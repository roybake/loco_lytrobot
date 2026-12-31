"""Sensor observations, tendon control and training randomization for LYT."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations import StatefulObservation, ObservationType
from loco_mujoco.core.control_functions import DefaultControl
from loco_mujoco.core.domain_randomizer.no_randomization import NoDomainRandomization
from loco_mujoco.core.initial_state_handler import InitialStateHandler
from loco_mujoco.core.terminal_state_handler import TerminalStateHandler
from loco_mujoco.core.reward import Reward
from .model import IMU_NAMES
from .contacts import contact_geometry, foot_force_ratio, foot_impact_penalty
from .footsteps import footstep_overlap
from .sheath import TendonSheath


def random_uniform(carry, shape, low, high, backend):
    key, subkey = jax.random.split(carry.key)
    values = jax.random.uniform(subkey, shape, minval=low, maxval=high)
    return backend.asarray(values), carry.replace(key=key)


def random_integer_inclusive(carry, low, high, backend):
    key, subkey = jax.random.split(carry.key)
    value = jax.random.randint(subkey, (), minval=int(low), maxval=int(high)+1)
    return backend.asarray(value), carry.replace(key=key)


def sensor_frame(imu, lengths, last_action, command, low, high, backend=np, tendon_velocity=None):
    """Shared simulation/hardware preprocessing; IMU is Nx6 (accel, gyro)."""
    imu = backend.asarray(imu) / backend.asarray([9.81, 9.81, 9.81, 10, 10, 10])
    length_obs = (backend.asarray(lengths) - (high+low)/2) / ((high-low)/2)
    components = [imu.reshape(-1), length_obs]
    if tendon_velocity is not None:
        components.append(backend.asarray(tendon_velocity))
    components.extend([last_action, command])
    return backend.clip(backend.concatenate(components), -20, 20)


def reference_at_phase(table, phase, backend=np):
    """Interpolate a cyclic control table in control-frame units."""
    table = backend.asarray(table)
    frames = table.shape[0]
    phase = phase % frames
    index = backend.astype(backend.floor(phase), int)
    fraction = phase-index
    return ((1-fraction)*backend.take(table, index, axis=0)
            +fraction*backend.take(table, (index+1) % frames, axis=0))


def tendon_velocity_from_lengths(lengths, previous, velocity, initialized, dt, scale, alpha, backend=np):
    derivative = backend.clip((lengths-previous)/dt, -20*scale, 20*scale)
    return backend.where(initialized, alpha*derivative+(1-alpha)*velocity, backend.zeros_like(lengths))


def standing_tendon_lengths(action, rest, scale, backend=np):
    shorten, extend = scale
    return rest + action * backend.where(action > 0, extend, shorten)


def filter_tendon_action(requested, applied, smoothing, max_length_rate, dt, half_range, backend=np):
    filtered = applied+smoothing*(requested-applied)
    delta = max_length_rate*dt/half_range
    return backend.clip(applied+backend.clip(filtered-applied, -delta, delta), -1, 1)


@struct.dataclass
class SensorState:
    history: object
    pipeline: object
    bias: object
    delay: object
    target_speed: object
    initialized: object
    previous_lengths: object
    tendon_velocity: object


class LYTSensorHistory(StatefulObservation):
    def __init__(self, obs_name="sensors", imu_names=IMU_NAMES, history_steps=5,
                 imu_noise_std=0.0, length_noise_std=0.0, imu_bias=0.0,
                 length_bias=0.0, delay_max_steps=0, speed_range=(0.6, 1.0),
                 tendon_velocity_scale=1.0, tendon_velocity_filter_alpha=1.0,
                 include_tendon_velocity=True, normalized_noise_std=0.0, **kwargs):
        super().__init__(obs_name, group="actor", allow_randomization=False, **kwargs)
        if history_steps < 1 or not 0 <= delay_max_steps <= 2:
            raise ValueError("history_steps >= 1 and delay_max_steps in [0, 2] are required")
        if not imu_names or len(set(imu_names)) != len(imu_names) or any(n not in IMU_NAMES for n in imu_names):
            raise ValueError("imu_names must select unique model IMU names")
        if any(not np.isfinite(x) or x < 0 for x in
               (imu_noise_std, length_noise_std, imu_bias, length_bias, normalized_noise_std)):
            raise ValueError("sensor noise and bias must be nonnegative")
        if len(speed_range) != 2 or not 0 <= speed_range[0] <= speed_range[1]:
            raise ValueError("speed_range must contain nonnegative ordered bounds")
        self.imu_names = tuple(imu_names)
        self.history_steps = history_steps
        self.imu_noise_std, self.length_noise_std = imu_noise_std, length_noise_std
        self.normalized_noise_std = normalized_noise_std
        self.imu_bias, self.length_bias = imu_bias, length_bias
        self.delay_max_steps, self.speed_range = delay_max_steps, tuple(speed_range)
        self.tendon_velocity_scale = tendon_velocity_scale
        self.tendon_velocity_filter_alpha = tendon_velocity_filter_alpha
        self.include_tendon_velocity = include_tendon_velocity
        if not np.isfinite(tendon_velocity_scale) or tendon_velocity_scale <= 0:
            raise ValueError("tendon_velocity_scale must be finite and positive")
        if not 0 < tendon_velocity_filter_alpha <= 1:
            raise ValueError("tendon_velocity_filter_alpha must be in (0, 1]")

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.sensor_ids = np.concatenate([
            np.arange(model.sensor_adr[model.sensor(name + kind).id],
                      model.sensor_adr[model.sensor(name + kind).id]+3)
            for name in self.imu_names for kind in ("acc", "gyro")])
        self.tendon_ids = model.actuator_trnid[:, 0].copy()
        self.low, self.high = model.actuator_ctrlrange.T.copy()
        self.measurement_dim = len(self.sensor_ids) + model.nu
        self.measurement_scale = np.concatenate((
            np.tile([9.81, 9.81, 9.81, 10.0, 10.0, 10.0], len(self.imu_names)),
            (self.high-self.low)/2))
        self.measurement_noise_std = np.sqrt(
            np.concatenate((np.full(len(self.sensor_ids), self.imu_noise_std),
                            np.full(model.nu, self.length_noise_std)))**2
            +(self.normalized_noise_std*self.measurement_scale)**2)
        # Frame: IMU + lengths + [velocity] + last_action + command
        velocity_dim = model.nu if self.include_tendon_velocity else 0
        self.frame_dim = self.measurement_dim + velocity_dim + model.nu + 3
        self.dim = self.history_steps * self.frame_dim
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-20.0]*self.dim, [20.0]*self.dim
        self._initialized_from_mj = True

    def init_state(self, env, key, model, data, backend):
        return SensorState(backend.zeros((self.history_steps, self.frame_dim)),
                           backend.zeros((3, self.measurement_dim)), backend.zeros(self.measurement_dim),
                           backend.asarray(0, dtype=int), backend.asarray(env.target_speed), backend.asarray(False),
                           backend.zeros(model.nu), backend.zeros(model.nu))

    def reset_state(self, env, model, data, carry, backend):
        state = self.init_state(env, carry.key, model, data, backend)
        bias_scale = np.concatenate((np.full(len(self.sensor_ids), self.imu_bias),
                                     np.full(model.nu, self.length_bias)))
        bias, carry = random_uniform(carry, (self.measurement_dim,), -1, 1, backend)
        delay, carry = random_uniform(carry, (), 0, self.delay_max_steps+1, backend)
        speed, carry = random_uniform(carry, (), *self.speed_range, backend)
        intensity = carry.domain_randomizer_state.episode_intensity
        if env.task == "deepmimic":
            speed = backend.asarray(env.target_speed)
        state = state.replace(bias=bias*backend.asarray(bias_scale)*intensity,
                             delay=(delay*intensity).astype(int), target_speed=speed,
                             previous_lengths=backend.zeros(model.nu), tendon_velocity=backend.zeros(model.nu))
        states = carry.observation_states.replace(**{self.name: state})
        return data, carry.replace(observation_states=states)

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        state = getattr(carry.observation_states, self.name)
        measurement = backend.concatenate((data.sensordata[self.sensor_ids], data.ten_length[self.tendon_ids]))
        key, subkey = jax.random.split(carry.key)
        randomizer = env._domain_randomizer
        noise_on_frame = randomizer.ramp_steps is not None and self.normalized_noise_std > 0
        if randomizer.enabled and not noise_on_frame:
            scale = backend.asarray(self.measurement_noise_std)*carry.domain_randomizer_state.episode_intensity
            measurement = measurement + state.bias + backend.asarray(jax.random.normal(subkey, measurement.shape))*scale
        pipeline = backend.concatenate((measurement[None], state.pipeline[:-1]), axis=0)
        pipeline = backend.where(state.initialized, pipeline, backend.broadcast_to(measurement, pipeline.shape))
        measured = pipeline[state.delay]

        # Calculate tendon velocity if enabled
        tendon_velocity = None
        lengths = measured[len(self.sensor_ids):]
        if self.include_tendon_velocity:
            tendon_velocity = tendon_velocity_from_lengths(
                lengths, state.previous_lengths, state.tendon_velocity, state.initialized,
                env.dt, self.tendon_velocity_scale, self.tendon_velocity_filter_alpha, backend)
            tendon_velocity = tendon_velocity/self.tendon_velocity_scale

        command = self.command(env, data, carry, backend)
        frame = sensor_frame(measured[:len(self.sensor_ids)].reshape((-1, 6)),
                             measured[len(self.sensor_ids):], carry.control_func_state.applied,
                             command, backend.asarray(self.low), backend.asarray(self.high), backend,
                             tendon_velocity=tendon_velocity)
        if noise_on_frame and randomizer.enabled and not randomizer.nominal:
            # Noise the normalized actor readings, including velocity and last control.
            # Keep commands and the length samples used for differentiation clean.
            proprio = frame[:-command.size]
            rnd = carry.domain_randomizer_state
            intensity = rnd.episode_intensity if env.course is not None else randomizer.intensity(rnd.schedule_steps, backend)
            noise = backend.asarray(jax.random.uniform(subkey, proprio.shape, minval=-1.0, maxval=1.0))
            frame = backend.concatenate((proprio + noise*self.normalized_noise_std*intensity, frame[-command.size:]))
        history = backend.concatenate((state.history[1:], frame[None]), axis=0)
        history = backend.where(state.initialized, history, backend.broadcast_to(frame, history.shape))

        # Update state with new tendon velocity info
        new_state = state.replace(history=history, pipeline=pipeline, initialized=backend.asarray(True))
        if self.include_tendon_velocity:
            new_state = new_state.replace(previous_lengths=lengths,
                                         tendon_velocity=tendon_velocity * self.tendon_velocity_scale)

        carry = carry.replace(key=key, observation_states=carry.observation_states.replace(**{self.name: new_state}))
        return history.ravel(), carry

    def command(self, env, data, carry, backend):
        speed = carry.observation_states.sensors.target_speed
        if env.task == "deepmimic":
            phase = carry.traj_state.subtraj_step_no / (env.th.len_trajectory(0)-1)
            return backend.asarray([speed/3, backend.sin(2*backend.pi*phase), backend.cos(2*backend.pi*phase)])
        return backend.asarray([speed/3, 0.0, 0.0])


@struct.dataclass
class TendonControlState:
    applied: object
    previous: object
    queue: object
    delay: object


class LYTTendonControl(DefaultControl):
    def __init__(self, env, smoothing=0.5, max_length_rate=1.0, delay_max_steps=0):
        if not 0 < smoothing <= 1 or max_length_rate <= 0 or not 0 <= delay_max_steps <= 2:
            raise ValueError("Invalid tendon smoothing/rate/delay configuration")
        self.smoothing, self.max_length_rate, self.delay_max_steps = smoothing, max_length_rate, delay_max_steps
        self.length_rates = np.asarray(max_length_rate)
        if env.model.nuser_actuator:
            # MJCF user[0] is the module's rated speed in m/s. Zero keeps the global limit.
            rated = env.model.actuator_user[:, 0]
            self.length_rates = np.where(rated > 0, np.minimum(rated, max_length_rate), max_length_rate)
        self.tendon_ids = env.model.actuator_trnid[:, 0].copy()
        if env.reference_control:
            self.mode = "reference_length_residual"
        else:
            self.mode = "standing_length_offset"
            low, high = env.model.actuator_ctrlrange.T
            self.action_offset = env.model.key("feet_down").ctrl.copy()
            self.action_scale = np.stack((self.action_offset-low, high-self.action_offset))
        self.residual_scale = -env.model.actuator_forcerange[:, 0]/env.model.actuator_gainprm[:, 0]
        super().__init__(env)

    def init_state(self, env, key, model, data, backend):
        return TendonControlState(backend.zeros(model.nu), backend.zeros(model.nu),
                                  backend.zeros((3, model.nu)), backend.asarray(0, dtype=int))

    def reset(self, env, model, data, carry, backend):
        # Initialize to measured length, avoiding a force impulse at RSI reset.
        initial = backend.clip((data.ten_length[self.tendon_ids]-self.norm_act_mean)/self.norm_act_delta, -1, 1)
        if env.reference_config.get("recorded_commands", False):
            carry = carry.replace(reward_state=carry.reward_state.replace(previous_action=initial))
        delay, carry = random_uniform(carry, (), 0, self.delay_max_steps+1, backend)
        delay = (delay*carry.domain_randomizer_state.episode_intensity).astype(int)
        state = TendonControlState(initial, initial, backend.tile(initial, (3, 1)), delay)
        ctrl = self.norm_act_mean + initial*self.norm_act_delta
        if backend == np:
            data.ctrl[:] = ctrl
        else:
            data = data.replace(ctrl=ctrl)
        randomization = carry.domain_randomizer_state
        randomization = randomization.replace(control_history=backend.broadcast_to(
            ctrl, randomization.control_history.shape))
        carry = carry.replace(domain_randomizer_state=randomization)
        return data, carry.replace(control_func_state=state)

    def generate_action(self, env, action, model, data, carry, backend):
        state = carry.control_func_state
        requested = backend.clip(action, -1, 1)
        if self.mode == "standing_length_offset":
            lengths = standing_tendon_lengths(requested, self.action_offset, self.action_scale, backend)
            requested = backend.clip((lengths-self.norm_act_mean)/self.norm_act_delta, -1, 1)
        elif self.mode == "reference_length_residual":
            if env.walking_commands is not None:
                command = env.obs_container["sensors"].command(env, data, carry, backend)
                base = command[-model.nu:]*self.norm_act_delta+self.norm_act_mean
            else:
                index = backend.minimum(carry.traj_state.subtraj_step_no+1, len(env.reference_tendon_commands)-1)
                base = backend.asarray(env.reference_tendon_commands)[index]
            lengths = base+requested*backend.asarray(self.residual_scale)
            requested = backend.clip((lengths-self.norm_act_mean)/self.norm_act_delta, -1, 1)
        requested = backend.clip(requested*carry.domain_randomizer_state.tendon_scale, -1, 1)
        # Delay/smooth/rate-limit the complete physical command, including the
        # reference. Sensor history always records that absolute command.
        queue = backend.concatenate((requested[None], state.queue[:-1]), axis=0)
        requested = queue[state.delay]
        applied = filter_tendon_action(requested, state.applied, self.smoothing, backend.asarray(self.length_rates),
                                      env.dt, backend.asarray(self.norm_act_delta), backend)
        state = state.replace(applied=applied, previous=state.applied, queue=queue)
        return self.norm_act_mean+applied*self.norm_act_delta, carry.replace(control_func_state=state)


class LYTInitialState(InitialStateHandler):
    def __init__(self, env, rsi_probability=0.9):
        if not 0 <= rsi_probability <= 1:
            raise ValueError("rsi_probability must be in [0, 1]")
        self.rsi_probability = rsi_probability

    def reset(self, env, model, data, carry, backend):
        if not env.fixed_start:
            phase, carry = random_uniform(carry, (), 0, env.th.len_trajectory(0)-1, backend)
            step = phase.astype(int)
            carry = carry.replace(traj_state=carry.traj_state.replace(
                subtraj_step_no=step, subtraj_step_no_init=step))
        if env.task == "deepmimic":
            value, carry = random_uniform(carry, (), 0, 1, backend)
            step = backend.where(value < self.rsi_probability, carry.traj_state.subtraj_step_no, 0)
            carry = carry.replace(traj_state=carry.traj_state.replace(
                subtraj_step_no=step, subtraj_step_no_init=step))
        sample = env.th.get_current_traj_data(carry, backend)
        qpos = backend.array(sample.qpos)
        qvel = backend.array(sample.qvel)
        recorded = env.task == "amp" and env.reference_config.get("recorded_commands", False)
        if env.task == "amp":
            from .walking import (sample_walking_command_speed, rotate_quaternion, walking_reference_pose,
                                  walking_reference_height, STANDING_TRANSITION_SPEED, yaw)
            route = None
            if recorded:
                choice, carry = random_uniform(carry, (), 0, 1, backend)
                moving = (choice < self.rsi_probability) & (not env.fixed_start)
                qpos = backend.where(moving, qpos, backend.asarray(env.standing_qpos))
            if env.course is not None:
                xy, route, turn, carry = env.course.sample(env, moving, carry, backend)
                heading, speed = route.target(xy, backend)
                heading = heading - turn - yaw(qpos[3:7], backend)
                surface = env.course.spawn_height(xy, heading, moving, carry.traj_state.subtraj_step_no, backend)
            else:
                choice, carry = random_uniform(carry, (), 0, len(env.spawn_offsets), backend)
                if env.fixed_start:
                    choice = backend.asarray(0)
                offset = backend.asarray(env.spawn_offsets)[choice.astype(int)]
                xy, surface = offset[:2], offset[2]
            if backend == np:
                qpos[:2] = xy
                qpos[2] += surface
            else:
                qpos = qpos.at[:2].set(xy).at[2].add(surface)
            if env.walking_commands is not None:
                if recorded:
                    if route is None:
                        speed, carry = sample_walking_command_speed(env, carry, backend, standing_probability=0.0)
                        heading = backend.where(moving, 0.0, -yaw(qpos[3:7], backend))
                    speed = backend.where(moving, speed, 0.0)
                    qvel = qvel*(speed/env.reference_speed)
                else:
                    speed, carry = sample_walking_command_speed(env, carry, backend)
                    heading, carry = random_uniform(carry, (), -np.pi, np.pi, backend)
                    if env.fixed_start:
                        speed = backend.asarray(env.target_speed)
                        heading = backend.asarray(0.0)
                    if env.walking_commands["initial_stand_time"] > 0:
                        speed = backend.asarray(0.0)
                        carry = carry.replace(traj_state=carry.traj_state.replace(
                            subtraj_step_no=backend.asarray(0, dtype=int),
                            subtraj_step_no_init=backend.asarray(0, dtype=int)))
                    qpos = walking_reference_pose(qpos, env.standing_qpos, speed, STANDING_TRANSITION_SPEED, backend)
                    height, vertical_velocity = walking_reference_height(
                        env, speed, carry.traj_state.subtraj_step_no, backend)
                    qpos = backend.concatenate((qpos[:2], (height+surface)[None], qpos[3:]))
                    qvel = qvel*(speed/env.reference_speed)
                    qvel = backend.concatenate((qvel[:2], vertical_velocity[None], qvel[3:]))
                sensor = carry.observation_states.sensors.replace(target_speed=speed, route=route)
                carry = carry.replace(observation_states=carry.observation_states.replace(sensors=sensor))
                c, s = backend.cos(heading), backend.sin(heading)
                velocity = backend.stack((c*qvel[0]-s*qvel[1], s*qvel[0]+c*qvel[1]))
                quaternion = rotate_quaternion(qpos[3:7], heading, backend)
                if backend == np:
                    qpos[3:7], qvel[:2] = quaternion, velocity
                else:
                    qpos = qpos.at[3:7].set(quaternion)
                    qvel = qvel.at[:2].set(velocity)
        if backend == np:
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            mujoco.mj_forward(model, data)
        else:
            from mujoco import mjx
            data = data.replace(qpos=qpos, qvel=qvel)
            if recorded:
                # Reward and control reset need foot poses and tendon lengths.
                # LYTRobot runs full dynamics once the new controls are in place.
                data = mjx.tendon(model, mjx.com_pos(model, mjx.kinematics(model, data)))
            else:
                data = mjx.forward(model, data)
        return data, carry


@struct.dataclass
class RandomizationState:
    mass: object
    friction: object
    damping: object
    strength: object
    schedule_steps: object
    episode_intensity: object
    payload: object
    gravity: object
    ground_friction: object
    tendon_scale: object
    sheath_mu: object
    action_delay: object
    control_history: object
    push_remaining: object
    push_wait: object
    push_vector: object
    push_body_id: object
    group: object


class LYTRandomizer(NoDomainRandomization):
    def __init__(self, env, enabled=True, mass_range=(0.85, 1.15), friction_range=(0.6, 1.3),
                 damping_range=(0.8, 1.2), strength_range=(0.8, 1.2), push_force=40.0, push_interval=250,
                 payload_mass_range=(0.0, 0.0), gravity_range=None, ground_friction_range=None,
                 tendon_length_scale_range=(1.0, 1.0), action_noise_std=0.0, action_delay_ms_range=(0.0, 0.0),
                 push_force_range=None, push_interval_range=None, push_duration_range=(1, 1),
                 start_steps=0, ramp_steps=None, sheath_mu_range=(0.0, 0.0), sheath_friction_limit_n=0.0):
        super().__init__(env)
        self.terrain = env.terrain_types == ["complex"]
        self.enabled = enabled
        if start_steps < 0 or (ramp_steps is not None and ramp_steps <= 0):
            raise ValueError("Require start_steps >= 0 and ramp_steps > 0")
        self.start_steps, self.ramp_steps = start_steps, ramp_steps
        self.nominal = False
        self.full_steps = start_steps + (ramp_steps or 0)
        # Standalone randomized evaluation uses full intensity. Training supplies its clock.
        self.initial_steps, self.steps_per_tick = self.full_steps, 0
        self.ranges = (tuple(mass_range), tuple(friction_range), tuple(damping_range), tuple(strength_range))
        self.baseline = {name: getattr(env.model, name).copy() for name in
                         ("body_mass", "body_inertia", "geom_friction", "dof_damping", "actuator_gainprm", "actuator_biasprm")}
        self.baseline_gravity = env.model.opt.gravity.copy()
        self.root_id = env.model.body("pelvis").id
        self.push_body_ids = np.flatnonzero((env.model.body_rootid == self.root_id) & (env.model.body_mass > 0))
        self.parent_ids = env.model.body_parentid.copy()
        self.ground_ids = np.flatnonzero((env.model.geom_bodyid == 0)
                                        & ((env.model.geom_contype != 0) | (env.model.geom_conaffinity != 0)))
        self.payload_range = tuple(payload_mass_range)
        gravity = abs(float(self.baseline_gravity[2]))
        self.gravity_range = tuple(gravity_range) if gravity_range is not None else (gravity, gravity)
        self.ground_friction_range = tuple(ground_friction_range) if ground_friction_range is not None else None
        self.tendon_range = tuple(tendon_length_scale_range)
        self.sheath_mu_range = tuple(sheath_mu_range)
        if not np.isfinite(sheath_friction_limit_n) or sheath_friction_limit_n < 0:
            raise ValueError("sheath_friction_limit_n must be finite and nonnegative")
        self.action_noise_std = float(action_noise_std)
        self.delay_ms_range = tuple(action_delay_ms_range)
        self.force_range = tuple(push_force_range) if push_force_range is not None else (0.0, push_force)
        self.interval_range = tuple(push_interval_range) if push_interval_range is not None else (push_interval, push_interval)
        self.duration_range = tuple(push_duration_range)
        positive_ranges = (*self.ranges, self.gravity_range, self.tendon_range,
                           self.interval_range, self.duration_range)
        if self.ground_friction_range is not None:
            positive_ranges += (self.ground_friction_range,)
        for bounds in (*positive_ranges, self.payload_range, self.delay_ms_range, self.force_range, self.sheath_mu_range):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError("Randomization ranges must have finite, nonnegative, ordered bounds")
        if (any(bounds[0] <= 0 for bounds in positive_ranges)
                or any(int(value) != value for bounds in (self.interval_range, self.duration_range,
                                                         self.delay_ms_range, self.force_range) for value in bounds)
                or not np.isfinite(self.action_noise_std) or self.action_noise_std < 0):
            raise ValueError("Physical scales must be positive; push steps, delay ms and force N must be integers; "
                             "action noise must be nonnegative")
        self.timestep = env.simulation_dt
        self.history_size = max(2, int(np.ceil(self.delay_ms_range[1]/1000/self.timestep))+2)
        self.sheath = (TendonSheath(env.model, sheath_friction_limit_n)
                       if enabled and sheath_friction_limit_n > 0 and self.sheath_mu_range[1] > 0 else None)

    def set_training_progress(self, completed, num_envs):
        self.initial_steps = min(completed, self.full_steps)
        self.steps_per_tick = num_envs

    def intensity(self, steps, backend):
        if not self.enabled or self.ramp_steps is None:
            return float(self.enabled)
        return backend.clip((steps - self.start_steps) / self.ramp_steps, 0.0, 1.0)

    def init_state(self, env, key, model, data, backend):
        # Terrain groups 0 and 1 get pushes, 2 has parameter noise only, 3 stays nominal.
        group = (jax.lax.axis_index("env") % 4 if self.terrain and self.steps_per_tick and backend == jnp
                 else backend.asarray(0, dtype=int))
        return RandomizationState(backend.ones(model.nbody), backend.ones(()), backend.ones(model.nv),
                                  backend.ones(model.nu), backend.asarray(self.initial_steps, dtype=int),
                                  backend.asarray(0.0),
                                  backend.asarray(0.0), backend.asarray(abs(self.baseline_gravity[2])),
                                  backend.asarray(self.baseline["geom_friction"][self.ground_ids[0], 0]),
                                  backend.ones(model.nu), backend.zeros(model.ntendon), backend.asarray(0.0),
                                  backend.zeros((self.history_size, model.nu)), backend.asarray(0, dtype=int),
                                  backend.asarray(self.interval_range[0], dtype=int), backend.zeros(3),
                                  backend.asarray(self.root_id, dtype=int), group)

    def reset(self, env, model, data, carry, backend):
        state = self.init_state(env, carry.key, model, data, backend)
        # A compact reset batch has different row indices from the running worlds.
        state = state.replace(group=carry.domain_randomizer_state.group)
        steps = carry.domain_randomizer_state.schedule_steps
        intensity = self.intensity(steps, backend) * (state.group != 3)
        state = state.replace(schedule_steps=steps, episode_intensity=backend.asarray(intensity))
        if self.enabled and not self.nominal:
            def blend(value, nominal):
                return value if self.ramp_steps is None else nominal + intensity * (value - nominal)

            values = []
            for shape, bounds in zip(((model.nbody,), (), (model.nv,), (model.nu,)), self.ranges):
                value, carry = random_uniform(carry, shape, *bounds, backend)
                values.append(blend(value, 1.0))
            payload, carry = random_uniform(carry, (), *self.payload_range, backend)
            gravity, carry = random_uniform(carry, (), *self.gravity_range, backend)
            tendon, carry = random_uniform(carry, (model.nu,), *self.tendon_range, backend)
            if self.ramp_steps is not None:
                bounds = [round(ms / (1000*self.timestep)) for ms in self.delay_ms_range]
                ticks, carry = random_integer_inclusive(carry, *bounds, backend)
                delay = backend.rint(intensity * ticks) * self.timestep
            else:
                delay_ms, carry = random_integer_inclusive(carry, *self.delay_ms_range, backend)
                delay = delay_ms / 1000
            wait, carry = random_uniform(carry, (), self.interval_range[0], self.interval_range[1]+1, backend)
            state = state.replace(mass=values[0], friction=values[1], damping=values[2], strength=values[3],
                                  payload=blend(payload, 0.0), gravity=blend(gravity, state.gravity),
                                  tendon_scale=blend(tendon, 1.0), action_delay=delay,
                                  push_wait=wait.astype(int))
            if self.ground_friction_range is not None:
                friction, carry = random_uniform(carry, (), *self.ground_friction_range, backend)
                state = state.replace(ground_friction=blend(friction, state.ground_friction))
            if self.sheath is not None:
                mu, carry = random_uniform(carry, (model.ntendon,), *self.sheath_mu_range, backend)
                state = state.replace(sheath_mu=blend(mu, 0.0))
        carry = carry.replace(domain_randomizer_state=state)
        if backend == np:
            if self.sheath is not None:
                model.tendon_frictionloss[:] = 0.0
            model, data, carry = self._apply(model, data, carry, backend)
            qpos, qvel, ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
            mujoco.mj_setConst(model, data)
            # mj_setConst computes constants at qpos0 and changes derived
            # quantities, so restore the reference state's kinematics.
            data.qpos[:], data.qvel[:], data.ctrl[:] = qpos, qvel, ctrl
            mujoco.mj_forward(model, data)
        return data, carry

    def _apply(self, model, data, carry, backend):
        if self.nominal:
            return model, data, carry
        s = carry.domain_randomizer_state
        values = {
            "body_mass": backend.asarray(self.baseline["body_mass"])*s.mass,
            "body_inertia": backend.asarray(self.baseline["body_inertia"])*s.mass[:, None],
            "geom_friction": backend.asarray(self.baseline["geom_friction"])*s.friction,
            "dof_damping": backend.asarray(self.baseline["dof_damping"])*s.damping,
            "actuator_gainprm": backend.asarray(self.baseline["actuator_gainprm"])*s.strength[:, None],
            "actuator_biasprm": backend.asarray(self.baseline["actuator_biasprm"])*s.strength[:, None],
        }
        gravity = backend.array(self.baseline_gravity)
        if backend == np:
            values["body_mass"][self.root_id] += s.payload
            gravity[2] = -s.gravity
            if self.ground_friction_range is not None and self.enabled:
                values["geom_friction"][self.ground_ids, 0] = s.ground_friction
        else:
            values["body_mass"] = values["body_mass"].at[self.root_id].add(s.payload)
            gravity = gravity.at[2].set(-s.gravity)
            if self.ground_friction_range is not None and self.enabled:
                values["geom_friction"] = values["geom_friction"].at[self.ground_ids, 0].set(s.ground_friction)
        subtree_mass = backend.array(values["body_mass"])
        for body in range(len(self.parent_ids)-1, 0, -1):
            parent = int(self.parent_ids[body])
            if backend == np:
                subtree_mass[parent] += subtree_mass[body]
            else:
                subtree_mass = subtree_mass.at[parent].add(subtree_mass[body])
        values["body_subtreemass"] = subtree_mass
        if backend == np:
            for name, value in values.items():
                getattr(model, name)[:] = value
            model.opt.gravity[:] = gravity
        else:
            model = model.replace(**values, opt=model.opt.replace(gravity=gravity))
        return model, data, carry

    def update(self, env, model, data, carry, backend):
        # Native MuJoCo keeps the model parameters applied at reset. MJX needs
        # them in each step because its model is shared across environments.
        if backend == np and not self.enabled:
            return model, data, carry
        if backend != np:
            model, data, carry = self._apply(model, data, carry, backend)
        s = carry.domain_randomizer_state
        # Saturation keeps a multi-billion-step run inside JAX's int32 range.
        steps = s.schedule_steps + backend.minimum(self.steps_per_tick, self.full_steps - s.schedule_steps)
        if self.nominal:
            return model, data, carry.replace(domain_randomizer_state=s.replace(schedule_steps=steps))
        key, subkey = jax.random.split(carry.key)
        direction = backend.asarray(jax.random.normal(subkey, (3,)))
        direction = direction/backend.maximum(backend.linalg.norm(direction), 1e-6)
        carry = carry.replace(key=key)
        magnitude, carry = random_integer_inclusive(carry, *self.force_range, backend)
        body_index, carry = random_integer_inclusive(carry, 0, len(self.push_body_ids)-1, backend)
        sampled_body_id = backend.asarray(self.push_body_ids)[body_index]
        duration, carry = random_uniform(carry, (), self.duration_range[0], self.duration_range[1]+1, backend)
        interval, carry = random_uniform(carry, (), self.interval_range[0], self.interval_range[1]+1, backend)
        active = s.push_remaining > 0
        intensity = s.episode_intensity if self.terrain else self.intensity(s.schedule_steps, backend)
        countdown = (s.group < 2) & ~active & (intensity > 0)
        start = countdown & (s.push_wait <= 1)
        body_id = backend.where(start, sampled_body_id, s.push_body_id)
        vector = backend.where(start, direction*magnitude*intensity, backend.where(active, s.push_vector, 0.0))
        remaining = backend.where(start, duration.astype(int)-1, backend.maximum(s.push_remaining-1, 0))
        wait = backend.where(start, interval.astype(int), s.push_wait - countdown.astype(int))
        forces = backend.zeros((model.nbody, 6))
        if backend == np:
            forces[body_id, :3] = vector
            data.xfrc_applied[:] = forces
        else:
            forces = forces.at[body_id, :3].set(vector)
            data = data.replace(xfrc_applied=forces)
        return model, data, carry.replace(domain_randomizer_state=s.replace(
            schedule_steps=steps, push_remaining=remaining, push_wait=wait, push_vector=vector,
            push_body_id=body_id))

    def update_action(self, env, action, model, data, carry, backend):
        if self.nominal or not self.enabled or self.action_noise_std == 0:
            return action, carry
        key, subkey = jax.random.split(carry.key)
        if self.ramp_steps is not None:
            action = backend.clip(action, -1, 1)
        noise = backend.asarray(jax.random.normal(subkey, action.shape))
        action = backend.clip(action + noise*self.action_noise_std*carry.domain_randomizer_state.episode_intensity, -1, 1)
        return action, carry.replace(key=key)

    def simulate(self, env, model, data, carry, backend):
        """Apply delayed controls at their arrival time within each physics tick."""
        from mujoco import mjx
        state = carry.domain_randomizer_state
        if backend == jnp and env.reference_config.get("recorded_commands", False):
            # The control tick ends with a full forward pass at the integrated pose.
            flags = model.opt.disableflags | mjx.DisableBit.SENSOR
            model = model.replace(opt=model.opt.replace(disableflags=flags))
        if self.nominal:
            return jax.lax.fori_loop(0, env._n_substeps, lambda _, d: mjx.step(model, d), data), carry

        def physics_step(system, data):
            if self.sheath is not None:
                system = self.sheath.apply(system, data, state.sheath_mu, backend)
            if backend == np:
                mujoco.mj_step(system, data)
                return data
            return mjx.step(system, data)

        if self.delay_ms_range[1] == 0 or (self.ramp_steps is not None and not self.enabled):
            if backend == np:
                if self.sheath is None:
                    mujoco.mj_step(model, data, env._n_substeps)
                else:
                    for _ in range(env._n_substeps):
                        data = physics_step(model, data)
            else:
                data = jax.lax.fori_loop(0, env._n_substeps, lambda _, x: physics_step(model, x), data)
            return data, carry
        command = backend.array(data.ctrl)
        if self.ramp_steps is not None:
            ticks = backend.rint(state.action_delay / self.timestep).astype(int)
        else:
            ticks = backend.floor(state.action_delay/self.timestep).astype(int)
            remainder = state.action_delay-ticks*self.timestep

        def step(_, runner):
            data, history = runner
            history = backend.concatenate((command[None], history[:-1]), axis=0)
            if self.ramp_steps is not None:
                ctrl = history[ticks]
                if backend == np:
                    data.ctrl[:] = ctrl
                else:
                    data = data.replace(ctrl=ctrl)
                return physics_step(model, data), history
            before, after = history[ticks+1], history[ticks]
            first_dt = backend.where(remainder > 0, remainder, self.timestep/2)
            first_ctrl = backend.where(remainder > 0, before, after)
            if backend == np:
                model.opt.timestep = float(first_dt)
                data.ctrl[:] = first_ctrl
                physics_step(model, data)
                model.opt.timestep = float(self.timestep-first_dt)
                data.ctrl[:] = after
                physics_step(model, data)
            else:
                first_model = model.replace(opt=model.opt.replace(timestep=first_dt))
                second_model = model.replace(opt=model.opt.replace(timestep=self.timestep-first_dt))
                data = physics_step(first_model, data.replace(ctrl=first_ctrl))
                data = physics_step(second_model, data.replace(ctrl=after))
            return data, history

        if backend == np:
            history = state.control_history
            try:
                for i in range(env._n_substeps):
                    data, history = step(i, (data, history))
            finally:
                model.opt.timestep = self.timestep
        else:
            data, history = jax.lax.fori_loop(0, env._n_substeps, step, (data, state.control_history))
        return data, carry.replace(domain_randomizer_state=state.replace(control_history=history))


def motion_tracking_errors(env, data, carry, backend):
    """Signed joint and identity-preserving world foot errors at this phase."""
    ref = env.th.get_current_traj_data(carry, backend)
    index = carry.traj_state.subtraj_step_no
    joints = data.qpos[env.tracking_qpos_indices]-ref.qpos[env.tracking_qpos_indices]
    feet = data.xpos[env.foot_body_ids]-backend.asarray(env.reference_feet)[index]
    return joints, feet


def ground_contacts(env, data, backend):
    """Geometric ground contact per labelled foot, usable on CPU and MJX."""
    pairs, distances, _ = contact_geometry(env, data, backend)
    bodies = backend.asarray(env.model.geom_bodyid)[backend.maximum(pairs, 0)]
    foot = backend.any(bodies[:, :, None, None]
                       == backend.asarray(env.foot_contact_body_ids)[None, None, :, :], axis=(1, 3))
    terrain = backend.any(pairs[:, :, None] == backend.asarray(env.ground_geom_ids)[None, None, :], axis=(1, 2))
    active = terrain & backend.all(pairs >= 0, axis=1) & (distances <= 0.002)
    return backend.any(foot & active[:, None], axis=0)


class LYTTerminal(TerminalStateHandler):
    """End failed physical episodes; all reference errors only assess quality."""

    def __init__(self, env, max_root_error=0.75, max_foot_error=0.20, max_joint_error=0.60,
                 fall_height=0.48, max_height=1.25, min_upright_z=0.35, reference_height=False):
        super().__init__(env)
        for name, value in (("max_root_error", max_root_error), ("max_foot_error", max_foot_error),
                            ("max_joint_error", max_joint_error)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.max_root_error = max_root_error
        self.max_foot_error, self.max_joint_error = max_foot_error, max_joint_error
        self.fall_height, self.max_height = fall_height, max_height
        self.min_upright_z, self.reference_height = min_upright_z, reference_height
        self.nominal_root_height = float(env.model.qpos0[2])

    def reset(self, env, model, data, carry, backend):
        return data, carry

    def health_failed(self, env, data, backend, carry=None):
        if env.task == "deepmimic":
            ground = backend.maximum(env.stair_height(data.qpos[0], backend),
                                     env.terrain_height(data.qpos[0], data.qpos[1], backend))
        else:
            ground = env.terrain_height(data.qpos[0], data.qpos[1], backend)
        height = data.qpos[2]-ground
        if self.reference_height:
            carry = env._additional_carry if carry is None else carry
            ref = env.th.get_current_traj_data(carry, backend)
            reference_height = ref.qpos[2]
            if env.walking_commands is not None:
                from .walking import walking_gait_speed, walking_reference_height
                sensor = carry.observation_states.sensors
                gait_speed = walking_gait_speed(sensor.reward_speed, sensor.reward_yaw_rate, env.turn_radius, backend)
                reference_height, _ = walking_reference_height(
                    env, gait_speed, sensor.phase, backend, blend=sensor.reward_walk_blend)
            height = data.qpos[2]-reference_height+self.nominal_root_height
        # z projection of pelvis local z for wxyz quaternion.
        upright = 1-2*(data.qpos[4]**2+data.qpos[5]**2)
        invalid = ~backend.all(backend.isfinite(data.qpos)) | ~backend.all(backend.isfinite(data.qvel))
        if self.reference_height:
            invalid = invalid | ~backend.all(backend.isfinite(data.ctrl))
        return invalid | (height < self.fall_height) | (height > self.max_height) | (upright < self.min_upright_z)

    def route_failed(self, env, data, carry, backend):
        if env.task != "deepmimic":
            return backend.asarray(False)
        ref = env.th.get_current_traj_data(carry, backend)
        return backend.sum((data.qpos[:3]-ref.qpos[:3])**2) > self.max_root_error**2

    def motion_failed(self, env, data, carry, backend):
        # Diagnostic only: pose/foot errors already lower imitation reward.
        # Cutting on these errors prevents the policy from learning recovery.
        if env.task != "deepmimic":
            return backend.asarray(False)
        joints, feet = motion_tracking_errors(env, data, carry, backend)
        return (backend.any(backend.abs(joints) > self.max_joint_error)
                | backend.any(backend.sum(feet**2, axis=-1) > self.max_foot_error**2))

    def tracking_failed(self, env, data, carry, backend):
        return self.route_failed(env, data, carry, backend)

    def check(self, env, data, carry, backend):
        return self.health_failed(env, data, backend, carry)

    def is_absorbing(self, env, obs, info, data, carry):
        return self.check(env, data, carry, np), carry

    def mjx_is_absorbing(self, env, obs, info, data, carry):
        return self.check(env, data, carry, jnp), carry


class LYTReward(Reward):
    @property
    def requires_trajectory(self):
        return self.task == "deepmimic"

    TRACKING_TERMS = ("pose", "velocity", "foot", "root", "root_velocity", "contact", "footstep")

    def __init__(self, env, pose_scale=2.0, velocity_scale=0.1, foot_scale=40.0,
                 root_scale=20.0, root_velocity_scale=4.0, action_rate_weight=0.02,
                 weights=None, flight_penalty_weight=1.0, foot_impact_penalty_coef=0.05):
        super().__init__(env)
        self.task = env.task
        self.pose_scale, self.velocity_scale = pose_scale, velocity_scale
        self.foot_scale, self.root_scale = foot_scale, root_scale
        self.root_velocity_scale = root_velocity_scale
        self.action_rate_weight = action_rate_weight
        # DeepMimic pose/velocity/end-effector/root split, plus root linear
        # velocity, reference contact timing and reference tread landing.
        weights = {"pose": 0.45, "velocity": 0.10, "foot": 0.15, "root": 0.10,
                   "root_velocity": 0.10, "contact": 0.05, "footstep": 0.05, **dict(weights or {})}
        unknown = set(weights)-set(self.TRACKING_TERMS)
        if unknown:
            raise ValueError(f"Unknown reward weights {sorted(unknown)}")
        for name, value in (*((f"weights.{k}", v) for k, v in weights.items()),
                            ("flight_penalty_weight", flight_penalty_weight),
                            ("foot_impact_penalty_coef", foot_impact_penalty_coef)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("At least one reward weight must be positive")
        # Normalized so that exact reference tracking earns 1 per step.
        self.weights = {name: float(weights[name])/total for name in self.TRACKING_TERMS}
        self.flight_penalty_weight = flight_penalty_weight
        self.foot_impact_penalty_coef = foot_impact_penalty_coef

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        control = carry.control_func_state
        smooth = self.action_rate_weight*backend.mean((control.applied-control.previous)**2)
        if env.task == "amp":
            target = carry.observation_states.sensors.target_speed
            speed = backend.exp(-4*(data.qvel[0]-target)**2-4*data.qvel[1]**2)
            upright = backend.clip(1-2*(data.qpos[4]**2+data.qpos[5]**2), 0, 1)
            supported = backend.any(ground_contacts(env, data, backend))
            reward = backend.where(supported, backend.maximum(0.7*speed+0.3*upright-smooth, 0),
                                   -self.flight_penalty_weight)
        else:
            ref = env.th.get_current_traj_data(carry, backend)
            joints, feet = motion_tracking_errors(env, data, carry, backend)
            quat_norm = backend.linalg.norm(data.qpos[3:7])*backend.linalg.norm(ref.qpos[3:7])
            quat_dot = backend.clip(backend.abs(backend.dot(data.qpos[3:7], ref.qpos[3:7]))/quat_norm, 0, 1)
            root_angle = 2*backend.arccos(quat_dot)
            pose = backend.exp(-self.pose_scale*(backend.sum(joints**2)+root_angle**2))
            joint_velocity = data.qvel[env.tracking_qvel_indices]-ref.qvel[env.tracking_qvel_indices]
            velocity = backend.exp(-self.velocity_scale*(backend.sum(joint_velocity**2)
                                      +backend.sum((data.qvel[3:6]-ref.qvel[3:6])**2)))
            # Labelled world foot positions also reject swapped or collapsed legs.
            foot = backend.exp(-self.foot_scale*backend.sum(feet**2))
            root = backend.exp(-self.root_scale*backend.sum((data.qpos[:3]-ref.qpos[:3])**2))
            # World-frame linear root velocity: the route must be covered at
            # the demonstrated speed, not merely reached later.
            root_velocity = backend.exp(-self.root_velocity_scale*backend.sum((data.qvel[:3]-ref.qvel[:3])**2))
            contacts = ground_contacts(env, data, backend)
            expected_contacts = backend.asarray(env.reference_contacts)[carry.traj_state.subtraj_step_no]
            contact = 1-backend.mean((contacts != expected_contacts).astype(float))
            ratios = footstep_overlap(env, data, carry, backend)
            due = backend.asarray(env.reference_footstep_frames)[carry.traj_state.subtraj_step_no] == carry.traj_state.subtraj_step_no
            # No labelled landing is due during flight: nothing to miss.
            landing = backend.where(backend.any(due), backend.sum(ratios)/backend.maximum(backend.sum(due), 1), 1.0)
            terms = {"pose": pose, "velocity": velocity, "foot": foot, "root": root,
                     "root_velocity": root_velocity, "contact": contact, "footstep": landing}
            tracking = sum(self.weights[name]*terms[name] for name in self.TRACKING_TERMS)
            reward = backend.maximum(tracking-smooth, 0.0)
        impact = foot_impact_penalty(foot_force_ratio(env, data, carry, backend), backend)
        return backend.where(absorbing, 0.0, reward)-self.foot_impact_penalty_coef*impact, carry


for component in (LYTSensorHistory, LYTTendonControl, LYTInitialState, LYTRandomizer, LYTTerminal, LYTReward):
    component.register()
ObservationType.register(LYTSensorHistory)
