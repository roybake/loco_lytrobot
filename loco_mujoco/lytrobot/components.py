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
from .contacts import contact_geometry
from .footsteps import footstep_overlap


def random_uniform(carry, shape, low, high, backend):
    key, subkey = jax.random.split(carry.key)
    values = jax.random.uniform(subkey, shape, minval=low, maxval=high)
    return backend.asarray(values), carry.replace(key=key)


def sensor_frame(imu, lengths, last_action, command, low, high, backend=np, tendon_velocity=None):
    """Shared simulation/hardware preprocessing; IMU is Nx6 (accel, gyro)."""
    imu = backend.asarray(imu) / backend.asarray([9.81, 9.81, 9.81, 10, 10, 10])
    length_obs = (backend.asarray(lengths) - (high+low)/2) / ((high-low)/2)
    components = [imu.ravel(), length_obs]
    if tendon_velocity is not None:
        components.append(backend.asarray(tendon_velocity))
    components.extend([last_action, command])
    return backend.clip(backend.concatenate(components), -20, 20)


def reference_at_phase(table, phase, backend=np):
    """Interpolate a cyclic control table in control-frame units."""
    table = backend.asarray(table)
    phase = phase % len(table)
    index = backend.floor(phase).astype(int)
    fraction = phase-index
    return (1-fraction)*table[index]+fraction*table[(index+1) % len(table)]


def tendon_velocity_from_lengths(lengths, previous, velocity, initialized, dt, scale, alpha, backend=np):
    derivative = backend.clip((lengths-previous)/dt, -20*scale, 20*scale)
    return backend.where(initialized, alpha*derivative+(1-alpha)*velocity, backend.zeros_like(lengths))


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
                 include_tendon_velocity=True, **kwargs):
        super().__init__(obs_name, group="actor", allow_randomization=False, **kwargs)
        if history_steps < 1 or not 0 <= delay_max_steps <= 2:
            raise ValueError("history_steps >= 1 and delay_max_steps in [0, 2] are required")
        if not imu_names or len(set(imu_names)) != len(imu_names) or any(n not in IMU_NAMES for n in imu_names):
            raise ValueError("imu_names must select unique model IMU names")
        if any(x < 0 for x in (imu_noise_std, length_noise_std, imu_bias, length_bias)):
            raise ValueError("sensor noise and bias must be nonnegative")
        if len(speed_range) != 2 or not 0 < speed_range[0] <= speed_range[1]:
            raise ValueError("speed_range must contain positive ordered bounds")
        self.imu_names = tuple(imu_names)
        self.history_steps = history_steps
        self.imu_noise_std, self.length_noise_std = imu_noise_std, length_noise_std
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
        if env.task == "deepmimic":
            speed = backend.asarray(env.target_speed)
        state = state.replace(bias=bias*backend.asarray(bias_scale), delay=delay.astype(int), target_speed=speed,
                             previous_lengths=backend.zeros(model.nu), tendon_velocity=backend.zeros(model.nu))
        states = carry.observation_states.replace(**{self.name: state})
        return data, carry.replace(observation_states=states)

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        state = getattr(carry.observation_states, self.name)
        measurement = backend.concatenate((data.sensordata[self.sensor_ids], data.ten_length[self.tendon_ids]))
        key, subkey = jax.random.split(carry.key)
        scale = backend.asarray(np.concatenate((np.full(len(self.sensor_ids), self.imu_noise_std),
                                                np.full(model.nu, self.length_noise_std))))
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
        self.tendon_ids = env.model.actuator_trnid[:, 0].copy()
        self.mode = ("reference_length_residual"
                     if env.task == "deepmimic" or env.walking_commands is not None else "absolute_length")
        self.residual_scale = -env.model.actuator_forcerange[:, 0]/env.model.actuator_gainprm[:, 0]
        super().__init__(env)

    def init_state(self, env, key, model, data, backend):
        return TendonControlState(backend.zeros(model.nu), backend.zeros(model.nu),
                                  backend.zeros((3, model.nu)), backend.asarray(0, dtype=int))

    def reset(self, env, model, data, carry, backend):
        # Initialize to measured length, avoiding a force impulse at RSI reset.
        initial = backend.clip((data.ten_length[self.tendon_ids]-self.norm_act_mean)/self.norm_act_delta, -1, 1)
        delay, carry = random_uniform(carry, (), 0, self.delay_max_steps+1, backend)
        state = TendonControlState(initial, initial, backend.tile(initial, (3, 1)), delay.astype(int))
        ctrl = self.norm_act_mean + initial*self.norm_act_delta
        if backend == np:
            data.ctrl[:] = ctrl
        else:
            data = data.replace(ctrl=ctrl)
        return data, carry.replace(control_func_state=state)

    def generate_action(self, env, action, model, data, carry, backend):
        state = carry.control_func_state
        requested = backend.clip(action, -1, 1)
        if self.mode == "reference_length_residual":
            if env.walking_commands is not None:
                sensor = carry.observation_states.sensors
                phase = sensor.phase+sensor.target_speed/env.reference_speed
                base = reference_at_phase(env.reference_tendon_commands, phase, backend)
            else:
                index = backend.minimum(carry.traj_state.subtraj_step_no+1, len(env.reference_tendon_commands)-1)
                base = backend.asarray(env.reference_tendon_commands)[index]
            lengths = base+requested*backend.asarray(self.residual_scale)
            requested = backend.clip((lengths-self.norm_act_mean)/self.norm_act_delta, -1, 1)
        # Delay/smooth/rate-limit the complete physical command, including the
        # reference. Sensor history always records that absolute command.
        queue = backend.concatenate((requested[None], state.queue[:-1]), axis=0)
        requested = queue[state.delay]
        applied = filter_tendon_action(requested, state.applied, self.smoothing, self.max_length_rate,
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
        if env.task == "amp":
            choice, carry = random_uniform(carry, (), 0, len(env.spawn_offsets), backend)
            if env.fixed_start:
                choice = backend.asarray(0)
            offset = backend.asarray(env.spawn_offsets)[choice.astype(int)]
            # Choose terrain independently of motion phase. Every terrain uses
            # the same AMP gait; no terrain label is exposed to the actor.
            xy = offset[:2]
            surface = offset[2]
            if backend == np:
                qpos[:2] = xy
                qpos[2] += surface
            else:
                qpos = qpos.at[:2].set(xy).at[2].add(surface)
            if env.walking_commands is not None:
                from .walking import SPEED_RANGE, rotate_quaternion
                speed, carry = random_uniform(carry, (), *SPEED_RANGE, backend)
                heading, carry = random_uniform(carry, (), -np.pi, np.pi, backend)
                if env.fixed_start:
                    speed = backend.asarray(env.target_speed)
                    heading = backend.asarray(0.0)
                qvel = qvel*(speed/env.reference_speed)
                sensor = carry.observation_states.sensors.replace(target_speed=speed)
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
            data = mjx.forward(model, data.replace(qpos=qpos, qvel=qvel))
        return data, carry


@struct.dataclass
class RandomizationState:
    mass: object
    friction: object
    damping: object
    strength: object
    step: object


class LYTRandomizer(NoDomainRandomization):
    def __init__(self, env, enabled=True, mass_range=(0.85, 1.15), friction_range=(0.6, 1.3),
                 damping_range=(0.8, 1.2), strength_range=(0.8, 1.2), push_force=40.0, push_interval=250):
        super().__init__(env)
        self.enabled, self.push_force, self.push_interval = enabled, push_force, push_interval
        self.ranges = (tuple(mass_range), tuple(friction_range), tuple(damping_range), tuple(strength_range))
        if any(len(r) != 2 or not 0 < r[0] <= r[1] for r in self.ranges) or push_force < 0 or push_interval < 1:
            raise ValueError("Invalid physical randomization ranges or push configuration")
        self.baseline = {name: getattr(env.model, name).copy() for name in
                         ("body_mass", "body_inertia", "geom_friction", "dof_damping", "actuator_gainprm", "actuator_biasprm")}
        self.root_id = env.model.body("pelvis").id
        self.parent_ids = env.model.body_parentid.copy()

    def init_state(self, env, key, model, data, backend):
        return RandomizationState(backend.ones(model.nbody), backend.ones(()), backend.ones(model.nv),
                                  backend.ones(model.nu), backend.asarray(0, dtype=int))

    def reset(self, env, model, data, carry, backend):
        state = self.init_state(env, carry.key, model, data, backend)
        if self.enabled:
            values = []
            for shape, bounds in zip(((model.nbody,), (), (model.nv,), (model.nu,)), self.ranges):
                value, carry = random_uniform(carry, shape, *bounds, backend)
                values.append(value)
            state = RandomizationState(*values, backend.asarray(0, dtype=int))
        carry = carry.replace(domain_randomizer_state=state)
        if backend == np:
            model, data, carry = self._apply(model, data, carry, backend)
            qpos, qvel, ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
            mujoco.mj_setConst(model, data)
            # mj_setConst computes constants at qpos0 and changes derived
            # quantities, so restore the reference state's kinematics.
            data.qpos[:], data.qvel[:], data.ctrl[:] = qpos, qvel, ctrl
            mujoco.mj_forward(model, data)
        return data, carry

    def _apply(self, model, data, carry, backend):
        s = carry.domain_randomizer_state
        values = {
            "body_mass": backend.asarray(self.baseline["body_mass"])*s.mass,
            "body_inertia": backend.asarray(self.baseline["body_inertia"])*s.mass[:, None],
            "geom_friction": backend.asarray(self.baseline["geom_friction"])*s.friction,
            "dof_damping": backend.asarray(self.baseline["dof_damping"])*s.damping,
            "actuator_gainprm": backend.asarray(self.baseline["actuator_gainprm"])*s.strength[:, None],
            "actuator_biasprm": backend.asarray(self.baseline["actuator_biasprm"])*s.strength[:, None],
        }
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
        else:
            model = model.replace(**values)
        return model, data, carry

    def update(self, env, model, data, carry, backend):
        # Native MuJoCo keeps the model parameters applied at reset. MJX needs
        # them in each step because its model is shared across environments.
        if backend != np:
            model, data, carry = self._apply(model, data, carry, backend)
        s = carry.domain_randomizer_state
        direction, carry = random_uniform(carry, (2,), -1, 1, backend)
        active = self.enabled & (s.step > 0) & (s.step % self.push_interval == 0)
        forces = backend.zeros((model.nbody, 6))
        if backend == np:
            forces[self.root_id, :2] = direction*self.push_force*active
            data.xfrc_applied[:] = forces
        else:
            forces = forces.at[self.root_id, :2].set(direction*self.push_force*active)
            data = data.replace(xfrc_applied=forces)
        return model, data, carry.replace(domain_randomizer_state=s.replace(step=s.step+1))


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
            height = data.qpos[2]-ref.qpos[2]+self.nominal_root_height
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
                 weights=None, flight_penalty_weight=1.0):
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
                            ("flight_penalty_weight", flight_penalty_weight)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("At least one reward weight must be positive")
        # Normalized so that exact reference tracking earns 1 per step.
        self.weights = {name: float(weights[name])/total for name in self.TRACKING_TERMS}
        self.flight_penalty_weight = flight_penalty_weight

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
            # Nonnegative, so ending the episode never beats continuing to track.
            reward = backend.maximum(tracking-smooth, 0.0)
        return backend.where(absorbing, 0.0, reward), carry


for component in (LYTSensorHistory, LYTTendonControl, LYTInitialState, LYTRandomizer, LYTTerminal, LYTReward):
    component.register()
ObservationType.register(LYTSensorHistory)
