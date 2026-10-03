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


def random_uniform(carry, shape, low, high, backend):
    key, subkey = jax.random.split(carry.key)
    values = jax.random.uniform(subkey, shape, minval=low, maxval=high)
    return backend.asarray(values), carry.replace(key=key)


def sensor_frame(imu, lengths, last_action, command, low, high, backend=np):
    """Shared simulation/hardware preprocessing; IMU is Nx6 (accel, gyro)."""
    imu = backend.asarray(imu) / backend.asarray([9.81, 9.81, 9.81, 10, 10, 10])
    length_obs = (backend.asarray(lengths) - (high+low)/2) / ((high-low)/2)
    return backend.clip(backend.concatenate((imu.ravel(), length_obs, last_action, command)), -20, 20)


@struct.dataclass
class SensorState:
    history: object
    pipeline: object
    bias: object
    delay: object
    target_speed: object
    initialized: object


class LYTSensorHistory(StatefulObservation):
    def __init__(self, obs_name="sensors", imu_names=IMU_NAMES, history_steps=5,
                 imu_noise_std=0.0, length_noise_std=0.0, imu_bias=0.0,
                 length_bias=0.0, delay_max_steps=0, speed_range=(0.6, 1.0), **kwargs):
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

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.sensor_ids = np.concatenate([
            np.arange(model.sensor_adr[model.sensor(name + kind).id],
                      model.sensor_adr[model.sensor(name + kind).id]+3)
            for name in self.imu_names for kind in ("acc", "gyro")])
        self.tendon_ids = model.actuator_trnid[:, 0].copy()
        self.low, self.high = model.actuator_ctrlrange.T.copy()
        self.measurement_dim = len(self.sensor_ids) + model.nu
        self.frame_dim = self.measurement_dim + model.nu + 3
        self.dim = self.history_steps * self.frame_dim
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-20.0]*self.dim, [20.0]*self.dim
        self._initialized_from_mj = True

    def init_state(self, env, key, model, data, backend):
        return SensorState(backend.zeros((self.history_steps, self.frame_dim)),
                           backend.zeros((3, self.measurement_dim)), backend.zeros(self.measurement_dim),
                           backend.asarray(0, dtype=int), backend.asarray(env.target_speed), backend.asarray(False))

    def reset_state(self, env, model, data, carry, backend):
        state = self.init_state(env, carry.key, model, data, backend)
        bias_scale = np.concatenate((np.full(len(self.sensor_ids), self.imu_bias),
                                     np.full(model.nu, self.length_bias)))
        bias, carry = random_uniform(carry, (self.measurement_dim,), -1, 1, backend)
        delay, carry = random_uniform(carry, (), 0, self.delay_max_steps+1, backend)
        speed, carry = random_uniform(carry, (), *self.speed_range, backend)
        if env.task == "deepmimic":
            speed = backend.asarray(env.target_speed)
        state = state.replace(bias=bias*backend.asarray(bias_scale), delay=delay.astype(int), target_speed=speed)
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
        if env.task == "deepmimic":
            phase = carry.traj_state.subtraj_step_no / (env.th.len_trajectory(0)-1)
            command = backend.asarray([state.target_speed/3, backend.sin(2*backend.pi*phase), backend.cos(2*backend.pi*phase)])
        else:
            command = backend.asarray([state.target_speed/3, 0.0, 0.0])
        frame = sensor_frame(measured[:len(self.sensor_ids)].reshape((-1, 6)),
                             measured[len(self.sensor_ids):], carry.control_func_state.applied,
                             command, backend.asarray(self.low), backend.asarray(self.high), backend)
        history = backend.concatenate((state.history[1:], frame[None]), axis=0)
        history = backend.where(state.initialized, history, backend.broadcast_to(frame, history.shape))
        state = state.replace(history=history, pipeline=pipeline, initialized=backend.asarray(True))
        carry = carry.replace(key=key, observation_states=carry.observation_states.replace(**{self.name: state}))
        return history.ravel(), carry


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
        queue = backend.concatenate((backend.clip(action, -1, 1)[None], state.queue[:-1]), axis=0)
        requested = queue[state.delay]
        filtered = state.applied + self.smoothing*(requested-state.applied)
        max_delta = self.max_length_rate*env.dt/backend.asarray(self.norm_act_delta)
        applied = backend.clip(state.applied+backend.clip(filtered-state.applied, -max_delta, max_delta), -1, 1)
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
        if backend == np:
            data.qpos[:] = qpos
            data.qvel[:] = sample.qvel
            mujoco.mj_forward(model, data)
        else:
            from mujoco import mjx
            data = mjx.forward(model, data.replace(qpos=qpos, qvel=sample.qvel))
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


class LYTTerminal(TerminalStateHandler):
    def reset(self, env, model, data, carry, backend):
        return data, carry

    def check(self, env, data, carry, backend):
        if env.task == "deepmimic":
            ground = backend.maximum(env.stair_height(data.qpos[0], backend),
                                     env.terrain_height(data.qpos[0], data.qpos[1], backend))
        else:
            ground = env.terrain_height(data.qpos[0], data.qpos[1], backend)
        height = data.qpos[2]-ground
        # z projection of pelvis local z for wxyz quaternion.
        upright = 1-2*(data.qpos[4]**2+data.qpos[5]**2)
        invalid = ~backend.all(backend.isfinite(data.qpos)) | ~backend.all(backend.isfinite(data.qvel))
        return invalid | (height < 0.48) | (height > 1.25) | (upright < 0.35)

    def is_absorbing(self, env, obs, info, data, carry):
        return self.check(env, data, carry, np), carry

    def mjx_is_absorbing(self, env, obs, info, data, carry):
        return self.check(env, data, carry, jnp), carry


class LYTReward(Reward):
    @property
    def requires_trajectory(self):
        return self.task == "deepmimic"

    def __init__(self, env, pose_scale=10.0, velocity_scale=0.1, foot_scale=40.0,
                 route_scale=12.0, action_rate_weight=0.02):
        super().__init__(env)
        self.task = env.task
        self.pose_scale, self.velocity_scale = pose_scale, velocity_scale
        self.foot_scale, self.route_scale = foot_scale, route_scale
        self.action_rate_weight = action_rate_weight

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        control = carry.control_func_state
        smooth = self.action_rate_weight*backend.mean((control.applied-control.previous)**2)
        if env.task == "amp":
            target = carry.observation_states.sensors.target_speed
            speed = backend.exp(-4*(data.qvel[0]-target)**2-4*data.qvel[1]**2)
            upright = backend.clip(1-2*(data.qpos[4]**2+data.qpos[5]**2), 0, 1)
            reward = 0.7*speed+0.3*upright-smooth
        else:
            ref = env.th.get_current_traj_data(carry, backend)
            index = carry.traj_state.subtraj_step_no
            pose = backend.exp(-self.pose_scale*backend.mean((data.qpos[7:]-ref.qpos[7:])**2))
            velocity = backend.exp(-self.velocity_scale*backend.mean((data.qvel[6:]-ref.qvel[6:])**2))
            quat_dot = backend.clip(backend.abs(backend.dot(data.qpos[3:7], ref.qpos[3:7])), 0, 1)
            orientation = backend.exp(-10*(2*backend.arccos(quat_dot))**2)
            foot = backend.exp(-self.foot_scale*backend.mean((data.xpos[env.foot_body_ids]-backend.asarray(env.reference_feet)[index])**2))
            route = backend.exp(-self.route_scale*backend.sum((data.qpos[:3]-ref.qpos[:3])**2))
            root_velocity = backend.exp(-backend.sum((data.qvel[:3]-ref.qvel[:3])**2))
            reward = 0.35*pose+0.1*velocity+0.1*orientation+0.15*foot+0.2*route+0.1*root_velocity-smooth
        return backend.where(absorbing, 0.0, backend.maximum(reward, 0)), carry


for component in (LYTSensorHistory, LYTTendonControl, LYTInitialState, LYTRandomizer, LYTTerminal, LYTReward):
    component.register()
ObservationType.register(LYTSensorHistory)
