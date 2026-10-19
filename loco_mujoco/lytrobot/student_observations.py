"""Deployable sensor frames and training context matching lytrobot-amp."""
import jax
import numpy as np
from flax import struct

from loco_mujoco.core.observations import StatefulObservation, ObservationType
from .components import LYTSensorHistory, SensorState, ground_contacts


JOINT_NAMES = tuple(f"{joint}_{side}" for side in ("r", "l") for joint in
                    ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle",
                     "ankle_angle", "subtalar_angle", "mtp_angle"))


@struct.dataclass
class StudentSensorState(SensorState):
    previous_lengths: object
    tendon_velocity: object


class LYTStudentSensors(LYTSensorHistory):
    def __init__(self, history_steps=5, tendon_velocity_scale=1.0,
                 tendon_velocity_filter_alpha=1.0, **kwargs):
        super().__init__(history_steps=history_steps+1, **kwargs)
        self.tendon_velocity_scale = tendon_velocity_scale
        self.tendon_velocity_filter_alpha = tendon_velocity_filter_alpha

    def _init_from_mj(self, env, model, data, current_obs_size):
        super()._init_from_mj(env, model, data, current_obs_size)
        # IMUs, lengths, causal velocities, last action, four command scalars,
        # then reference tendon commands at 0.0 / 0.1 / 0.2 seconds.
        self.frame_dim = len(self.sensor_ids)+6*model.nu+4
        self.dim = self.history_steps*self.frame_dim
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-20.0]*self.dim, [20.0]*self.dim

    def init_state(self, env, key, model, data, backend):
        base = super().init_state(env, key, model, data, backend)
        return StudentSensorState(base.history, base.pipeline, base.bias, base.delay,
                                  base.target_speed, base.initialized,
                                  backend.zeros(model.nu), backend.zeros(model.nu))

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        state = carry.observation_states.sensors
        measurement = backend.concatenate((data.sensordata[self.sensor_ids], data.ten_length[self.tendon_ids]))
        key, subkey = jax.random.split(carry.key)
        scale = backend.asarray(np.concatenate((np.full(len(self.sensor_ids), self.imu_noise_std),
                                               np.full(model.nu, self.length_noise_std))))
        measurement = measurement+state.bias+backend.asarray(jax.random.normal(subkey, measurement.shape))*scale
        pipeline = backend.concatenate((measurement[None], state.pipeline[:-1]), axis=0)
        pipeline = backend.where(state.initialized, pipeline, backend.broadcast_to(measurement, pipeline.shape))
        measured = pipeline[state.delay]
        lengths = measured[len(self.sensor_ids):]
        derivative = backend.clip((lengths-state.previous_lengths)/env.dt,
                                  -20*self.tendon_velocity_scale, 20*self.tendon_velocity_scale)
        alpha = self.tendon_velocity_filter_alpha
        velocity = backend.where(state.initialized,
                                 alpha*derivative+(1-alpha)*state.tendon_velocity, 0.0)
        index = carry.traj_state.subtraj_step_no
        count = env.th.len_trajectory(0)
        angle = 2*backend.pi*index/count
        command = backend.stack((backend.sin(angle), backend.cos(angle),
                                 backend.asarray(1.0), state.target_speed/3))
        offsets = backend.asarray([0, round(0.1/env.dt), round(0.2/env.dt)])
        preview = backend.asarray(env._reward_function.reference_tendon_commands)[(index+offsets) % count].ravel()
        imu = measured[:len(self.sensor_ids)].reshape((-1, 6))/backend.asarray([9.81, 9.81, 9.81, 10, 10, 10])
        last_action = backend.where(state.initialized, backend.clip(carry.last_action, -1, 1), 0.0)
        frame = backend.clip(backend.concatenate((imu.ravel(), (lengths-self.low)/((self.high-self.low)/2)-1,
                                                 velocity/self.tendon_velocity_scale, last_action,
                                                 command, preview)), -20, 20)
        history = backend.concatenate((state.history[1:], frame[None]), axis=0)
        history = backend.where(state.initialized, history, backend.broadcast_to(frame, history.shape))
        state = state.replace(history=history, pipeline=pipeline, initialized=backend.asarray(True),
                              previous_lengths=lengths, tendon_velocity=velocity)
        return history.ravel(), carry.replace(key=key, observation_states=carry.observation_states.replace(sensors=state))


class LYTStudentContext(StatefulObservation):
    def __init__(self, obs_name="student_context", **kwargs):
        super().__init__(obs_name, group="student_context", allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.velocity_indices = model.jnt_dofadr[[model.joint(name).id for name in JOINT_NAMES]].copy()
        self.dim = 25
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-1.0]*25, [1.0]*25
        self._initialized_from_mj = True

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        return backend.concatenate((backend.clip(data.qvel[:3]/3, -1, 1),
                                    ground_contacts(env, data, backend).astype(float),
                                    backend.clip(data.qvel[self.velocity_indices]/10, -1, 1),
                                    backend.zeros(6))), carry


LYTStudentSensors.register()
LYTStudentContext.register()
ObservationType.register(LYTStudentSensors)
ObservationType.register(LYTStudentContext)
