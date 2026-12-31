"""Native LocoMuJoCo environments for the 14 tendon actuator LYT robot."""
import mujoco
import numpy as np
import jax.numpy as jnp
from flax import struct
from pathlib import Path

from loco_mujoco.environments.base import LocoEnv
from loco_mujoco.core.mujoco_base import Mujoco
from loco_mujoco.core.mujoco_mjx import Mjx
from loco_mujoco.core.observations import StatefulObservation, ObservationType
from loco_mujoco.core.utils import info_property
from loco_mujoco.trajectory import TrajectoryTransitions
from .components import LYTSensorHistory, ground_contacts, motion_tracking_errors
from .contacts import (FOOT_GEOM_NAMES, init_contact_indices, normalized_ground_forces, reference_ground_contacts,
                       reference_ground_distances, sole_regions)
from .model import (build_spec, surface_height, heightfield_surfaces, LANE_Y,
                    STAIR_SCENE, TERRAIN_FILES, PROJECT_ROOT, ROBOT_ROOT)
from .motion import make_trajectory, load_clip
from .command_config import PHYSICS_TIMESTEP
from .command_terrain import TerrainCourse
from .footsteps import (stair_surfaces, sole_offsets, sole_corners, tread_contacts, reference_footsteps,
                        footstep_observation)
from .feasibility import audit_dynamics
from .reference_reward import LYTReferenceReward
from .student_observations import LYTStudentSensors, LYTStudentContext
from .walking import (LYTWalkingSensors, LYTWalkingReward, initialize_walking_experts,
                      SPEED_RANGE, STANDING_TRANSITION_SPEED, advance_commands,
                      rotate_quaternion, walking_reference_pose, walking_reference_height, walking_phase_rate, wrap_angle, yaw,
                      slew_walking_command, walking_gait_speed, walking_turn_rate,
                      walking_command_velocity, heading_turn_rate)
from .reference_walking import LYTReferenceWalkingSensors


CLOCK_OCTAVES = (1, 2, 4, 8, 16, 32, 64, 128)   # phase = t / T over the whole route
CLOCK_LOOKAHEAD = (10, 20, 40)                  # frames at 100 Hz: 0.1 / 0.2 / 0.4 s
CLOCK_COMMAND_LOOKAHEAD = (20, 40)


class LYTClockFeatures(StatefulObservation):
    """Feed-forward schedule that depends ONLY on the controller clock.

    Fixed scene + fixed motion means the contact schedule, the stair heights the
    feet will meet and the reference tendon commands are known constants of the
    clock. They are deployable (no state estimate, no perception) and give the
    blind actor the "where am I in the choreography" information that a single
    sin/cos cycle over the 23.5 s route resolves very poorly.
    """

    def __init__(self, obs_name="clock", **kwargs):
        super().__init__(obs_name, group="actor", allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.low, self.high = model.actuator_ctrlrange.T.copy()
        self.dim = (2*len(CLOCK_OCTAVES) + 2*(1+len(CLOCK_LOOKAHEAD))
                    + len(CLOCK_COMMAND_LOOKAHEAD)*model.nu + 2*len(CLOCK_LOOKAHEAD))
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self._initialized_from_mj = True

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        return self.features_at_step(env, carry.traj_state.subtraj_step_no, backend), carry

    def reference_features(self, env):
        return np.stack([self.features_at_step(env, index, np)
                         for index in range(env.th.len_trajectory(0))]).astype(np.float32)

    def features_at_step(self, env, index, backend):
        n = env.th.len_trajectory(0)
        angle = 2*backend.pi*backend.asarray(CLOCK_OCTAVES, dtype=float)*(index/(n-1))
        fourier = backend.concatenate((backend.sin(angle), backend.cos(angle)))
        offsets = backend.asarray((0,)+CLOCK_LOOKAHEAD)
        idx = backend.minimum(index+offsets, n-1)
        contacts = backend.asarray(env.reference_contacts.astype(np.float32))[idx].ravel()
        low, high = backend.asarray(self.low), backend.asarray(self.high)
        commands = (backend.asarray(env.reference_tendon_commands)-(high+low)/2)/((high-low)/2)
        cmd_idx = backend.minimum(index+backend.asarray(CLOCK_COMMAND_LOOKAHEAD), n-1)
        preview = commands[cmd_idx].ravel()
        foot_z = backend.asarray(env.reference_feet[:, :, 2])
        foot_dz = (foot_z[idx[1:]]-foot_z[index][None]).ravel()
        return backend.concatenate((fourier, contacts, preview, foot_dz))


class LYTPrivileged(StatefulObservation):
    walking_context_fields = (
        "goal_speed_m_s", "goal_yaw_rate_rad_s", "command_hold_remaining_s", "initial_stand_remaining_s",
        "progress_distance_m", "progress_command_distance_m", "progress_elapsed_s", "progress_failed",
    )

    def __init__(self, obs_name="privileged", **kwargs):
        super().__init__(obs_name, group="critic", allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        # +26: joint errors (12), root position error (3), root angle error (1),
        # world foot errors (6), actual and reference contacts (2+2).
        command_dim = ((6+model.nu if env.reference_control else 4)
                       if env.walking_commands is not None else 3)
        self.include_walking_context = env.walking_commands is not None and not env.reference_control
        if env.reference_config.get("recorded_commands", False):
            self.mass_ids = np.flatnonzero(model.body_mass > 0)
            self.damping_ids = np.flatnonzero(model.dof_damping > 0)
            actuators = [model.actuator(i).name for i in range(model.nu)]
            self.walking_context_fields = (*self.walking_context_fields,
                "path_heading_error_sin", "path_heading_error_cos",
                "landing_lead_r", "landing_lead_l", "landing_age_r", "landing_age_l",
                "air_time_r", "air_time_l",
                "standing_offset_x_m", "standing_offset_y_m",
                "launch_elapsed_s", "launch_r_x_m", "launch_r_y_m", "launch_l_x_m", "launch_l_y_m",
                *(f"tension_ratio_{name}" for name in actuators),
                *(f"target_length_m_{name}" for name in actuators),
                *(f"ground_force_bw_{side}_{axis}" for side in "rl" for axis in "xyz"),
                *(f"contact_{region}_{side}" for region in ("heel", "forefoot", "toe", "inclined") for side in "rl"),
                "clearance_r_m", "clearance_l_m",
                *(f"foot_velocity_{side}_{axis}_m_s" for side in "rl" for axis in "xyz"),
                *(f"push_{axis}_n" for axis in "xyz"), *(f"push_offset_{axis}_m" for axis in "xyz"),
                "push_remaining_s", "action_delay_s", "payload_kg", "ground_friction", "gravity_m_s2",
                "episode_intensity",
                *(f"mass_scale_{model.body(i).name}" for i in self.mass_ids),
                *(f"damping_scale_{model.joint(model.dof_jntid[i]).name}" for i in self.damping_ids),
                *(f"gain_scale_{name}" for name in actuators),
                *(f"target_scale_{name}" for name in actuators),
                *(f"sheath_mu_{model.tendon(i).name}" for i in range(model.ntendon)))
            grid = [(x, y) for x in range(-20, 61, 20) for y in range(-40, 41, 20)]
            self.terrain_grid = np.asarray(grid, dtype=np.float32)/100
            self.terrain_origin = grid.index((0, 0))
            self.walking_context_fields += tuple(f"height_m_x{x}_y{y}_cm" for x, y in grid)
        self.dim = model.nq+model.nv+command_dim+model.nu+((30+26) if env.task == "deepmimic" else 0)
        if self.include_walking_context:
            self.dim += len(self.walking_context_fields)
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self._initialized_from_mj = True

    def command_context(self, env, data, carry, backend):
        state, reward = carry.observation_states.sensors, carry.reward_state
        rnd = carry.domain_randomizer_state
        walking = env._reward_function
        heading = yaw(data.qpos[3:7], backend)
        error = state.heading-heading
        force = normalized_ground_forces(env, data, carry, backend)
        sole = walking.sole_positions(data)
        ground = 0.0 if env.course is None else env.course.height(sole[:, :2], backend)
        clearance = (sole[:, 2]-ground).reshape(2, 2).min(axis=1)
        # MuJoCo expresses spatial velocity about the root subtree COM.
        cvel = data.cvel[env.foot_body_ids]
        offset = data.xpos[env.foot_body_ids]-data.subtree_com[walking.pelvis_id]
        velocity = cvel[:, 3:]+backend.cross(cvel[:, :3], offset)
        push_offset = backend.where(backend.any(rnd.push_vector != 0),
                                    data.xipos[rnd.push_body_id]-data.qpos[:3], 0.0)
        # The no-landing sentinel is outside the useful time range of the gait.
        max_age = 2 * env.gait.preferred / env.walking_commands["walking_speed_range"][0]
        values = (
            backend.stack((backend.sin(error), backend.cos(error))),
            reward.landing_lead, backend.minimum(reward.landing_age, max_age), reward.air_time,
            data.qpos[:2]-state.standing_position,
            backend.asarray([reward.launch_ticks * env.dt]), reward.launch_travel.ravel(),
            -data.actuator_force/backend.asarray(walking.force_limits), data.ctrl,
            force.ravel(), sole_regions(env, data, backend).ravel(), clearance, velocity.ravel(),
            rnd.push_vector, push_offset,
            backend.stack((rnd.push_remaining*env.dt, rnd.action_delay, rnd.payload,
                           rnd.ground_friction, rnd.gravity, rnd.episode_intensity)),
            rnd.mass[self.mass_ids], rnd.damping[self.damping_ids], rnd.strength, rnd.tendon_scale, rnd.sheath_mu,
        )
        heights = (env.course.local_heights(data.qpos[:2], heading, self.terrain_grid, backend)
                   if env.course is not None else backend.zeros(len(self.terrain_grid)))
        return values + (heights-heights[self.terrain_origin],)

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        target = carry.observation_states.sensors.target_speed
        if env.task == "deepmimic":
            phase = carry.traj_state.subtraj_step_no/(env.th.len_trajectory(0)-1)
            command = backend.asarray([target/3, backend.sin(2*backend.pi*phase), backend.cos(2*backend.pi*phase)])
        elif env.walking_commands is not None:
            command = env.obs_container["sensors"].command(env, data, carry, backend)
        else:
            command = backend.asarray([target/3, 0.0, 0.0])
        values = (data.qpos, data.qvel, command, carry.control_func_state.applied)
        if self.include_walking_context:
            state = carry.observation_states.sensors
            values += (backend.stack((
                state.goal_speed, state.goal_yaw_rate, state.remaining, state.stand_remaining*env.dt,
                state.progress_distance, state.progress_command_distance, state.progress_steps*env.dt,
                backend.asarray(state.stalled, dtype=float),
            )),)
            if env.reference_config.get("recorded_commands", False):
                values += self.command_context(env, data, carry, backend)
        if env.task == "deepmimic":
            index = carry.traj_state.subtraj_step_no
            ref = env.th.get_current_traj_data(carry, backend)
            joints, feet = motion_tracking_errors(env, data, carry, backend)
            quat_dot = backend.clip(backend.abs(backend.dot(data.qpos[3:7], ref.qpos[3:7]))
                                    / (backend.linalg.norm(data.qpos[3:7])*backend.linalg.norm(ref.qpos[3:7])), 0, 1)
            errors = backend.concatenate((
                joints, data.qpos[:3]-ref.qpos[:3], backend.asarray([2*backend.arccos(quat_dot)]), feet.ravel(),
                ground_contacts(env, data, backend).astype(float),
                backend.asarray(env.reference_contacts.astype(np.float32))[index]))
            values += (footstep_observation(env, data, carry, backend), errors)
        return backend.concatenate(values), carry


@struct.dataclass
class AMPMotionState:
    history: object
    initialized: object


class LYTAMPFeatures(StatefulObservation):
    def __init__(self, obs_name="amp_features", **kwargs):
        super().__init__(obs_name, group=["critic", "discriminator"], allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.history_offset = max(1, round(0.1/env.dt)) if env.task == "amp" else 0
        if env.walking_commands is not None:
            joints = [model.joint(f"{name}_{side}").id for side in ("r", "l")
                      for name in ("hip_flexion", "hip_adduction", "hip_rotation",
                                   "knee_angle", "ankle_angle", "subtalar_angle")]
            # Passive patella/toe states are not demonstrated gait targets.
            self.joint_qpos = model.jnt_qposadr[joints].copy()
            self.joint_qvel = model.jnt_dofadr[joints].copy()
        else:
            self.joint_qpos = np.arange(7, model.nq)
            self.joint_qvel = np.arange(6, model.nv)
        self.frame_dim = 4+len(self.joint_qpos)+6+len(self.joint_qvel)+6+(env.task == "amp")
        self.dim = self.frame_dim*(2 if self.history_offset else 1)
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self.foot_ids = np.array([model.body("foot_r").id, model.body("foot_l").id])
        self.root_id = model.body("pelvis").id
        self._initialized_from_mj = True

    def init_state(self, env, key, model, data, backend):
        if not self.history_offset:
            return super().init_state(env, key, model, data, backend)
        return AMPMotionState(backend.zeros((self.history_offset+1, self.frame_dim)),
                              backend.asarray(False))

    def reset_state(self, env, model, data, carry, backend):
        if not self.history_offset:
            return data, carry
        state = self.init_state(env, carry.key, model, data, backend)
        carry = carry.replace(observation_states=carry.observation_states.replace(**{self.name: state}))
        if env.reference_config.get("recorded_commands", False):
            carry = self.advance_history(env, data, carry, backend)
        return data, carry

    def kinematic_features(self, env, data, backend, target_velocity, ground_height=None):
        rotation = data.xmat[self.root_id].reshape((3, 3))
        feet = (data.xpos[self.foot_ids]-data.xpos[self.root_id]) @ rotation
        orientation = data.qpos[3:7]
        angular = data.qvel[3:6]
        if env.walking_commands is not None:
            # The gait prior judges tilt and leg motion independently of the
            # world heading and commanded rotation about the vertical axis.
            orientation = rotate_quaternion(orientation, -yaw(orientation, backend), backend)
            orientation = backend.where(orientation[0] < 0, -orientation, orientation)
            angular = angular-rotation[2]*(rotation @ angular)[2]
        linear = data.qvel[:3]-backend.concatenate((target_velocity, backend.zeros(1)))
        velocity = backend.concatenate((linear @ rotation, angular, data.qvel[self.joint_qvel]))
        features = backend.concatenate((orientation, data.qpos[self.joint_qpos], velocity, feet.ravel()))
        if env.task == "amp":
            if ground_height is None:
                ground_height = env.terrain_height(data.qpos[0], data.qpos[1], backend)
            height = data.qpos[2]-ground_height
            features = backend.concatenate((backend.asarray([height]), features))
        return features

    def current_frame(self, env, data, carry, backend):
        target_velocity = backend.zeros(2)
        if (env.reference_walking_contract is not None and env.reference_walking_contract.get(
                "amp_root_velocity") == "actual_minus_commanded_horizontal_velocity"):
            sensor = carry.observation_states.sensors
            target_velocity = walking_command_velocity(
                sensor.reward_speed, sensor.reward_heading, backend)
        return self.kinematic_features(env, data, backend, target_velocity)

    def advance_history(self, env, data, carry, backend):
        frame = self.current_frame(env, data, carry, backend)
        state = getattr(carry.observation_states, self.name)
        history = backend.concatenate((state.history[1:], frame[None]), axis=0)
        history = backend.where(state.initialized, history, backend.broadcast_to(frame, history.shape))
        state = state.replace(history=history, initialized=backend.asarray(True))
        return carry.replace(observation_states=carry.observation_states.replace(**{self.name: state}))

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        if not self.history_offset:
            return self.current_frame(env, data, carry, backend), carry
        if not env.reference_config.get("recorded_commands", False):
            carry = self.advance_history(env, data, carry, backend)
        history = getattr(carry.observation_states, self.name).history
        return backend.concatenate((history[0], history[-1])), carry


for obs in (LYTClockFeatures, LYTPrivileged, LYTAMPFeatures):
    obs.register()
    ObservationType.register(obs)


def reference_tables(env, qpos, qvel):
    """Declared contacts, sole corners, feet, steps and zero-force commands.

    Rebuilt from scratch for any candidate motion, so a regenerated clip is
    judged with exactly the geometry the environment will use at training time
    (same scene, same contact test, same tendon zero-force table).
    """
    model = env.model
    data = mujoco.MjData(model)
    frames = len(qpos)
    tables = {"contacts": np.empty((frames, 2), dtype=bool),
              "corners": np.empty((frames, 2, 4, 3), dtype=np.float32),
              "feet": np.empty((frames, 2, 3), dtype=np.float32),
              "supports": np.full((frames, 2), -1, dtype=np.int32),
              "heights": np.zeros((frames, 2), dtype=np.float32),
              "tendon_commands": np.empty((frames, model.nu), dtype=np.float32)}
    surface_heights = model.geom_pos[:, 2]+np.where(
        model.geom_type == mujoco.mjtGeom.mjGEOM_BOX, model.geom_size[:, 2], 0)
    velocity_offset = -model.actuator_biasprm[:, 2]/model.actuator_gainprm[:, 0]
    for i, (q, v) in enumerate(zip(np.asarray(qpos), np.asarray(qvel))):
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_forward(model, data)
        tables["feet"][i] = data.xpos[env.foot_body_ids]
        tables["contacts"][i] = ground_contacts(env, data, np)
        tables["corners"][i] = sole_corners(env, data, np)
        touching, ground_ids = tread_contacts(env, data, np)
        for side in range(2):
            candidates = ground_ids[touching[:, side]]
            if len(candidates):
                support = candidates[np.argmax(surface_heights[candidates])]
                tables["supports"][i, side], tables["heights"][i, side] = support, surface_heights[support]
        # The zero-force PD target at the demonstrated length/velocity.
        tables["tendon_commands"][i] = data.actuator_length+velocity_offset*data.actuator_velocity
    return tables


class LYTRobot(LocoEnv):
    """CPU evaluation environment. MjxLYTRobot shares the same scene and sensors."""
    mjx_enabled = False

    def _walking_speed_error(self, data, carry, backend):
        sensors = carry.observation_states.sensors
        direction = backend.stack((backend.cos(sensors.reward_heading),
                                   backend.sin(sensors.reward_heading)))
        forward = backend.dot(data.qvel[:2], direction)
        active = sensors.reward_speed > 0 if self.launch_steps is not None else sensors.stand_remaining <= 0
        error = backend.where(active, backend.abs(forward-sensors.reward_speed), 0.0)
        return error, backend.asarray(active, dtype=float)

    def _update_info_dictionary(self, info, obs, data, carry):
        info = super()._update_info_dictionary(info, obs, data, carry)
        if self.walking_commands is not None:
            info["speed_error"], info["speed_error_active"] = self._walking_speed_error(data, carry, np)
            if self.reference_config.get("recorded_commands", False):
                info.update(self._walking_quality(data, carry, np))
        return info

    def _mjx_update_info_dictionary(self, info, obs, data, carry):
        info = super()._mjx_update_info_dictionary(info, obs, data, carry)
        if self.walking_commands is not None:
            info["speed_error"], info["speed_error_active"] = self._walking_speed_error(data, carry, jnp)
            if self.reference_config.get("recorded_commands", False):
                info.update(self._walking_quality(data, carry, jnp))
        return info

    def _is_done(self, obs, absorbing, info, data, carry):
        if self.course is None:
            return super()._is_done(obs, absorbing, info, data, carry)
        # CPU increments its counter after this check. MJX starts at step one.
        return absorbing or info["route_complete"] or self._cur_step_in_episode + 1 >= self.info.horizon

    def _mjx_is_done(self, obs, absorbing, info, data, carry):
        done = super()._mjx_is_done(obs, absorbing, info, data, carry)
        # Completing the course ends sampling while preserving the value of walking on.
        return done | info["route_complete"] if self.course is not None else done

    def _walking_quality(self, data, carry, backend):
        state, reward = carry.observation_states.sensors, carry.reward_state
        active = state.reward_speed > 0
        heading_error = backend.abs(wrap_angle(state.reward_heading-yaw(data.qpos[3:7], backend), backend))
        target = self.gait.preferred * self.gait.stride_scale(state.reward_speed, backend)
        minimum = self.walking_commands["walking_speed_range"][0]
        fell = self._terminal_state_handler.health_failed(self, data, backend, carry)
        failed = state.stalled | fell
        if state.route is not None:
            outside = self.course.outside(data.qpos[:2], backend)
            failed |= outside
        # A landing contributes once, even if the next step is delayed.
        touchdown = (reward.landing_age == 0) & (state.reward_speed >= minimum) & ~failed
        recent = reward.landing_age < 2*target/backend.maximum(state.reward_speed, minimum)
        error = backend.sum(backend.where(touchdown, backend.abs(reward.landing_lead-target), 0.0))
        both = backend.any(touchdown) & backend.all(recent)
        symmetry = backend.where(both, backend.abs(reward.landing_lead[0]-reward.landing_lead[1]), 0.0)
        metrics = {"heading_error": backend.where(active, heading_error, 0.0),
                   "heading_active": backend.asarray(active, dtype=float),
                   "step_length_error": error, "step_length_active": backend.sum(touchdown),
                   "step_symmetry_error": symmetry, "step_symmetry_active": backend.asarray(both, dtype=float)}
        metrics["start_attempts"] = reward.start_attempts
        metrics["first_steps"] = reward.first_steps
        if state.route is not None:
            metrics["fell"] = fell
            metrics["stalled"] = state.stalled & ~fell & ~outside
            metrics["route_fraction"] = state.route.fraction
            metrics["route_distance_m"] = state.route.distance_m
            metrics["route_progress_m"] = state.route.progress_m
            metrics["route_complete"] = state.route.complete & ~failed
        return metrics

    def __init__(self, task="amp", reference=None, sensors=None, control=None,
                 randomization=None, terrain=None, reward=None, rsi_probability=0.9,
                 fixed_start=False, collision="mesh", target_speed=0.8, robot_dir=None,
                 timestep=PHYSICS_TIMESTEP, n_substeps=10, horizon=1000, expert_samples=8192, terminal=None,
                 student_policy=False, walking_commands=None, policy_contract=None, training=False, **kwargs):
        self.task, self.target_speed = task, target_speed
        self.reference_walking_contract = None
        if kwargs.get("reward_type") == "LYTReferenceWalkingReward":
            if walking_commands is None:
                raise ValueError("LYTReferenceWalkingReward requires walking_commands")
            self.reference_walking_contract = {
                "amp_root_velocity": "actual_minus_commanded_horizontal_velocity",
                "velocity_error_penalty": "forward_error_over_tracking_sigma_uncapped",
            }
        elif (walking_commands is not None and kwargs.get("reward_type", "LYTWalkingReward") == "LYTWalkingReward"
              and policy_contract is not None and policy_contract.get("control_mode") == "reference_length_residual"):
            self.reference_walking_contract = dict(policy_contract["walking_commands"])
            kwargs["reward_type"] = "LYTReferenceWalkingReward"
        self.reference_control = task == "deepmimic" or self.reference_walking_contract is not None
        self.student_policy = student_policy
        self.manual_commands = False
        self._manual_heading_request = None
        self.walking_commands = None
        self.course = None
        self.launch_steps = None
        self.terrain_config = dict(terrain or {})
        self.terrain_types = list(self.terrain_config.get("types", ["flat", "slope_up", "slope_down", "rough"]))
        complex_terrain = self.terrain_types == ["complex"]
        if complex_terrain:
            if (task != "amp" or walking_commands is None or self.reference_control
                    or not (reference or {}).get("recorded_commands") or "turn_angle_range" not in walking_commands):
                raise ValueError("Complex terrain requires command AMP with recorded walking and heading commands")
        elif not self.terrain_types or any(kind not in LANE_Y for kind in self.terrain_types):
            raise ValueError("Use flat/slope_up/slope_down/rough lanes, or complex terrain alone")
        if walking_commands is not None:
            if task != "amp" or student_policy or not (complex_terrain or self.terrain_types == ["flat"]):
                raise ValueError("walking_commands requires flat or complex AMP terrain without student_policy")
            sensors = dict(sensors or {})
            speed_range = tuple(sensors.get("speed_range", SPEED_RANGE))
            if (len(speed_range) != 2 or not np.isfinite(speed_range).all()
                    or speed_range[0] != 0 or not 0 < speed_range[1] <= SPEED_RANGE[1]):
                raise ValueError(f"Commanded walking speed_range must be [0, max_speed] "
                                 f"with 0 < max_speed <= {SPEED_RANGE[1]} m/s")
            sensors["speed_range"] = speed_range
            self.walking_commands = {"resample_time": [2.0, 4.0], "acceleration": 0.2,
                                     "max_yaw_rate": 0.6, "yaw_acceleration": 1.2,
                                     "max_turn_speed": speed_range[1],
                                     "initial_stand_time": 0.0,
                                     "walk_transition_time": 0.5,
                                     "walking_speed_range": list(speed_range),
                                     **dict(walking_commands)}
            settings = self.walking_commands
            if "turn_angle_range" in settings:
                angles = settings["turn_angle_range"]
                if (len(angles) != 2 or not np.isfinite(angles).all()
                        or not -180 <= angles[0] < angles[1] <= 180):
                    raise ValueError("turn_angle_range requires ordered degrees within [-180, 180]")
            duration = settings["resample_time"]
            if (len(duration) != 2 or not np.isfinite(duration).all()
                    or not 0 < duration[0] <= duration[1]
                    or any(not np.isfinite(settings[k]) or settings[k] <= 0
                           for k in ("acceleration", "yaw_acceleration", "max_turn_speed",
                                     "walk_transition_time"))):
                raise ValueError("Walking command durations, acceleration and turn speed must be finite and positive")
            if not np.isfinite(settings["max_yaw_rate"]) or settings["max_yaw_rate"] < 0:
                raise ValueError("max_yaw_rate must be finite and nonnegative")
            speeds = settings["walking_speed_range"]
            if (len(speeds) != 2 or not np.isfinite(speeds).all()
                    or not 0 <= speeds[0] <= speeds[1] <= speed_range[1]
                    or not np.isfinite(settings["initial_stand_time"]) or settings["initial_stand_time"] < 0):
                raise ValueError("Invalid walking_speed_range or initial_stand_time")
            if not np.isfinite(target_speed) or not speed_range[0] <= target_speed <= speed_range[1]:
                raise ValueError(f"Walking target_speed must be in {list(speed_range)} m/s")
        if student_policy and (task != "amp" or list((terrain or {}).get("types", [])) != ["flat"]):
            raise ValueError("The recurrent student profile uses the flat AMP walking task")
        self.fixed_start = fixed_start
        self.expert_samples = int(expert_samples)
        if self.expert_samples < 2:
            raise ValueError("expert_samples must be >= 2")
        reference = dict(reference or {})
        self.reference_config = reference
        if reference.get("recorded_commands", False):
            if self.walking_commands["walking_speed_range"][0] <= 0:
                raise ValueError("Recorded walking requires a positive minimum walking speed")
            launch_time = self.walking_commands.get("launch_time", 0.0)
            self.launch_steps = round(launch_time/(timestep*n_substeps))
        self.reference_clip_to_joint_limits = bool(reference.get("clip_to_joint_limits", False))
        self.reference_expert_paths = [
            Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path
            for path in reference.get("expert_paths", [])]
        if self.reference_expert_paths and self.walking_commands is None:
            raise ValueError("reference.expert_paths requires commanded walking")
        self.reference_noise = (
            float(reference.get("joint_position_noise_std", 0.0)),
            float(reference.get("joint_velocity_noise_std", 0.0)))
        if not np.isfinite(self.reference_noise).all() or min(self.reference_noise) < 0:
            raise ValueError("Reference joint position/velocity noise must be finite and nonnegative")
        if "path" in reference and not Path(reference["path"]).is_absolute():
            reference["path"] = str(PROJECT_ROOT / reference["path"])
        robot_root = Path(robot_dir).resolve() if robot_dir else ROBOT_ROOT
        spec = build_spec(task, collision, terrain, robot_root, training=training,
                          command_amp=reference.get("recorded_commands", False))
        sensor_type = (LYTWalkingSensors if self.walking_commands is not None else
                       LYTStudentSensors if student_policy else LYTSensorHistory)
        if self.reference_walking_contract is not None:
            sensor_type = LYTReferenceWalkingSensors
        obs = [sensor_type(**dict(sensors or {}))]
        if task == "deepmimic":
            obs.append(LYTClockFeatures())
        obs += [LYTStudentContext() if student_policy else LYTPrivileged(), LYTAMPFeatures()]
        if sensor_type is LYTWalkingSensors:
            obs[0].group.append("critic")
            obs.append(ObservationType.LastAction("last_action", group="critic", allow_randomization=False))
        actions = [act.name for act in spec.actuators]
        core_params = dict(
            control_type="LYTTendonControl", control_params=dict(control or {}),
            reward_type="LYTWalkingReward" if self.walking_commands is not None else "LYTReward",
            reward_params=dict(reward or {}), goal_type="NoGoal",
            init_state_type="LYTInitialState", init_state_params={"rsi_probability": rsi_probability},
            terminal_state_type="LYTWalkingTerminal" if self.walking_commands is not None else "LYTTerminal",
            terminal_state_params=dict(terminal or {}),
            domain_randomization_type="LYTRandomizer",
            domain_randomization_params=dict(randomization or {}),
            th_params={"random_start": False, "fixed_start_conf": (0, 0)})
        if self.mjx_enabled and reference.get("recorded_commands", False):
            # Convex collision scratch is shared across worlds and distinct from contact points.
            core_params["nccdmax"] = 32
            core_params["nconmax"] = 128 if complex_terrain else 32
            core_params["njmax"] = (512 if complex_terrain else 128) + len(actions)
        core_params.update(kwargs)
        super().__init__(spec=spec, observation_spec=obs, actuation_spec=actions,
                         timestep=timestep, n_substeps=n_substeps, horizon=horizon,
                         **core_params)
        if self.mjx_enabled and complex_terrain and reference.get("recorded_commands", False):
            self.reset_batch_size = min(64, self.n_envs)
            self.reset_data = self._make_warp_data(self.reset_batch_size)
        if self.model.nu != 14 or np.any(self.model.actuator_trntype != mujoco.mjtTrn.mjTRN_TENDON):
            raise ValueError("LYT requires the 14 supplied tendon length actuators")
        init_contact_indices(self)
        tracking_joints = [self.model.joint(f"{joint}_{side}").id for side in ("r", "l")
                           for joint in ("hip_flexion", "hip_adduction", "hip_rotation",
                                         "knee_angle", "ankle_angle", "subtalar_angle")]
        # Only angular leg DOFs define the demonstrated gait. Patella slides
        # and unrecorded passive toes must not dilute the imitation objective.
        self.tracking_qpos_indices = self.model.jnt_qposadr[tracking_joints].copy()
        self.tracking_qvel_indices = self.model.jnt_dofadr[tracking_joints].copy()
        self.heightfields = heightfield_surfaces(self.model)
        if complex_terrain:
            field, = self.heightfields
            self.course = TerrainCourse(self.model, field, self.terrain_config, self.walking_commands)
        self.spawn_offsets = []
        ray_data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, ray_data)
        for kind in self.terrain_types:
            if kind == "complex":
                continue  # Course starts are sampled continuously at reset.
            default_x = {"slope_up": 2.0, "slope_down": 5.0}.get(kind, 0.0)
            x = self.terrain_config.get("spawn_x", {}).get(kind, default_x)
            count = 1 if fixed_start else int(self.terrain_config.get("spawn_variants", 16))
            if count < 1:
                raise ValueError("terrain.spawn_variants must be positive")
            bounds = self.terrain_config.get("spawn_x_ranges", {}).get(kind,
                     {"rough": [1.2, 6.0], "slope_up": [1.5, 2.5], "slope_down": [4.8, 5.8]}.get(kind, [x, x]))
            xs = [x] if count == 1 else np.linspace(*bounds, count)
            for x in xs:
                y = LANE_Y[kind]
                hit = np.array([-1], dtype=np.int32)
                distance = mujoco.mj_ray(self.model, ray_data, np.array([x, y, 5.0]), np.array([0.0, 0.0, -1.0]),
                                        np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8), 1, -1, hit)
                if distance < 0:
                    raise ValueError(f"No terrain support at {kind} spawn ({x}, {y})")
                self.spawn_offsets.append([x, y, 5.0-distance])
        trajectory, self.reference_audit = make_trajectory(
            self.model, task, self.dt, reference)
        self.load_trajectory(trajectory)
        if self.walking_commands is not None:
            if self.reference_control and not self.reference_audit["clips"][0]["loop"]:
                raise ValueError("Commanded walking requires a looping gait reference")
            self.reference_speed = float(np.linalg.norm(np.mean(np.asarray(trajectory.data.qvel)[:, :2], axis=0)))
            if not np.isfinite(self.reference_speed) or self.reference_speed <= 0:
                raise ValueError("Walking reference must have positive mean horizontal speed")
        self.foot_body_ids = np.array([self.model.body("foot_r").id, self.model.body("foot_l").id])
        self.foot_contact_body_ids = np.array([[self.model.body(f"{part}_{side}").id
                                                for part in ("foot", "toe")] for side in ("r", "l")])
        self.ground_geom_ids = np.flatnonzero(self.model.geom_bodyid == 0)
        self.reference_feet = np.empty((len(trajectory.data.qpos), 2, 3), dtype=np.float32)
        contact_labels = self.reference_audit["clips"][0]["foot_contact"]
        self.reference_contacts = np.asarray(contact_labels, dtype=bool) if contact_labels is not None else None
        self.reference_tendon_commands = None
        self.reference_sole_corners = None
        self.reference_dynamics = None
        if task == "amp":
            # The walking archive contains poses and velocities. Derive its
            # support labels from collider distances, including small positive
            # gaps that zero collision margins omit from the contact list.
            contact_data = mujoco.MjData(self.model)
            contacts = []
            walking_soles = []
            for q, v in zip(np.asarray(trajectory.data.qpos), np.asarray(trajectory.data.qvel)):
                contact_data.qpos[:], contact_data.qvel[:] = q, v
                mujoco.mj_forward(self.model, contact_data)
                contacts.append(reference_ground_contacts(self, contact_data))
                if self.course is not None:
                    walking_soles.append(self.course.walking_sole(self.model, contact_data))
            if self.course is not None:
                self.course.prepare_spawn_soles(walking_soles)
            self.reference_contacts = np.asarray(contacts, dtype=bool)
            self.reference_audit["clips"][0]["foot_contact"] = self.reference_contacts.tolist()
        if task == "deepmimic":
            self.foot_geom_ids = np.array([self.model.geom(name).id for name in FOOT_GEOM_NAMES]).reshape(2, 2)
            self.foot_sole_corners = sole_offsets(self.model, self.foot_geom_ids)
            tables = reference_tables(self, np.asarray(trajectory.data.qpos),
                                     np.asarray(trajectory.data.qvel))
            corners = tables["corners"]
            self.reference_feet = tables["feet"]
            self.reference_contacts = tables["contacts"]
            self.reference_audit["clips"][0]["foot_contact"] = self.reference_contacts.tolist()
            self.reference_tendon_commands = tables["tendon_commands"]
            (self.reference_footsteps, self.reference_footstep_supports,
             self.reference_footstep_frames) = reference_footsteps(corners, tables["supports"],
                                                                   tables["heights"])
            # Servo travel cannot prove that the demonstrated body motion is
            # producible: the same clip is audited against CoP inside the
            # declared contact polygon, capture-point consistency at touchdown
            # and the tension-only force-limited tendon set.
            self.reference_sole_corners = corners
            settings = dict(reference.get("dynamics_audit", {}))
            if settings.pop("enabled", True):
                strict = settings.pop("strict", False)
                self.reference_dynamics = audit_dynamics(
                    self.model, np.asarray(trajectory.data.qpos), np.asarray(trajectory.data.qvel),
                    self.dt, self.reference_contacts, corners, self.reference_tendon_commands,
                    **settings)
                self.reference_audit["clips"][0]["dynamics"] = self.reference_dynamics
                if strict and not self.reference_dynamics["feasible"]:
                    raise ValueError(
                        f"{reference.get('path', 'reference')} is dynamically infeasible: "
                        f"{self.reference_dynamics['violations']}. Regenerate the clip with "
                        "python -m loco_mujoco.lytrobot.repair, or set "
                        "reference.dynamics_audit.strict=false to train on it knowingly.")
        self.stair_geoms = stair_surfaces(self.model)
        if task == "deepmimic":
            self.platform_start = max(self.stair_geoms, key=lambda step: step[2])[0]
            self.stairs_end = self.stair_geoms[-1][1]
            self.reference_audit["terrain_sources"] = [str(robot_root / STAIR_SCENE)]
        else:
            self.reference_audit["terrain_sources"] = [str(Path(self.terrain_config.get("files", {}).get(
                kind, robot_root / "terrains" / TERRAIN_FILES[kind])).resolve())
                for kind in self.terrain_types if kind != "flat"]
        if isinstance(self._reward_function, LYTWalkingReward):
            initialize_walking_experts(self)
        elif isinstance(self._reward_function, LYTReferenceReward):
            self._reward_function.initialize_reference(self)
            if self.walking_commands is not None and self.reference_control:
                low, high = self.model.actuator_ctrlrange.T
                self.reference_tendon_commands = (
                    (high+low)/2+self._reward_function.reference_tendon_commands*((high-low)/2)
                ).astype(np.float32)

    @info_property
    def root_body_name(self):
        return "pelvis"

    @info_property
    def root_free_joint_xml_name(self):
        return "root"

    @info_property
    def upper_body_xml_name(self):
        return "pelvis"

    @info_property
    def root_height_healthy_range(self):
        return (0.48, 1.25)

    @info_property
    def foot_geom_names(self):
        return list(FOOT_GEOM_NAMES)

    @info_property
    def goal_visualization_arrow_offset(self):
        return [0, 0, 0.5]

    def stair_height(self, x, backend):
        height = backend.asarray(0.0)
        for start, end, top in self.stair_geoms:
            height = backend.where((x >= start) & (x < end), top, height)
        return height

    def terrain_height(self, x, y, backend):
        if self.course is not None:
            return self.course.height(backend.stack((x, y)), backend)
        return surface_height(x, y, self.heightfields, backend)

    def set_walking_command(self, speed, yaw_rate, heading_delta=0.0):
        """Slew manual command goals once per control tick and update the observation."""
        if self.walking_commands is None:
            raise ValueError("Keyboard control requires a commanded walking checkpoint")
        if not np.isfinite([speed, yaw_rate, heading_delta]).all():
            raise ValueError("Walking commands must be finite")
        self.manual_commands = True
        carry = self._additional_carry
        state = carry.observation_states.sensors
        maximum = self.walking_commands["max_yaw_rate"]
        goal_heading = state.goal_heading
        if "turn_angle_range" in self.walking_commands:
            angle = float(np.clip(yaw_rate, *self.walking_commands["turn_angle_range"]))
            request = (speed > 0, angle)
            if request != self._manual_heading_request:
                goal_heading = np.asarray(wrap_angle(yaw(self._data.qpos[3:7], np)+np.deg2rad(angle), np))
            self._manual_heading_request = request
            yaw_rate = heading_turn_rate(speed, goal_heading, state.heading, maximum)
        goal_turn = np.asarray(np.clip(yaw_rate, -maximum, maximum))
        goal_speed = np.asarray(np.clip(speed, *self.walking_commands["walking_speed_range"])
                                if speed > 0 or goal_turn != 0 else 0.0)
        if "turn_angle_range" in self.walking_commands:
            # Manual and sampled goals both advance after physics, once per tick.
            speed, turn = state.target_speed, state.yaw_rate
        else:
            speed, turn, goal_speed = slew_walking_command(
                state.target_speed, state.yaw_rate, goal_speed, goal_turn,
                self.walking_commands["max_turn_speed"], maximum, self.walking_commands["acceleration"]*self.dt,
                self.walking_commands["yaw_acceleration"]*self.dt,
                start_speed=self.walking_commands["walking_speed_range"][0])
        state = state.replace(target_speed=np.asarray(speed), goal_speed=goal_speed,
                              yaw_rate=np.asarray(turn), goal_yaw_rate=goal_turn,
                              goal_heading=goal_heading,
                              heading=wrap_angle(state.heading+heading_delta, np),
                              stand_remaining=np.asarray(0, dtype=int))
        return self._refresh_walking_observation(state)

    def _refresh_walking_observation(self, state):
        carry = self._additional_carry
        carry = carry.replace(observation_states=carry.observation_states.replace(sensors=state))
        sensor = self.obs_container["sensors"]
        history = state.history.copy()
        history[-1, -sensor.command_dim:] = sensor.command(self, self._data, carry, np)
        state = state.replace(history=history)
        self._additional_carry = carry.replace(observation_states=carry.observation_states.replace(sensors=state))
        self._obs = self._obs.copy()
        self._obs[sensor.obs_ind] = history.ravel()
        privileged, _ = self.obs_container["privileged"].get_obs_and_update_state(
            self, self.model, self._data, self._additional_carry, np)
        self._obs[self.obs_container["privileged"].obs_ind] = privileged
        return self._obs

    def _simulation_step(self, model, data, carry):
        data, carry = self._domain_randomizer.simulate(self, model, data, carry, np)
        if self.reference_config.get("recorded_commands", False):
            mujoco.mj_forward(model, data)
        return data, carry

    def _mjx_simulation_step(self, model, data, carry):
        data, carry = self._domain_randomizer.simulate(self, model, data, carry, jnp)
        if self.reference_config.get("recorded_commands", False):
            from mujoco import mjx
            if self._domain_randomizer.sheath is not None and not self._domain_randomizer.nominal:
                model = self._domain_randomizer.sheath.apply(model, data, carry.domain_randomizer_state.sheath_mu, jnp)
            data = mjx.forward(model, data)
        return data, carry

    def _advance_walking(self, data, carry, backend):
        if self.walking_commands is not None:
            carry = advance_commands(self, data, carry, backend)
            if self.reference_config.get("recorded_commands", False):
                # Publish the current landing state before critic observations and metrics.
                carry = self.obs_container["amp_features"].advance_history(self, data, carry, backend)
                carry = self._reward_function.advance(self, data, carry, backend)
        return carry

    def _simulation_post_step(self, model, data, carry):
        data, carry = super()._simulation_post_step(model, data, carry)
        return data, self._advance_walking(data, carry, np)

    def _mjx_simulation_post_step(self, model, data, carry):
        data, carry = super()._mjx_simulation_post_step(model, data, carry)
        return data, self._advance_walking(data, carry, jnp)

    def _reset_carry(self, model, data, carry):
        self._manual_heading_request = None
        data, carry = super()._reset_carry(model, data, carry)
        # Control reset changes ctrl after initial-state/randomization forward.
        # IMUs must describe the initialized length commands, not ctrl=0.
        if self._domain_randomizer.sheath is not None:
            self._domain_randomizer.sheath.apply(model, data, carry.domain_randomizer_state.sheath_mu, np)
        mujoco.mj_forward(model, data)
        return data, carry

    def _mjx_reset_carry(self, model, data, carry):
        from mujoco import mjx
        data, carry = super()._mjx_reset_carry(model, data, carry)
        model, data, carry = self._domain_randomizer._apply(model, data, carry, jnp)
        if self._domain_randomizer.sheath is not None and not self._domain_randomizer.nominal:
            model = self._domain_randomizer.sheath.apply(model, data, carry.domain_randomizer_state.sheath_mu, jnp)
        return mjx.forward(model, data), carry

    # LocoEnv normally recenters reference XY at each reset. Both these tasks
    # use fixed world geometry, so keep the original world coordinates.
    def set_sim_state_from_traj_data(self, data, traj_data, carry):
        return Mujoco.set_sim_state_from_traj_data(data, traj_data, carry)

    def mjx_set_sim_state_from_traj_data(self, data, traj_data, carry):
        return Mjx.mjx_set_sim_state_from_traj_data(data, traj_data, carry)

    def create_dataset(self, rng_key=None):
        if self.reference_config.get("recorded_commands", False):
            from .command_reference import command_dataset
            return command_dataset(self, rng_key)
        full_dim = self.info.observation_space.shape[0]
        indices = self.obs_container.get_obs_ind_by_group("discriminator")
        feature = self.obs_container["amp_features"]
        recorded_walking = (self._reward_function.get_name() == "LYTWalkingReward"
                            or bool(self.reference_expert_paths))
        transform_walking = self.walking_commands is not None and not recorded_walking
        if recorded_walking:
            speed_range = np.asarray(self.walking_commands["walking_speed_range"])
            walking_rate_range = speed_range/self.reference_speed
        relative_velocity = (self.reference_walking_contract is not None and self.reference_walking_contract.get(
            "amp_root_velocity") == "actual_minus_commanded_horizontal_velocity")
        data = mujoco.MjData(self.model)
        observations, next_observations, dones = [], [], []
        expert_speeds = []
        q, v = np.array(self.th.traj.data.qpos), np.array(self.th.traj.data.qvel)
        rng = np.random.default_rng(np.asarray(rng_key) if rng_key is not None else 0)
        if any(self.reference_noise):
            joints = [joint for joint in range(self.model.njnt)
                      if self.model.jnt_qposadr[joint] in feature.joint_qpos and self.model.jnt_limited[joint]]
        clips = [(q[int(a):int(b)], v[int(a):int(b)], report["loop"],
                  self.reference_speed if self.walking_commands is not None else 1.0, None)
                 for a, b, report in zip(self.th.traj.data.split_points[:-1],
                                         self.th.traj.data.split_points[1:], self.reference_audit["clips"])]
        if self.reference_expert_paths:
            clips = []
            for path in self.reference_expert_paths:
                with np.load(path, allow_pickle=True) as source:
                    clip_count = len(source["split_points"])-1
                    nominal_speed = float(source["speed_m_s"]) if "speed_m_s" in source else None
                    nominal_turn = float(source["yaw_rate_rad_s"]) if "yaw_rate_rad_s" in source else 0.0
                if nominal_speed is not None and (not np.isfinite(nominal_speed) or nominal_speed <= 0):
                    raise ValueError(f"{path}: speed_m_s must be finite and positive")
                if (nominal_speed is not None and not nominal_turn
                        and not speed_range[0] <= nominal_speed <= speed_range[1]):
                    continue
                if (abs(nominal_turn) > self.walking_commands["max_yaw_rate"]
                        or (nominal_turn and nominal_speed is not None
                            and nominal_speed > self.walking_commands["max_turn_speed"])):
                    continue
                for clip_index in range(clip_count):
                    clip_q, clip_v, _ = load_clip(
                        path, self.model, self.dt, self.reference_clip_to_joint_limits,
                        preserve_root_xy_velocity=True, clip_index=clip_index)
                    straight_speed = None
                    if (self.reference_config.get("recorded_commands", False)
                            and path.stem in ("B3_walk", "walk_1p0_straight")):
                        duration = (len(clip_q)-1)*self.dt
                        straight_speed = float(np.linalg.norm(clip_q[-1, :2]-clip_q[0, :2]))/duration
                    clips.append((clip_q, clip_v, False, straight_speed, nominal_speed))
        for q, v, loop, clip_speed, demonstrated_speed in clips:
            frame_count = len(q)
            count = frame_count if loop else frame_count-1
            selected = np.linspace(0, count-1, min(self.expert_samples, count), dtype=int)
            if transform_walking:
                maximum = self.walking_commands["walking_speed_range"][1]
                speeds = rng.uniform(0.0, maximum, (6, len(selected)))
                speeds[rng.random(speeds.shape) < 0.2] = 0.0
                max_turn = self.walking_commands["max_yaw_rate"]
                turns = rng.uniform(-max_turn, max_turn, speeds.shape)
                choice = rng.random(turns.shape)
                turns = np.where(choice < 0.4, 0.0,
                                 np.where(choice < 0.5, -max_turn, np.where(choice < 0.6, max_turn, turns)))
                speeds = np.where(turns != 0, np.minimum(speeds, self.walking_commands["max_turn_speed"]), speeds)
                speeds[0], turns[0] = 0.0, 0.0
                speeds[1] = np.where(turns[1] != 0, min(maximum, self.walking_commands["max_turn_speed"]), maximum)
                speeds[2] = self.walking_commands["walking_speed_range"][0]
                turns = walking_turn_rate(speeds, turns, self.walking_commands["max_turn_speed"], max_turn)
                gait_speeds = walking_gait_speed(speeds, turns, self.turn_radius)
                rates = gait_speeds/clip_speed
                phase_rates = walking_phase_rate(gait_speeds, self.reference_speed, STANDING_TRANSITION_SPEED)
            elif recorded_walking:
                if self.reference_expert_paths:
                    # Prepared clips already have consistent timestamps, poses and velocities.
                    rates = (rng.uniform(*(speed_range/clip_speed), size=(1, len(selected)))
                             if clip_speed is not None else np.ones((1, len(selected))))
                else:
                    rates = rng.uniform(*walking_rate_range, size=(1, len(selected)))
                phase_rates = rates
                expert_speeds.append(rates[0]*np.linalg.norm(v[selected, :2], axis=1))
            else:
                rates = phase_rates = np.ones((1, len(selected)))
            for batch, (batch_rates, batch_phase_rates) in enumerate(zip(rates, phase_rates)):
                pairs = np.zeros((2, len(selected), full_dim), dtype=np.float32)
                for row, (i, rate, phase_rate) in enumerate(zip(selected, batch_rates, batch_phase_rates)):
                    for side in (0, 1):
                        current = i+side*phase_rate
                        current = current % frame_count if loop else min(current, frame_count-1)
                        past = current-feature.history_offset*phase_rate
                        past = past % frame_count if loop else max(0, past)
                        frames = (past, current) if feature.history_offset else (current,)
                        motion = []
                        for frame in frames:
                            index = int(np.floor(frame))
                            following = (index+1) % frame_count if loop else min(index+1, frame_count-1)
                            fraction = frame-index
                            position = (1-fraction)*q[index]+fraction*q[following]
                            # Interpolate the shortest quaternion arc.
                            sign = 1 if np.dot(q[index, 3:7], q[following, 3:7]) >= 0 else -1
                            position[3:7] = (1-fraction)*q[index, 3:7]+fraction*sign*q[following, 3:7]
                            position[3:7] /= np.linalg.norm(position[3:7])
                            velocity = rate*((1-fraction)*v[index]+fraction*v[following])
                            if transform_walking:
                                gait_speed = gait_speeds[batch, row]
                                position = walking_reference_pose(position, self.standing_qpos, gait_speed,
                                                                  STANDING_TRANSITION_SPEED)
                                velocity[:2] *= speeds[batch, row]/max(gait_speed, 1e-8)
                                _, vertical_velocity = walking_reference_height(self, gait_speed, frame)
                                velocity[2] = vertical_velocity
                            if any(self.reference_noise):
                                position[feature.joint_qpos] += rng.normal(
                                    0.0, self.reference_noise[0], len(feature.joint_qpos))
                                velocity[feature.joint_qvel] += rng.normal(
                                    0.0, self.reference_noise[1], len(feature.joint_qvel))
                                for joint in joints:
                                    qi = self.model.jnt_qposadr[joint]
                                    position[qi] = np.clip(position[qi], *self.model.jnt_range[joint])
                            data.qpos[:] = position
                            data.qvel[:] = velocity
                            mujoco.mj_forward(self.model, data)
                            if transform_walking:
                                data.qpos[2] -= reference_ground_distances(self, data).min()
                                mujoco.mj_forward(self.model, data)
                            command_velocity = np.zeros(2)
                            if relative_velocity:
                                if recorded_walking:
                                    direction = walking_command_velocity(1.0, yaw(position[3:7], np), np)
                                    commanded = (max(np.dot(velocity[:2], direction), 0.0)
                                                 if demonstrated_speed is None else demonstrated_speed * rate)
                                    command_velocity = commanded*direction
                                else:
                                    command_velocity = walking_command_velocity(
                                        speeds[batch, row], yaw(position[3:7], np), np)
                            motion.append(feature.kinematic_features(self, data, np, command_velocity))
                        pairs[side, row, indices] = np.concatenate(motion)
                observations.append(pairs[0]); next_observations.append(pairs[1])
                done = (np.zeros(len(selected), dtype=np.float32) if loop else
                        (selected+batch_phase_rates >= frame_count-1).astype(np.float32))
                dones.append(done)
        observations = np.concatenate(observations)
        next_observations = np.concatenate(next_observations)
        done = np.concatenate(dones)
        if recorded_walking:
            # Balance speed bands using the retimed velocity seen by the discriminator.
            groups = np.digitize(np.concatenate(expert_speeds), [0.01, STANDING_TRANSITION_SPEED])
            selected = []
            for group, name in enumerate(("standing", "startup/braking", "walking")):
                candidates = np.flatnonzero(groups == group)
                if not len(candidates):
                    raise ValueError(f"Walking experts contain no {name} samples")
                selected.append(rng.choice(candidates, self.expert_samples, replace=True))
            selected = np.concatenate(selected)
            observations, next_observations, done = (
                observations[selected], next_observations[selected], done[selected])
        done = jnp.asarray(done)
        return TrajectoryTransitions(jnp.asarray(observations), jnp.asarray(next_observations),
                                     jnp.zeros_like(done), done)


class MjxLYTRobot(LYTRobot):
    mjx_enabled = True


LYTRobot.register()
MjxLYTRobot.register()
