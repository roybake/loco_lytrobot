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
from .contacts import init_contact_indices, reference_ground_contacts
from .model import (build_spec, surface_height, heightfield_surfaces, LANE_Y,
                    MODEL_FILES, TERRAIN_FILES, PROJECT_ROOT, ROBOT_ROOT)
from .motion import make_trajectory
from .footsteps import (sole_corners, tread_contacts, reference_footsteps,
                        footstep_observation)
from .feasibility import audit_dynamics
from .reference_reward import LYTReferenceReward
from .student_observations import LYTStudentSensors, LYTStudentContext
from .walking import (LYTWalkingSensors, SPEED_RANGE, advance_commands, rotate_quaternion,
                      wrap_angle, yaw)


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
    def __init__(self, obs_name="privileged", **kwargs):
        super().__init__(obs_name, group="critic", allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        # +26: joint errors (12), root position error (3), root angle error (1),
        # world foot errors (6), actual and reference contacts (2+2).
        command_dim = 6+model.nu if env.walking_commands is not None else 3
        self.dim = model.nq+model.nv+command_dim+model.nu+((30+26) if env.task == "deepmimic" else 0)
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self._initialized_from_mj = True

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
        return data, carry.replace(observation_states=carry.observation_states.replace(**{self.name: state}))

    def kinematic_features(self, env, data, backend):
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
        velocity = backend.concatenate((data.qvel[:3] @ rotation, angular, data.qvel[self.joint_qvel]))
        features = backend.concatenate((orientation, data.qpos[self.joint_qpos], velocity, feet.ravel()))
        if env.task == "amp":
            height = data.qpos[2]-env.terrain_height(data.qpos[0], data.qpos[1], backend)
            features = backend.concatenate((backend.asarray([height]), features))
        return features

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        frame = self.kinematic_features(env, data, backend)
        if not self.history_offset:
            return frame, carry
        state = getattr(carry.observation_states, self.name)
        history = backend.concatenate((state.history[1:], frame[None]), axis=0)
        history = backend.where(state.initialized, history, backend.broadcast_to(frame, history.shape))
        state = state.replace(history=history, initialized=backend.asarray(True))
        carry = carry.replace(observation_states=carry.observation_states.replace(**{self.name: state}))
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
    def __init__(self, task="amp", reference=None, sensors=None, control=None,
                 randomization=None, terrain=None, reward=None, rsi_probability=0.9,
                 fixed_start=False, collision="box", target_speed=0.8, robot_dir=None,
                 timestep=0.002, n_substeps=5, horizon=1000, expert_samples=8192, terminal=None,
                 student_policy=False, walking_commands=None, **kwargs):
        self.task, self.target_speed = task, target_speed
        self.student_policy = student_policy
        self.manual_commands = False
        self.walking_commands = None
        if walking_commands is not None:
            if task != "amp" or student_policy or list((terrain or {}).get("types", [])) != ["flat"]:
                raise ValueError("walking_commands requires the flat AMP task without student_policy")
            self.walking_commands = {"resample_time": [2.0, 4.0], "acceleration": 0.2,
                                     "max_yaw_rate": 0.6, "yaw_acceleration": 1.2,
                                     **dict(walking_commands)}
            settings = self.walking_commands
            duration = settings["resample_time"]
            if (len(duration) != 2 or not np.isfinite(duration).all()
                    or not 0 < duration[0] <= duration[1]
                    or any(not np.isfinite(settings[k]) or settings[k] <= 0
                           for k in ("acceleration", "max_yaw_rate", "yaw_acceleration"))):
                raise ValueError("Walking command durations, acceleration and turn limits must be finite and positive")
            if not np.isfinite(target_speed) or not SPEED_RANGE[0] <= target_speed <= SPEED_RANGE[1]:
                raise ValueError("Walking target_speed must be in [0.6, 1.28] m/s")
            sensors = dict(sensors or {})
            if tuple(sensors.get("speed_range", SPEED_RANGE)) != SPEED_RANGE:
                raise ValueError("Commanded walking speed_range must be [0.6, 1.28] m/s")
            sensors["speed_range"] = SPEED_RANGE
        if student_policy and (task != "amp" or list((terrain or {}).get("types", [])) != ["flat"]):
            raise ValueError("The recurrent student profile uses the flat AMP walking task")
        self.fixed_start = fixed_start
        self.terrain_config = dict(terrain or {})
        self.terrain_types = list(self.terrain_config.get("types", ["flat", "slope_up", "slope_down", "rough"]))
        if not self.terrain_types or any(kind not in LANE_Y for kind in self.terrain_types):
            raise ValueError("terrain.types must select flat/slope_up/slope_down/rough")
        self.expert_samples = int(expert_samples)
        if self.expert_samples < 2:
            raise ValueError("expert_samples must be >= 2")
        reference = dict(reference or {})
        if task == "deepmimic" and collision != "box":
            raise ValueError("Stair landing areas require collision=box to define the robot soles")
        if "path" in reference and not Path(reference["path"]).is_absolute():
            reference["path"] = str(PROJECT_ROOT / reference["path"])
        robot_root = Path(robot_dir).resolve() if robot_dir else ROBOT_ROOT
        spec = build_spec(task, collision, terrain, robot_root)
        sensor_type = (LYTWalkingSensors if self.walking_commands is not None else
                       LYTStudentSensors if student_policy else LYTSensorHistory)
        obs = [sensor_type(**dict(sensors or {}))]
        if task == "deepmimic":
            obs.append(LYTClockFeatures())
        obs += [LYTStudentContext() if student_policy else LYTPrivileged(), LYTAMPFeatures()]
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
        core_params.update(kwargs)
        super().__init__(spec=spec, observation_spec=obs, actuation_spec=actions,
                         timestep=timestep, n_substeps=n_substeps, horizon=horizon,
                         **core_params)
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
        self.spawn_offsets = []
        ray_data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, ray_data)
        for kind in self.terrain_types:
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
        trajectory, self.reference_audit = make_trajectory(self.model, task, self.dt, reference)
        self.load_trajectory(trajectory)
        if self.walking_commands is not None:
            if not self.reference_audit["clips"][0]["loop"]:
                raise ValueError("Commanded walking requires a looping gait reference")
            self.reference_speed = float(np.linalg.norm(np.mean(np.asarray(trajectory.data.qvel)[:, :2], axis=0)))
            if not np.isfinite(self.reference_speed) or self.reference_speed <= 0:
                raise ValueError("Walking reference must have positive mean horizontal speed")
        self.foot_body_ids = np.array([self.model.body("foot_r").id, self.model.body("foot_l").id])
        self.foot_contact_body_ids = np.array([[self.model.body(f"{part}_{side}").id
                                                for part in ("foot", "toe")] for side in ("r", "l")])
        self.foot_geom_ids = np.array([self.model.geom("foot_r").id, self.model.geom("foot_l").id])
        self.ground_geom_ids = np.flatnonzero(self.model.geom_bodyid == 0)
        self.foot_sole_corners = (np.array([[-1, -1, -1], [1, -1, -1],
                                           [1, 1, -1], [-1, 1, -1]])[None]
                                  * self.model.geom_size[self.foot_geom_ids, None])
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
            for q, v in zip(np.asarray(trajectory.data.qpos), np.asarray(trajectory.data.qvel)):
                contact_data.qpos[:], contact_data.qvel[:] = q, v
                mujoco.mj_forward(self.model, contact_data)
                contacts.append(reference_ground_contacts(self, contact_data))
            self.reference_contacts = np.asarray(contacts, dtype=bool)
            self.reference_audit["clips"][0]["foot_contact"] = self.reference_contacts.tolist()
        if task == "deepmimic":
            tables = reference_tables(self, np.asarray(trajectory.data.qpos),
                                     np.asarray(trajectory.data.qvel))
            corners = tables["corners"]
            self.reference_feet = tables["feet"]
            self.reference_contacts = tables["contacts"]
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
        self.stair_geoms = [(g.pos[0]-g.size[0], g.pos[0]+g.size[0], g.pos[2]+g.size[2])
                            for g in spec.worldbody.geoms
                            if task == "deepmimic" and g.type == mujoco.mjtGeom.mjGEOM_BOX]
        if task == "deepmimic":
            self.reference_audit["terrain_sources"] = [str(robot_root / MODEL_FILES[task])]
        else:
            self.reference_audit["terrain_sources"] = [str(Path(self.terrain_config.get("files", {}).get(
                kind, robot_root / "terrains" / TERRAIN_FILES[kind])).resolve())
                for kind in self.terrain_types if kind != "flat"]
        if isinstance(self._reward_function, LYTReferenceReward):
            self._reward_function.initialize_reference(self)
            if self.walking_commands is not None:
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
        return ["foot_r", "foot_l"]

    @info_property
    def goal_visualization_arrow_offset(self):
        return [0, 0, 0.5]

    def stair_height(self, x, backend):
        height = backend.asarray(0.0)
        for start, end, top in self.stair_geoms:
            height = backend.where((x >= start) & (x < end), top, height)
        return height

    def terrain_height(self, x, y, backend):
        return surface_height(x, y, self.heightfields, backend)

    def set_walking_command(self, speed, yaw_rate, heading_delta=0.0):
        """Update the current observation without taking an extra sensor sample."""
        if self.walking_commands is None:
            raise ValueError("Keyboard control requires a commanded walking checkpoint")
        if not np.isfinite([speed, yaw_rate, heading_delta]).all():
            raise ValueError("Walking commands must be finite")
        self.manual_commands = True
        carry = self._additional_carry
        state = carry.observation_states.sensors
        maximum = self.walking_commands["max_yaw_rate"]
        state = state.replace(target_speed=np.asarray(np.clip(speed, *SPEED_RANGE)),
                              yaw_rate=np.asarray(np.clip(yaw_rate, -maximum, maximum)),
                              heading=wrap_angle(state.heading+heading_delta, np))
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

    def _simulation_post_step(self, model, data, carry):
        data, carry = super()._simulation_post_step(model, data, carry)
        if self.walking_commands is not None:
            carry = advance_commands(self, data, carry, np)
        return data, carry

    def _mjx_simulation_post_step(self, model, data, carry):
        data, carry = super()._mjx_simulation_post_step(model, data, carry)
        if self.walking_commands is not None:
            carry = advance_commands(self, data, carry, jnp)
        return data, carry

    def _reset_carry(self, model, data, carry):
        data, carry = super()._reset_carry(model, data, carry)
        # Control reset changes ctrl after initial-state/randomization forward.
        # IMUs must describe the initialized length commands, not ctrl=0.
        mujoco.mj_forward(model, data)
        return data, carry

    def _mjx_reset_carry(self, model, data, carry):
        from mujoco import mjx
        data, carry = super()._mjx_reset_carry(model, data, carry)
        model, data, carry = self._domain_randomizer._apply(model, data, carry, jnp)
        return mjx.forward(model, data), carry

    # LocoEnv normally recenters reference XY at each reset. Both these tasks
    # use fixed world geometry, so keep the original world coordinates.
    def set_sim_state_from_traj_data(self, data, traj_data, carry):
        return Mujoco.set_sim_state_from_traj_data(data, traj_data, carry)

    def mjx_set_sim_state_from_traj_data(self, data, traj_data, carry):
        return Mjx.mjx_set_sim_state_from_traj_data(data, traj_data, carry)

    def create_dataset(self, rng_key=None):
        # Only clean kinematics train the discriminator. Actor sensor history,
        # command, sensor noise and physics randomization cannot become a
        # shortcut for distinguishing demonstrations from the live policy.
        full_dim = self.info.observation_space.shape[0]
        indices = self.obs_container.get_obs_ind_by_group("discriminator")
        feature = self.obs_container["amp_features"]
        data = mujoco.MjData(self.model)
        observations, next_observations, dones = [], [], []
        q, v = np.asarray(self.th.traj.data.qpos), np.asarray(self.th.traj.data.qvel)
        for clip, (a, b) in enumerate(zip(self.th.traj.data.split_points[:-1], self.th.traj.data.split_points[1:])):
            a, b = int(a), int(b)
            loop = self.reference_audit["clips"][clip]["loop"]
            count = b-a if loop else b-a-1
            selected = np.unique(np.linspace(a, a+count-1, min(self.expert_samples, count)).astype(int))
            rates = (np.linspace(*SPEED_RANGE, 5)/self.reference_speed
                     if self.walking_commands is not None else [1.0])
            for rate in rates:
                pairs = np.zeros((2, len(selected), full_dim), dtype=np.float32)
                for row, i in enumerate(selected):
                    for side in (0, 1):
                        current = a+(i+side*rate-a) % (b-a) if loop else i+side
                        past = (a+(current-feature.history_offset*rate-a) % (b-a) if loop
                                else max(a, current-feature.history_offset))
                        frames = (past, current) if feature.history_offset else (current,)
                        motion = []
                        for frame in frames:
                            index = int(np.floor(frame))
                            following = a+(index+1-a) % (b-a) if loop else min(index+1, b-1)
                            fraction = frame-index
                            position = (1-fraction)*q[index]+fraction*q[following]
                            # Interpolate the shortest quaternion arc.
                            sign = 1 if np.dot(q[index, 3:7], q[following, 3:7]) >= 0 else -1
                            position[3:7] = (1-fraction)*q[index, 3:7]+fraction*sign*q[following, 3:7]
                            position[3:7] /= np.linalg.norm(position[3:7])
                            data.qpos[:] = position
                            data.qvel[:] = ((1-fraction)*v[index]+fraction*v[following])*rate
                            mujoco.mj_forward(self.model, data)
                            motion.append(feature.kinematic_features(self, data, np))
                        pairs[side, row, indices] = np.concatenate(motion)
                observations.append(pairs[0]); next_observations.append(pairs[1])
                done = np.zeros(len(selected), dtype=np.float32) if loop else (selected == b-2).astype(np.float32)
                dones.append(done)
        done = jnp.asarray(np.concatenate(dones))
        return TrajectoryTransitions(jnp.asarray(np.concatenate(observations)),
                                     jnp.asarray(np.concatenate(next_observations)), jnp.zeros_like(done), done)


class MjxLYTRobot(LYTRobot):
    mjx_enabled = True


LYTRobot.register()
MjxLYTRobot.register()
