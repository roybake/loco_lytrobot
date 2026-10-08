"""Native LocoMuJoCo environments for the 14 tendon actuator LYT robot."""
import mujoco
import numpy as np
import jax.numpy as jnp
from pathlib import Path

from loco_mujoco.environments.base import LocoEnv
from loco_mujoco.core.mujoco_base import Mujoco
from loco_mujoco.core.mujoco_mjx import Mjx
from loco_mujoco.core.observations import StatefulObservation, ObservationType
from loco_mujoco.core.utils import info_property
from loco_mujoco.trajectory import TrajectoryTransitions
from .components import LYTSensorHistory, ground_contacts
from .model import build_spec, surface_height, heightfield_surfaces, LANE_Y, PROJECT_ROOT
from .motion import make_trajectory
from .footsteps import (sole_corners, tread_contacts, reference_footsteps,
                        footstep_observation)


class LYTPrivileged(StatefulObservation):
    def __init__(self, obs_name="privileged", **kwargs):
        super().__init__(obs_name, group="critic", allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.dim = model.nq+model.nv+3+model.nu+(30 if env.task == "deepmimic" else 0)
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self._initialized_from_mj = True

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        target = carry.observation_states.sensors.target_speed
        if env.task == "deepmimic":
            phase = carry.traj_state.subtraj_step_no/(env.th.len_trajectory(0)-1)
            command = backend.asarray([target/3, backend.sin(2*backend.pi*phase), backend.cos(2*backend.pi*phase)])
        else:
            command = backend.asarray([target/3, 0.0, 0.0])
        values = (data.qpos, data.qvel, command, carry.control_func_state.applied)
        if env.task == "deepmimic":
            values += (footstep_observation(env, data, carry, backend),)
        return backend.concatenate(values), carry


class LYTAMPFeatures(StatefulObservation):
    def __init__(self, obs_name="amp_features", **kwargs):
        super().__init__(obs_name, group=["critic", "discriminator"], allow_randomization=False, **kwargs)

    def _init_from_mj(self, env, model, data, current_obs_size):
        self.dim = model.nq-3+model.nv+6
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-np.inf]*self.dim, [np.inf]*self.dim
        self.foot_ids = np.array([model.body("foot_r").id, model.body("foot_l").id])
        self.root_id = model.body("pelvis").id
        self._initialized_from_mj = True

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        rotation = data.xmat[self.root_id].reshape((3, 3))
        feet = (data.xpos[self.foot_ids]-data.xpos[self.root_id]) @ rotation
        velocity = backend.concatenate((data.qvel[:3] @ rotation, data.qvel[3:]))
        return backend.concatenate((data.qpos[3:], velocity, feet.ravel())), carry


for obs in (LYTPrivileged, LYTAMPFeatures):
    obs.register()
    ObservationType.register(obs)


class LYTRobot(LocoEnv):
    """CPU evaluation environment. MjxLYTRobot shares the same scene and sensors."""
    mjx_enabled = False

    def __init__(self, task="amp", reference=None, sensors=None, control=None,
                 randomization=None, terrain=None, reward=None, rsi_probability=0.9,
                 fixed_start=False, collision="box", target_speed=0.8, robot_dir=None,
                 timestep=0.002, n_substeps=5, horizon=1000, expert_samples=8192, terminal=None, **kwargs):
        self.task, self.target_speed = task, target_speed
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
        spec = build_spec(task, collision, terrain, robot_dir)
        obs = [LYTSensorHistory(**dict(sensors or {})), LYTPrivileged(), LYTAMPFeatures()]
        actions = [act.name for act in spec.actuators]
        core_params = dict(
            control_type="LYTTendonControl", control_params=dict(control or {}),
            reward_type="LYTReward", reward_params=dict(reward or {}), goal_type="NoGoal",
            init_state_type="LYTInitialState", init_state_params={"rsi_probability": rsi_probability},
            terminal_state_type="LYTTerminal", terminal_state_params=dict(terminal or {}),
            domain_randomization_type="LYTRandomizer",
            domain_randomization_params=dict(randomization or {}),
            th_params={"random_start": False, "fixed_start_conf": (0, 0)})
        core_params.update(kwargs)
        super().__init__(spec=spec, observation_spec=obs, actuation_spec=actions,
                         timestep=timestep, n_substeps=n_substeps, horizon=horizon,
                         **core_params)
        if self.model.nu != 14 or np.any(self.model.actuator_trntype != mujoco.mjtTrn.mjTRN_TENDON):
            raise ValueError("LYT requires the 14 supplied tendon length actuators")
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
            default_x = {"slope_up": 3.0, "slope_down": 3.0}.get(kind, 0.0)
            x = self.terrain_config.get("spawn_x", {}).get(kind, default_x)
            count = 1 if fixed_start else int(self.terrain_config.get("spawn_variants", 16))
            if count < 1:
                raise ValueError("terrain.spawn_variants must be positive")
            bounds = self.terrain_config.get("spawn_x_ranges", {}).get(kind,
                     {"rough": [-26.0, 24.0], "slope_up": [-1.0, 14.0], "slope_down": [-7.0, 8.0]}.get(kind, [x, x]))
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
        self.foot_body_ids = np.array([self.model.body("foot_r").id, self.model.body("foot_l").id])
        self.foot_geom_ids = np.array([self.model.geom("foot_r").id, self.model.geom("foot_l").id])
        self.ground_geom_ids = np.flatnonzero(self.model.geom_bodyid == 0)
        self.foot_sole_corners = (np.array([[-1, -1, -1], [1, -1, -1],
                                           [1, 1, -1], [-1, 1, -1]])[None]
                                  * self.model.geom_size[self.foot_geom_ids, None])
        self.reference_feet = np.empty((len(trajectory.data.qpos), 2, 3), dtype=np.float32)
        self.reference_contacts = None
        self.reference_tendon_commands = None
        if task == "deepmimic":
            data = mujoco.MjData(self.model)
            self.reference_tendon_commands = np.empty((len(trajectory.data.qpos), self.model.nu), dtype=np.float32)
            self.reference_contacts = np.empty((len(trajectory.data.qpos), 2), dtype=bool)
            corners = np.empty((len(trajectory.data.qpos), 2, 4, 3), dtype=np.float32)
            supports = np.full((len(trajectory.data.qpos), 2), -1, dtype=np.int32)
            heights = np.zeros((len(trajectory.data.qpos), 2), dtype=np.float32)
            surface_heights = self.model.geom_pos[:, 2]+np.where(
                self.model.geom_type == mujoco.mjtGeom.mjGEOM_BOX, self.model.geom_size[:, 2], 0)
            velocity_offset = -self.model.actuator_biasprm[:, 2]/self.model.actuator_gainprm[:, 0]
            for i, (q, v) in enumerate(zip(np.asarray(trajectory.data.qpos), np.asarray(trajectory.data.qvel))):
                data.qpos[:], data.qvel[:] = q, v
                mujoco.mj_forward(self.model, data)
                self.reference_feet[i] = data.xpos[self.foot_body_ids]
                self.reference_contacts[i] = ground_contacts(self, data, np)
                corners[i] = sole_corners(self, data, np)
                contacts, ground_ids = tread_contacts(self, data, np)
                for side in range(2):
                    candidates = ground_ids[contacts[:, side]]
                    if len(candidates):
                        support = candidates[np.argmax(surface_heights[candidates])]
                        supports[i, side], heights[i, side] = support, surface_heights[support]
                # The zero-force PD target at the demonstrated length/velocity.
                self.reference_tendon_commands[i] = data.actuator_length+velocity_offset*data.actuator_velocity
            (self.reference_footsteps, self.reference_footstep_supports,
             self.reference_footstep_frames) = reference_footsteps(corners, supports, heights)
        self.stair_geoms = [(g.pos[0]-g.size[0], g.pos[0]+g.size[0], g.pos[2]+g.size[2])
                            for g in spec.geoms if g.name.startswith("stairs_") and g.type == mujoco.mjtGeom.mjGEOM_BOX]
        self.reference_audit["terrain_sources"] = [str(Path(self.terrain_config.get("files", {}).get(
            kind, PROJECT_ROOT / "robot" / "terrains" / (kind+".xml"))).resolve())
            for kind in (["stairs"] if task == "deepmimic" else self.terrain_types) if kind != "flat"]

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
        for a, b in zip(self.th.traj.data.split_points[:-1], self.th.traj.data.split_points[1:]):
            selected = np.unique(np.linspace(int(a), int(b)-2, min(self.expert_samples, int(b-a)-1)).astype(int))
            pairs = np.zeros((2, len(selected), full_dim), dtype=np.float32)
            for row, i in enumerate(selected):
                for side in (0, 1):
                    data.qpos[:], data.qvel[:] = q[i+side], v[i+side]
                    mujoco.mj_forward(self.model, data)
                    pairs[side, row, indices] = feature.get_obs_and_update_state(self, self.model, data, None, np)[0]
            observations.append(pairs[0]); next_observations.append(pairs[1])
            done = (selected == int(b)-2).astype(np.float32)
            dones.append(done)
        done = jnp.asarray(np.concatenate(dones))
        return TrajectoryTransitions(jnp.asarray(np.concatenate(observations)),
                                     jnp.asarray(np.concatenate(next_observations)), jnp.zeros_like(done), done)


class MjxLYTRobot(LYTRobot):
    mjx_enabled = True


LYTRobot.register()
MjxLYTRobot.register()
