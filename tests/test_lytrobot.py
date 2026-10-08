"""Mechanical, observation and deployment gates for the local LYT integration."""
import json
from pathlib import Path
import importlib.util

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from loco_mujoco.algorithms.common.dataclasses import TrainState
from loco_mujoco.lytrobot import LYTRobot
from loco_mujoco.lytrobot.model import ROBOT_ROOT, build_spec, heightfield_surfaces, surface_height
from loco_mujoco.lytrobot.train import load_config, observation_contract
from loco_mujoco.lytrobot.motion import load_clip, reference_frame_times
from loco_mujoco.lytrobot.deploy import export_actor
from loco_mujoco.lytrobot.checkpoints import resolve_checkpoint, save_checkpoint


def test_checkpoint_directory_uses_its_own_saved_agent(tmp_path):
    old = tmp_path / "original" / "step_000000000016" / "AMPJax_saved.pkl"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"original checkpoint")
    copy = tmp_path / "copied" / "step_000000000016" / old.name
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"copied checkpoint")
    (copy.parent.parent / "progress.json").write_text(json.dumps({"checkpoint": str(old)}))
    assert resolve_checkpoint(copy.parent.parent) == copy
    assert resolve_checkpoint(copy) == copy


@pytest.fixture(scope="module")
def walk_env():
    return LYTRobot(reference={"clip_to_joint_limits": True}, terrain={"types": ["flat"]},
                    randomization={"enabled": False}, fixed_start=True, expert_samples=32, headless=True)


@pytest.fixture(scope="module")
def stair_env():
    # Mirror configs/deepmimic.yaml: the stair clip is solved for a staircase
    # 0.39 m ahead of its raw qpos origin, and the reference must load without
    # joint-limit projection now that the model ranges match the clip.
    config = load_config("deepmimic")
    environment = OmegaConf.to_container(config.environment, resolve=True)
    environment["randomization"] = {"enabled": False}
    environment["fixed_start"] = True
    return LYTRobot(**environment, headless=True)


@pytest.mark.parametrize("profile", ["amp", "amp_warmup", "amp_flat", "amp_slope_up",
                                    "amp_slope_down", "amp_rough", "deepmimic"])
def test_all_training_profiles_use_the_same_sensor_actor(profile, walk_env, stair_env):
    config = load_config(profile)
    assert config.wandb.enabled is True
    assert config.wandb.mode == "online"
    assert config.wandb.project == "lytrobot"
    assert config.control_frequency_hz == 100
    assert config.environment.timestep*config.environment.n_substeps == pytest.approx(0.01)
    assert len(config.environment.sensors.imu_names) == 7
    assert config.environment.sensors.history_steps == 5
    env = stair_env if profile == "deepmimic" else walk_env
    algorithm = PPOJax if profile == "deepmimic" else AMPJax
    conf = algorithm.init_agent_conf(env, config)
    np.testing.assert_array_equal(conf.network.actor_obs_ind, np.arange(365))
    assert env.obs_container["sensors"].frame_dim == 73


def test_control_frequency_rejects_inconsistent_simulation_clock():
    with pytest.raises(ValueError, match="control_frequency_hz"):
        load_config("deepmimic", ["environment.timestep=0.004"])
    config = load_config("deepmimic", ["environment.timestep=0.001", "environment.n_substeps=10"])
    assert config.control_frequency_hz == 100


def test_reference_selection_limits_and_fixed_stair_world_pose(walk_env, stair_env):
    assert Path(walk_env.reference_audit["clips"][0]["source"]).name == "walk1_mjcf.npz"
    assert Path(stair_env.reference_audit["clips"][0]["source"]).name == "stairs_supported.npz"
    for env in (walk_env, stair_env):
        q = np.asarray(env.th.traj.data.qpos)
        for jid in range(1, env.model.njnt):
            qi = env.model.jnt_qposadr[jid]
            lo, hi = env.model.jnt_range[jid]
            assert np.all(q[:, qi] >= lo-1e-6) and np.all(q[:, qi] <= hi+1e-6)
    # Both clips must fit the robot limits without being projected onto them.
    for env in (walk_env, stair_env):
        assert env.reference_audit["clips"][0]["joint_limit_violations"] == {}
    stair_env.reset(jax.random.PRNGKey(8))
    np.testing.assert_allclose(stair_env._data.qpos, stair_env.th.traj.data.qpos[0], atol=1e-6)
    # No LocoEnv XY recentering: the stair route keeps its world coordinates,
    # shifted by the authored root x offset.
    assert stair_env.reference_audit["clips"][0]["root_x_offset_m"] == pytest.approx(-0.39)
    assert stair_env._data.qpos[0] == pytest.approx(0.30275596 - 0.39, abs=1e-4)
    assert stair_env.model.nhfield == 0  # Original stairs, no entrance aprons.
    with np.load(ROBOT_ROOT / "reference_data" / "walk1_mjcf.npz", allow_pickle=True) as original:
        np.testing.assert_allclose(walk_env.th.traj.data.qvel[0, :2], original["qvel"][0, :2], atol=1e-6)


def test_stair_reference_feet_rest_on_the_treads(stair_env):
    """The clip is only usable if its stance foot lands on, not inside, a step.

    Dropping the authored root x offset leaves the foot buried up to 131 mm in
    the step blocks, which also corrupts reference_feet and every RSI reset.
    """
    env = stair_env
    q = np.asarray(env.th.traj.data.qpos)
    model = env.model
    names = [model.geom(i).name for i in range(model.ngeom)]
    steps = {i for i, n in enumerate(names) if ("stair" in n or "platform" in n)
             and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX}
    # collision="box" keeps only these two foot proxies collidable; the toe
    # meshes are renamed visual_* with contype=0.
    feet = {model.geom(n).id for n in ("foot_r", "foot_l")}
    data = mujoco.MjData(model)
    worst, contacts = 0.0, 0
    for i in range(len(q)):
        data.qpos[:] = q[i]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for c in data.contact[:data.ncon]:
            on_step = c.geom1 in steps or c.geom2 in steps
            on_foot = c.geom1 in feet or c.geom2 in feet
            if on_step and on_foot:
                contacts += 1
                if c.dist < 0:
                    worst = max(worst, -c.dist)
    assert worst < 0.01, f"reference foot sinks {worst*1000:.1f} mm into a step"
    assert contacts > 1000, "reference feet barely touch the treads"


def test_local_slowdown_preserves_source_poses_and_other_frame_intervals(stair_env):
    env = stair_env
    q = np.asarray(env.th.traj.data.qpos)
    report = env.reference_audit["clips"][0]
    with np.load(ROBOT_ROOT / "reference_data" / "multimotion" / "stairs_supported.npz") as source:
        names, original = source["joint_names"].tolist(), source["qpos"].copy()
        original[:, 0] += report["root_x_offset_m"]
        knees = original[:, [6+names.index("knee_angle_"+s) for s in ("r", "l")]]
        times, audit = reference_frame_times(knees, float(source["frequency"]),
                                             report["knee_flexion_slowdown"]["settings"])
        fast = audit["slowed_interval_indices"]
        assert len(fast) == 10
        intervals = np.diff(times)
        np.testing.assert_allclose(intervals[fast], 0.1, atol=1e-12)
        np.testing.assert_allclose(np.delete(intervals, fast), 0.025, atol=1e-12)
        # Original poses whose timestamps coincide with the 100 Hz clock
        # are retained exactly; other poses remain interpolation keyframes.
        aligned = np.abs(times/env.dt-np.rint(times/env.dt)) < 1e-8
        steps = np.rint(times[aligned]/env.dt).astype(int)
        assert aligned.sum() > 400
        np.testing.assert_allclose(q[steps, :7], original[aligned, :7], atol=1e-6)
        for i, name in enumerate(names[1:], 1):
            np.testing.assert_allclose(q[steps, env.model.joint(name).qposadr[0]],
                                       original[aligned, 6+i], atol=1e-6)
    assert report["keyframe_duration_s"] == pytest.approx(23.525)
    assert report["playback_duration_s"] == pytest.approx(23.52)
    assert (env.th.len_trajectory(0)-1)*env.dt == pytest.approx(23.52)
    assert env.info.horizon*env.dt > report["keyframe_duration_s"]


def test_only_fast_flexion_stretches_the_shared_pose_clock():
    knees = np.array([[0, 0], [-0.52, 0], [-0.54, 0], [0, 0], [0, -0.3], [0, -0.32]])
    times, audit = reference_frame_times(knees, 40,
        {"speed_threshold_rad_s": 10, "factor": 4})
    # Slow bends on either leg, keep normal flexion and fast extension at
    # their original speed. Both legs share the same time at every pose.
    np.testing.assert_allclose(np.diff(times), [.1, .025, .025, .1, .025])
    assert audit["slowed_interval_indices"] == [0, 3]


@pytest.mark.parametrize("name", ["speed_threshold_rad_s", "factor"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_knee_slowdown_is_rejected(stair_env, name, value):
    slowdown = {"speed_threshold_rad_s": 10, "factor": 4, name: value}
    with pytest.raises(ValueError, match="knee_flexion_slowdown"):
        load_clip(ROBOT_ROOT / "reference_data" / "multimotion" / "stairs_supported.npz",
                  stair_env.model, stair_env.dt, knee_flexion_slowdown=slowdown)


def test_causal_sensor_history_reset_and_actuator_limits(walk_env):
    walk_env.reset(jax.random.PRNGKey(2))
    sensors = walk_env.obs_container["sensors"]
    assert sensors.imu_names == ("root", "femur_r", "tibia_r", "foot_r", "femur_l", "tibia_l", "foot_l")
    assert sensors.dim == 365
    history = walk_env._additional_carry.observation_states.sensors.history
    np.testing.assert_allclose(history, np.tile(history[-1], (5, 1)))
    before = walk_env._data.ctrl.copy()
    observation, reward, *_ = walk_env.step(np.full(14, 100.0))
    assert np.isfinite(observation).all() and np.isfinite(reward)
    assert np.all(walk_env._data.ctrl <= walk_env.model.actuator_ctrlrange[:, 1]+1e-7)
    assert np.max(np.abs(walk_env._data.ctrl-before)) <= walk_env._control_func.max_length_rate*walk_env.dt+1e-7
    walk_env.reset(jax.random.PRNGKey(2))
    history = walk_env._additional_carry.observation_states.sensors.history
    np.testing.assert_allclose(history, np.tile(history[-1], (5, 1)))


@pytest.mark.parametrize("fixture", ["walk_env", "stair_env"])
def test_reference_tendons_can_release_and_reach_the_full_pull(fixture, request):
    env = request.getfixturevalue(fixture)
    model, data = env.model, mujoco.MjData(env.model)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert np.all(model.actuator_biasprm[:, 2] < 0)  # All length servos have damping.
    for q, v in zip(env.th.traj.data.qpos, env.th.traj.data.qvel):
        data.qpos[:], data.qvel[:] = q, v
        data.ctrl[:] = model.actuator_ctrlrange[:, 1]
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.actuator_force, 0, atol=1e-5)
        data.ctrl[:] = model.actuator_ctrlrange[:, 0]
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.actuator_force, model.actuator_forcerange[:, 0], atol=1e-5)


@pytest.mark.parametrize("fixture", ["walk_env", "stair_env"])
def test_reset_imu_describes_the_initialized_length_commands(fixture, request):
    env = request.getfixturevalue(fixture)
    env.reset(jax.random.PRNGKey(2))
    imu_before = env._data.sensordata.copy()
    force_before = env._data.actuator_force.copy()
    mujoco.mj_forward(env.model, env._data)
    np.testing.assert_allclose(imu_before, env._data.sensordata, atol=1e-5)
    np.testing.assert_allclose(force_before, env._data.actuator_force, atol=1e-5)


def test_actor_has_no_privileged_inputs_and_amp_dataset_is_clean(walk_env):
    actor = walk_env.obs_container.get_obs_ind_by_group("actor")
    critic = walk_env.obs_container.get_obs_ind_by_group("critic")
    discriminator = walk_env.obs_container.get_obs_ind_by_group("discriminator")
    assert not set(actor).intersection(critic)
    assert not set(actor).intersection(discriminator)
    data = walk_env.create_dataset()
    assert len(data.observations) <= 32
    assert np.isfinite(data.observations).all()
    assert np.all(np.asarray(data.observations)[:, actor] == 0)
    config = load_config("amp_warmup", ["experiment.hidden_layers=[16,16]", "experiment.total_timesteps=4096",
                                      "experiment.num_envs=128"])
    conf = AMPJax.init_agent_conf(walk_env, config)
    np.testing.assert_array_equal(conf.discriminator.input_obs_ind, discriminator)
    policy_targets, expert_targets = AMPJax._get_discriminator_targets(3, 2)
    np.testing.assert_array_equal(policy_targets, -np.ones(3))
    np.testing.assert_array_equal(expert_targets, np.ones(2))


def test_randomized_mjx_mass_keeps_subtree_mass_consistent(walk_env):
    from mujoco import mjx
    walk_env.reset(jax.random.PRNGKey(1))
    model = mjx.put_model(walk_env.model)
    data = mjx.put_data(walk_env.model, walk_env._data)
    carry = walk_env._additional_carry
    state = carry.domain_randomizer_state.replace(mass=jnp.full(walk_env.model.nbody, 1.15))
    model, _, _ = walk_env._domain_randomizer.update(walk_env, model, data,
                                                     carry.replace(domain_randomizer_state=state), jnp)
    np.testing.assert_allclose(model.body_subtreemass[1], jnp.sum(model.body_mass[1:]), rtol=1e-6)


def test_export_parity_and_privileged_state_invariance(stair_env, tmp_path):
    config = load_config("deepmimic", ["experiment.hidden_layers=[16,16]", "experiment.total_timesteps=4096",
                                     "experiment.num_envs=128"])
    conf = PPOJax.init_agent_conf(stair_env, config)
    observation = stair_env.reset(jax.random.PRNGKey(3))
    variables = conf.network.init(jax.random.PRNGKey(9), jnp.asarray(observation))
    state = TrainState.create(apply_fn=conf.network.apply, params=variables["params"],
                              run_stats=variables["run_stats"], tx=conf.tx)
    agent = PPOJax._agent_state(state)
    checkpoint = save_checkpoint(tmp_path, "model", PPOJax, conf, agent, config,
                                 observation_contract(stair_env), {"completed_timesteps": 0})
    export_actor(checkpoint, tmp_path / "deployment", numpy_runtime=True)
    module_spec = importlib.util.spec_from_file_location("standalone_sensor_policy", tmp_path / "deployment" / "sensor_policy.py")
    runtime = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(runtime)
    policy = runtime.SensorPolicy(tmp_path / "deployment")
    distribution, _ = conf.network.apply(variables, jnp.asarray(observation))
    actor_input = observation[stair_env.obs_container.get_obs_ind_by_group("actor")]
    np.testing.assert_allclose(policy.actor(actor_input), distribution.mean(), atol=1e-5)
    altered = np.asarray(observation).copy()
    altered[stair_env.obs_container.get_obs_ind_by_group("critic")] += 1000
    other, _ = conf.network.apply(variables, jnp.asarray(altered))
    np.testing.assert_allclose(other.mean(), distribution.mean(), atol=1e-6)
    assert "critic_indices" not in policy.manifest
    assert policy.weights["mean"].shape == (365,)
    sensors = stair_env.obs_container["sensors"]
    lengths = stair_env._data.ten_length[sensors.tendon_ids]
    commands = policy.step(stair_env._data.sensordata[sensors.sensor_ids].reshape(7, 6), lengths)
    assert commands.shape == (14,) and np.isfinite(commands).all()
    assert np.all(commands >= policy.low) and np.all(commands <= policy.high)


def test_six_degree_slopes_and_smooth_ground_interfaces():
    model = build_spec().compile()
    fields = heightfield_surfaces(model)
    for prefix, lane_y, sign in (("slope_up", 120, 1), ("slope_down", 140, -1)):
        xs = np.linspace(3, 6, 50)
        heights = np.array([surface_height(x, lane_y, fields, np) for x in xs])
        angle = np.rad2deg(np.arctan(np.polyfit(xs, heights, 1)[0]))
        assert angle == pytest.approx(sign*6.0, abs=0.002)
        geom = next(model.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith(prefix+"_"))
        hid = int(geom.dataid.item())
        count = model.hfield_nrow[hid]*model.hfield_ncol[hid]
        start = model.hfield_adr[hid]
        samples = model.hfield_data[start:start+count].reshape(model.hfield_nrow[hid], model.hfield_ncol[hid])
        assert np.all(samples[[0, -1], :] == 0) and np.all(samples[:, [0, -1]] == 0)
    rough = next(model.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith("rough_"))
    hid = int(rough.dataid.item())
    rows, cols = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
    start = model.hfield_adr[hid]
    samples = model.hfield_data[start:start+rows*cols].reshape(rows, cols)
    assert np.all(samples[[0, -1], :] == 0) and np.all(samples[:, [0, -1]] == 0)
    assert model.hfield_size[hid, :3].tolist() == [25.0, 25.0, 0.3]
    assert json.loads((ROBOT_ROOT / "terrains" / "training_terrain_manifest.json").read_text())["stairs_transition"] is False
