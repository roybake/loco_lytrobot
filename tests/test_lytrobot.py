"""Mechanical, observation and deployment gates for the local LYT integration."""
import json
from pathlib import Path
import importlib.util
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from loco_mujoco.lytrobot.amp import LYTReferenceAMPJax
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
    # 0.39 m ahead of its raw qpos origin and loads unmodified, without
    # retiming or joint-limit projection.
    config = load_config("deepmimic")
    environment = OmegaConf.to_container(config.environment, resolve=True)
    environment["randomization"] = {"enabled": False}
    environment["fixed_start"] = True
    return LYTRobot(**environment, headless=True)


@pytest.mark.parametrize("profile", ["amp", "amp_warmup", "amp_flat", "amp_slope_up",
                                    "amp_slope_down", "amp_rough", "deepmimic"])
def test_training_profiles_use_sensor_history_and_deepmimic_clock(profile, walk_env, stair_env):
    config = load_config(profile)
    assert config.wandb.enabled is True
    assert config.wandb.mode == "online"
    assert config.wandb.project == "lytrobot"
    assert config.control_frequency_hz == 100
    assert config.environment.timestep*config.environment.n_substeps == pytest.approx(0.01)
    assert len(config.environment.sensors.imu_names) == 7
    assert config.environment.sensors.history_steps == 5
    env = stair_env if profile == "deepmimic" else walk_env
    if profile == "amp_flat":
        env = LYTRobot(**OmegaConf.to_container(config.environment, resolve=True), headless=True)
    algorithm = (PPOJax if profile == "deepmimic" else
                 LYTReferenceAMPJax if profile == "amp_flat" else AMPJax)
    conf = algorithm.init_agent_conf(env, config)
    actor_dim = 780 if profile == "amp_flat" else 493 if profile == "deepmimic" else 435
    np.testing.assert_array_equal(conf.network.actor_obs_ind, np.arange(actor_dim))
    assert observation_contract(env)["actor_dim"] == actor_dim
    assert env.obs_container["sensors"].frame_dim == (130 if profile == "amp_flat" else 87)
    if profile == "amp_flat":
        env.stop()


def test_control_frequency_rejects_inconsistent_simulation_clock():
    with pytest.raises(ValueError, match="control_frequency_hz"):
        load_config("deepmimic", ["environment.timestep=0.004"])
    config = load_config("deepmimic", ["environment.timestep=0.001", "environment.n_substeps=10"])
    assert config.control_frequency_hz == 100


def test_reference_selection_limits_and_fixed_stair_world_pose(walk_env, stair_env):
    assert Path(walk_env.reference_audit["clips"][0]["source"]).name == "walking_cycle.npz"
    assert Path(stair_env.reference_audit["clips"][0]["source"]).name == "stairs_supported.npz"
    for env in (walk_env, stair_env):
        q = np.asarray(env.th.traj.data.qpos)
        for jid in range(1, env.model.njnt):
            if not env.model.jnt_limited[jid]:
                continue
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
    with np.load(ROBOT_ROOT / "reference_data" / "prepared" / "walking_cycle.npz") as original:
        np.testing.assert_allclose(walk_env.th.traj.data.qpos[0, :7], original["qpos"][0, :7], atol=1e-6)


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


def test_stair_reference_keeps_original_poses_and_timing(stair_env):
    env = stair_env
    q = np.asarray(env.th.traj.data.qpos)
    report = env.reference_audit["clips"][0]
    assert report["knee_flexion_slowdown"]["slowed_intervals"] == 0
    assert not report["projected"] and not report["joint_limit_violations"]
    with np.load(ROBOT_ROOT / "reference_data" / "multimotion" / "stairs_supported.npz") as source:
        names, original = source["joint_names"].tolist(), source["qpos"].copy()
        frequency = float(source["frequency"])
    original[:, 0] += report["root_x_offset_m"]
    # Every 40 Hz source pose whose timestamp lands on the 100 Hz clock is
    # reproduced exactly (every second source frame, 0.05 s apart).
    steps = np.arange(0, len(original), 2)
    rows = np.rint(steps/frequency/env.dt).astype(int)
    np.testing.assert_allclose(q[rows, :7], original[steps, :7], atol=1e-6)
    for i, name in enumerate(names[1:], 1):
        expected = original[steps, 6+i]
        joint = env.model.joint(name).id
        for kind, child, parent, coefficients in zip(
                env.model.eq_type, env.model.eq_obj1id, env.model.eq_obj2id, env.model.eq_data):
            if kind == mujoco.mjtEq.mjEQ_JOINT and child == joint and parent >= 0:
                parent_column = 6 + names.index(env.model.joint(parent).name)
                expected = np.polynomial.polynomial.polyval(original[steps, parent_column], coefficients[:5])
        np.testing.assert_allclose(q[rows, env.model.joint(name).qposadr[0]], expected, atol=1e-6)
    assert report["keyframe_duration_s"] == pytest.approx((len(original)-1)/frequency)
    assert (env.th.len_trajectory(0)-1)*env.dt == pytest.approx(report["playback_duration_s"])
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
    assert sensors.dim == 435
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
def test_reference_tendon_force_ranges_match_the_motion_audit(fixture, request):
    env = request.getfixturevalue(fixture)
    model, data = env.model, mujoco.MjData(env.model)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # The walking model includes P servos; PD damping must oppose velocity.
    assert np.all(model.actuator_biasprm[:, 2] <= 0)
    release_forces, pull_forces = [], []
    for q, v in zip(env.th.traj.data.qpos, env.th.traj.data.qvel):
        data.qpos[:], data.qvel[:] = q, v
        data.ctrl[:] = model.actuator_ctrlrange[:, 1]
        mujoco.mj_forward(model, data)
        release_forces.append(data.actuator_force.copy())
        data.ctrl[:] = model.actuator_ctrlrange[:, 0]
        mujoco.mj_forward(model, data)
        pull_forces.append(data.actuator_force.copy())
    release_forces, pull_forces = np.asarray(release_forces), np.asarray(pull_forces)
    assert np.all(pull_forces <= release_forces+1e-5)
    assert np.all(pull_forces >= model.actuator_forcerange[:, 0]-1e-5)
    assert np.all(release_forces <= 1e-5)
    audit = env.reference_audit["clips"][0]["actuators"]
    for index in range(model.nu):
        actuator = audit[model.actuator(index).name]
        assert np.mean(release_forces[:, index] < -1e-4) == pytest.approx(actuator["cannot_release_fraction"])
        assert np.mean(pull_forces[:, index] > model.actuator_forcerange[index, 0]+1e-4) == pytest.approx(
            actuator["full_force_unavailable_fraction"])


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
    # This test exercises mass randomization only. JAX does not implement the
    # production Warp model's contact-force sensors, so omit those observers.
    spec = walk_env._mjspec.copy()
    for sensor in list(spec.sensors):
        if sensor.type == mujoco.mjtSensor.mjSENS_CONTACT:
            spec.delete(sensor)
    mechanical = spec.compile()
    np.testing.assert_array_equal(mechanical.body_mass, walk_env.model.body_mass)
    state_data = mujoco.MjData(mechanical)
    state_data.qpos[:] = walk_env._data.qpos
    state_data.qvel[:] = walk_env._data.qvel
    mujoco.mj_forward(mechanical, state_data)
    model = mjx.put_model(mechanical)
    data = mjx.put_data(mechanical, state_data)
    carry = walk_env._additional_carry
    state = carry.domain_randomizer_state.replace(mass=jnp.full(walk_env.model.nbody, 1.15))
    model, _, _ = walk_env._domain_randomizer.update(walk_env, model, data,
                                                     carry.replace(domain_randomizer_state=state), jnp)
    np.testing.assert_allclose(model.body_subtreemass[1], jnp.sum(model.body_mass[1:]), rtol=1e-6)


def test_export_parity_and_privileged_state_invariance(stair_env, tmp_path):
    config = load_config("deepmimic", ["experiment.hidden_layers=[16,16]", "experiment.total_timesteps=8192",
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
    assert policy.weights["mean"].shape == (493,)
    assert policy.manifest["actor_dim"] == 493
    np.testing.assert_allclose(policy.weights["reference_clock_features"][0],
                               observation[stair_env.obs_container["clock"].obs_ind], atol=1e-6)
    sensors = stair_env.obs_container["sensors"]
    lengths = stair_env._data.ten_length[sensors.tendon_ids]
    commands = policy.step(stair_env._data.sensordata[sensors.sensor_ids].reshape(7, 6), lengths)
    assert commands.shape == (14,) and np.isfinite(commands).all()
    assert np.all(commands >= policy.low) and np.all(commands <= policy.high)


def test_current_terrain_assets_and_three_degree_slopes():
    model = build_spec().compile()
    fields = heightfield_surfaces(model)
    for lane_y, sign, interval in ((120, 1, (2.1, 2.9)), (140, -1, (5.1, 5.9))):
        xs = np.linspace(*interval, 50)
        heights = np.array([surface_height(x, lane_y, fields, np) for x in xs])
        angle = np.rad2deg(np.arctan(np.polyfit(xs, heights, 1)[0]))
        assert angle == pytest.approx(sign*3.0, abs=0.002)
    for prefix, filename in (("slope_up", "slope.xml"), ("slope_down", "slope.xml"), ("rough", "rough.xml")):
        source = ET.parse(ROBOT_ROOT / "terrains" / filename)
        for field in source.findall("./asset/hfield"):
            hid = model.hfield(prefix+"_"+field.get("name")).id
            rows, cols = int(field.get("nrow")), int(field.get("ncol"))
            assert (model.hfield_nrow[hid], model.hfield_ncol[hid]) == (rows, cols)
            start = model.hfield_adr[hid]
            np.testing.assert_allclose(model.hfield_data[start:start+rows*cols],
                                       np.fromstring(field.get("elevation"), sep=" "), atol=1e-7)
            np.testing.assert_allclose(model.hfield_size[hid], np.fromstring(field.get("size"), sep=" "))
