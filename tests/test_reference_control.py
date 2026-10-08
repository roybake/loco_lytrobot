"""Physical tendon commands must follow labelled reference poses plus residuals."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from omegaconf import OmegaConf
import pytest

from loco_mujoco.lytrobot.env import LYTRobot
from loco_mujoco.lytrobot.train import load_config, observation_contract
from loco_mujoco.lytrobot.deploy import SensorPolicy


@pytest.fixture(scope="module")
def env():
    config = load_config("deepmimic", ["environment.randomization.enabled=false",
        "environment.fixed_start=true", "environment.control.smoothing=1",
        "environment.control.max_length_rate=100", "environment.control.delay_max_steps=0"])
    e = LYTRobot(**OmegaConf.to_container(config.environment, resolve=True), headless=True)
    e.reset(jax.random.PRNGKey(0))
    yield e
    e.stop()


@pytest.mark.parametrize("phase", [0, 140, 500, 1600, 2352])
@pytest.mark.parametrize("residual", [0.0, -0.25, 0.25])
def test_reference_and_residual_are_processed_identically_on_cpu_and_jax(env, phase, residual):
    carry = env._additional_carry.replace(traj_state=env._additional_carry.traj_state.replace(
        subtraj_step_no=phase))
    action = np.full(env.model.nu, residual)
    fn = lambda a, c: env._control_func.generate_action(env, a, env.model, None, c, jnp)
    gpu, _ = jax.jit(fn)(jnp.asarray(action), carry)
    cpu, _ = env._control_func.generate_action(env, action, env.model, None, carry, np)
    expected = env.reference_tendon_commands[min(phase+1, len(env.reference_tendon_commands)-1)]
    expected = np.clip(expected+action*env._control_func.residual_scale,
                       env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
    np.testing.assert_allclose(cpu, expected, atol=1e-6)
    np.testing.assert_allclose(gpu, expected, atol=1e-6)


def test_zero_residual_is_the_reference_pd_target_not_the_control_midpoint(env):
    phase = 500
    data = mujoco.MjData(env.model)
    data.qpos[:] = env.th.traj.data.qpos[phase]
    data.qvel[:] = env.th.traj.data.qvel[phase]
    data.ctrl[:] = env.reference_tendon_commands[phase]
    mujoco.mj_forward(env.model, data)
    np.testing.assert_allclose(data.actuator_force, 0, atol=0.005)
    assert not np.allclose(data.ctrl, env._control_func.norm_act_mean)


def test_knee_flexor_keeps_original_routing_and_symmetric_pull_direction(env):
    m, d = env.model, mujoco.MjData(env.model)
    for side, sign in (("r", 1), ("l", -1)):
        np.testing.assert_allclose(m.site("%s125" % side).pos,
            [0.013352985, sign*0.018059673, -0.339780802], atol=1e-9)
        np.testing.assert_allclose(m.site("%s12" % side).pos,
            [-0.001497374, -sign*0.005591954, -0.047868267], atol=1e-9)
    arms = []
    for side in ("r", "l"):
        d.qpos[:] = m.qpos0
        d.qpos[m.joint("knee_angle_"+side).qposadr[0]] = 0.06
        mujoco.mj_forward(m, d)
        act = m.actuator("knee_"+side+"b").id
        start, count = d.moment_rowadr[act], d.moment_rownnz[act]
        row = np.zeros(m.nv)
        row[d.moment_colind[start:start+count]] = d.actuator_moment[start:start+count]
        arm = row[m.joint("knee_angle_"+side).dofadr[0]]
        assert arm > 0  # Negative tendon force flexes the knee on the original path.
        arms.append(arm)
    np.testing.assert_allclose(arms[0], arms[1], atol=1e-6)


def test_numpy_runtime_uses_the_same_reference_clock_and_residual_units(env, tmp_path):
    contract = observation_contract(env)
    manifest = {**contract, "layers": 1, "task": "deepmimic", "default_target_speed": 1.28,
        "route_duration": (len(env.reference_tendon_commands)-1)*env.dt,
        "control": {"smoothing": 1, "max_length_rate": 100}}
    import json
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    np.savez(tmp_path/"actor.npz", mean=np.zeros(365), variance=np.ones(365),
        kernel_0=np.zeros((365, 14)), bias_0=np.full(14, -0.25),
        reference_commands_m=env.reference_tendon_commands)
    policy = SensorPolicy(tmp_path)
    lengths = env._data.actuator_length.copy()
    policy.reset(lengths)
    target = policy.step(np.zeros((7, 6)), lengths, elapsed=5.0)
    expected = np.clip(env.reference_tendon_commands[501]-0.25*env._control_func.residual_scale,
                       env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
    np.testing.assert_allclose(target, expected, atol=1e-6)
    assert contract["control_mode"] == "reference_length_residual"
    assert len(contract["reference_commands_sha256"]) == 64
