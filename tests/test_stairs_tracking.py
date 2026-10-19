"""Motion deviations lower reward but do not cut recoverable episodes."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from omegaconf import OmegaConf
import pytest

from loco_mujoco.lytrobot.components import LYTTerminal
from loco_mujoco.lytrobot.footsteps import (footstep_overlap, footstep_observation,
                                          quadrilateral_intersection_area, reference_footsteps)
from loco_mujoco.lytrobot.env import LYTRobot
from loco_mujoco.lytrobot.train import load_config


@pytest.fixture(scope="module")
def tracking_env():
    config = load_config("deepmimic", ["environment.randomization.enabled=false",
                                      "environment.fixed_start=true"])
    env = LYTRobot(**OmegaConf.to_container(config.environment, resolve=True), headless=True)
    env.reset(jax.random.PRNGKey(0))
    yield env
    env.stop()


def reference_state(env, phase):
    carry = env._additional_carry.replace(traj_state=env._additional_carry.traj_state.replace(
        subtraj_step_no=phase))
    control = carry.control_func_state
    carry = carry.replace(control_func_state=control.replace(previous=control.applied))
    ref = env.th.get_current_traj_data(carry, np)
    data = mujoco.MjData(env.model)
    data.qpos[:], data.qvel[:] = ref.qpos, ref.qvel
    mujoco.mj_forward(env.model, data)
    return data, carry


def cpu_and_jax(env, data, carry):
    terminal = env._terminal_state_handler

    def measure(q, v, x, geom_xpos, geom_xmat, sensordata, backend):
        contacts = SimpleNamespace(geom=backend.asarray(data.contact.geom),
                                   dist=backend.asarray(data.contact.dist),
                                   frame=backend.asarray(data.contact.frame))
        d = SimpleNamespace(qpos=q, qvel=v, xpos=x, geom_xpos=geom_xpos,
                            geom_xmat=geom_xmat, sensordata=sensordata, contact=contacts)
        absorbing = terminal.check(env, d, carry, backend)
        reward = env._reward_function(None, None, None, absorbing, {}, env, env.model, d, carry, backend)[0]
        return (reward, absorbing, terminal.route_failed(env, d, carry, backend),
                terminal.motion_failed(env, d, carry, backend))

    cpu = measure(data.qpos, data.qvel, data.xpos, data.geom_xpos, data.geom_xmat, data.sensordata, np)
    compiled = jax.jit(lambda q, v, x, gx, gm, sd: measure(q, v, x, gx, gm, sd, jnp))
    gpu = compiled(*(jnp.asarray(value) for value in
                     (data.qpos, data.qvel, data.xpos, data.geom_xpos, data.geom_xmat, data.sensordata)))
    np.testing.assert_allclose(cpu, gpu, atol=3e-5)
    return cpu


def reference_reward(env, phase):
    # Weights are normalized: exact tracking earns 1 at every phase.
    return 1.0


def test_route_lag_reduces_reward_without_terminating_on_cpu_and_jax(tracking_env):
    env = tracking_env
    for lag in (0.0, 0.5, 1.0):
        data, carry = reference_state(env, 500)
        data.qpos[0] -= lag
        mujoco.mj_forward(env.model, data)
        assert not env._terminal_state_handler.health_failed(env, data, np)
        reward, failed, route_failed, motion_failed = cpu_and_jax(env, data, carry)
        if lag == 0:
            assert reward == pytest.approx(reference_reward(env, 500), abs=3e-5)
        else:
            assert 0 < reward < reference_reward(env, 500)
        assert not failed
        assert route_failed == (lag > 0.75)
        assert motion_failed == (lag > 0.20)


def test_collapsed_legs_lose_reward_without_cutting_the_episode(tracking_env):
    env = tracking_env
    phase = int(np.argmax(np.linalg.norm(env.reference_feet[:, 0]-env.reference_feet[:, 1], axis=-1)))
    data, carry = reference_state(env, phase)
    right, left = env.tracking_qpos_indices.reshape(2, 6)
    average = (data.qpos[right]+data.qpos[left])/2
    data.qpos[right], data.qpos[left] = average, average
    mujoco.mj_forward(env.model, data)
    assert not env._terminal_state_handler.health_failed(env, data, np)
    reward, failed, route_failed, motion_failed = cpu_and_jax(env, data, carry)
    # Additive terms: the pose credit is lost, root route and speed are
    # still tracked.
    assert reward < 1-0.9*env._reward_function.weights["pose"]
    assert not failed and motion_failed and not route_failed


def test_left_and_right_feet_cannot_be_exchanged(tracking_env):
    env = tracking_env
    phase = int(np.argmax(np.linalg.norm(env.reference_feet[:, 0]-env.reference_feet[:, 1], axis=-1)))
    data, carry = reference_state(env, phase)
    data.xpos[env.foot_body_ids] = data.xpos[env.foot_body_ids[::-1]].copy()
    reward, failed, route_failed, motion_failed = cpu_and_jax(env, data, carry)
    assert reward < reference_reward(env, phase) and not failed and motion_failed and not route_failed


def test_one_bad_joint_cannot_be_hidden_by_other_joints(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    data.qpos[env.tracking_qpos_indices[3]] += 0.61
    # Keep foot errors zero to isolate the joint reward penalty.
    reward, failed, route_failed, motion_failed = cpu_and_jax(env, data, carry)
    expected = reference_reward(env, 500)-env._reward_function.weights["pose"]*(1-np.exp(-2.0*0.61**2))
    assert reward == pytest.approx(expected, abs=3e-5)
    assert not failed and motion_failed and not route_failed


def test_joint_deviation_can_recover_to_the_reference(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    index = env.tracking_qpos_indices[3]
    original = float(data.qpos[index])
    data.qpos[index] += 0.61
    low_reward, failed, _, mismatch = cpu_and_jax(env, data, carry)
    assert not failed and mismatch
    data.qpos[index] = original
    recovered, failed, _, mismatch = cpu_and_jax(env, data, carry)
    assert not failed and not mismatch
    assert recovered > low_reward
    assert recovered == pytest.approx(reference_reward(env, 500), abs=3e-5)


def test_falling_still_terminates_with_zero_reward(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    data.qpos[2] -= 0.5
    assert env._terminal_state_handler.health_failed(env, data, np)
    reward, failed, _, _ = cpu_and_jax(env, data, carry)
    assert failed and reward == 0


def test_velocity_error_is_summed_over_the_demonstrated_hinges(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    data.qvel[env.tracking_qvel_indices] += 2.0
    reward, failed, _, _ = cpu_and_jax(env, data, carry)
    weight = env._reward_function.weights["velocity"]
    expected = reference_reward(env, 500)-weight+weight*np.exp(-0.1*12*2**2)
    assert reward == pytest.approx(expected, abs=3e-5)
    assert not failed


def test_passive_coordinates_do_not_dilute_pose_tracking(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    for name in ("patella_r_j1", "patella_l_j1", "mtp_angle_r", "mtp_angle_l"):
        data.qpos[env.model.joint(name).qposadr[0]] += 0.01
    reward, failed, _, _ = cpu_and_jax(env, data, carry)
    assert reward == pytest.approx(reference_reward(env, 500), abs=3e-5)
    assert not failed


def test_complete_reference_passes_health_route_and_quality_checks(tracking_env):
    env = tracking_env
    for phase in range(env.th.len_trajectory(0)):
        data, carry = reference_state(env, phase)
        assert not env._terminal_state_handler.check(env, data, carry, np), phase
        assert not env._terminal_state_handler.motion_failed(env, data, carry, np), phase
        due = env.reference_footstep_frames[phase] == phase
        np.testing.assert_allclose(footstep_overlap(env, data, carry, np), due.astype(float), atol=3e-5)


@pytest.mark.parametrize("offset,angle,expected", [
    ((0, 0), 0, 4), ((1, 0), 0, 2), ((2, 0), 0, 0), ((3, 0), 0, 0),
    ((0, 0), np.pi/4, 8*(np.sqrt(2)-1)), ((0, 0), np.pi/2, 4)])
def test_rotated_sole_intersection_on_cpu_and_jax(offset, angle, expected):
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    sole = square @ rotation.T+offset
    # Translation far down the route must not change the overlap area.
    for origin in (np.zeros(2), np.array([6.0, -0.1])):
        cpu = quadrilateral_intersection_area(sole+origin, square+origin, np)
        compiled = jax.jit(lambda a, b: quadrilateral_intersection_area(a, b, jnp))
        actual = compiled(jnp.asarray(sole+origin), jnp.asarray(square+origin))
        assert cpu == pytest.approx(expected, abs=1e-6)
        assert float(actual) == pytest.approx(expected, abs=3e-6)


def test_landing_requires_the_labelled_foot_and_the_same_tread(tracking_env):
    env = tracking_env
    phase = 500
    data, carry = reference_state(env, phase)
    due = env.reference_footstep_frames[phase] == phase
    np.testing.assert_allclose(footstep_overlap(env, data, carry, np), due, atol=3e-5)
    original = data.geom_xpos[env.foot_geom_ids].copy()
    data.geom_xpos[env.foot_geom_ids] = original[::-1]
    np.testing.assert_allclose(footstep_overlap(env, data, carry, np), 0, atol=1e-7)
    data.geom_xpos[env.foot_geom_ids] = original
    # Identical XY areas receive no credit if the foot is airborne or on a
    # different tread, even though there can still be a geometric overlap.
    data.contact.dist[:] = 0.1
    np.testing.assert_array_equal(footstep_overlap(env, data, carry, np), [0, 0])
    data, carry = reference_state(env, phase)
    supports = env.reference_footstep_supports[phase]
    pairs = data.contact.geom
    other = next(g for g in env.ground_geom_ids if g not in supports)
    pairs[np.isin(pairs, supports[supports >= 0])] = other
    np.testing.assert_array_equal(footstep_overlap(env, data, carry, np), [0, 0])
    data, carry = reference_state(env, phase)
    data.contact.frame[:] = np.tile([1, 0, 0, 0, 1, 0, 0, 0, 1], (len(data.contact), 1))
    np.testing.assert_array_equal(footstep_overlap(env, data, carry, np), [0, 0])


def test_privileged_targets_follow_the_next_same_foot_landing(tracking_env):
    env = tracking_env
    phase = int(np.flatnonzero(env.reference_footstep_frames[:, 0] > np.arange(len(env.reference_footsteps)))[0])
    data, carry = reference_state(env, phase)
    features = footstep_observation(env, data, carry, np).reshape(2, 15)
    for side in range(2):
        frame = env.reference_footstep_frames[phase, side]
        assert frame >= phase
        np.testing.assert_allclose(features[side, :12].reshape(4, 3)+data.qpos[:3],
                                   env.reference_footsteps[frame, side], atol=1e-7)
        np.testing.assert_allclose(features[side, 12:], [1, frame == phase, (frame-phase)*env.dt])
    obs, _ = env.obs_container["privileged"].get_obs_and_update_state(env, env.model, data, carry, np)
    np.testing.assert_allclose(obs[-56:-26], features.ravel())
    assert env.obs_container["privileged"].dim == env.model.nq+env.model.nv+3+env.model.nu+56
    assert obs.shape == (env.obs_container["privileged"].dim,)
    np.testing.assert_allclose(obs[-26:-4], 0, atol=1e-6)
    np.testing.assert_array_equal(obs[-4:-2], env.reference_contacts[phase])
    np.testing.assert_array_equal(obs[-2:], env.reference_contacts[phase])
    actor = env.obs_container.get_obs_ind_by_group("actor")
    critic = env.obs_container.get_obs_ind_by_group("critic")
    np.testing.assert_array_equal(actor, np.arange(423))
    assert not set(actor).intersection(critic)
    # Reference-state initialization and the final route tick use these same
    # indices, without wrapping a target back to the start of the route.
    for phase in (0, len(env.reference_footsteps)-1):
        data, carry = reference_state(env, phase)
        observation = footstep_observation(env, data, carry, np)
        assert np.isfinite(observation).all()


@pytest.mark.parametrize("phase", [0, 500, -1])
def test_clock_and_tracking_observations_match_on_cpu_and_jax(tracking_env, phase):
    from mujoco import mjx

    env = tracking_env
    phase = phase % env.th.len_trajectory(0)
    data, carry = reference_state(env, phase)
    clock = env.obs_container["clock"]
    privileged = env.obs_container["privileged"]
    original_clock = clock.get_obs_and_update_state(env, env.model, data, carry, np)[0]
    data.qpos[env.tracking_qpos_indices[0]] += 0.1
    data.qpos[:3] += [0.05, -0.03, 0.02]
    mujoco.mju_mulQuat(data.qpos[3:7], np.array([np.cos(0.05), 0, 0, np.sin(0.05)]),
                      data.qpos[3:7].copy())
    mujoco.mj_forward(env.model, data)
    cpu = (clock.get_obs_and_update_state(env, env.model, data, carry, np)[0],
           privileged.get_obs_and_update_state(env, env.model, data, carry, np)[0])
    np.testing.assert_array_equal(cpu[0], original_clock)
    assert cpu[0].shape == (58,)
    np.testing.assert_allclose(cpu[1][-26], 0.1, atol=1e-6)
    np.testing.assert_allclose(cpu[1][-14:-11], [0.05, -0.03, 0.02], atol=1e-6)
    np.testing.assert_allclose(cpu[1][-11], 0.1, atol=1e-5)
    compiled = jax.jit(lambda d: (
        clock.get_obs_and_update_state(env, env.model, d, carry, jnp)[0],
        privileged.get_obs_and_update_state(env, env.model, d, carry, jnp)[0]))
    gpu = compiled(mjx.put_data(env.model, data))
    for actual, expected in zip(gpu, cpu):
        np.testing.assert_allclose(actual, expected, atol=1e-4)
    if phase == env.th.len_trajectory(0)-1:
        np.testing.assert_array_equal(cpu[0][-6:], 0)
        np.testing.assert_array_equal(cpu[0][16:24].reshape(4, 2),
                                      np.tile(env.reference_contacts[-1], (4, 1)))


def test_final_swing_has_no_fabricated_landing():
    corners = np.arange(3*2*4*3, dtype=float).reshape(3, 2, 4, 3)
    supports = np.array([[0, -1], [-1, 5], [-1, -1]])
    targets, ground, frames = reference_footsteps(corners, supports, np.zeros((3, 2)))
    np.testing.assert_array_equal(frames, [[0, 1], [-1, 1], [-1, -1]])
    np.testing.assert_array_equal(ground, [[0, 5], [-1, 5], [-1, -1]])
    np.testing.assert_array_equal(targets[frames < 0], 0)


def test_large_joint_errors_lower_reward_but_never_below_zero(tracking_env):
    # A negative step reward would make falling (reward 0) preferable to
    # continuing after a deviation.
    env = tracking_env
    rewards = []
    for error in (0.0, 0.5, 1.0):
        data, carry = reference_state(env, 500)
        data.qpos[env.tracking_qpos_indices] += error
        reward, failed, _, _ = cpu_and_jax(env, data, carry)
        assert not failed
        rewards.append(reward)
    assert 0 <= rewards[2] < rewards[1] < rewards[0]


def test_root_speed_lag_lowers_reward(tracking_env):
    env = tracking_env
    data, carry = reference_state(env, 500)
    data.qvel[0] -= 0.5
    reward, failed, _, _ = cpu_and_jax(env, data, carry)
    weight = env._reward_function.weights["root_velocity"]
    assert reward == pytest.approx(reference_reward(env, 500)-weight+weight*np.exp(-4.0*0.5**2), abs=3e-5)
    assert not failed


def test_reward_weights_are_validated(tracking_env):
    from loco_mujoco.lytrobot.components import LYTReward
    with pytest.raises(ValueError, match="Unknown reward weights"):
        LYTReward(tracking_env, weights={"stride": 1.0})
    with pytest.raises(ValueError, match="weights.pose"):
        LYTReward(tracking_env, weights={"pose": -1.0})


@pytest.mark.parametrize("name", ["max_root_error", "max_foot_error", "max_joint_error"])
@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan")])
def test_invalid_tracking_threshold_is_rejected(tracking_env, name, threshold):
    with pytest.raises(ValueError, match=name):
        LYTTerminal(tracking_env, **{name: threshold})
