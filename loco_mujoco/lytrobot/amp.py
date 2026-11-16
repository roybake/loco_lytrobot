"""AMP discriminator reward used by lytrobot-amp Teacher/Student training."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from loco_mujoco.algorithms import GAILJax
from .student import StudentAgentConf, student_agent_conf, train_student


class LYTWalkingAMPJax(GAILJax):
    @classmethod
    def init_agent_conf(cls, env, config):
        conf = super().init_agent_conf(env, config)
        sensor = env.obs_container["sensors"]
        privileged = env.obs_container["privileged"].obs_ind
        start = env.model.nq+env.model.nv
        # Sensor frames already use physical scales. Keep the actor's input
        # transform fixed so statistics updates cannot bypass the PPO KL limit.
        fixed = jnp.concatenate((jnp.asarray(sensor.obs_ind),
                                 jnp.asarray(privileged[start:start+sensor.command_dim])))
        obs_dim = env.info.observation_space.shape[0]
        fixed = jnp.concatenate([fixed+i*obs_dim for i in range(config.experiment.len_obs_history)])
        return replace(conf, network=conf.network.clone(fixed_obs_ind=fixed))

    @classmethod
    def _predict_rewards(cls, obs, discriminator, disc_train_state):
        logits = discriminator.apply({'params': disc_train_state.params,
                                      'run_stats': disc_train_state.run_stats}, obs)
        return jnp.clip(jax.nn.softplus(logits), 0.0, 5.0)

    @classmethod
    def _get_discriminator_targets(cls, plcy_batch_size, expert_batch_size):
        return jnp.full((plcy_batch_size,), 0.2), jnp.full((expert_batch_size,), 0.8)


class LYTReferenceAMPJax(LYTWalkingAMPJax):
    _agent_conf = StudentAgentConf

    @classmethod
    def init_agent_conf(cls, env, config):
        return student_agent_conf(env, config)

    @classmethod
    def _train_fn(cls, rng, env, agent_conf, agent_state=None, mh=None,
                  progress_callback=None, rollout_state=None):
        return train_student(cls, rng, env, agent_conf, agent_state, mh,
                             progress_callback, rollout_state)
