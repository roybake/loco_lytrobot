"""AMP discriminator reward used by lytrobot-amp Teacher/Student training."""
import jax
import jax.numpy as jnp

from loco_mujoco.algorithms import GAILJax
from .student import StudentAgentConf, student_agent_conf, train_student


class LYTWalkingAMPJax(GAILJax):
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
