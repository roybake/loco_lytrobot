import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal
from typing import Sequence
import distrax


def get_activation_fn(name: str):
    """ Get activation function by name from the flax.linen module."""
    if name == "gelu":
        return lambda x: nn.gelu(x, approximate=False)
    try:
        # Use getattr to dynamically retrieve the activation function from jax.nn
        return getattr(nn, name)
    except AttributeError:
        raise ValueError(f"Activation function '{name}' not found. Name must be the same as in flax.linen!")


class FullyConnectedNet(nn.Module):

    hidden_layer_dims: Sequence[int]
    output_dim: int
    activation: str = "tanh"
    output_activation: str = None    # none means linear activation
    use_running_mean_stand: bool = True
    squeeze_output: bool = True
    input_obs_ind: jnp.ndarray = None
    residual_connections: bool = False
    layer_norm: bool = False

    def setup(self):
        self.activation_fn = get_activation_fn(self.activation)
        self.output_activation_fn = get_activation_fn(self.output_activation) \
            if self.output_activation is not None else lambda x: x

    @nn.compact
    def __call__(self, x, *, features=False):

        if self.input_obs_ind is not None and not features:
            x = x[..., self.input_obs_ind]
        if self.use_running_mean_stand:
            x = RunningMeanStd()(x)

        # build network
        for i, dim_layer in enumerate(self.hidden_layer_dims):
            residual = x
            x = nn.Dense(dim_layer, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                         name=f"Dense_{i}")(x)
            if self.layer_norm:
                x = nn.LayerNorm(epsilon=1e-5, name=f"LayerNorm_{i}")(x)
            x = self.activation_fn(x)
            if self.residual_connections:
                if residual.shape[-1] != dim_layer:
                    residual = nn.Dense(dim_layer, use_bias=False, kernel_init=orthogonal(1.0),
                                        name=f"ResidualProjection_{i}")(residual)
                x = x+residual

        # add last layer
        x = nn.Dense(self.output_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0),
                     name=f"Dense_{len(self.hidden_layer_dims)}")(x)
        x = self.output_activation_fn(x)

        return jnp.squeeze(x) if self.squeeze_output else x


class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    activation: str = "tanh"
    init_std: float = 0.2
    learnable_std: bool = True
    hidden_layer_dims: Sequence[int] = (1024, 512)
    actor_obs_ind: jnp.ndarray = None
    critic_obs_ind: jnp.ndarray = None
    min_action_std: float = 0.05
    max_action_std: float = 0.6
    residual_connections: bool = False
    layer_norm: bool = False
    critic_hidden_layer_dims: Sequence[int] = None
    fixed_obs_ind: jnp.ndarray = None

    def setup(self):
        self.activation_fn = get_activation_fn(self.activation)
        if not 0 < self.min_action_std <= self.init_std <= self.max_action_std:
            raise ValueError("Require 0 < min_action_std <= init_std <= max_action_std")

    @nn.compact
    def __call__(self, x, *, value_only=False):

        x = RunningMeanStd(fixed_obs_ind=self.fixed_obs_ind)(x)

        if not value_only:
            actor_x = x if self.actor_obs_ind is None else x[..., self.actor_obs_ind]
            actor_mean = FullyConnectedNet(self.hidden_layer_dims, self.action_dim, self.activation,
                                           "tanh", False, False, name="FullyConnectedNet_0",
                                           residual_connections=self.residual_connections, layer_norm=self.layer_norm)(actor_x)
            actor_logtstd = self.param("log_std", nn.initializers.constant(jnp.log(self.init_std)),
                                       (self.action_dim,))
            if not self.learnable_std:
                actor_logtstd = jax.lax.stop_gradient(actor_logtstd)
            actor_logtstd = jnp.clip(actor_logtstd, jnp.log(self.min_action_std), jnp.log(self.max_action_std))
            pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))

        # build critic
        critic_x = x if self.critic_obs_ind is None else x[..., self.critic_obs_ind]
        critic = FullyConnectedNet(self.critic_hidden_layer_dims or self.hidden_layer_dims, 1, self.activation, None, False, False,
                                   name="FullyConnectedNet_1",
                                   residual_connections=self.residual_connections, layer_norm=self.layer_norm)(critic_x)
        if value_only:
            return jnp.squeeze(critic, axis=-1)
        return pi, jnp.squeeze(critic, axis=-1)


class RunningMeanStd(nn.Module):
    """Layer that maintains running mean and variance for input normalization."""

    fixed_obs_ind: jnp.ndarray = None

    @nn.compact
    def __call__(self, x):

        x = jnp.atleast_2d(x)

        # Initialize running mean, variance, and count
        mean = self.variable('run_stats', 'mean', lambda: jnp.zeros(x.shape[-1]))
        var = self.variable('run_stats', 'var', lambda: jnp.ones(x.shape[-1]))
        count = self.variable('run_stats', 'count', lambda: jnp.array(1e-6))

        # Initialization keeps unit variance; the dummy zero input is not data.
        # PPO freezes these statistics during collection and optimization.
        if self.is_initializing() or not self.is_mutable_collection('run_stats'):
            return jnp.squeeze((x - mean.value) / jnp.sqrt(var.value + 1e-8))

        # Compute batch mean and variance
        batch_mean = jnp.mean(x, axis=0)
        batch_var = jnp.var(x, axis=0) + 1e-6  # Add epsilon for numerical stability
        batch_count = x.shape[0]

        # Update counts
        updated_count = count.value + batch_count

        # Numerically stable mean and variance update
        delta = batch_mean - mean.value
        new_mean = mean.value + delta * batch_count / updated_count

        # Compute the new variance using Welford's method
        m_a = var.value * count.value
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * count.value * batch_count / updated_count
        new_var = M2 / updated_count

        # Keep commands in their fixed physical scales.
        if self.fixed_obs_ind is not None:
            new_mean = new_mean.at[self.fixed_obs_ind].set(0.0)
            new_var = new_var.at[self.fixed_obs_ind].set(1.0)

        # Normalize input
        normalized_x = (x - new_mean) / jnp.sqrt(new_var + 1e-8)

        # Update state variables
        mean.value = new_mean
        var.value = new_var
        count.value = updated_count

        return jnp.squeeze(normalized_x)
