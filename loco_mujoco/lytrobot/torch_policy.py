"""PyTorch inference for the sensor-only actor saved in latest.pt or best.pt."""
import torch
from torch import nn


class SensorActor(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_layers, activation="tanh",
                 residual_connections=False, layer_norm=False, **unused):
        super().__init__()
        activations = {"gelu": nn.GELU, "tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError(f"Unsupported actor activation: {activation}")
        self.activation = activations[activation]()
        self.register_buffer("mean", torch.zeros(observation_dim))
        self.register_buffer("variance", torch.ones(observation_dim))
        sizes = [observation_dim, *hidden_layers, action_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.norms = nn.ModuleList(nn.LayerNorm(n) for n in hidden_layers) if layer_norm else None
        self.residual_connections = residual_connections
        if residual_connections:
            self.skips = nn.ModuleList(nn.Linear(a, b, bias=False) if a != b else nn.Identity()
                                       for a, b in zip(sizes[:-2], sizes[1:-1]))

    def forward(self, observations):
        x = (observations-self.mean)/torch.sqrt(self.variance+1e-8)
        for i, layer in enumerate(self.layers):
            residual = x
            x = layer(x)
            if i+1 < len(self.layers):
                if self.norms is not None:
                    x = self.norms[i](x)
                x = self.activation(x)
                if self.residual_connections:
                    x = x+self.skips[i](residual)
        return torch.tanh(x)


class RecurrentSensorActor(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_layers, recurrent_hidden_dim=128, **unused):
        super().__init__()
        self.recurrent = nn.GRUCell(observation_dim, recurrent_hidden_dim)
        sizes = [recurrent_hidden_dim, *hidden_layers, action_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))

    def forward(self, observations, hidden_state):
        hidden = self.recurrent(observations, hidden_state)
        x = hidden
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index+1 < len(self.layers):
                x = torch.nn.functional.elu(x)
        return torch.tanh(x), hidden


def load_actor(path):
    from .checkpoints import read_pt
    data = read_pt(path)
    actor_type = RecurrentSensorActor if data["actor_config"].get("recurrent", False) else SensorActor
    actor = actor_type(**data["actor_config"])
    actor.load_state_dict(data["actor_state_dict"])
    return actor.eval(), data
