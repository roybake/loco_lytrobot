"""PyTorch inference for the sensor-only actor saved in latest.pt or best.pt."""
import torch
from torch import nn

from .checkpoints import read_pt


class SensorActor(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_layers, activation="tanh", **unused):
        super().__init__()
        activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError(f"Unsupported actor activation: {activation}")
        self.activation = activations[activation]()
        self.register_buffer("mean", torch.zeros(observation_dim))
        self.register_buffer("variance", torch.ones(observation_dim))
        sizes = [observation_dim, *hidden_layers, action_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))

    def forward(self, observations):
        x = (observations-self.mean)/torch.sqrt(self.variance+1e-8)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i+1 < len(self.layers):
                x = self.activation(x)
        return x


def load_actor(path):
    data = read_pt(path)
    actor = SensorActor(**data["actor_config"])
    actor.load_state_dict(data["actor_state_dict"])
    return actor.eval(), data
