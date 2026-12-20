import numpy as np
import torch
from torch import nn

from .arena import ACTIONS, OBS_SIZE


class QNetwork(nn.Module):
    def __init__(self, observation_size=OBS_SIZE):
        super().__init__()
        self.observation_size = observation_size
        self.layers = nn.Sequential(
            nn.Linear(observation_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, len(ACTIONS)),
        )

    def forward(self, state):
        return self.layers(state)

    def initialize_from(self, weights):
        initial = weights["layers.0.weight"]
        if initial.shape[1] == OBS_SIZE and self.observation_size > OBS_SIZE:
            expanded = initial.new_zeros((initial.shape[0], self.observation_size))
            expanded[:, :OBS_SIZE] = initial
            weights = {**weights, "layers.0.weight": expanded}
        self.load_state_dict(weights)


class ActorCritic(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        self.observation_size = observation_size
        self.features = nn.Sequential(
            nn.Linear(observation_size, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
        )
        self.actor = nn.Linear(128, len(ACTIONS))
        self.critic = nn.Linear(128, 1)
        for layer in self.features[::2]:
            nn.init.orthogonal_(layer.weight, gain=2 ** .5)
            nn.init.zeros_(layer.bias)
        for layer, gain in ((self.actor, .01), (self.critic, 1.0)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, state):
        return self.actor(self.features(state))

    def policy_value(self, state):
        hidden = self.features(state)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


class Replay:
    def __init__(self, capacity, observation_size=OBS_SIZE):
        self.state = np.zeros((capacity, observation_size), np.float32)
        self.next_state = np.zeros_like(self.state)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.terminal = np.zeros(capacity, np.float32)
        self.position = self.size = 0

    def add(self, state, action, reward, next_state, terminal):
        count = len(state)
        indices = (self.position + np.arange(count)) % len(self.action)
        self.state[indices], self.next_state[indices] = state, next_state
        self.action[indices], self.reward[indices], self.terminal[indices] = action, reward, terminal
        self.position = (self.position + count) % len(self.action)
        self.size = min(self.size + count, len(self.action))

    def sample(self, rng, count, device):
        indices = rng.integers(0, self.size, count)
        return tuple(torch.as_tensor(array[indices], device=device) for array in (
            self.state, self.action, self.reward, self.next_state, self.terminal,
        ))
