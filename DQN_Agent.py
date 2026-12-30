"""Connect 4 DQN with mixed replay and legal-action masking."""

import random

import torch
import torch.nn.functional as F
from torch import nn, optim

from MixedReplay import MixedReplayMemory


class Network(nn.Module):
    def __init__(self, state_size, action_size, seed=42):
        super().__init__()
        self.seed = torch.manual_seed(seed)

        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


LEARNING_RATE = 5e-4
MINIBATCH_SIZE = 128
DISCOUNT_FACTOR = 0.99
REPLAY_BUFFER_SIZE = 100_000
INTERPOLATION_PARAMETER = 0.01
ETA = 0.8
PER_EPSILON = 1e-4
PER_ALPHA = 0.8
PER_BETA_START = 0.5
PER_BETA_FRAMES = 15000
UPDATE_EVERY = 4


def legal_next_values(q_values, states):
    # A column is playable iff the top cell is empty. Draws have no legal move.
    legal = states[:, : q_values.shape[1]] == 0
    best = q_values.masked_fill(~legal, -torch.inf).amax(dim=1, keepdim=True)
    return torch.where(legal.any(dim=1, keepdim=True), best, 0.0)


class AgentMR:
    def __init__(self, state_dim, action_dim, env=None, eta=ETA):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.local_qnetwork = Network(state_dim, action_dim).to(self.device)
        self.target_qnetwork = Network(state_dim, action_dim).to(self.device)
        self.target_qnetwork.load_state_dict(self.local_qnetwork.state_dict())
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr=LEARNING_RATE)
        self.memory = MixedReplayMemory(
            REPLAY_BUFFER_SIZE,
            eta=eta,
            epsilon=PER_EPSILON,
            alpha=PER_ALPHA,
            beta_start=PER_BETA_START,
            beta_frames=PER_BETA_FRAMES,
        )
        self.gamma = DISCOUNT_FACTOR
        self.t_step = 0
        self.env = env

    def act(self, state, eps=0.9):
        valid = self.env.get_valid_actions()

        # Exploration
        if random.random() < eps:
            return random.choice(valid)

        # Inference
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.local_qnetwork(state_t)  # shape [1,7]
        q = q.squeeze(0)  # shape [7]

        # Mask out illegal moves
        mask = torch.full(q.shape, -1e9, device=self.device)  # shape [7]
        mask[valid] = 0
        q = q + mask

        max_q = q.max().item()
        best_actions = [
            idx for idx, val in enumerate(q.tolist()) if abs(val - max_q) < 1e-6
        ]
        return random.choice(best_actions)

    def step(self, state, action, reward, next_state, done):
        self.memory.push((state, action, reward, next_state, done))
        self.t_step = (self.t_step + 1) % UPDATE_EVERY
        if self.t_step == 0 and self.memory.per.tree.n_entries > MINIBATCH_SIZE:
            experiences = self.memory.sample(MINIBATCH_SIZE)
            self.learn(experiences)

    def learn(self, experiences):
        (states, actions, rewards, next_states, dones), idxs, is_weights = experiences
        # compute targets
        with torch.no_grad():
            next_q = legal_next_values(self.target_qnetwork(next_states), next_states)
        q_targets = rewards + self.gamma * next_q * (1 - dones)
        # expected
        q_expected = self.local_qnetwork(states).gather(1, actions)
        # loss with IS weights
        td_errors = (q_expected - q_targets).detach().cpu().squeeze().numpy()
        loss = (is_weights * F.mse_loss(q_expected, q_targets, reduction="none")).mean()
        # optimize
        self.optimizer.zero_grad()
        loss.backward()
        # to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.local_qnetwork.parameters(), 10.0)

        self.optimizer.step()
        # update priorities
        self.memory.update_priorities(idxs, td_errors)
        # soft-update target
        self.soft_update(
            self.local_qnetwork, self.target_qnetwork, INTERPOLATION_PARAMETER
        )

    def soft_update(self, local_model, target_modal, interpolation_parameter):
        """Soft update model parameters: θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(
            target_modal.parameters(), local_model.parameters()
        ):
            target_param.data.copy_(
                interpolation_parameter * local_param.data
                + (1.0 - interpolation_parameter) * target_param.data
            )
