import torch

from linear_replay import ReplayMemory
from priority_replay import PriorityReplayMemory


class MixedReplayMemory:
    """
    Mixes PriorityReplayMemory with uniform ReplayMemory.
      - capacity: total buffer size
      - eta: fraction of each batch drawn from prioritized replay (0.0–1.0)
      - **per_kwargs: passed through to PriorityReplayMemory
    """

    def __init__(self, capacity, eta=0.8, **per_kwargs):
        self.capacity = capacity
        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1")
        self.eta = eta

        # Prioritized buffer
        self.per = PriorityReplayMemory(capacity, **per_kwargs)
        # Uniform buffer
        self.unif = ReplayMemory(capacity)

        # device for tensors
        self.device = self.per.device

    def push(self, experience):
        # Add to both buffers
        self.per.push(experience)
        self.unif.push(experience)

    def sample(self, batch_size):
        # number of PER vs. uniform samples
        k_per = int(self.eta * batch_size)
        k_unif = batch_size - k_per

        if k_per == batch_size:
            return self.per.sample(batch_size)
        if k_per == 0:
            weights = torch.ones((batch_size, 1), device=self.device)
            return self.unif.sample(batch_size), [], weights

        # Keep prioritized rows first so TD errors line up with tree indices.
        # The network has no batch-dependent layers and loss is a mean.
        prioritized, indices, weights = self.per.sample(k_per)
        uniform = self.unif.sample(k_unif)
        batch = tuple(torch.cat((a, b)) for a, b in zip(prioritized, uniform))
        return batch, indices, torch.cat((weights, weights.new_ones(k_unif, 1)))

    def update_priorities(self, idxs, errors):
        self.per.update_priorities(idxs, errors[: len(idxs)])
