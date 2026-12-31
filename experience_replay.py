from collections import deque
import random


class ReplayMemory:
    """Fixed-size FIFO replay buffer for experience replay."""

    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)
        self._rng = random.Random(seed) if seed is not None else random

    def append(self, new_exp):
        self.memory.append(new_exp)

    def sample(self, sample_size):
        return self._rng.sample(self.memory, sample_size)

    def __len__(self):
        return len(self.memory)
