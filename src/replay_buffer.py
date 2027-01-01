import numpy as np


class ReplayBuffer:

    def __init__(self, capacity, state_dim, noise_dim):

        self.capacity = capacity
        self.size = 0
        self.ptr = 0

        self.states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )

        self.noises = np.zeros(
            (capacity, noise_dim), dtype=np.float32
        )

        self.rewards = np.zeros(
            capacity, dtype=np.float32
        )

        self.next_states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )

        self.masks = np.zeros(
            capacity, dtype=np.float32
        )
    def add(self, state, noise, reward, next_state, mask):

        self.states[self.ptr] = state
        self.noises[self.ptr] = noise
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.masks[self.ptr] = mask

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    def sample(self, batch_size):

        if self.size == 0:
            raise ValueError("Replay buffer is empty")

        indices = np.random.randint(
            0, self.size, size=batch_size
        )

        return {
            "states": self.states[indices],
            "noises": self.noises[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "masks": self.masks[indices]
        }