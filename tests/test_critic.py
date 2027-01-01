import numpy as np
import torch

from src.critic import LatentCritic
from src.replay_buffer import ReplayBuffer


def test_critic():

    critic = LatentCritic()

    buffer = ReplayBuffer(
        capacity=1000,
        state_dim=8,
        noise_dim=32
    )

    # Generate synthetic transitions
    for _ in range(500):
        buffer.add(
            state=np.random.randn(8),
            noise=np.random.randn(32),
            reward=-1.0,
            next_state=np.random.randn(8),
            mask=1.0
        )

    # Sample a minibatch
    batch = buffer.sample(256)

    states = torch.from_numpy(batch["states"])
    noises = torch.from_numpy(batch["noises"])

    # Forward pass
    q_values = critic(states, noises)

    print(critic)
    print("Q-values shape:", q_values.shape)
    print("First predictions:", q_values[:5])

    # Sanity checks
    assert q_values.shape == (256,)
    assert torch.isfinite(q_values).all()

    n_params = sum(p.numel() for p in critic.parameters())

    print("Number of parameters:", n_params)
    