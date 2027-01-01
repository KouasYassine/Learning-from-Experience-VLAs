import numpy as np
import torch

from src.sac import SAC
from src.replay_buffer import ReplayBuffer


def test_critic_update():

    agent = SAC()

    buffer = ReplayBuffer(
        capacity=1000,
        state_dim=8,
        noise_dim=32
    )

    for _ in range(1000):

        buffer.add(
            state=np.random.randn(8),
            noise=np.random.randn(32),
            reward=-1.0,
            next_state=np.random.randn(8),
            mask=1.0
        )

    initial_params = [
        p.detach().clone()
        for p in agent.critic.parameters()
    ]

    for step in range(100):

        batch = buffer.sample(256)

        metrics = agent.update_critic(batch)

        if step % 10 == 0:
            print(f"Step {step}: {metrics}")

        assert np.isfinite(metrics["critic_loss"])

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            initial_params,
            agent.critic.parameters()
        )
    )