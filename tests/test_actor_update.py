import numpy as np
import torch

from src.sac import SAC


def test_actor_update():

    agent = SAC()

    batch = {
        "states": np.random.randn(256, 8).astype(np.float32)
    }

    initial_actor = [
        p.detach().clone()
        for p in agent.actor.parameters()
    ]

    initial_critic = [
        p.detach().clone()
        for p in agent.critic.parameters()
    ]

    for step in range(50):

        metrics = agent.update_actor(batch)

        if step % 10 == 0:
            print(f"Step {step}: {metrics}")

        assert np.isfinite(metrics["actor_loss"])

    # Actor must change
    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            initial_actor, agent.actor.parameters()
        )
    )

    # Critic must remain unchanged
    assert all(
        torch.equal(old, new)
        for old, new in zip(
            initial_critic, agent.critic.parameters()
        )
    )
    