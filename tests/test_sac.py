import torch

from src.sac import SAC


def test_sac():

    agent = SAC()

    # Check initialization
    for p, target_p in zip(
        agent.critic.parameters(),
        agent.target_critic.parameters()
    ):
        assert torch.equal(p, target_p)
        assert not target_p.requires_grad

    # Check Bellman target
    rewards = torch.tensor([-1.0, 0.0])
    masks = torch.tensor([1.0, 0.0])
    next_q = torch.tensor([-5.0, -5.0])

    targets = agent.compute_target(
        rewards, masks, next_q
    )

    print("Bellman targets:", targets)

    expected = torch.tensor([-5.900944, 0.0])

    assert torch.allclose(targets, expected)

    # Check soft update
    with torch.no_grad():
        p = next(agent.critic.parameters())
        target_p = next(agent.target_critic.parameters())

        old_target = target_p.clone()

        p.add_(1.0)
        agent.soft_update()

        assert torch.allclose(
            target_p, old_target + agent.tau,
            atol=1e-6
        )
        