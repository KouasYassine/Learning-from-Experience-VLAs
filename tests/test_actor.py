import torch

from src.actor import LatentActor


def test_actor():

    actor = LatentActor()

    states = torch.randn(256, 8)

    mean, std = actor(states)

    noise = actor.sample(states)

    print(actor)
    print("Mean shape:", mean.shape)
    print("Std shape:", std.shape)
    print("Noise shape:", noise.shape)
    print("Minimum:", noise.min().item())
    print("Maximum:", noise.max().item())

    assert mean.shape == (256, 32)
    assert std.shape == (256, 32)
    assert noise.shape == (256, 32)

    assert torch.all(std > 0)
    assert torch.all(noise.abs() <= 1)
    assert torch.isfinite(noise).all()

    assert noise.requires_grad