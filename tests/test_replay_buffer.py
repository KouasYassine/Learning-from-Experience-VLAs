import numpy as np
from src.replay_buffer import ReplayBuffer


def test_replay_buffer():

    buffer = ReplayBuffer(
        capacity=1000,
        state_dim=8,
        noise_dim=32
    )

    for i in range(1500):

        state = np.random.randn(8)
        noise = np.random.randn(32)
        reward = -1.0
        next_state = np.random.randn(8)
        mask = 1.0

        buffer.add(state, noise, reward, next_state, mask)

    assert buffer.size == 1000
    assert buffer.ptr == 500

    batch = buffer.sample(256)

    assert batch["states"].shape == (256, 8)
    assert batch["noises"].shape == (256, 32)
    assert batch["rewards"].shape == (256,)
    assert batch["next_states"].shape == (256, 8)
    assert batch["masks"].shape == (256,)