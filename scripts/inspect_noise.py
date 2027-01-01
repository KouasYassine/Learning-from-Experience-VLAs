import numpy as np

rng = np.random.default_rng(42)

action_dim = 32
action_horizon = 50

# Standard pi0 inference
gaussian_noise = rng.standard_normal(
    (1, action_horizon, action_dim)
)

# Simulated latent actor output
latent_action = rng.standard_normal((1, action_dim))

# DSRL noise construction
dsrl_noise = np.repeat(
    latent_action[:, None, :],
    action_horizon,
    axis=1
)

print("Gaussian noise:", gaussian_noise.shape)
print("Latent action:", latent_action.shape)
print("DSRL noise:", dsrl_noise.shape)

print("\nGaussian noise - first two steps")
print(gaussian_noise[0, :2, :5])

print("\nDSRL noise - first two steps")
print(dsrl_noise[0, :2, :5])