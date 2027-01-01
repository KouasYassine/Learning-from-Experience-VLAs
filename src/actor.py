import torch
import torch.nn as nn


class LatentActor(nn.Module):

    def __init__(self, state_dim=8, noise_dim=32):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU()
        )

        self.mean = nn.Linear(128, noise_dim)
        self.log_std = nn.Linear(128, noise_dim)

    def forward(self, states):

        features = self.backbone(states)

        mean = self.mean(features)
        log_std = self.log_std(features)

        log_std = torch.clamp(log_std, -20, 2)

        std = torch.exp(log_std)

        return mean, std
    def sample(self, states):

        mean, std = self.forward(states)

        distribution = torch.distributions.Normal(
            mean, std
        )

        u = distribution.rsample()

        noise = torch.tanh(u)

        return noise
    def sample_with_log_prob(self, states):

        mean, std = self.forward(states)

        distribution = torch.distributions.Normal(
            mean, std
        )

        u = distribution.rsample()

        noise = torch.tanh(u)

        # Gaussian log-probability
        log_prob = distribution.log_prob(u)

        # Correction for the tanh transformation
        log_prob -= 2 * (
            0.69314718056 - u
            - torch.nn.functional.softplus(-2 * u)
        )

        # Sum over the 32 latent dimensions
        log_prob = log_prob.sum(dim=-1)

        return noise, log_prob