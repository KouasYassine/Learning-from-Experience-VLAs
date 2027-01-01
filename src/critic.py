import torch
import torch.nn as nn


class LatentCritic(nn.Module):

    def __init__(self, state_dim=8, noise_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim + noise_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, states, noises):

        x = torch.cat((states, noises), dim=-1)

        return self.net(x).squeeze(-1)
    