import copy
import torch

from src.critic import LatentCritic

from src.actor import LatentActor
import torch.nn.functional as F
class SAC:

    def __init__(
        self,
        state_dim=8,
        noise_dim=32,
        critic_lr=3e-4,
        gamma=0.999,
        tau=0.005,
        query_freq=20
    ):

        self.gamma = gamma
        self.tau = tau
        self.query_freq = query_freq

        # Online critic
        self.critic = LatentCritic(state_dim, noise_dim)

        # Target critic
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)
        #Actor
        self.actor = LatentActor(state_dim, noise_dim)

        # Optimizer
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr
        )
        self.alpha = 0.2

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=1e-4
        )
    @torch.no_grad()
    def soft_update(self):

        for target_param, param in zip(
            self.target_critic.parameters(),
            self.critic.parameters()
        ):

            target_param.lerp_(param, self.tau)
    @torch.no_grad()
    def compute_target(self, rewards, masks, next_q):

        discount = self.gamma ** self.query_freq

        target = rewards + discount * masks * next_q

        return target
    
    def update_critic(self, batch):

        states = torch.from_numpy(batch["states"])
        noises = torch.from_numpy(batch["noises"])
        rewards = torch.from_numpy(batch["rewards"])
        next_states = torch.from_numpy(batch["next_states"])
        masks = torch.from_numpy(batch["masks"])

        # Compute Bellman targets
        with torch.no_grad():

            next_noises = self.actor.sample(next_states)

            next_q = self.target_critic(
                next_states, next_noises
            )

            targets = self.compute_target(
                rewards, masks, next_q
            )

        # Current Q predictions
        current_q = self.critic(states, noises)

        # Critic loss
        critic_loss = F.mse_loss(current_q, targets)

        # Gradient descent
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update target critic
        self.soft_update()

        return {
            "critic_loss": critic_loss.item(),
            "mean_q": current_q.mean().item(),
            "mean_target": targets.mean().item()
        }
    def update_actor(self, batch):

        states = torch.from_numpy(batch["states"])

        # Generate new latent actions
        noises, log_probs = self.actor.sample_with_log_prob(
            states
        )

        # Evaluate their quality
        q_values = self.critic(states, noises)

        # Actor loss
        actor_loss = (
            self.alpha * log_probs - q_values
        ).mean()

        # Update actor parameters only
        self.actor_optimizer.zero_grad()

        actor_loss.backward(
            inputs=tuple(self.actor.parameters())
        )

        self.actor_optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "entropy": -log_probs.mean().item(),
            "mean_q_actor": q_values.mean().item()
        }