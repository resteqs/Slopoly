import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

MASK_VALUE = -1e9  # illegal logits get replaced with this value to avoid sampling them, e^{-1e9} is effectively 0


def layer_init(
    layer: nn.Linear, gain: float = np.sqrt(2), bias: float = 0.0
) -> nn.Linear:
    """Orthogonal initialization of weights and constant bias"""
    # orthogonal init because it starts with weights that keeps the signal's size roughly constant across layers
    # gain is a scaling factor for the ewights. sqrt(2) is standard value for hidden layers
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs with logit-level invalid action masking"""

    def __init__(self, obs_dim: int, num_actions: int = 50, hidden_dim: int = 256):
        super().__init__()
        # actor: observation -> 256 -> 256 -> 50 logits, one per action
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            # gain on actor output makes all 50 logits start almost at 0;
            # first policy is then close to uniform over the legal actions -> lots of room for exploration
            layer_init(nn.Linear(hidden_dim, num_actions), gain=0.01),
        )

        # critic: observation -> 256 -> 256 -> 1 number, V(s) = value of state s
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(
                nn.Linear(hidden_dim, 1), gain=1.0
            ),  # gain of 1.0 lets value estimates move freely from the start
        )

    def _distribution(
        self, obs: torch.Tensor, legal_action_mask: torch.Tensor
    ) -> Categorical:
        """Masked action distribution. Illegal actions get a probability exactly 0."""
        logits = self.actor(obs)
        # flipping the action mask, so True marks illegal actions, setting them to -1e9 so that e^{-1e9} is effectively 0, and they will never be sampled
        masked_logits = logits.masked_fill(~legal_action_mask, MASK_VALUE)
        return Categorical(logits=masked_logits)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """State value V(s), shape (B,)."""
        # squeeze to remove the last dimension, so that the output shape is (B,) instead of (B, 1)
        return self.critic(obs).squeeze(-1)

    def act(
        self, obs: torch.Tensor, action_mask: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pick a legal action. Returns (actions, log_probs, entropy, values), each (B,)."""
        # no torch.no_grad() here, because collector should call act inside with torch.no_grad()

        dist = self._distribution(obs, action_mask)
        # deterministic = False is for training (sampling from the distribution)
        # deterministic = True is for evaluation (picking the action with the highest probability)
        if deterministic:
            actions = dist.probs.argmax(dim=-1)
        else:
            actions = dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), self.get_value(obs)

    # this function is used by the PPO update to evaluate how likely the action we took back then
    # is under the current weights
    def evaluate_actions(
        self, obs: torch.Tensor, action_mask: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score already taken actions under current weights. Returns (log_probs, entropy, values), each (B,)."""
        dist = self._distribution(obs, action_mask)
        return dist.log_prob(actions), dist.entropy(), self.get_value(obs)
