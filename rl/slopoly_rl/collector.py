"""Rollout collector. Interface: docs/rl_interfaces.md, Learner transition + Rollout batch."""

from dataclasses import dataclass
import torch
import numpy as np
from slopoly_rl.config import RunConfig


@dataclass
class LearnerTransition:
    """Dataclass storing information of one agent decision through any forced steps and opponent turns until agent is at decision again or the game ends"""

    obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_t, me)
    action_mask: np.ndarray  # shape: (50,), bool — eng.legal_mask(s_t)
    action: int  # scalar in [0, 49] chosen by learner at t
    log_prob: float  # log pi_old(action | obs) under masked distribution
    value: float  # V_old(obs) predicted at decision t
    reward: (
        float  # accumulated reward from t until learner's next decision (or game end)
    )
    terminated: bool  # True when eng.is_over(s_{t+1}) is True
    truncated: bool  # True only if externally cut off before eng.is_over(s_{t+1})
    next_obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_{t+1}, me)
    next_action_mask: (
        np.ndarray
    )  # shape: (50,), bool — eng.legal_mask(s_{t+1}) (all False if over)


@dataclass
class RolloutBatch:
    """Dataclass storing N game sequences of length M and necessary metadata"""

    # Populated by Collector — shape (M, N, ...)
    obs: torch.Tensor  # (M, N, D), float32
    action_masks: torch.Tensor  # (M, N, 50), bool
    actions: torch.Tensor  # (M, N), int64
    log_probs: torch.Tensor  # (M, N), float32
    rewards: torch.Tensor  # (M, N), float32
    terminated: torch.Tensor  # (M, N), bool
    truncated: torch.Tensor  # (M, N), bool
    values: torch.Tensor  # (M, N), float32

    # Bootstrap state after step M-1 — shape (N, ...)
    next_obs: torch.Tensor  # (N, D), float32
    next_terminated: torch.Tensor  # (N,), bool
    next_truncated: torch.Tensor  # (N,), bool

    # Populated by GAE — shape (M, N)
    advantages: torch.Tensor | None = (
        None  # (M, N), float32 (normalized per minibatch in Update)
    )
    returns: torch.Tensor | None = None  # (M, N), float32 (advantages + values)


class RolloutCollector:
    """Populates RolloutBatch"""

    def __init__(self, cfg: RunConfig):
        pass

    def collect(self):
        pass
