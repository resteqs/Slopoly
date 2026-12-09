"""Player protocol and player implementations (#22). Interface: docs/rl_interfaces.md, Player."""

from typing import Any, Protocol
import numpy as np

from monopoly.actions import (
    BUILD_BASE,
    BUY,
    DECLINE_BUY,
    END_TURN,
    N_STREETS,
    PAY_JAIL_FINE,
    ROLL,
    USE_JAIL_CARD,
)

__all__ = [
    "Player",
    "RandomPlayer",
    "BuyOnlyPlayer",
    "BuyAndBuildPlayer",
    "PolicyPlayer",
]


class Player(Protocol):
    name: str

    def reset(self, env_indices: list[int] | None = None) -> None:
        """Resets per-episode internal state (no-op for stateless bots/policies)."""
        ...

    def select_actions(
        self,
        obs: np.ndarray,  # (B, D), float32
        action_mask: np.ndarray,  # (B, 50), bool
    ) -> np.ndarray:  # (B,), int64 — guaranteed legal (action_mask[b, a[b]] is True)
        ...


def _validate_mask(action_mask: np.ndarray) -> np.ndarray:
    """Validate and normalize a batched `(B, A)` legal-action mask."""
    mask = np.asarray(action_mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty action mask, got shape {mask.shape}")
    if not np.all(mask.any(axis=1)):
        raise ValueError(
            "Every environment in the batch must have at least one legal action"
        )
    return mask


def _select_by_priority(
    action_mask: np.ndarray, priority: tuple[int, ...]
) -> np.ndarray:
    """Pick the highest-priority legal action for each row in `action_mask`."""
    mask = _validate_mask(action_mask)
    # Fallback to the first legal action in case an unforeseen legal action appears.
    actions = np.argmax(mask, axis=1).astype(np.int64)
    # Apply priorities from lowest to highest so earlier entries overwrite later ones.
    for action_idx in reversed(priority):
        if action_idx < mask.shape[1]:
            actions = np.where(mask[:, action_idx], action_idx, actions)
    return actions


class RandomPlayer:
    """Uniformly samples a legal action per environment using a seeded RNG."""

    def __init__(self, seed: int | None = None, name: str = "random") -> None:
        self.name = name
        self._rng = np.random.default_rng(seed)

    def reset(self, env_indices: list[int] | None = None) -> None:
        return None

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        mask = _validate_mask(action_mask)
        # Gumbel-free uniform tie-breaking over legal entries: illegal entries stay -1.0 < [0, 1).
        scores = self._rng.random(mask.shape)
        masked_scores = np.where(mask, scores, -1.0)
        return np.argmax(masked_scores, axis=1).astype(np.int64)


class BuyOnlyPlayer:
    """Buys every affordable property and keeps cash liquid (never builds or pays fine)."""

    _PRIORITY: tuple[int, ...] = (BUY, USE_JAIL_CARD, ROLL, END_TURN, DECLINE_BUY)

    def __init__(self, name: str = "buy_only") -> None:
        self.name = name

    def reset(self, env_indices: list[int] | None = None) -> None:
        return None

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        return _select_by_priority(action_mask, self._PRIORITY)


class BuyAndBuildPlayer:
    """Buys every affordable property, greedily builds highest-index streets, and leaves jail fast."""

    _PRIORITY: tuple[int, ...] = (
        BUY,
        *range(BUILD_BASE + N_STREETS - 1, BUILD_BASE - 1, -1),
        USE_JAIL_CARD,
        PAY_JAIL_FINE,
        ROLL,
        END_TURN,
        DECLINE_BUY,
    )

    def __init__(self, name: str = "buy_and_build") -> None:
        self.name = name

    def reset(self, env_indices: list[int] | None = None) -> None:
        return None

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        return _select_by_priority(action_mask, self._PRIORITY)


class PolicyPlayer:
    """Wraps an `ActorCriticPolicy` module so it satisfies `Player`."""

    def __init__(
        self,
        policy: Any,
        *,
        name: str = "policy",
        deterministic: bool = True,
        device: Any | None = None,
    ) -> None:
        import torch

        self._torch = torch
        self.policy = policy
        self.name = name
        self.deterministic = deterministic

        if device is not None:
            self.device = torch.device(device)
        elif hasattr(policy, "parameters"):
            first_param = next(policy.parameters(), None)
            self.device = (
                first_param.device if first_param is not None else torch.device("cpu")
            )
        else:
            self.device = torch.device("cpu")

    def reset(self, env_indices: list[int] | None = None) -> None:
        return None

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        mask = _validate_mask(action_mask)
        obs_t = self._torch.as_tensor(
            obs, dtype=self._torch.float32, device=self.device
        )
        mask_t = self._torch.as_tensor(mask, dtype=self._torch.bool, device=self.device)
        with self._torch.no_grad():
            actions_t, _, _, _ = self.policy.act(
                obs_t, mask_t, deterministic=self.deterministic
            )
        return actions_t.detach().cpu().numpy().astype(np.int64, copy=False)
