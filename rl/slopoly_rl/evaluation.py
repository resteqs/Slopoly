"""Players and evaluation (#22). Interface: docs/rl_interfaces.md, Player."""

from typing import Protocol
import numpy as np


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
