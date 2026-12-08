"""Reward function (#20). Interface: docs/rl_interfaces.md, Reward."""

from monopoly import Engine, State


def compute_reward(
    prev_state: State,
    action: int,
    events: list[dict],
    next_state: State,
    me: int,
    eng: Engine,
) -> float:
    """Return the sparse outcome reward from the learner's perspective."""
    if not eng.is_over(next_state) or next_state.winner == -2: # -2 represents a draw
        return 0.0
    return 1.0 if next_state.winner == me else -1.0
