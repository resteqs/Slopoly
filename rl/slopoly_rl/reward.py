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
    """Sparse outcome reward from the learner's perspective.

    +1 if the opponent goes bankrupt, -1 if the learner does, 0 for every other step.
    A game cut off at the turn limit (rules.max_rounds) is a draw and also gives 0, even
    though the engine names the richer player as the winner.

    Basically it's a workaround to give 0 point reward when the game is cut off, because
    the engine estimates the winner automatically based on the net worth. IF we change this
    engine logic, later we can rewrite the reward function.
    """
    for event in events:
        if event["type"] == "game_over" and event["reason"] == "bankruptcy":
            return 1.0 if event["winner"] == me else -1.0
    return 0.0
