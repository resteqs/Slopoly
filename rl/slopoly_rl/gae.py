"""Generalized Advantage Estimation (#20). Interface: docs/rl_interfaces.md, Reward + Rollout batch."""

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn one rollout into advantages and value targets.

    The batch has M steps (rows) of N parallel games (columns).
    Row t of a column is one learner transition s_t -> s_{t+1}:

        rewards      (M, N)  reward collected on the way from s_t to s_{t+1}
        values       (M, N)  V(s_t), the critic's estimate when the action was chosen
        terminated   (M, N)  the game ended at s_{t+1}, the row below is a new game
        last_values  (N,)    V of the state after the last row, one per game

    A game cut off at the turn limit is a draw and counts as terminated
    (docs/rl_interfaces.md, Reward), so the only unfinished games are the ones still
    running in the last row.

    Returns (advantages, returns), both (M, N), where returns = advantages + values.
    """
    # Some wrong shapes would not fail below: with one game (N = 1), PyTorch broadcasting
    # turns e.g. (M,) rewards and (M, 1) values into an (M, M) table without any error.
    if not (rewards.shape == values.shape and values.shape == terminated.shape) or (
        last_values.shape != values.shape[1:]
    ):
        raise ValueError(
            "expected rewards, values, terminated of shape (M, N) and last_values of shape (N,)"
        )

    # V(s_{t+1}) for every row - the state an action leads to.
    # The last row has no row below, so it uses last_values.
    next_values = torch.cat([values[1:], last_values.unsqueeze(0)])

    # 0 where the game ended at this row, 1 where it goes on. After an ending the row
    # below is a different game, so neither its value nor its advantage may be used.
    game_goes_on = 1.0 - terminated.float()

    # One-step TD error of every transition, all rows and columns at once.
    deltas = rewards + gamma * next_values * game_goes_on - values

    # How much of A_{t+1} flows into A_t: gamma * lambda inside a game, 0 across games.
    carry = gamma * gae_lambda * game_goes_on

    # A_t = delta_t + carry_t * A_{t+1}, so walk from the last row up.
    advantages = torch.zeros_like(deltas)
    advantage_below = torch.zeros_like(deltas[0])  # A_{t+1}, one number per game

    for t in reversed(range(len(deltas))):  # counts M-1, M-2, …, 0
        advantage_below = deltas[t] + carry[t] * advantage_below
        advantages[t] = advantage_below

    return advantages, advantages + values
