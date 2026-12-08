"""Known-answer tests for GAE. Every expected value is a hand calculation, written out in the comments."""

import torch

from slopoly_rl.gae import compute_gae

NO = False
YES = True


def column(*numbers):
    """One game column: a list of per-step values becomes an (M, 1) tensor."""
    return torch.tensor(numbers).reshape(-1, 1)


def test_three_step_win_with_lambda_one_gives_discounted_return():
    # The ticket's hand check: one game, three decisions, a win at the end.
    #   delta_2 = 1 + 0         - 0.8 = 0.20    A_2 = 0.20
    #   delta_1 = 0 + 0.9 * 0.8 - 0.6 = 0.12    A_1 = 0.12 + 0.9 * 0.20 = 0.30
    #   delta_0 = 0 + 0.9 * 0.6 - 0.5 = 0.04    A_0 = 0.04 + 0.9 * 0.30 = 0.31
    # With lambda = 1 the returns are the plain discounted rewards: 0.81, 0.9, 1.
    advantages, returns = compute_gae(
        rewards=column(0.0, 0.0, 1.0),
        values=column(0.5, 0.6, 0.8),
        terminated=column(NO, NO, YES),
        last_values=torch.tensor([0.0]),
        gamma=0.9,
        gae_lambda=1.0,
    )

    torch.testing.assert_close(advantages, column(0.31, 0.30, 0.20))
    torch.testing.assert_close(returns, column(0.81, 0.90, 1.00))


def test_lambda_zero_gives_the_one_step_td_error():
    # Same game as above. With lambda = 0 nothing is carried, so A_t = delta_t.
    advantages, returns = compute_gae(
        rewards=column(0.0, 0.0, 1.0),
        values=column(0.5, 0.6, 0.8),
        terminated=column(NO, NO, YES),
        last_values=torch.tensor([0.0]),
        gamma=0.9,
        gae_lambda=0.0,
    )

    torch.testing.assert_close(advantages, column(0.04, 0.12, 0.20))
    torch.testing.assert_close(returns, column(0.54, 0.72, 1.00))


def test_game_boundaries_and_the_unfinished_last_row():
    # Two columns, gamma * lambda = 0.9 * 0.5 = 0.45.
    # Column A: a win in row 0, then a new game that is still running in row 1.
    #   row 1: 0 + 0.9 * 0.4 - 0.2 = 0.16   (0.4 is last_values: the game goes on)
    #   row 0: 1 + 0         - 0.5 = 0.50   (row 1 belongs to the new game, nothing is used)
    # Column B: one game that is lost in row 1.
    #   row 1: -1 + 0            - (-0.2) = -0.80   (last_values 0.9 is a new game, not used)
    #   row 0:  0 + 0.9 * (-0.2) - 0.1    = -0.28, plus 0.45 * (-0.80) = -0.64
    advantages, returns = compute_gae(
        rewards=torch.tensor([[1.0, 0.0], [0.0, -1.0]]),
        values=torch.tensor([[0.5, 0.1], [0.2, -0.2]]),
        terminated=torch.tensor([[YES, NO], [NO, YES]]),
        last_values=torch.tensor([0.4, 0.9]),
        gamma=0.9,
        gae_lambda=0.5,
    )

    torch.testing.assert_close(advantages, torch.tensor([[0.50, -0.64], [0.16, -0.80]]))
    torch.testing.assert_close(returns, torch.tensor([[1.00, -0.54], [0.36, -1.00]]))
