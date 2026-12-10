"""Known-answer tests for GAE. Every expected value is a hand calculation, written out in the comments."""

import pytest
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


def test_game_ending_mid_batch_uses_nothing_from_the_next_game():
    # Game A: rows 0-1, won in row 1. Game B: starts in row 2, still running.
    # gamma = 0.9, lambda = 1, so a leak across the boundary would be carried in full.
    #   row 2 (B): 0 + 0.9 * 0.4 - 0.3 = 0.06    A = 0.06   (0.4 = last_values)
    #   row 1 (A): 1 + 0         - 0.6 = 0.40    A = 0.40   (not 0.67 or 0.454: B's value
    #                                                         0.3 and advantage 0.06 unused)
    #   row 0 (A): 0 + 0.9 * 0.6 - 0.5 = 0.04    A = 0.04 + 0.9 * 0.40 = 0.40
    advantages, returns = compute_gae(
        rewards=column(0.0, 1.0, 0.0),
        values=column(0.5, 0.6, 0.3),
        terminated=column(NO, YES, NO),
        last_values=torch.tensor([0.4]),
        gamma=0.9,
        gae_lambda=1.0,
    )

    torch.testing.assert_close(advantages, column(0.40, 0.40, 0.06))
    torch.testing.assert_close(returns, column(0.90, 1.00, 0.36))


def test_last_row_bootstraps_only_games_that_are_still_running():
    # A one-row batch with two games, gamma = 0.9 (lambda has no effect with one row).
    # Game 0 is lost in this row: last_values (100, the next game's value) must be ignored.
    #   -1 + 0 - 0.2 = -1.20
    # Game 1 is still running: its future is the critic's guess 0.5.
    #    0 + 0.9 * 0.5 - 0.1 = 0.35
    advantages, returns = compute_gae(
        rewards=torch.tensor([[-1.0, 0.0]]),
        values=torch.tensor([[0.2, 0.1]]),
        terminated=torch.tensor([[YES, NO]]),
        last_values=torch.tensor([100.0, 0.5]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    torch.testing.assert_close(advantages, torch.tensor([[-1.20, 0.35]]))
    torch.testing.assert_close(returns, torch.tensor([[-1.00, 0.45]]))


def test_each_column_is_its_own_stream_of_games():
    # 3 rows x 2 columns (not square, so mixing up rows and columns cannot go unnoticed).
    # gamma = 0.5, lambda = 0.5, so gamma * lambda = 0.25.
    # Column 0: one game running through the whole batch, last_values 0.8.
    #   row 2: 0 + 0.5 * 0.8 - 0.6 = -0.2    A = -0.2
    #   row 1: 0 + 0.5 * 0.6 - 0.4 = -0.1    A = -0.1 + 0.25 * (-0.2)  = -0.15
    #   row 0: 0 + 0.5 * 0.4 - 0.2 =  0.0    A =  0.0 + 0.25 * (-0.15) = -0.0375
    # Column 1: a win in row 0, then a new game lost in row 2 (last_values 0.9 unused).
    #   row 2: -1 + 0             - (-0.4) = -0.6    A = -0.6
    #   row 1:  0 + 0.5 * (-0.4)  - 0.0    = -0.2    A = -0.2 + 0.25 * (-0.6) = -0.35
    #   row 0:  1 + 0             - 0.6    =  0.4    A =  0.4   (row 1 is a new game)
    advantages, returns = compute_gae(
        rewards=torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, -1.0]]),
        values=torch.tensor([[0.2, 0.6], [0.4, 0.0], [0.6, -0.4]]),
        terminated=torch.tensor([[NO, YES], [NO, NO], [NO, YES]]),
        last_values=torch.tensor([0.8, 0.9]),
        gamma=0.5,
        gae_lambda=0.5,
    )

    torch.testing.assert_close(
        advantages, torch.tensor([[-0.0375, 0.40], [-0.15, -0.35], [-0.2, -0.6]])
    )
    torch.testing.assert_close(
        returns, torch.tensor([[0.1625, 1.00], [0.25, -0.35], [0.4, -1.0]])
    )


def test_flat_rewards_from_a_single_game_are_rejected():
    # One environment (N = 1, as in a probe environment) with rewards stored as a flat (M,)
    # list. PyTorch would broadcast (M,) against (M, 1) into an (M, M) table without any
    # error, mixing every step with every other step, so GAE refuses the input.
    with pytest.raises(ValueError, match="shape"):
        compute_gae(
            rewards=torch.zeros(3),
            values=torch.zeros((3, 1)),
            terminated=torch.zeros((3, 1), dtype=torch.bool),
            last_values=torch.zeros(1),
            gamma=0.9,
            gae_lambda=0.95,
        )
