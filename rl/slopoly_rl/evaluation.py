"""Players and evaluation (#22). Interface: docs/rl_interfaces.md, Player."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol
import numpy as np

from monopoly import Engine, RulesConfig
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
from monopoly.encode import encode_baseline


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


@dataclass(frozen=True)
class EvalResult:
    opponent: str
    n_games: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    draw_rate: float
    ci_low: float
    ci_high: float
    turn_limit_rate: float
    mean_game_length: float
    mean_net_worth: float


def win_rate_ci(wins: int, n_games: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for `wins / n_games`."""
    if n_games <= 0:
        raise ValueError(f"n_games must be positive, got {n_games}")
    if wins < 0 or wins > n_games:
        raise ValueError(f"wins must be in [0, {n_games}], got {wins}")
    if z < 0:
        raise ValueError(f"z must be non-negative, got {z}")

    p = wins / n_games
    z2 = z * z
    denom = 1.0 + z2 / n_games
    center = (p + z2 / (2.0 * n_games)) / denom
    margin = (z / denom) * math.sqrt(
        p * (1.0 - p) / n_games + z2 / (4.0 * n_games * n_games)
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def evaluate_matchup(
    player: Player,
    opponent: Player,
    seeds: Sequence[int],
    rules: RulesConfig | None = None,
    obs_groups: tuple[str, ...] = ("core", "bank", "exposure"),
) -> EvalResult:
    """Play `player` vs `opponent` across `seeds` with alternating seats and return metrics."""
    n_games = len(seeds)
    if n_games == 0:
        raise ValueError("seeds must not be empty")

    rules = rules or RulesConfig(max_rounds=200, auto_single_action=True)
    eng = Engine(rules)

    wins = 0
    losses = 0
    draws = 0
    turn_limits = 0
    total_turns = 0
    total_net_worth = 0

    for game_idx, seed in enumerate(seeds):
        player_seat = game_idx % 2
        seats = (player, opponent) if player_seat == 0 else (opponent, player)
        player.reset([0])
        opponent.reset([0])

        state, last_events = eng.reset_auto(int(seed))
        while not eng.is_over(state):
            seat = eng.current_player(state)
            obs = encode_baseline(
                state, seat, groups=obs_groups, max_rounds=rules.max_rounds
            ).reshape(1, -1)
            mask = eng.legal_mask(state).reshape(1, -1)
            action = int(seats[seat].select_actions(obs, mask)[0])
            state, last_events = eng.step_auto(state, action)

        game_over_event = next(
            (ev for ev in reversed(last_events) if ev.get("type") == "game_over"),
            None,
        )
        if (
            game_over_event is not None
            and game_over_event.get("reason") == "turn_limit"
        ):
            turn_limits += 1

        final_nw = (
            int(game_over_event["net_worth"][player_seat])
            if game_over_event is not None
            else int(eng.net_worth(state, player_seat))
        )

        winner = int(state.winner)
        if winner == player_seat:
            wins += 1
        elif winner == -2:
            draws += 1
        else:
            losses += 1

        total_turns += int(state.turn)
        total_net_worth += final_nw

    ci_low, ci_high = win_rate_ci(wins, n_games)
    return EvalResult(
        opponent=opponent.name,
        n_games=n_games,
        wins=wins,
        losses=losses,
        draws=draws,
        win_rate=wins / n_games,
        draw_rate=draws / n_games,
        ci_low=ci_low,
        ci_high=ci_high,
        turn_limit_rate=turn_limits / n_games,
        mean_game_length=total_turns / n_games,
        mean_net_worth=total_net_worth / n_games,
    )


DEFAULT_EVAL_GAMES = 1_000
DEFAULT_EVAL_SEED = 100_042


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


def default_eval_seeds(
    n_games: int = DEFAULT_EVAL_GAMES, base_seed: int = DEFAULT_EVAL_SEED
) -> list[int]:
    """Return deterministic evaluation seeds with an even count for 50/50 seat alternation."""
    if n_games <= 0 or n_games % 2 != 0:
        raise ValueError(f"n_games must be a positive even integer, got {n_games}")
    return [base_seed + i for i in range(n_games)]


def default_baselines(seed: int = 0) -> list[Player]:
    """Return the three v1 fixed baselines: random, buy_only, and buy_and_build."""
    return [RandomPlayer(seed=seed), BuyOnlyPlayer(), BuyAndBuildPlayer()]


def evaluate_against_baselines(
    player: Player,
    *,
    n_games: int = DEFAULT_EVAL_GAMES,
    base_seed: int = DEFAULT_EVAL_SEED,
    baseline_seed: int = 0,
    rules: RulesConfig | None = None,
    obs_groups: tuple[str, ...] = ("core", "bank", "exposure"),
) -> list[EvalResult]:
    """Evaluate `player` against all three v1 baselines over fixed alternating-seat seeds."""
    seeds = default_eval_seeds(n_games=n_games, base_seed=base_seed)
    return [
        evaluate_matchup(player, opponent, seeds, rules=rules, obs_groups=obs_groups)
        for opponent in default_baselines(seed=baseline_seed)
    ]


def format_eval_table(player_name: str, results: Sequence[EvalResult]) -> str:
    """Render evaluation metrics against each opponent as an aligned text table."""
    n_games = results[0].n_games if results else 0
    lines = [
        f"Evaluation for '{player_name}' ({n_games} games/opponent, alternating seats)",
        (
            f"{'Opponent':<15} {'Win rate (95% CI)':<25} {'Draws':>7} "
            f"{'Turn limit':>10} {'Avg turns':>10} {'Avg net worth':>14}"
        ),
        "-" * 86,
    ]
    for r in results:
        win_col = f"{r.win_rate:5.1%} [{r.ci_low:5.1%}, {r.ci_high:5.1%}]"
        lines.append(
            f"{r.opponent:<15} {win_col:<25} {r.draw_rate:>7.1%} "
            f"{r.turn_limit_rate:>10.1%} {r.mean_game_length:>10.1f} "
            f"{r.mean_net_worth:>14.1f}"
        )
    return "\n".join(lines)


def _build_cli_player(name: str, seed: int) -> Player:
    if name == "random":
        return RandomPlayer(seed=seed)
    if name == "buy_only":
        return BuyOnlyPlayer()
    if name == "buy_and_build":
        return BuyAndBuildPlayer()
    raise ValueError(f"Unknown player: {name}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: evaluate a baseline player against all three v1 baselines."""
    parser = argparse.ArgumentParser(
        description="Evaluate a Slopoly player against v1 baselines."
    )
    parser.add_argument(
        "--player",
        choices=("random", "buy_only", "buy_and_build"),
        default="random",
    )
    parser.add_argument("--games", type=int, default=DEFAULT_EVAL_GAMES)
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument("--player-seed", type=int, default=1)
    parser.add_argument("--baseline-seed", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=200)
    args = parser.parse_args(argv)

    player = _build_cli_player(args.player, args.player_seed)
    rules = RulesConfig(max_rounds=args.max_rounds, auto_single_action=True)
    results = evaluate_against_baselines(
        player,
        n_games=args.games,
        base_seed=args.seed,
        baseline_seed=args.baseline_seed,
        rules=rules,
    )
    print(format_eval_table(player.name, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
