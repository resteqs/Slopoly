"""Evaluation harness (#22). Interface: docs/rl_interfaces.md, Player."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math

from monopoly import Engine, RulesConfig
from monopoly.encode import encode_baseline
from slopoly_rl.config import RunConfig
from slopoly_rl.players import (
    BuyAndBuildPlayer,
    BuyOnlyPlayer,
    Player,
    RandomPlayer,
)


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


DEFAULT_EVAL_GAMES = RunConfig.eval_games
DEFAULT_EVAL_SEED = RunConfig.eval_seed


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
