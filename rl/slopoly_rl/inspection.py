"""Value and policy inspection for trained checkpoints and probes (#68).

Uses only the public ActorCriticPolicy (get_value, act, evaluate_actions) and Player
interfaces from docs/rl_interfaces.md — no changes to the network or player protocols.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monopoly import Engine, RulesConfig
from monopoly.actions import ActionSpace
from monopoly.data import DEFAULT_BOARD
from monopoly.encode import encode_baseline

from slopoly_rl.evaluation import DEFAULT_EVAL_SEED, default_eval_seeds
from slopoly_rl.players import BuyAndBuildPlayer, BuyOnlyPlayer, Player, RandomPlayer
from slopoly_rl.reward import compute_reward
from slopoly_rl.train import load_checkpoint

_ACTIONS = ActionSpace()


@dataclass
class DecisionRecord:
    """Policy beliefs recorded at one learner decision."""

    step: int
    turn: int
    action: int
    value: float
    entropy: float
    action_probs: dict[int, float]
    reward: float = 0.0
    discounted_return: float = 0.0


@dataclass
class GameTrace:
    """Beliefs and discounted outcomes across one finished game."""

    seed: int
    seat: int
    opponent: str
    gamma: float
    outcome: str  # "win", "loss", or "draw"
    total_reward: float
    decisions: list[DecisionRecord] = field(default_factory=list)

    @property
    def values(self) -> list[float]:
        return [d.value for d in self.decisions]

    @property
    def entropies(self) -> list[float]:
        return [d.entropy for d in self.decisions]

    @property
    def returns(self) -> list[float]:
        return [d.discounted_return for d in self.decisions]

    @property
    def explained_variance(self) -> float:
        return explained_variance(self.values, self.returns)


@dataclass(frozen=True)
class CalibrationBin:
    """One bin of a reliability diagram (Guo et al., 2017)."""

    bin_low: float
    bin_high: float
    count: int
    mean_predicted: float
    mean_actual: float

    @property
    def abs_error(self) -> float:
        return abs(self.mean_actual - self.mean_predicted)


@dataclass(frozen=True)
class CalibrationReport:
    """Pooled calibration and value diagnostics across finished games."""

    n_games: int
    n_decisions: int
    wins: int
    losses: int
    draws: int
    ece: float
    explained_variance: float
    value_mae: float
    mean_entropy: float
    bins: list[CalibrationBin]


# --- Metrics & policy queries ---


def explained_variance(values: Sequence[float], returns: Sequence[float]) -> float:
    """1 - Var(returns - values) / Var(returns); NaN if returns are constant."""
    if len(values) != len(returns):
        raise ValueError("values and returns must have the same length")
    if len(values) < 2:
        return float("nan")
    v = np.asarray(values, dtype=np.float64)
    y = np.asarray(returns, dtype=np.float64)
    var_y = float(np.var(y))
    return float("nan") if var_y < 1e-12 else float(1.0 - np.var(y - v) / var_y)


def compute_discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Exact Monte Carlo discounted returns G_t = r_t + gamma * G_{t+1}."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def legal_action_probs(
    policy: Any, obs_t: torch.Tensor, mask_t: torch.Tensor
) -> dict[int, float]:
    """Return {action_idx: prob} over legal actions via policy.evaluate_actions."""
    legal = torch.nonzero(mask_t[0], as_tuple=False).squeeze(-1)
    k = int(legal.numel())
    if k == 0:
        return {}
    logp, _, _ = policy.evaluate_actions(
        obs_t.expand(k, -1), mask_t.expand(k, -1), legal
    )
    probs = torch.exp(logp).detach().cpu().tolist()
    return {int(i): float(p) for i, p in zip(legal.tolist(), probs)}


def _action_label(idx: int, is_probe: bool = False) -> str:
    if is_probe or not (0 <= idx < len(_ACTIONS)):
        return f"action_{idx}"
    info = _ACTIONS.action(idx)
    if "space" in info:
        return f"{info['type']}({DEFAULT_BOARD.names[info['space']]})"
    return str(info["type"])


def _format_probs(probs: dict[int, float], is_probe: bool = False) -> str:
    top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return ", ".join(f"{_action_label(i, is_probe)}: {p:.2f}" for i, p in top)


# --- Game tracing ---


def _step_opponent(
    eng: Any,
    state: Any,
    seat: int,
    opponent: Player,
    encode_fn: Callable,
    reward_fn: Callable | None,
) -> tuple[Any, float]:
    """Step opponent turns until it is `seat`'s turn or the game ends."""
    reward = 0.0
    while not eng.is_over(state) and eng.current_player(state) != seat:
        opp = eng.current_player(state)
        obs = encode_fn(state, opp).reshape(1, -1)
        mask = eng.legal_mask(state).reshape(1, -1)
        act = int(opponent.select_actions(obs, mask)[0])
        prev = state
        state, events = eng.step_auto(state, act)
        if reward_fn is not None:
            reward += float(reward_fn(prev, act, events, state, seat, eng))
    return state, reward


def inspect_game(
    policy: Any,
    opponent: Player,
    seed: int,
    *,
    seat: int = 0,
    gamma: float = 0.99,
    deterministic: bool = True,
    rules: RulesConfig | None = None,
    obs_groups: tuple[str, ...] = ("core", "bank", "exposure"),
    reward_fn: Callable = compute_reward,
    env_factory: Callable | None = None,
    encode: Callable | None = None,
) -> GameTrace:
    """Play one game and record V(s), entropy, legal action probabilities, and G_t."""
    rules = rules or RulesConfig(max_rounds=200, auto_single_action=True)
    eng = env_factory() if env_factory is not None else Engine(rules)
    encode_fn = encode or (
        lambda s, p: encode_baseline(
            s, p, groups=obs_groups, max_rounds=rules.max_rounds
        )
    )
    param = next(policy.parameters(), None) if hasattr(policy, "parameters") else None
    dev = param.device if param is not None else torch.device("cpu")

    opponent.reset([0])
    state, _ = eng.reset_auto(int(seed))
    state, _ = _step_opponent(eng, state, seat, opponent, encode_fn, None)

    decisions: list[DecisionRecord] = []
    with torch.no_grad():
        while not eng.is_over(state):
            obs_t = torch.as_tensor(
                encode_fn(state, seat).reshape(1, -1), dtype=torch.float32, device=dev
            )
            mask_t = torch.as_tensor(
                eng.legal_mask(state).reshape(1, -1), dtype=torch.bool, device=dev
            )
            act_t, _, ent_t, val_t = policy.act(
                obs_t, mask_t, deterministic=deterministic
            )
            action = int(act_t.item())
            probs = legal_action_probs(policy, obs_t, mask_t)
            turn = int(getattr(state, "turn", len(decisions)))

            prev = state
            state, events = eng.step_auto(state, action)
            r = float(reward_fn(prev, action, events, state, seat, eng))
            state, opp_r = _step_opponent(
                eng, state, seat, opponent, encode_fn, reward_fn
            )
            decisions.append(
                DecisionRecord(
                    step=len(decisions),
                    turn=turn,
                    action=action,
                    value=float(val_t.item()),
                    entropy=float(ent_t.item()),
                    action_probs=probs,
                    reward=r + opp_r,
                )
            )

    rets = compute_discounted_returns([d.reward for d in decisions], gamma)
    for rec, ret in zip(decisions, rets):
        rec.discounted_return = ret

    total_r = float(sum(d.reward for d in decisions))
    outcome = "win" if total_r > 0 else ("loss" if total_r < 0 else "draw")
    return GameTrace(int(seed), seat, opponent.name, gamma, outcome, total_r, decisions)


def inspect_games(
    policy: Any,
    opponent: Player,
    seeds: Sequence[int],
    *,
    alternate_seats: bool = True,
    **kwargs: Any,
) -> list[GameTrace]:
    """Run `inspect_game` over `seeds` (alternating seats 0/1 for Monopoly games)."""
    if not seeds:
        raise ValueError("seeds must not be empty")
    alt = alternate_seats and kwargs.get("env_factory") is None
    return [
        inspect_game(policy, opponent, s, seat=(i % 2 if alt else 0), **kwargs)
        for i, s in enumerate(seeds)
    ]


# --- Calibration ---


def compute_calibration(
    traces: Sequence[GameTrace],
    *,
    n_bins: int = 10,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> CalibrationReport:
    """Bin pooled (predicted V, actual G_t) pairs and compute ECE and explained variance."""
    low, high = value_range
    if n_bins <= 0 or high <= low:
        raise ValueError(f"Invalid n_bins={n_bins} or value_range={value_range}")

    wins = sum(t.outcome == "win" for t in traces)
    losses = sum(t.outcome == "loss" for t in traces)
    draws = len(traces) - wins - losses
    all_dec = [d for t in traces for d in t.decisions]
    if not all_dec:
        nan = float("nan")
        return CalibrationReport(
            len(traces), 0, wins, losses, draws, nan, nan, nan, nan, []
        )

    preds = np.array([d.value for d in all_dec], dtype=np.float64)
    targets = np.array([d.discounted_return for d in all_dec], dtype=np.float64)
    entropies = np.array([d.entropy for d in all_dec], dtype=np.float64)

    width = (high - low) / n_bins
    # Clamp out-of-range critic outputs into outermost bins so no decision is dropped.
    bin_ids = np.clip(np.floor((preds - low) / width).astype(np.int64), 0, n_bins - 1)

    bins: list[CalibrationBin] = []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            bins.append(
                CalibrationBin(
                    bin_low=low + b * width,
                    bin_high=low + (b + 1) * width,
                    count=int(mask.sum()),
                    mean_predicted=float(preds[mask].mean()),
                    mean_actual=float(targets[mask].mean()),
                )
            )
    ece = sum((b.count / len(all_dec)) * b.abs_error for b in bins)

    return CalibrationReport(
        n_games=len(traces),
        n_decisions=len(all_dec),
        wins=wins,
        losses=losses,
        draws=draws,
        ece=float(ece),
        explained_variance=explained_variance(preds, targets),
        value_mae=float(np.mean(np.abs(preds - targets))),
        mean_entropy=float(np.mean(entropies)),
        bins=bins,
    )


# --- W&B logging & CLI ---


def _select_samples(traces: Sequence[GameTrace], k: int) -> list[GameTrace]:
    """Pick up to `k` games, preferring one win, one loss, and one draw first."""
    picks: list[int] = []
    for want in ("win", "loss", "draw"):
        hit = next(
            (i for i, t in enumerate(traces) if t.outcome == want and i not in picks),
            None,
        )
        if hit is not None:
            picks.append(hit)
    picks.extend(i for i in range(len(traces)) if i not in picks)
    return [traces[i] for i in picks[:k]]


def log_inspection_to_wandb(
    run: Any,
    traces: Sequence[GameTrace],
    report: CalibrationReport,
    *,
    prefix: str = "inspect",
    max_sample_games: int = 5,
    is_probe: bool = False,
) -> None:
    """Log calibration diagram, summary scalars, and per-game belief plots to W&B."""
    import wandb

    payload: dict[str, Any] = {
        f"{prefix}/n_games": report.n_games,
        f"{prefix}/n_decisions": report.n_decisions,
        f"{prefix}/win_rate": report.wins / report.n_games if report.n_games else 0.0,
        f"{prefix}/ece": report.ece,
        f"{prefix}/explained_variance": report.explained_variance,
        f"{prefix}/value_mae": report.value_mae,
        f"{prefix}/mean_entropy": report.mean_entropy,
    }

    if report.bins:
        cal_cols = ["bin_low", "bin_high", "count", "mean_pred", "mean_actual", "err"]
        cal_rows = [
            [
                b.bin_low,
                b.bin_high,
                b.count,
                b.mean_predicted,
                b.mean_actual,
                b.abs_error,
            ]
            for b in report.bins
        ]
        xs = [b.mean_predicted for b in report.bins]
        payload[f"{prefix}/calibration_table"] = wandb.Table(
            columns=cal_cols, data=cal_rows
        )
        payload[f"{prefix}/calibration_diagram"] = wandb.plot.line_series(
            xs=xs,
            ys=[[b.mean_actual for b in report.bins], xs],
            keys=["actual mean return", "perfect (y = x)"],
            title=f"Value calibration ({report.n_games} games, ECE={report.ece:.3f})",
            xname="predicted V(s)",
        )

    dec_cols = ["step", "turn", "action", "legal_probs", "value", "return", "entropy"]
    for idx, tr in enumerate(_select_samples(traces, max_sample_games)):
        if not tr.decisions:
            continue
        tag = f"{prefix}/game_{idx:02d}_seed{tr.seed}_{tr.outcome}"
        steps = [d.step for d in tr.decisions]
        payload[f"{tag}/value_curve"] = wandb.plot.line_series(
            xs=steps,
            ys=[tr.values, tr.returns],
            keys=["predicted V(s)", f"actual return (gamma={tr.gamma})"],
            title=f"seed={tr.seed} vs {tr.opponent} ({tr.outcome}, EV={tr.explained_variance:.2f})",
            xname="decision step",
        )
        ent_tbl = wandb.Table(
            columns=["step", "entropy"],
            data=[[d.step, d.entropy] for d in tr.decisions],
        )
        payload[f"{tag}/entropy_curve"] = wandb.plot.line(
            ent_tbl, x="step", y="entropy", title=f"Entropy — seed={tr.seed}"
        )
        dec_rows = [
            [
                d.step,
                d.turn,
                _action_label(d.action, is_probe),
                _format_probs(d.action_probs, is_probe),
                d.value,
                d.discounted_return,
                d.entropy,
            ]
            for d in tr.decisions
        ]
        payload[f"{tag}/decisions"] = wandb.Table(columns=dec_cols, data=dec_rows)

    run.log(payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a checkpoint's value and policy beliefs."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--opponent", choices=("random", "buy_only", "buy_and_build"), default="random"
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--sample-games", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args(argv)

    policy, meta = load_checkpoint(args.checkpoint)
    cfg = meta.get("config", {})
    obs_groups = tuple(meta["obs_groups"])
    gamma = float(args.gamma if args.gamma is not None else cfg.get("gamma", 0.99))
    rules = RulesConfig(max_rounds=int(meta["max_rounds"]), auto_single_action=True)
    seeds = default_eval_seeds(n_games=args.games, base_seed=args.seed)
    opps = {
        "random": RandomPlayer(seed=0),
        "buy_only": BuyOnlyPlayer(),
        "buy_and_build": BuyAndBuildPlayer(),
    }

    traces = inspect_games(
        policy,
        opps[args.opponent],
        seeds,
        gamma=gamma,
        rules=rules,
        obs_groups=obs_groups,
    )
    report = compute_calibration(traces, n_bins=args.bins)

    label = cfg.get("run_name", args.checkpoint.stem)
    print(
        f"{label} vs {args.opponent} ({report.n_games} games: W {report.wins} / L {report.losses} / D {report.draws})"
    )
    print(
        f"ECE={report.ece:.4f} | EV={report.explained_variance:.3f} | MAE={report.value_mae:.4f} | H={report.mean_entropy:.4f}"
    )
    for b in report.bins:
        print(
            f"  [{b.bin_low:+.2f}, {b.bin_high:+.2f}] n={b.count:4d}  pred={b.mean_predicted:+.3f}  actual={b.mean_actual:+.3f}  |err|={b.abs_error:.3f}"
        )

    if args.wandb:
        import wandb

        run = wandb.init(
            entity="slopoly",
            project="slopoly-rl",
            name=args.run_name or f"inspect_{label}_vs_{args.opponent}",
            job_type="inspection",
            config={
                "checkpoint": str(args.checkpoint),
                "opponent": args.opponent,
                "games": args.games,
                "gamma": gamma,
            },
        )
        try:
            log_inspection_to_wandb(
                run, traces, report, max_sample_games=args.sample_games
            )
        finally:
            run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
