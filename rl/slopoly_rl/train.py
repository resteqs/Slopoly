"""End-to-end PPO training loop: rollouts, GAE, PPO update, probes, W&B, checkpoints."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import torch
import wandb

from monopoly import Engine, RulesConfig
from monopoly.encode import encode_baseline
from monopoly.export_replay import write_replay
from slopoly_rl.collector import RolloutCollector
from slopoly_rl.config import RunConfig, seed_everything
from slopoly_rl.evaluation import (
    EvalResult,
    evaluate_against_baselines,
    format_eval_table,
)
from slopoly_rl.gae import compute_gae
from slopoly_rl.network import ActorCritic
from slopoly_rl.players import Player, PolicyPlayer, RandomPlayer
from slopoly_rl.ppo import ppo_update
from slopoly_rl.probes import NoOpponent, collector_kwargs
from slopoly_rl.reward import compute_reward


def update_learning_rate(
    optimizer: torch.optim.Optimizer, cfg: RunConfig, update: int, num_updates: int
) -> float:
    """Linearly decay Adam learning rate towards 0 across updates."""
    # at update 1 frac is 1.0 (full lr), at the last update frac is 1/num_updates (still > 0)
    if cfg.anneal_lr:
        frac = 1.0 - (update - 1) / num_updates
        lr_now = cfg.learning_rate * frac
    else:
        lr_now = cfg.learning_rate

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr_now
    return lr_now


def run_ppo_iteration(
    collector: RolloutCollector,
    policy: ActorCritic,
    opponent: Player,
    optimizer: torch.optim.Optimizer,
    cfg: RunConfig,
    device: torch.device,
) -> tuple[dict[str, float], int, float | None]:
    """Run one PPO iteration: collect rollout, compute GAE, and update weights."""
    # 1. collect M steps across N parallel environments
    batch = collector.collect(policy, opponent)

    # 2. bootstrap V(s_next) for environments that are still running at step M-1:
    with torch.no_grad():
        last_values = policy.get_value(batch.next_obs.to(device)).cpu()

    # 3. compute advantages and returns with GAE and attach them to the batch
    advantages, returns = compute_gae(
        rewards=batch.rewards,
        values=batch.values,
        terminated=batch.terminated,
        last_values=last_values,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )
    batch.advantages = advantages
    batch.returns = returns

    # 4. update policy and value network over shuffled minibatches
    diagnostics = ppo_update(policy, optimizer, batch, cfg, device)

    # track finished games in this rollout so we can see rollout reward during training
    games_finished = int(batch.terminated.sum().item())
    mean_terminal_reward = (
        float(batch.rewards[batch.terminated].mean().item())
        if games_finished > 0
        else None
    )

    return diagnostics, games_finished, mean_terminal_reward


def save_checkpoint(
    path: Path,
    policy: ActorCritic,
    cfg: RunConfig,
    obs_dim: int,
    update: int,
    global_step: int,
) -> Path:
    """Save weights plus architecture, encoding and config metadata needed to reload later."""
    path.parent.mkdir(parents=True, exist_ok=True)

    # store plain python types + tensors so torch.load(..., weights_only=True) works safely
    checkpoint = {
        "model_state_dict": policy.state_dict(),
        "obs_dim": obs_dim,
        "num_actions": cfg.num_actions,
        "hidden_dim": cfg.hidden_dim,
        "obs_groups": list(cfg.obs_groups),
        "max_rounds": cfg.max_rounds,
        "engine_version": cfg.engine_version,
        "config": asdict(cfg),
        "update": update,
        "global_step": global_step,
    }
    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    path: Path, device: torch.device = torch.device("cpu")
) -> tuple[ActorCritic, dict]:
    """Load a saved checkpoint and return (policy in eval mode, metadata dict)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    policy = ActorCritic(
        obs_dim=checkpoint["obs_dim"],
        num_actions=checkpoint["num_actions"],
        hidden_dim=checkpoint["hidden_dim"],
    ).to(device)

    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy, checkpoint


def export_eval_replay(
    player: Player,
    opponent: Player,
    seed: int,
    out_path: Path,
    rules: RulesConfig,
    obs_groups: tuple[str, ...] = ("core", "bank", "exposure"),
    player_seat: int = 0,
) -> Path:
    """Play one full game and write a viewer-compatible *.replay.jsonl file."""
    eng = Engine(rules)
    seats = (player, opponent) if player_seat == 0 else (opponent, player)
    player.reset([0])
    opponent.reset([0])

    s = eng.reset(seed)
    actions: list[int] = []
    while not eng.is_over(s):
        legal = eng.legal_list(s)
        # write_replay replays via eng.step (not step_auto), so we must record
        # forced actions too
        if len(legal) == 1:
            action = legal[0]
        else:
            seat = eng.current_player(s)
            obs = encode_baseline(
                s, seat, groups=obs_groups, max_rounds=rules.max_rounds
            ).reshape(1, -1)
            mask = eng.legal_mask(s).reshape(1, -1)
            action = int(seats[seat].select_actions(obs, mask)[0])
        s, _ = eng.step(s, action)
        actions.append(action)

    players_meta = [
        {"name": seats[0].name, "kind": "policy" if seats[0] is player else "bot"},
        {"name": seats[1].name, "kind": "policy" if seats[1] is player else "bot"},
    ]
    write_replay(out_path, rules, seed, actions, players=players_meta)
    return out_path


def train_on_probe(probe_cls, cfg: RunConfig, num_updates: int = 80) -> ActorCritic:
    """Train a fresh ActorCritic on a probe environment using the real PPO step."""
    seed_everything(cfg)
    device = torch.device("cpu")

    collector = RolloutCollector(cfg, **collector_kwargs(probe_cls))
    policy = ActorCritic(
        obs_dim=collector.D, num_actions=cfg.num_actions, hidden_dim=cfg.hidden_dim
    ).to(device)
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps
    )
    opponent = NoOpponent()

    for update in range(1, num_updates + 1):
        update_learning_rate(optimizer, cfg, update, num_updates)
        run_ppo_iteration(collector, policy, opponent, optimizer, cfg, device)

    policy.eval()
    return policy


def _log_checkpoint_artifact(
    run, path: Path, artifact_name: str, aliases: list[str]
) -> None:
    """Upload a checkpoint file as a W&B model artifact."""
    artifact = wandb.Artifact(name=artifact_name, type="model")
    artifact.add_file(str(path))
    run.log_artifact(artifact, aliases=aliases)


def _eval_metrics_dict(results: list[EvalResult]) -> dict[str, float]:
    """Flatten evaluation results per opponent into W&B metric keys."""
    metrics: dict[str, float] = {}
    for res in results:
        prefix = f"eval/{res.opponent}"
        metrics[f"{prefix}/win_rate"] = res.win_rate
        metrics[f"{prefix}/ci_low"] = res.ci_low
        metrics[f"{prefix}/ci_high"] = res.ci_high
        metrics[f"{prefix}/draw_rate"] = res.draw_rate
        metrics[f"{prefix}/turn_limit_rate"] = res.turn_limit_rate
        metrics[f"{prefix}/mean_game_length"] = res.mean_game_length
        metrics[f"{prefix}/mean_net_worth"] = res.mean_net_worth
    return metrics


def train(
    cfg: RunConfig,
    opponent: Player | None = None,
    use_wandb: bool = True,
    checkpoint_dir: Path | None = None,
    run_final_eval: bool = False,
) -> tuple[ActorCritic, list[EvalResult]]:
    """Train a PPO agent on 2-player Monopoly with periodic eval, checkpoints, and W&B."""
    if cfg.num_updates <= 0:
        raise ValueError(
            f"total_timesteps ({cfg.total_timesteps}) must be at least batch_size ({cfg.batch_size})"
        )

    seed_everything(cfg)
    # RolloutCollector runs environments and creates tensors on CPU, so keep policy on CPU
    device = torch.device("cpu")

    collector = RolloutCollector(cfg, reward_fn=compute_reward)
    obs_dim = collector.D
    policy = ActorCritic(
        obs_dim=obs_dim,
        num_actions=cfg.num_actions,
        hidden_dim=cfg.hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps
    )

    if opponent is None:
        opponent = RandomPlayer(seed=cfg.seed + 10_000)

    rules = RulesConfig(
        max_rounds=cfg.max_rounds,
        auto_single_action=cfg.auto_single_action,
    )
    ckpt_dir = checkpoint_dir or Path("checkpoints") / cfg.run_name
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"

    run = None
    if use_wandb:
        run = wandb.init(
            entity="slopoly",
            project="slopoly-rl",
            name=cfg.run_name,
            config=asdict(cfg),
        )

    best_win_rate = -1.0
    last_eval: list[EvalResult] = []
    start_time = time.perf_counter()

    try:
        for update in range(1, cfg.num_updates + 1):
            policy.train()
            lr_now = update_learning_rate(optimizer, cfg, update, cfg.num_updates)
            diagnostics, games_finished, mean_terminal_reward = run_ppo_iteration(
                collector, policy, opponent, optimizer, cfg, device
            )

            global_step = update * cfg.batch_size
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            sps = int(global_step / elapsed)

            log_data: dict[str, float] = {
                f"train/{k}": v for k, v in diagnostics.items()
            }

            log_data["train/learning_rate"] = lr_now
            log_data["train/sps"] = float(sps)
            log_data["train/games_finished"] = float(games_finished)
            if mean_terminal_reward is not None:
                log_data["train/mean_terminal_reward"] = mean_terminal_reward

            is_eval_step = (
                update % cfg.eval_interval_updates == 0 or update == cfg.num_updates
            )
            if is_eval_step:
                policy.eval()
                eval_player = PolicyPlayer(
                    policy, name=cfg.run_name, deterministic=True, device=device
                )
                last_eval = evaluate_against_baselines(
                    eval_player,
                    n_games=cfg.eval_episodes,
                    base_seed=cfg.eval_seed,
                    rules=rules,
                    obs_groups=cfg.obs_groups,
                )

                log_data.update(_eval_metrics_dict(last_eval))

                print(
                    f"\n[update {update}/{cfg.num_updates}, step {global_step}, {sps} sps]"
                )
                print(format_eval_table(cfg.run_name, last_eval))

                save_checkpoint(latest_path, policy, cfg, obs_dim, update, global_step)
                aliases = ["latest"]

                random_res = next(r for r in last_eval if r.opponent == "random")
                if random_res.win_rate >= best_win_rate:
                    best_win_rate = random_res.win_rate
                    save_checkpoint(
                        best_path, policy, cfg, obs_dim, update, global_step
                    )
                    aliases.append("best")

                if run is not None:
                    _log_checkpoint_artifact(run, latest_path, cfg.run_name, aliases)
                    replay_path = ckpt_dir / f"eval_update_{update}.replay.jsonl"
                    export_eval_replay(
                        eval_player,
                        RandomPlayer(seed=0),
                        seed=cfg.eval_seed,
                        out_path=replay_path,
                        rules=rules,
                        obs_groups=cfg.obs_groups,
                    )
                    replay_art = wandb.Artifact(
                        name=f"{cfg.run_name}_replays", type="replay"
                    )
                    replay_art.add_file(str(replay_path))
                    run.log_artifact(replay_art)

            if run is not None:
                run.log(log_data, step=global_step)

        if run_final_eval and best_path.exists():
            best_policy, _ = load_checkpoint(best_path, device=device)
            best_player = PolicyPlayer(
                best_policy,
                name=f"{cfg.run_name}_best",
                deterministic=True,
                device=device,
            )

            last_eval = evaluate_against_baselines(
                best_player,
                n_games=cfg.eval_games,
                base_seed=cfg.eval_seed,
                rules=rules,
                obs_groups=cfg.obs_groups,
            )
            print(
                f"\nFinal evaluation of best checkpoint ({cfg.eval_games} games/opponent):"
            )
            print(format_eval_table(best_player.name, last_eval))
            if run is not None:
                final_metrics = {
                    f"final/{k}": v for k, v in _eval_metrics_dict(last_eval).items()
                }
                run.log(final_metrics, step=cfg.num_updates * cfg.batch_size)
    finally:
        if run is not None:
            run.finish()

    policy.eval()
    return policy, last_eval


def export_replays_from_checkpoint(
    checkpoint_path: Path,
    out_dir: Path,
    n_replays: int = 20,
    base_seed: int = 200_000,
) -> list[Path]:
    """Export n_replays games of a saved checkpoint vs RandomPlayer for the viewer."""
    policy, meta = load_checkpoint(checkpoint_path)
    obs_groups = tuple(meta["obs_groups"])
    rules = RulesConfig(max_rounds=meta["max_rounds"], auto_single_action=True)
    run_name = meta["config"].get("run_name", checkpoint_path.stem)

    player = PolicyPlayer(policy, name=run_name, deterministic=True)
    opponent = RandomPlayer(seed=0)
    paths: list[Path] = []

    for i in range(n_replays):
        out_path = out_dir / f"{run_name}_game_{i:02d}.replay.jsonl"
        export_eval_replay(
            player,
            opponent,
            seed=base_seed + i,
            out_path=out_path,
            rules=rules,
            obs_groups=obs_groups,
            player_seat=i % 2,
        )
        paths.append(out_path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a PPO agent on 2-player Monopoly."
    )
    parser.add_argument("--run-name", type=str, default="monopoly_ppo_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--final-eval", action="store_true")
    parser.add_argument(
        "--export-replays",
        type=int,
        default=0,
        help="If > 0, export this many viewer replays from the best checkpoint after training.",
    )
    args = parser.parse_args(argv)

    cfg = RunConfig(
        run_name=args.run_name,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        eval_interval_updates=args.eval_interval,
        eval_episodes=args.eval_episodes,
    )
    train(cfg, use_wandb=not args.no_wandb, run_final_eval=args.final_eval)

    if args.export_replays > 0:
        best_ckpt = Path("checkpoints") / cfg.run_name / "best.pt"
        replay_dir = Path("runs") / cfg.run_name / "replays"
        paths = export_replays_from_checkpoint(
            best_ckpt, replay_dir, n_replays=args.export_replays
        )
        print(f"Exported {len(paths)} replays to {replay_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
