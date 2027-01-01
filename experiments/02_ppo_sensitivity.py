"""Plan or run the first pass of the two-player PPO sensitivity study (#58)."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from monopoly import RulesConfig
from slopoly_rl.config import RunConfig
from slopoly_rl.evaluation import evaluate_against_baselines, format_eval_table
from slopoly_rl.players import PolicyPlayer
from slopoly_rl.train import train

SEEDS = tuple(range(42, 49))
CONFIRMATION_SEEDS = tuple(range(49, 60))
CONFIRMATION_SETTINGS = {
    "baseline",
    "ent_coef-0.04",
    "update_epochs-8",
    "learning_rate-0.001",
}
STEP_BUDGET = 262_144
EVAL_INTERVAL_STEPS = 32_768
EVAL_MAX_ROUNDS = 200
VARIANTS = {
    "learning_rate": (0.0000625, 0.000125, 0.00025, 0.0005, 0.001),
    "ent_coef": (0.0025, 0.005, 0.01, 0.02, 0.04),
    "num_steps": (64, 128, 256, 512),
    "update_epochs": (1, 2, 4, 8),
    "max_rounds": (200, 400, 1_000),
}


def first_pass_configs(
    seeds: tuple[int, ...] = SEEDS, *, confirmation: bool = False
) -> list[RunConfig]:
    baseline = RunConfig(total_timesteps=STEP_BUDGET)
    settings = [("baseline", baseline)]
    for field, values in VARIANTS.items():
        for value in values:
            if value != getattr(baseline, field):
                settings.append(
                    (f"{field}-{value:g}", replace(baseline, **{field: value}))
                )

    # Match the evaluation cadence in environment steps even when rollouts differ.
    return [
        replace(
            cfg,
            seed=seed,
            run_name=f"s58-{setting}-s{seed}",
            eval_interval_updates=EVAL_INTERVAL_STEPS // cfg.batch_size,
        )
        for setting, cfg in settings
        if not confirmation or setting in CONFIRMATION_SETTINGS
        for seed in seeds
    ]


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_job(
    cfg: RunConfig, run_dir: Path, *, use_wandb: bool, eval_max_rounds: int
) -> None:
    run_dir.mkdir(exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    started = perf_counter()
    policy, _ = train(cfg, use_wandb=use_wandb, checkpoint_dir=checkpoint_dir)
    training_seconds = perf_counter() - started
    checkpoint = checkpoint_dir / "latest.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected final checkpoint at {checkpoint}")

    # Keep the end-of-budget policy and use identical evaluation rules for ranking.
    player = PolicyPlayer(policy, name=cfg.run_name)
    evaluations = {}
    for rounds in sorted({eval_max_rounds, cfg.max_rounds}):
        started = perf_counter()
        results = evaluate_against_baselines(
            player,
            n_games=cfg.eval_games,
            base_seed=cfg.eval_seed,
            rules=RulesConfig(
                max_rounds=rounds, auto_single_action=cfg.auto_single_action
            ),
            obs_groups=cfg.obs_groups,
        )
        evaluations[str(rounds)] = {
            "seconds": perf_counter() - started,
            "opponents": [asdict(result) for result in results],
        }
        print(
            format_eval_table(f"{cfg.run_name} at {rounds} rounds", results), flush=True
        )

    write_json(
        run_dir / "summary.json",
        {
            "config": asdict(cfg),
            "checkpoint": str(checkpoint.relative_to(run_dir)),
            "training_seconds_including_progress_evals": training_seconds,
            "comparison_max_rounds": eval_max_rounds,
            "evaluations_by_max_rounds": evaluations,
        },
    )


def run_plan(
    configs: list[RunConfig], out: Path, *, use_wandb: bool, eval_max_rounds: int
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".running"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        # Keep the settings stable when resuming an interrupted sweep.
        manifest = out / "plan.json"
        plan = {
            "use_wandb": use_wandb,
            "comparison_max_rounds": eval_max_rounds,
            "configs": [asdict(cfg) for cfg in configs],
        }
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != json.loads(
                json.dumps(plan)
            ):
                raise ValueError(
                    f"{manifest} differs from this plan. Choose another --out."
                )
        else:
            write_json(manifest, plan)

        for number, cfg in enumerate(configs, 1):
            run_dir = out / cfg.run_name
            if (run_dir / "summary.json").is_file():
                print(
                    f"[{number}/{len(configs)}] Already finished: {cfg.run_name}",
                    flush=True,
                )
                continue
            print(f"[{number}/{len(configs)}] Training {cfg.run_name}", flush=True)
            run_job(cfg, run_dir, use_wandb=use_wandb, eval_max_rounds=eval_max_rounds)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="train the jobs after printing the plan"
    )
    parser.add_argument(
        "--out", type=Path, help="directory for checkpoints and results"
    )
    parser.add_argument(
        "--no-wandb", action="store_true", help="keep every result local"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="test the runner offline with one update"
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="override the default seeds for the selected pass",
    )
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="run the baseline and three finalists on fresh seeds",
    )
    args = parser.parse_args()
    default_seeds = CONFIRMATION_SEEDS if args.confirmation else SEEDS
    seeds = tuple(args.seeds) if args.seeds is not None else default_seeds
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("--seeds expects distinct, nonnegative integers")
    if args.smoke and (args.seeds is not None or args.confirmation):
        parser.error("--seeds applies to the sweep; the smoke run uses seed 42")

    if args.smoke:
        configs = [
            RunConfig(
                run_name="s58-sweep-smoke",
                num_envs=2,
                num_steps=8,
                total_timesteps=16,
                num_minibatches=2,
                eval_interval_updates=1,
                max_rounds=2,
                eval_episodes=4,
                eval_games=4,
            )
        ]
        eval_max_rounds = 2
        out = args.out or Path("runs/s58-sweep-smoke")
    else:
        configs = first_pass_configs(seeds, confirmation=args.confirmation)
        eval_max_rounds = EVAL_MAX_ROUNDS
        default_output = (
            "runs/s58-confirmation" if args.confirmation else "runs/s58-first-pass"
        )
        out = args.out or Path(default_output)

    print(f"{len(configs)} run(s); comparison limit: {eval_max_rounds} rounds")
    print(
        "run,seed,learning_rate,ent_coef,num_steps,update_epochs,max_rounds,steps,updates"
    )
    for cfg in configs:
        print(
            f"{cfg.run_name},{cfg.seed},{cfg.learning_rate:g},{cfg.ent_coef:g},"
            f"{cfg.num_steps},{cfg.update_epochs},{cfg.max_rounds},"
            f"{cfg.total_timesteps},{cfg.num_updates}"
        )

    if args.run:
        try:
            run_plan(
                configs,
                out,
                use_wandb=not (args.no_wandb or args.smoke),
                eval_max_rounds=eval_max_rounds,
            )
        except FileExistsError as exc:
            if exc.filename != str(out / ".running"):
                raise
            parser.error(
                f"{out} is locked. Remove .running only if the previous process is no longer active."
            )
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
