# Experiments

One Jupyter notebook per experiment, committed with executed outputs so the charts render directly on GitHub. Keep text short and let the plots carry the result.

| Notebook | Issue | Summary |
|---|---|---|
| [01_m1_2p_baseline.ipynb](01_m1_2p_baseline.ipynb) | #74 | 2p PPO baseline vs. random (99.4% to 99.8% across 3 seeds), `buy_and_build` (~94%), `buy_only` (~56%, 48% timeouts) |
| [02_ppo_sensitivity.ipynb](02_ppo_sensitivity.ipynb) | #58 | 163 runs. Exploration bonus 0.04 led on 11 fresh seeds (+4.0 percentage points against buy-only). |

## Running or adding a notebook

```bash
cd rl && uv run --with jupyter --with matplotlib jupyter lab ../experiments
```

Workflow:
1. Plan the experiment in a GitHub Experiment issue (`type:experiment`).
2. Add one notebook (`<NN>_<slug>.ipynb`) that pulls its metrics from W&B (`slopoly/slopoly-rl`), run all cells so plots are saved, and add one row to the table above.
3. Open a PR with `Closes #<n>` so the issue closes and the Kanban card moves to Done.

## Reproducing #58

From the repository root, preview the 119-job first pass and run a one-update smoke test:

```bash
uv run --project rl python experiments/02_ppo_sensitivity.py
uv run --project rl python experiments/02_ppo_sensitivity.py --smoke --run
```

To repeat the experiment, run the seven-seed sweep and the separate 44-job confirmation pass:

```bash
WANDB_RUN_GROUP=slopoly-58-ppo-sensitivity uv run --project rl python experiments/02_ppo_sensitivity.py --run
WANDB_RUN_GROUP=slopoly-58-ppo-sensitivity uv run --project rl python experiments/02_ppo_sensitivity.py --confirmation --run
```

Use `--seeds` and a distinct `--out` for separate batches. Rerunning the same command in the same checkout skips
completed jobs. Use `--no-wandb` to keep training local. Each job writes its final checkpoint and a `summary.json`.
Final rankings use the common 200-round evaluation. Longer-limit jobs also record results at their training limit.

The notebook reads the published final evaluations from the pinned W&B artifact
`slopoly/slopoly-rl/s58-final-evaluations:v0`. It needs W&B project access to rerun.
The [W&B dashboard](https://forge.coreweave.com/wandb/slopoly/slopoly-rl/reports/Slopoly-PPO-hyperparameter-performance--VmlldzoxODQ5NjA2Mg==)
also shows the training curves.
