# Experiments

One Jupyter notebook per experiment, committed with executed outputs so the charts render directly on GitHub. Keep text short and let the plots carry the result.

| Notebook | Issue | Summary |
|---|---|---|
| [01_m1_2p_baseline.ipynb](01_m1_2p_baseline.ipynb) | #74 | 2p PPO baseline vs. random (99.4% to 99.8% across 3 seeds), `buy_and_build` (~94%), `buy_only` (~56%, 48% timeouts) |

## Running or adding a notebook

```bash
cd rl && uv run --with jupyter --with matplotlib jupyter lab ../experiments
```

Workflow:
1. Plan the experiment in a GitHub Experiment issue (`type:experiment`).
2. Add one notebook (`<NN>_<slug>.ipynb`) that pulls its metrics from W&B (`slopoly/slopoly-rl`), run all cells so plots are saved, and add one row to the table above.
3. Open a PR with `Closes #<n>` so the issue closes and the Kanban card moves to Done.
