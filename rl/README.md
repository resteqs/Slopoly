# rl/ (learning zone)

The team writes this part: PPO, networks, reward functions, observation encoders, self-play.
AI agents act as tutors here (see [AGENTS.md](../AGENTS.md)).

Starting points:
- Engine API: `reset`, `legal_mask`, `step`, `current_player` ([engine/README.md](../engine/README.md))
- Starter observation: `monopoly.encode.encode_baseline` ([docs/game_state.md §5](../docs/game_state.md))
- One config per experiment, saved with the run. Set seeds for torch, NumPy and the engine.
- Log to W&B (#1) and save checkpoints as artifacts, never to Git.

## Setup
```bash
cd rl && uv sync && uv run pytest
```
`uv sync` installs the engine (`../engine`, editable, so engine changes show up without reinstalling), NumPy,
`torch==2.15.0` and `wandb`. On Linux/Windows torch comes from the PyTorch CPU index (no CUDA download);
on macOS it is the normal PyPI wheel (CPU + MPS).

### Intel macOS (`x86_64`)
PyTorch no longer ships `macosx_*_x86_64` wheels for `torch==2.15.0` (macOS wheels are Apple Silicon `arm64` only). To run `rl/` locally on an Intel Mac using the existing `rl/uv.lock` (`torch==2.15.0+cpu`) without modifying `rl/pyproject.toml`:

- **VS Code / Cursor Dev Container:** run **Dev Containers: Reopen in Container** (uses [`.devcontainer/`](../.devcontainer/devcontainer.json) to run native Linux `x86_64` and runs `cd rl && uv sync --frozen`).
- **Plain Docker CLI:** from the repo root, build and enter the container (named volumes keep Linux `.venv` binaries separate from macOS and cache `uv` downloads):
  ```bash
  docker build -t slopoly-rl -f .devcontainer/Dockerfile .
  docker run --rm -it \
    -v "$PWD:/workspace" \
    -v slopoly-rl-venv:/workspace/rl/.venv \
    -v slopoly-engine-venv:/workspace/engine/.venv \
    -v slopoly-uv-cache:/root/.cache/uv \
    -w /workspace slopoly-rl bash
  ```
  Then inside the container:
  ```bash
  cd rl && uv sync --frozen && uv run pytest && uvx ruff@0.17.4 format --check .
  ```

Note that `engine/` has no `torch` dependency and still runs natively on Intel macOS (`cd engine && uv sync && uv run pytest`).

## Module map
Package `slopoly_rl/`: one module per component, so owners don't edit the same files. Section names refer to
[docs/rl_interfaces.md](../docs/rl_interfaces.md) (#17).

| Module | Ticket | Interface section |
|---|---|---|
| `collector.py` | #18 | Learner transition, Rollout batch |
| `network.py` | #19 | Policy |
| `reward.py` | #20 | Reward |
| `gae.py` | #20 | Reward, Rollout batch |
| `ppo.py` | #21 | Rollout batch, Policy |
| `players.py` | #22 | Player |
| `evaluation.py` | #22 | Evaluation harness |
| `probes.py` | #23 | Learner transition |
| `inspection.py` | #68 | Policy, Player |
| `config.py` | #17 | Config |

Tests go in `tests/` (`test_<module>.py`). W&B: team `slopoly`, project `slopoly-rl`.

## Play against a trained model

From the repository root:

```bash
uv run --project rl python -m slopoly_rl.play --opponents best-2p,random
uv run --project rl python -m slopoly_rl.play --opponents checkpoints/my-run/best.pt
```

Choose a move by number. The tool takes forced moves for you. Enter `q` to stop and save the game so far.
Open the resulting file from `replays/` in the viewer, or choose its location with `--out`.

Use one to three opponents separated by commas. Built-in bots are `random`, `buy_only`, and
`buy_and_build`. You can also use a local checkpoint path or a W&B model reference such as
`slopoly/slopoly-rl/m1_ppo_seed44:best`. The shortcut `best-2p` loads that M1 checkpoint.
Sign in to W&B before loading a remote model. A two-player model at a larger table still sees
only one opponent at a time through the current observation format.
