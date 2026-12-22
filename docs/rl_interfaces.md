# RL Pipeline Interfaces

> **Status:** Skeleton (`#17`) — Component owners: review your section, resolve the `TODO` guiding question, and merge your PR. If the suggested default works as-is, remove the `TODO` banner and keep the schema.

## Pipeline Overview

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                       PPO ON-POLICY LOOP                            │
  │                                                                     │
  │   ┌──────────┐  (5) Player   ┌───────────┐  (3) Policy  ┌─────────┐ │
  │   │  Engine  │◄─────────────►│ Collector │◄────────────►│ Network │ │
  │   └────┬─────┘               └─────┬─────┘              └────▲────┘ │
  │        │                           │                         │      │
  │        │ (1) Learner Transition    │                         │      │
  │        ▼                           │                         │      │
  │   ┌──────────┐                     │                         │      │
  │   │  Reward  │─────────────────────┤                         │      │
  │   └──────────┘  (4) Reward         │                         │      │
  │                                    ▼                         │      │
  │                              (2) Rollout Batch               │      │
  │                                    │                         │      │
  │                                    ▼                         │      │
  │                              ┌───────────┐                   │      │
  │                              │    GAE    │                   │      │
  │                              └─────┬─────┘                   │      │
  │                                    │ (2) Rollout Batch       │      │
  │                                    ▼  (+ advantages/returns) │      │
  │                              ┌───────────┐                   │      │
  │                              │  Update   │───────────────────┘      │
  │                              └───────────┘                          │
  │                                                                     │
  │   [Evaluation] reuses (5) Player to pit Learner vs. Bots/Checkpoints│
  │   [Config (6)] parameterizes & seeds every box above                │
  └─────────────────────────────────────────────────────────────────────┘
```

| # | Section | What it settles | Owner |
|---|---|---|---|
| 1 | **Learner transition** | How multi-decision turns, forced steps (`step_auto`), opponent turns, and game end collapse into one step | Collector (`#18`) |
| 2 | **Rollout batch** | Tensor shapes, dtypes, and devices handed from Collector to GAE and PPO Update | Collector (`#18`) with GAE (`#20`) |
| 3 | **Policy** | Network interface for masked action sampling (`act`) and scoring (`evaluate_actions`) | Network (`#19`) with Update (`#21`) |
| 4 | **Reward** | Reward function signature/signal and terminal vs. `max_rounds` cutoff flags | Reward / GAE (`#20`) |
| 5 | **Player** | Unified batched agent interface for random bots, scripted bots, checkpoints, and the learner | Evaluation (`#22`) (Complete) |
| 6 | **Config** | Complete reproducibility config (seeds, git/engine provenance, rules, PPO hyperparameters) | `#17` (Complete) |

---

## Observation (N players)

### Player ordering

The observation puts the acting player (`me`) first, then lists opponents in **relative turn order**.
For example, with four players and `me` in seat 2, the order is `[me, 3, 0, 1]`.
Each slot has the same meaning from any seat, so the policy can reuse what it learns about the opponent who plays next without having to learn each seating arrangement separately.

Relative ordering does not guarantee **permutation invariance**. Turn order can matter tactically in Monopoly, e.g the next opponent may buy the last available street in a colour group before other players can act. If we want the policy to make the same prediction regardless of how opponents are listed, we can use [Deep Sets](https://arxiv.org/abs/1703.06114) and include each opponent's relative turn position as a feature so the policy still knows who moves next.

### Player slots and padding

Always reserve four slots (`me` and three opponents) so the policy receives the same input size for 2–4 players. Fill the first `n_players` slots in relative seat order and pad the rest. Keep bankrupt players in their original relative slots so the remaining opponents and their property ownership channels stay aligned. The next opponent in turn order is the first active opponent after `me`.

Each slot has an `active` flag. Set it to `1` for a player still in the game, even if they have zero cash. For unused or bankrupt slots, set `active` and all other player features to `0`, including the entire position vector. This prevents padding from looking like a player on Los and hides any cash left in the engine state after bankruptcy.

Include the starting player count (`n_players`) once per observation. It distinguishes unused slots from eliminated players even when the active flags are identical.

| Situation | `n_players` | `active` in relative slot order |
|---|---:|---|
| Two players, both active | 2 | `[1, 1, 0, 0]` |
| Three players, all active | 3 | `[1, 1, 1, 0]` |
| Four players, second opponent bankrupt | 4 | `[1, 1, 0, 1]` |
| Four players, last two opponents bankrupt | 4 | `[1, 1, 0, 0]` |

### Observation features and checkpoint compatibility
* **Roadmap:** Multiplayer design [#41](https://github.com/resteqs/Slopoly/issues/41) · Encoding [#42](https://github.com/resteqs/Slopoly/issues/42) (yandevelop)

For a fixed set of feature groups, use the same `float32[D]` layout for 2–4 players.
Keep the [baseline](../engine/monopoly/encode.py) feature scales unless specified below.

| Feature | Multiplayer encoding |
|---|---|
| Players | Encode position, cash, jail turns, jail cards and `active` for all four relative slots. Include `n_players` once. |
| Ownership | Use five channels per space in the order `[me, opp1, opp2, opp3, bank]`. Set only the owner's channel to 1. Leave all five at 0 for non-ownable spaces. |
| Turn progress | Use `turn / (max_rounds × n_players)`. Keep the starting player count in the denominator after eliminations. |
| Shared features | Keep building levels, doubles, phase and bank supply once per observation. |

A checkpoint trained on two-player games with this padded layout can run in four-player games if the feature order, scales and action mapping match. This enables continued training across table sizes, although the extra opponent slots were always zero during two-player training. Existing checkpoints trained with `encode_baseline` expect a smaller input and cannot use the multiplayer layout directly.

---

## 1. Learner Transition
* **Owner:** Collector (`#18`)
* **Provides:** Collector $\rightarrow$ Rollout Batch

### Implemented as
* Collector owns one `monopoly.Engine(rules)` per environment and calls `eng.reset_auto(seed)` / `eng.step_auto(s, action)` so single-action forced steps are skipped automatically.
* After the learner (`seat = me`) takes action `a_t`, Collector continues stepping the opponent via `opponent.select_actions(...)` + `eng.step_auto(...)` and accumulates intermediate rewards until `eng.current_player(s) == me` again or `eng.is_over(s)` becomes `True`.
* Observations are ego-centric via `encode_baseline(s, me, groups=cfg.obs_groups)` so one policy plays both seats seamlessly.

```python
from dataclasses import dataclass
import numpy as np


@dataclass
class LearnerTransition:
    obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_t, me)
    action_mask: np.ndarray  # shape: (50,), bool — eng.legal_mask(s_t)
    action: int  # scalar in [0, 49] chosen by learner at t
    log_prob: float  # log pi_old(action | obs) under masked distribution
    value: float  # V_old(obs) predicted at decision t
    reward: (
        float  # accumulated reward from t until learner's next decision (or game end)
    )
    terminated: bool  # True when eng.is_over(s_{t+1}) is True
    truncated: bool  # True only if externally cut off before eng.is_over(s_{t+1})
    next_obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_{t+1}, me)
    next_action_mask: (
        np.ndarray
    )  # shape: (50,), bool — eng.legal_mask(s_{t+1}) (all False if over)
```

---

## 2. Rollout Batch
* **Owner:** Collector (`#18`) with GAE (`#20`)
* **Provides:** Collector $\rightarrow$ GAE $\rightarrow$ PPO Update

### Implemented as
Time-major `(M, N, ...)` tensors (`M = num_steps`, `N = num_envs`) during GAE computation, flattened to `(M * N, ...)` when slicing shuffled minibatches in the PPO update:

```python
from dataclasses import dataclass
import torch


@dataclass
class RolloutBatch:
    # Populated by Collector (#18) — shape (M, N, ...)
    obs: torch.Tensor  # (M, N, D), float32
    action_masks: torch.Tensor  # (M, N, 50), bool
    actions: torch.Tensor  # (M, N), int64
    log_probs: torch.Tensor  # (M, N), float32
    rewards: torch.Tensor  # (M, N), float32
    terminated: torch.Tensor  # (M, N), bool
    truncated: torch.Tensor  # (M, N), bool
    values: torch.Tensor  # (M, N), float32

    # Bootstrap state after step M-1 — shape (N, ...)
    next_obs: torch.Tensor  # (N, D), float32
    next_terminated: torch.Tensor  # (N,), bool
    next_truncated: torch.Tensor  # (N,), bool

    # Populated by GAE (#20) — shape (M, N)
    advantages: torch.Tensor | None = (
        None  # (M, N), float32 (normalized per minibatch in Update)
    )
    returns: torch.Tensor | None = None  # (M, N), float32 (advantages + values)
```

---

## 3. Policy
* **Owner:** Network (`#19`) with Update (`#21`)
* **Provides:** Network $\rightarrow$ Collector & PPO Update

> **TODO (`#19`, `#21`):** Confirm logit-level invalid action masking (`logits.masked_fill(~action_mask, -1e9)`, matching `engine/README.md`) before `Categorical`, and confirm separate actor/critic MLPs with orthogonal initialization (`sqrt(2)` hidden gain, `0.01` actor head gain, `1.0` critic head gain).

### Suggested Default
A PyTorch `nn.Module` implementing `ActorCriticPolicy` over the 50-action space (`num_actions = 50`):

```python
from typing import Protocol
import torch


class ActorCriticPolicy(Protocol):
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns state value V(s), shape (B,), float32."""
        ...

    def act(
        self,
        obs: torch.Tensor,  # (B, D), float32
        action_mask: torch.Tensor,  # (B, 50), bool
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Masks invalid logits with -1e9 and samples (or argmaxes) a legal action.
        Returns:
            actions:   (B,), int64
            log_probs: (B,), float32
            entropy:   (B,), float32
            values:    (B,), float32
        """
        ...

    def evaluate_actions(
        self,
        obs: torch.Tensor,  # (B, D), float32
        action_mask: torch.Tensor,  # (B, 50), bool
        actions: torch.Tensor,  # (B,), int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Scores previously taken actions under current parameters.
        Returns:
            log_probs: (B,), float32
            entropy:   (B,), float32
            values:    (B,), float32
        """
        ...
```

---

## 4. Reward
* **Owner:** Reward / GAE (`#20`)
* **Provides:** Reward Function $\rightarrow$ Collector $\rightarrow$ GAE

### Reward per rank (2–4 players)
* **Roadmap:** Multiplayer design [#41](https://github.com/resteqs/Slopoly/issues/41) · Rank reward [#44](https://github.com/resteqs/Slopoly/issues/44)

Use **Option B (linear rank reward)** as the baseline. Each place gained is worth the same
amount within a game, so the learner benefits from improving its finish even when it loses.
Use the starting player count to select the column. Award the outcome once per player when
their rank is settled. All other steps give zero.

| Place | 2 players | 3 players | 4 players |
|---|---:|---:|---:|
| 1st | +1 | +1 | +1 |
| 2nd | −1 | 0 | +1/3 |
| 3rd | — | −1 | −1/3 |
| 4th | — | — | −1 |

Rewards sum to zero across the table for each player count. This keeps the average outcome
at zero, although PPO does not require it. A positive reward for second place in a four-player
game may favour consistent finishes over risky attempts to win.

### Proposed reward ablation (4 players)
* **Roadmap:** Ablation [#51](https://github.com/resteqs/Slopoly/issues/51) · Evaluation v2 [#45](https://github.com/resteqs/Slopoly/issues/45)

Train a separate policy for each reward scheme to test how much weight to give winning.

| Scheme | 1st | 2nd | 3rd | 4th | What it rewards |
|---|---:|---:|---:|---:|---|
| A — Win-based | +1 | −1/3 | −1/3 | −1/3 | Only winning improves the outcome |
| B — Linear rank (baseline) | +1 | +1/3 | −1/3 | −1 | Equal gains for each place |
| C — Extra weight on winning | +1 | 0 | −0.5 | −1 | Moving from second to first is worth twice any other one-place gain |

Vary only the reward values. Use the same training budget, seeds, opponents, rules and PPO
settings across runs. Rotate seats evenly and use the same evaluation seeds for each scheme.

- **Win rate** — Report the fraction of games won against each fixed opponent lineup.
- **Sample efficiency** — Compare win rates at equal numbers of learner decisions during training.
- **Training stability** — Report the spread of win rates across training seeds at each evaluation.
- **Generalization** — Evaluate final policies against opponent strategies excluded from training and checkpoint selection.

### Current two-player implementation (v1)
1. **Reward signature** (`slopoly_rl/reward.py`). The collector calls it once per engine step, for the learner's and the opponent's steps, and sums the results into the row's reward. New rewards (net worth, personalities) only need a new function with this signature; GAE does not change.
   ```python
   def compute_reward(
       prev_state: "State",
       action: int,
       events: list[dict],
       next_state: "State",
       me: int,
       eng: "Engine",
   ) -> float: ...
   ```
2. **v1 signal:** sparse outcome only. `+1.0` when the opponent goes bankrupt, `-1.0` when the learner does (`game_over` event with reason `"bankruptcy"`), `0.0` for every other step.
3. **Turn limit = draw:** a game cut off at `rules.max_rounds` (`game_over` reason `"turn_limit"`) gives `0.0` to both seats, even though the engine still sets `s.winner` by net worth. It is a real end of the game, so the collector sets `terminated = eng.is_over(s)`. Nothing in v1 truncates (abandons a game that would have gone on), so `truncated` is always `False` and GAE ignores it.
4. **GAE** (`slopoly_rl/gae.py`):
   ```python
   def compute_gae(
       rewards: torch.Tensor,  # (M, N) batch.rewards
       values: torch.Tensor,  # (M, N) batch.values
       terminated: torch.Tensor,  # (M, N) batch.terminated
       last_values: torch.Tensor,  # (N,)   policy.get_value(batch.next_obs), under no_grad
       gamma: float,
       gae_lambda: float,
   ) -> tuple[torch.Tensor, torch.Tensor]: ...  # (advantages, returns), both (M, N)
   ```
   The value of the next state is `values[t + 1]`, and `last_values` for the last row. Where `terminated[t]` is set, neither the next value nor the next row's advantage is used, because the row below is a new game. Advantages are returned raw; the PPO update normalises them per minibatch.

---

## 5. Player
* **Owner:** Evaluation (`#22`) (Complete)
* **Provides:** Agents (Random, Scripted, Frozen Checkpoint, Learner) $\rightarrow$ Collector & Arena

Confirmed contract:
- `select_actions` always takes batched `(B, D)` `float32` observations and `(B, 50)` `bool` legal masks and returns `(B,)` `int64` legal action indices (`action_mask[b, actions[b]] == True` for every `b`), sharing one vectorized path across both self-play rollouts (`#18`) and head-to-head evaluation (`#22`).
- Random and pure-mask scripted baselines (`#22`), frozen checkpoints, and the active learner all conform to this single protocol.
- Stateless bots/policies implement `reset(env_indices)` as a no-op; stateful players (e.g., future recurrent policies or per-env RNGs) reset only the given `env_indices` (or all envs when `None`).

```python
from typing import Protocol
import numpy as np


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
```

---

## 6. Config
* **Owner:** `#17` (Complete)
* **Provides:** Single immutable source of truth for exact run reproducibility, engine rules, and PPO hyperparameters.

```python
from dataclasses import dataclass, field
import random
import subprocess
import numpy as np
import torch


def _current_git_commit() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", True


@dataclass(frozen=True)
class RunConfig:
    # --- Reproducibility & Provenance ---
    run_name: str = "monopoly_ppo_v1"
    seed: int = 42
    torch_deterministic: bool = True
    git_commit: str = field(default_factory=lambda: _current_git_commit()[0])
    git_dirty: bool = field(default_factory=lambda: _current_git_commit()[1])
    engine_version: str = "0.1.0"

    # --- Monopoly Engine & Observation ---
    num_actions: int = 50
    max_rounds: int = 200  # Game ends at max_rounds * 2 player turns
    auto_single_action: bool = True  # Engine auto-steps forced actions
    obs_groups: tuple[str, ...] = ("core", "bank", "exposure")
    hidden_dim: int = 256  # MLP width for separate actor/critic

    # --- Vectorized Rollout (Detail #1) ---
    num_envs: int = 8  # N parallel Engine instances
    num_steps: int = 128  # M learner decisions per env per rollout
    total_timesteps: int = 1_000_000

    # --- Core PPO Hyperparameters (Details #2–#13) ---
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True  # Detail #4: linear decay to 0
    gamma: float = 0.99  # Detail #5: discount factor
    gae_lambda: float = 0.95  # Detail #5: GAE lambda
    num_minibatches: int = 4  # Detail #6: minibatch size = (N * M) // 4
    update_epochs: int = 4  # Detail #6: K epochs per rollout
    norm_adv: bool = True  # Detail #7: per-minibatch advantage norm
    clip_coef: float = 0.2  # Detail #8: surrogate clip epsilon
    clip_vloss: bool = True  # Detail #9: clipped value function loss
    ent_coef: float = 0.01  # Detail #10: entropy coefficient c_2
    vf_coef: float = 0.5  # Detail #10: value loss coefficient c_1
    max_grad_norm: float = 0.5  # Detail #11: global L2 grad norm clip
    adam_eps: float = 1e-5  # Detail #3: Adam epsilon
    target_kl: float | None = None  # Detail #12: optional KL early-stop

    # --- Evaluation ---
    eval_interval_updates: int = 25
    eval_episodes: int = 100  # 50 games as seat 0 + 50 games as seat 1
    eval_games: int = 1_000  # full offline evaluation (500 as seat 0 + 500 as seat 1)
    eval_seed: int = 100_042  # fixed base seed for standalone evaluation harness

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size

    def env_seeds(self) -> list[int]:
        """Distinct per-environment PCG64 seeds derived from master seed."""
        return [self.seed + i for i in range(self.num_envs)]

    def eval_seeds(self) -> list[int]:
        """Disjoint deterministic seed range for evaluation games."""
        return [self.seed + 100_000 + i for i in range(self.eval_episodes)]


def seed_everything(cfg: RunConfig) -> None:
    """Call once at entrypoint startup before creating engines or networks."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic
```