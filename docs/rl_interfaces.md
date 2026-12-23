# RL Pipeline Interfaces

> **Status:** All v1 (2-player) pipeline interfaces (`#17`–`#24`) are implemented in `rl/slopoly_rl/`. The v2 (2–4 player) observation, transition, seat-assignment, rank-reward, and auction designs (`#41`) are specified below alongside the current v1 contracts.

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

| # | Section | What it settles | Module(s) | Status |
|---|---|---|---|---|
| — | **Observation (N players)** | Relative turn ordering, 4-slot padding, and checkpoint compatibility for 2–4 players | `engine/monopoly/encode.py` (`#41`, `#42`) | Design (v2) |
| — | **Auctions (v2)** | Bidding order, discrete raise actions, auto-drop, and engine contract impact | `engine/monopoly/` + `encode.py` (`#41`) | Design (v2) |
| 1 | **Learner transition** | How multi-decision turns, forced steps (`step_auto`), opponent turns, seat assignment, and elimination/game end collapse into one step | `slopoly_rl/collector.py` (`#18`), `probes.py` (`#23`) | Implemented (v1) · Design (v2) |
| 2 | **Rollout batch** | Tensor shapes, dtypes, and devices handed from Collector to GAE and PPO Update | `slopoly_rl/collector.py` (`#18`), `gae.py` (`#20`) | Implemented (v1) |
| 3 | **Policy** | Masked actor-critic interface (`act`, `evaluate_actions`, `get_value`) and PPO update step | `slopoly_rl/network.py` (`#19`), `ppo.py` (`#21`) | Implemented (v1) |
| 4 | **Reward** | Reward function signature/signal, GAE, and v2 multiplayer rank rewards | `slopoly_rl/reward.py`, `gae.py` (`#20`, `#44`) | Implemented (v1) · Design (v2) |
| 5 | **Player** | Unified batched agent protocol for bots, checkpoints, and the learner, plus evaluation harness | `slopoly_rl/players.py`, `evaluation.py` (`#22`) | Implemented (v1) |
| 6 | **Config** | Immutable reproducibility config (seeds, git/engine provenance, rules, PPO hyperparameters) | `slopoly_rl/config.py` (`#17`) | Implemented (v1) |

---

## Observation (N players)

### Player ordering

The observation puts the acting player (`me`) first, then lists opponents in **relative turn order**.
For example, with four players and `me` in seat 2, the order is `[me, 3, 0, 1]`.
Each slot has the same meaning from any seat, so the policy can reuse what it learns about the opponent who plays next without having to learn each seating arrangement separately.

Relative ordering does not guarantee **permutation invariance**. Turn order can matter tactically in Monopoly, e.g the next opponent may buy the last available street in a colour group before other players can act. If we want the policy to make the same prediction regardless of how opponents are listed, we can use [Deep Sets](https://arxiv.org/abs/1703.06114) and include each opponent's relative turn position as a feature so the policy still knows who moves next.

### Player slots and padding

Always reserve four slots (`me` and three opponents) so the policy receives the same input size for 2–4 players. Fill the first `n_players` slots in relative seat order and pad the rest. Keep bankrupt players in their original relative slots so the remaining opponents and their property ownership channels stay aligned. The next opponent in turn order is the first active opponent after `me`.

Each slot has an `active` flag. Set it to `1` for a player still in the game, even if they have zero cash. For unused or bankrupt slots, set `active` and all other player features to `0`, including the entire position vector. This prevents padding from looking like a player on 'Los' and hides any cash left in the engine state after bankruptcy.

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

## Auctions (v2)

* **Roadmap:** Multiplayer design [#41](https://github.com/resteqs/Slopoly/issues/41) · toggled via `RulesConfig(auctions=True)`

### Rules and bidding order

* **Trigger & eligibility:** Whenever a player lands on an unowned property and declines to buy it at list price (including when `cash < price`), an auction starts immediately. All active (non-bankrupt) players may participate, **including the player who declined**.
* **Bidding order:** Fixed clockwise order matching the regular turn order, starting with the first active player **after** the player who declined.
* **Starting price & discrete action space:** Bidding starts from `current_bid = 0` with a minimum opening bid of `10`. Four discrete actions extend the v1 action space (`50` → `54` when `rules.auctions = True`):
  * `AUCTION_DROP` — withdraw from the current auction (cannot re-enter).
  * `AUCTION_BID_10` (`+10`) — raise `current_bid` by `10` (opens bidding at `10` when `current_bid == 0`).
  * `AUCTION_BID_50` (`+50`) — raise `current_bid` by `50`.
  * `AUCTION_BID_100` (`+100`) — raise `current_bid` by `100`.
* **Legal masking & auto-drop:** A raise `+k` is **illegal** if `cash < current_bid + k` (the player has not enough cash). When a player cannot afford the minimum raise, only `AUCTION_DROP` is legal; with `rules.auto_single_action = True`, the engine drops them automatically.
* **Termination:**
  * If all active players drop before any bid is placed, the property remains unowned (with the bank).
  * Once at least one bid is placed and all other participating players have dropped, the remaining highest bidder wins immediately, pays `current_bid` to the bank, and receives the property. (If all other players drop before the last remaining player has acted, that player still gets one decision to drop or place an opening bid.)

> **Contract note (`docs/game_state.md`):** Implementing auctions changes the engine/RL/viewer contract in [game_state.md](game_state.md). It requires a new `AUCTION` phase, auction state fields (`current_bid`, `highest_bidder`, per-seat `dropped` mask, `auction_space`), extended `ActionSpace(rules)` indices, new replay event types, a `schema`/`engine_version` bump, and auction features in the observation encoder so the policy can observe the current bid and active bidders.

---

## 1. Learner Transition

* **Owner:** Collector (`#18`) · **Module:** `slopoly_rl/collector.py` (reused by `slopoly_rl/probes.py`, `#23`)
* **Provides:** Collector $\rightarrow$ Rollout Batch

### Multiplayer design (v2)

* **Roadmap:** Multiplayer design [#41](https://github.com/resteqs/Slopoly/issues/41)

#### Multiplayer learner transition

* The transition boundary stays the same as v1: all actions taken by all opponents between two learner decisions collapse into one `LearnerTransition`, accumulating any reward earned by `me` during those steps.
* **Early termination on learner bankruptcy:** In 3–4 player games, if `me` goes bankrupt before `eng.is_over(s)` becomes `True`, `me`'s placement and rank reward are already settled and independent of how the remaining opponents finish. The collector therefore sets `terminated = eng.is_over(s) or bool(s.bankrupt[me])` and resets the environment immediately without simulating the remaining turns.
* **Multiple opponents:** Rather than assuming a single opponent (`opp_seat = 1 - me`), the collector steps whichever opponent seat `eng.current_player(s)` is active, computing an ego-centric observation `encode(s, current_player)` for that seat. It supports both a shared opponent policy and heterogeneous opponent lineups across the remaining seats.

#### Seat assignment

* **Training:** On every reset, sample `me` uniformly from `range(n_players)`. Also shuffle/sample the opponents assigned to the remaining seats across episodes (e.g. mixing opponent lineups such as three `BuyOnly` bots or three past learner checkpoints) so relative opponent slots do not correlate with a fixed opponent identity.
* **Evaluation:** Generalize v1 seat alternation (`eval_games % 2 == 0`) to `eval_games % n_players == 0` with `me = game_idx % n_players` over paired seeds so every seat is evaluated evenly.
* **Table size (`n_players`):** Keep `n_players` fixed per run in `RunConfig` for v2. *Note:* a policy trained with a fixed `n_players` will not automatically generalize to arbitrary table sizes; training a single policy for any 2–4 player count requires sampling `n_players` per episode.

### Implemented as (v1)

* `RolloutCollector` owns one `monopoly.Engine(rules)` per environment (`N = cfg.num_envs`), seeded from `np.random.SeedSequence(cfg.seed).spawn(N)`, and calls `eng.reset_auto(seed)` / `eng.step_auto(s, action)` so single-action forced steps are skipped automatically.
* On each game start/reset, the learner's seat (`me`) is sampled uniformly from `range(n_seats)` (`n_seats = 2` for 2-player Monopoly). Observations are ego-centric via `encode_baseline(s, me, cfg.obs_groups, cfg.max_rounds)` so one policy plays all seats seamlessly.
* After the learner (`seat = me`) takes action `a_t`, Collector continues stepping the opponent via `opponent.select_actions(...)` + `eng.step_auto(...)` and accumulates intermediate rewards until `eng.current_player(s) == me` again or `eng.is_over(s)` becomes `True`. When a game finishes, Collector calls `opponent.reset([i])` and resets that environment immediately.
* Optional `env_factory`, `encode`, and `n_seats` constructor arguments allow swapping Monopoly for single-seat probe environments (`slopoly_rl/probes.py`, via `collector_kwargs(...)`).
* `LearnerTransition` defines the single-step transition schema; at runtime `RolloutCollector.collect(policy, opponent)` writes transitions directly into the pre-allocated `RolloutBatch` tensors.

```python
from dataclasses import dataclass
import numpy as np


@dataclass
class LearnerTransition:
    obs: np.ndarray               # (D,), float32 — encode_baseline(s_t, me)
    action_mask: np.ndarray       # (50,), bool — eng.legal_mask(s_t)
    action: int                   # scalar in [0, 49] chosen by learner at t
    log_prob: float               # log pi_old(action | obs) under masked distribution
    value: float                  # V_old(obs) predicted at decision t
    reward: float                 # accumulated reward from t until learner's next decision (or game end)
    terminated: bool              # True when eng.is_over(s_{t+1}) is True
    truncated: bool               # True only if externally cut off before eng.is_over(s_{t+1})
    next_obs: np.ndarray          # (D,), float32 — encode_baseline(s_{t+1}, me)
    next_action_mask: np.ndarray  # (50,), bool — eng.legal_mask(s_{t+1}) (all False if over)
```

```python
class RolloutCollector:
    def __init__(
        self,
        cfg: RunConfig,
        reward_fn,
        env_factory=None,
        encode=None,
        n_seats: int = 2,
    ): ...

    def collect(self, policy, opponent) -> RolloutBatch: ...
```

---

## 2. Rollout Batch

* **Owner:** Collector (`#18`) with GAE (`#20`) · **Module:** `slopoly_rl/collector.py`
* **Provides:** Collector $\rightarrow$ GAE $\rightarrow$ PPO Update

### Implemented as

Time-major `(M, N, ...)` CPU tensors (`M = cfg.num_steps`, `N = cfg.num_envs`) produced by `RolloutCollector.collect`. The training loop (`slopoly_rl/train.py`) bootstraps `last_values = policy.get_value(batch.next_obs.to(device)).cpu()` under `torch.no_grad()`, calls `compute_gae(...)` to populate `batch.advantages` and `batch.returns`, and hands the batch to `ppo_update(...)`, which moves it to `device` and flattens `(M, N, ...)` to `(M * N, ...)` for shuffled minibatch epochs.

```python
from dataclasses import dataclass
import torch


@dataclass
class RolloutBatch:
    # Populated by Collector (#18) — shape (M, N, ...)
    obs: torch.Tensor             # (M, N, D), float32
    action_masks: torch.Tensor    # (M, N, 50), bool
    actions: torch.Tensor         # (M, N), int64
    log_probs: torch.Tensor       # (M, N), float32
    rewards: torch.Tensor         # (M, N), float32
    terminated: torch.Tensor      # (M, N), bool
    truncated: torch.Tensor       # (M, N), bool
    values: torch.Tensor          # (M, N), float32

    # Bootstrap state after step M-1 — shape (N, ...)
    next_obs: torch.Tensor        # (N, D), float32
    next_terminated: torch.Tensor # (N,), bool — equals terminated[M - 1]
    next_truncated: torch.Tensor  # (N,), bool

    # Populated by GAE (#20) — shape (M, N)
    advantages: torch.Tensor | None = None  # (M, N), float32 (normalized per minibatch in Update)
    returns: torch.Tensor | None = None     # (M, N), float32 (advantages + values)
```

---

## 3. Policy

* **Owner:** Network (`#19`) with Update (`#21`) · **Modules:** `slopoly_rl/network.py`, `slopoly_rl/ppo.py`
* **Provides:** Network $\rightarrow$ Collector & PPO Update

### Implemented as

`ActorCritic(obs_dim, num_actions=50, hidden_dim=256)` (`slopoly_rl/network.py`) is a PyTorch `nn.Module` with:
* Separate actor and critic 2-hidden-layer `Tanh` MLPs (`obs_dim → hidden_dim → hidden_dim → out`).
* Orthogonal weight initialization (`layer_init`) with `sqrt(2)` hidden gain, `0.01` actor head gain, `1.0` critic head gain, and `0.0` constant bias.
* Logit-level invalid action masking (`MASK_VALUE = -1e9`, `logits.masked_fill(~legal_action_mask, MASK_VALUE)`) before constructing `torch.distributions.Categorical(logits=...)`.
* `act(...)` does not wrap itself in `torch.no_grad()`; callers (`RolloutCollector`, `PolicyPlayer`) run it inside `with torch.no_grad():`.

```python
from typing import Protocol
import torch


class ActorCriticPolicy(Protocol):
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns state value V(s), shape (B,), float32."""
        ...

    def act(
        self,
        obs: torch.Tensor,          # (B, D), float32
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
        obs: torch.Tensor,          # (B, D), float32
        action_mask: torch.Tensor,  # (B, 50), bool
        actions: torch.Tensor,      # (B,), int64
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

### PPO update (`slopoly_rl/ppo.py`)

```python
def ppo_update(
    policy: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    cfg: RunConfig,
    device: torch.device,
) -> dict[str, float]: ...
```

Runs `cfg.update_epochs` shuffled epochs of size `cfg.minibatch_size` with optional per-minibatch advantage normalization (`cfg.norm_adv`), clipped surrogate loss (`cfg.clip_coef`), optional clipped value loss (`cfg.clip_vloss`), entropy bonus (`cfg.ent_coef`), global gradient norm clipping (`cfg.max_grad_norm`), and optional KL early-stopping (`cfg.target_kl`, k3 estimator). Returns averaged diagnostics:
`policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `explained_variance`.

---

## 4. Reward

* **Owner:** Reward / GAE (`#20`) · **Modules:** `slopoly_rl/reward.py`, `slopoly_rl/gae.py`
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

### Bankruptcy and turn-limit ranking (2-4 players)

* **Bankruptcy:** Going bankrupt does not carry a fixed `-1` penalty; the learner simply receives the rank reward from the table above for the place achieved when eliminated (determined by how many players are still active at that moment).
* **Ties & simultaneous bankruptcy:** If two or more players go bankrupt on the same step (e.g. a collect-from-each-player card) or tie on `net_worth` at the turn limit, they share those places and each receives the **average** of the tied rank rewards.
* **Turn-limit finish (`reason == "turn_limit"`):**
  * **Baseline:** Rank the remaining non-bankrupt players by `net_worth` into the unfilled places and award the corresponding rank rewards (averaging ties).
  * **Ablation option:** Test replacing surviving players' turn-limit reward with a fixed value (e.g. `0.0` or a penalty to discourage overly long games). Any fixed turn-limit penalty must be **no lower than the lowest reward achievable by finishing a game normally** (and should be checked against the rank table so surviving to the turn limit is not rewarded worse than an earlier bankruptcy rank).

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
       prev_state: State,
       action: int,
       events: list[dict],
       next_state: State,
       me: int,
       eng: Engine,
   ) -> float: ...
   ```
2. **v1 signal:** sparse outcome only. `+1.0` when the opponent goes bankrupt, `-1.0` when the learner does (`game_over` event with reason `"bankruptcy"`), `0.0` for every other step.
3. **Turn limit = draw:** a game cut off at `rules.max_rounds` (`game_over` reason `"turn_limit"`) gives `0.0` to both seats, even though the engine still sets `s.winner` by net worth. It is a real end of the game, so the collector sets `terminated = eng.is_over(s)`. Nothing in v1 truncates (abandons a game that would have gone on), so `truncated` is always `False` and GAE ignores it.
4. **GAE** (`slopoly_rl/gae.py`):
   ```python
   def compute_gae(
       rewards: torch.Tensor,      # (M, N) batch.rewards
       values: torch.Tensor,       # (M, N) batch.values
       terminated: torch.Tensor,   # (M, N) batch.terminated
       last_values: torch.Tensor,  # (N,)   policy.get_value(batch.next_obs), under no_grad
       gamma: float,
       gae_lambda: float,
   ) -> tuple[torch.Tensor, torch.Tensor]: ...  # (advantages, returns), both (M, N)
   ```
   The value of the next state is `values[t + 1]`, and `last_values` for the last row. Where `terminated[t]` is set, neither the next value nor the next row's advantage is used, because the row below is a new game. Advantages are returned raw; the PPO update normalises them per minibatch.

---

## 5. Player

* **Owner:** Evaluation (`#22`) · **Modules:** `slopoly_rl/players.py`, `slopoly_rl/evaluation.py`
* **Provides:** Agents (Random, Scripted, Frozen Checkpoint, Learner) $\rightarrow$ Collector & Arena

### Implemented as

* `select_actions` always takes batched `(B, D)` `float32` observations and `(B, 50)` `bool` legal masks and returns `(B,)` `int64` legal action indices (`action_mask[b, actions[b]] == True` for every `b`), sharing one vectorized path across both rollouts (`#18`) and head-to-head evaluation (`#22`).
* Concrete implementations in `slopoly_rl/players.py`: `RandomPlayer`, `BuyOnlyPlayer`, `BuyAndBuildPlayer`, and `PolicyPlayer` (wraps any `ActorCriticPolicy`, `deterministic=True` by default). Single-seat probes use `NoOpponent` (`slopoly_rl/probes.py`).
* Stateless bots/policies implement `reset(env_indices)` as a no-op; stateful players reset only the given `env_indices` (or all envs when `None`).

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
        obs: np.ndarray,          # (B, D), float32
        action_mask: np.ndarray,  # (B, 50), bool
    ) -> np.ndarray:  # (B,), int64 — guaranteed legal (action_mask[b, a[b]] is True)
        ...
```

### Evaluation harness (`slopoly_rl/evaluation.py`)

* `evaluate_matchup(player, opponent, seeds, rules=None, obs_groups=("core", "bank", "exposure")) -> EvalResult` plays alternating seats (`game_idx % 2`) and returns an `EvalResult` (`opponent`, `n_games`, `wins`, `losses`, `draws`, `win_rate`, `draw_rate`, `ci_low`, `ci_high`, `turn_limit_rate`, `mean_game_length`, `mean_net_worth`) using 95% Wilson score confidence intervals (`win_rate_ci`).
* `evaluate_against_baselines(player, *, n_games=1000, base_seed=100_042, baseline_seed=0, rules=None, obs_groups=...) -> list[EvalResult]` evaluates against `default_baselines()` (`RandomPlayer`, `BuyOnlyPlayer`, `BuyAndBuildPlayer`) over `default_eval_seeds(...)` (must be positive and even). `format_eval_table(player_name, results)` renders the summary table.

---

## 6. Config

* **Owner:** `#17` · **Module:** `slopoly_rl/config.py`
* **Provides:** Single immutable source of truth for exact run reproducibility, engine rules, and PPO hyperparameters.

### Implemented as

```python
from dataclasses import dataclass, field
import random
import subprocess
import numpy as np
from monopoly import ENGINE_VERSION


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
    engine_version: str = ENGINE_VERSION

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

    def __post_init__(self) -> None:
        if self.num_envs <= 0:
            raise ValueError("The number of parallel environments must be positive")
        if self.num_steps <= 0:
            raise ValueError("The number of update steps must be positive")
        if self.num_minibatches <= 0:
            raise ValueError("The number of minibatches must be positive")
        if self.total_timesteps <= 0:
            raise ValueError("The number of timesteps must be positive")
        if self.batch_size % self.num_minibatches != 0:
            raise ValueError("Batchsize must be divisible by number of minibatches")
        if self.eval_episodes % 2 != 0:
            raise ValueError("The number of eval episodes must be divisible by 2")
        if self.eval_games <= 0 or self.eval_games % 2 != 0:
            raise ValueError("eval_games must be a positive even integer")


def seed_everything(cfg: RunConfig) -> None:
    """Call once at entrypoint startup before creating engines or networks."""
    import torch

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic
```