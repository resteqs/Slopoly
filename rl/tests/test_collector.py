"""Public-interface tests for RolloutCollector (#18)."""

import numpy as np
import torch

from slopoly_rl.collector import RolloutBatch, RolloutCollector
from slopoly_rl.config import RunConfig


class _FirstLegalPolicy:
    """Deterministic stub policy that picks the lowest-index legal action."""

    def __init__(self) -> None:
        self.grad_enabled_during_act: list[bool] = []

    def act(
        self, obs: torch.Tensor, action_mask: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.grad_enabled_during_act.append(torch.is_grad_enabled())
        b = obs.shape[0]
        actions = action_mask.to(torch.int64).argmax(dim=-1)
        log_probs = torch.full((b,), -0.5, dtype=torch.float32)
        entropy = torch.zeros((b,), dtype=torch.float32)
        values = torch.full((b,), 1.25, dtype=torch.float32)
        return actions, log_probs, entropy, values


class _FirstLegalOpponent:
    """Deterministic stub opponent implementing the Player protocol."""

    name = "first_legal"

    def __init__(self) -> None:
        self.reset_calls: list[list[int] | None] = []

    def reset(self, env_indices: list[int] | None = None) -> None:
        self.reset_calls.append(env_indices)

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        assert obs.ndim == 2 and action_mask.ndim == 2
        assert action_mask.shape[1] == 50
        return np.argmax(action_mask, axis=-1).astype(np.int64)


def _zero_reward(prev_state, action, events, next_state, me, eng) -> float:
    return 0.0


def test_rollout_batch_shapes_dtypes_and_legal_actions():
    cfg = RunConfig(num_envs=3, num_steps=4, max_rounds=10, seed=7)
    collector = RolloutCollector(cfg, reward_fn=_zero_reward)
    policy = _FirstLegalPolicy()
    opponent = _FirstLegalOpponent()

    batch = collector.collect(policy, opponent)

    assert isinstance(batch, RolloutBatch)
    m, n = cfg.num_steps, cfg.num_envs
    d = batch.obs.shape[-1]
    assert d > 0

    assert batch.obs.shape == (m, n, d) and batch.obs.dtype == torch.float32
    assert (
        batch.action_masks.shape == (m, n, 50)
        and batch.action_masks.dtype == torch.bool
    )
    assert batch.actions.shape == (m, n) and batch.actions.dtype == torch.int64
    assert batch.log_probs.shape == (m, n) and batch.log_probs.dtype == torch.float32
    assert batch.rewards.shape == (m, n) and batch.rewards.dtype == torch.float32
    assert batch.terminated.shape == (m, n) and batch.terminated.dtype == torch.bool
    assert batch.truncated.shape == (m, n) and batch.truncated.dtype == torch.bool
    assert batch.values.shape == (m, n) and batch.values.dtype == torch.float32

    assert batch.next_obs.shape == (n, d) and batch.next_obs.dtype == torch.float32
    assert (
        batch.next_terminated.shape == (n,)
        and batch.next_terminated.dtype == torch.bool
    )
    assert (
        batch.next_truncated.shape == (n,) and batch.next_truncated.dtype == torch.bool
    )
    assert batch.advantages is None and batch.returns is None

    assert not batch.truncated.any()
    assert not batch.next_truncated.any()

    # Every recorded action must be legal under its corresponding action mask
    chosen_legal = batch.action_masks.gather(-1, batch.actions.unsqueeze(-1)).squeeze(
        -1
    )
    assert chosen_legal.all()


def test_reward_accumulates_across_opponent_turns_and_uses_no_grad():
    cfg = RunConfig(num_envs=2, num_steps=6, max_rounds=50, seed=11)
    step_calls = 0

    def count_step_reward(prev_state, action, events, next_state, me, eng) -> float:
        nonlocal step_calls
        assert prev_state is not next_state
        step_calls += 1
        return 1.0

    collector = RolloutCollector(cfg, reward_fn=count_step_reward)
    policy = _FirstLegalPolicy()
    opponent = _FirstLegalOpponent()

    batch = collector.collect(policy, opponent)

    assert policy.grad_enabled_during_act == [False] * cfg.num_steps
    # Every learner + opponent step_auto during the rollout must be summed into batch.rewards
    assert batch.rewards.sum().item() == float(step_calls)
    # At least one step should include opponent turns (> 1.0 reward)
    assert (batch.rewards >= 1.0).all()
    assert (batch.rewards > 1.0).any()


def test_episode_termination_auto_reset_and_next_terminated_boundary():
    cfg = RunConfig(num_envs=2, num_steps=6, max_rounds=1, seed=123)
    collector = RolloutCollector(cfg, reward_fn=_zero_reward)
    policy = _FirstLegalPolicy()
    opponent = _FirstLegalOpponent()

    batch = collector.collect(policy, opponent)

    # With max_rounds=1, multiple games finish and auto-reset within 6 steps
    assert batch.terminated.any()
    assert len(opponent.reset_calls) == int(batch.terminated.sum().item())
    assert torch.equal(batch.next_terminated, batch.terminated[-1])


def test_collect_continues_and_is_deterministic_from_seed():
    cfg = RunConfig(num_envs=2, num_steps=4, max_rounds=10, seed=42)
    c1 = RolloutCollector(cfg, reward_fn=_zero_reward)
    c2 = RolloutCollector(cfg, reward_fn=_zero_reward)

    b1_a = c1.collect(_FirstLegalPolicy(), _FirstLegalOpponent())
    b1_b = c1.collect(_FirstLegalPolicy(), _FirstLegalOpponent())
    b2_a = c2.collect(_FirstLegalPolicy(), _FirstLegalOpponent())
    b2_b = c2.collect(_FirstLegalPolicy(), _FirstLegalOpponent())

    for a, b in [(b1_a, b2_a), (b1_b, b2_b)]:
        assert torch.equal(a.obs, b.obs)
        assert torch.equal(a.actions, b.actions)
        assert torch.equal(a.rewards, b.rewards)
        assert torch.equal(a.terminated, b.terminated)
        assert torch.equal(a.next_obs, b.next_obs)
        assert torch.equal(a.next_terminated, b.next_terminated)
