"""Public-interface tests for RolloutCollector (#18).

Expected values come from docs/rl_interfaces.md (§1 Learner transition, §2 Rollout batch,
§4 Reward, §5 Player) and from the deterministic stubs below, never from collector internals.
"""

import numpy as np
import torch
from monopoly.encode import encode_baseline

from slopoly_rl.collector import RolloutBatch, RolloutCollector
from slopoly_rl.config import RunConfig

NUM_ACTIONS = 50
STUB_LOG_PROB = -0.5
STUB_VALUE = 1.25


# --------------------------------------------------------------------------- stubs
class _FirstLegalPolicy:
    """ActorCriticPolicy stub: lowest-index legal action, constant log_prob / value."""

    def __init__(self) -> None:
        self.grad_enabled: list[bool] = []
        self.batch_sizes: list[int] = []

    def act(self, obs, action_mask, deterministic: bool = False):
        self.grad_enabled.append(torch.is_grad_enabled())
        self.batch_sizes.append(obs.shape[0])
        b = obs.shape[0]
        actions = action_mask.to(torch.int64).argmax(dim=-1)
        log_probs = torch.full((b,), STUB_LOG_PROB, dtype=torch.float32)
        entropy = torch.zeros((b,), dtype=torch.float32)
        values = torch.full((b,), STUB_VALUE, dtype=torch.float32)
        return actions, log_probs, entropy, values


class _FirstLegalOpponent:
    """Player stub (§5): lowest-index legal action; records what it was shown."""

    name = "first_legal"

    def __init__(self) -> None:
        self.reset_calls: list[list[int] | None] = []
        self.seen_obs: list[np.ndarray] = []

    def reset(self, env_indices: list[int] | None = None) -> None:
        self.reset_calls.append(env_indices)

    def select_actions(self, obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
        assert obs.ndim == 2 and action_mask.shape == (obs.shape[0], NUM_ACTIONS)
        self.seen_obs.extend(o.copy() for o in obs)
        return np.argmax(action_mask, axis=-1).astype(np.int64)


class _RecordingReward:
    """reward_fn stub. Splits calls into learner steps and opponent steps by who acted
    in prev_state, and returns score(next_state, me, eng, is_learner)."""

    def __init__(self, score=lambda next_state, me, eng, is_learner: 0.0) -> None:
        self.score = score
        self.learner_calls: list[tuple] = []  # (prev_state, action, me, eng)
        self.opponent_calls: list[tuple] = []  # (prev_state, me)
        self.log: list[tuple] = []  # (eng, is_learner, prev_turn, next_turn, next_over)
        self.total = 0.0

    def __call__(self, prev_state, action, events, next_state, me, eng) -> float:
        assert me in (0, 1)
        assert prev_state is not next_state, (
            "prev_state must be a copy, not the live state"
        )
        is_learner = eng.current_player(prev_state) == me
        if is_learner:
            self.learner_calls.append((prev_state, action, me, eng))
        else:
            self.opponent_calls.append((prev_state, me))
        self.log.append(
            (
                eng,
                is_learner,
                int(prev_state.turn),
                int(next_state.turn),
                eng.is_over(next_state),
            )
        )
        r = float(self.score(next_state, me, eng, is_learner))
        self.total += r
        return r


def _terminal_reward(next_state, me, eng, is_learner) -> float:
    """Default signal from §4: +1 win / -1 loss / 0 draw or non-terminal, from `me`'s view."""
    if not eng.is_over(next_state):
        return 0.0
    if next_state.winner == me:
        return 1.0
    if next_state.winner == 1 - me:
        return -1.0
    return 0.0


# --------------------------------------------------------------------------- tests
def test_batch_contract_shapes_dtypes_and_policy_outputs():
    """§2 layout + the policy's outputs are stored as returned, under no_grad."""
    cfg = RunConfig(num_envs=3, num_steps=4, max_rounds=10, seed=7)
    collector = RolloutCollector(cfg, reward_fn=_RecordingReward())
    policy = _FirstLegalPolicy()

    batch = collector.collect(policy, _FirstLegalOpponent())

    assert isinstance(batch, RolloutBatch)
    m, n = cfg.num_steps, cfg.num_envs
    d = batch.obs.shape[-1]
    expected = {
        "obs": ((m, n, d), torch.float32),
        "action_masks": ((m, n, NUM_ACTIONS), torch.bool),
        "actions": ((m, n), torch.int64),
        "log_probs": ((m, n), torch.float32),
        "rewards": ((m, n), torch.float32),
        "terminated": ((m, n), torch.bool),
        "truncated": ((m, n), torch.bool),
        "values": ((m, n), torch.float32),
        "next_obs": ((n, d), torch.float32),
        "next_terminated": ((n,), torch.bool),
        "next_truncated": ((n,), torch.bool),
    }
    for field, (shape, dtype) in expected.items():
        t = getattr(batch, field)
        assert t.shape == shape, field
        assert t.dtype == dtype, field
    assert batch.advantages is None and batch.returns is None

    # One batched forward pass per step, over all N envs, without autograd
    assert policy.batch_sizes == [n] * m
    assert policy.grad_enabled == [False] * m
    assert torch.all(batch.log_probs == STUB_LOG_PROB)
    assert torch.all(batch.values == STUB_VALUE)

    # Monopoly v1 never truncates (§4)
    assert not batch.truncated.any() and not batch.next_truncated.any()

    # Every row is a real decision: never a finished game, and the action is legal
    assert batch.action_masks.any(dim=-1).all()
    chosen = batch.action_masks.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
    assert chosen.all()


def test_rows_align_with_learner_decisions_and_seat_perspective():
    """§1: row (t, i) holds obs/mask/action of the same learner decision, encoded
    ego-centrically for the learner; the opponent is shown its own perspective."""
    cfg = RunConfig(num_envs=2, num_steps=8, max_rounds=5, seed=3)
    reward = _RecordingReward()
    opponent = _FirstLegalOpponent()
    collector = RolloutCollector(cfg, reward_fn=reward)

    batch = collector.collect(_FirstLegalPolicy(), opponent)

    m, n = cfg.num_steps, cfg.num_envs
    # Exactly one learner step per row; collect steps env 0..N-1 inside each t
    assert len(reward.learner_calls) == m * n
    for k, (prev_state, action, me, eng) in enumerate(reward.learner_calls):
        t, i = divmod(k, n)
        expected_obs = encode_baseline(prev_state, me, cfg.obs_groups, cfg.max_rounds)
        assert np.array_equal(batch.obs[t, i].numpy(), expected_obs), (t, i)
        assert np.array_equal(
            batch.action_masks[t, i].numpy(), eng.legal_mask(prev_state)
        )
        assert batch.actions[t, i].item() == action

    # Opponent decisions are encoded from the opponent's seat (1 - me)
    assert reward.opponent_calls, "expected some opponent turns inside the rollout"
    for prev_state, me in reward.opponent_calls:
        expected = encode_baseline(prev_state, 1 - me, cfg.obs_groups, cfg.max_rounds)
        assert any(np.array_equal(expected, o) for o in opponent.seen_obs)


def test_reward_sums_one_learner_step_plus_opponent_steps_per_row():
    """§1: reward accumulates from the learner's decision until its next decision.
    Learner steps score 1, opponent steps score 1000, so every row must be 1 + 1000*k."""
    cfg = RunConfig(num_envs=2, num_steps=8, max_rounds=20, seed=11)
    reward = _RecordingReward(
        score=lambda next_state, me, eng, is_learner: 1.0 if is_learner else 1000.0
    )
    collector = RolloutCollector(cfg, reward_fn=reward)

    batch = collector.collect(_FirstLegalPolicy(), _FirstLegalOpponent())

    rows = batch.rewards.to(torch.int64)
    assert torch.all(rows % 1000 == 1), "each row must contain exactly one learner step"
    assert torch.any(rows > 1), "opponent turns must be folded into the learner's row"
    # Nothing dropped or double counted (opening moves after a reset score nothing)
    assert batch.rewards.sum().item() == reward.total


def test_episode_boundaries_terminal_reward_and_auto_reset():
    """§2/§4: terminal rewards land on terminated rows, a terminated row is followed by a
    fresh game, and next_terminated mirrors the last row."""
    cfg = RunConfig(num_envs=4, num_steps=16, max_rounds=3, seed=123)
    reward = _RecordingReward(score=_terminal_reward)
    opponent = _FirstLegalOpponent()
    collector = RolloutCollector(cfg, reward_fn=reward)

    batch = collector.collect(_FirstLegalPolicy(), opponent)

    m, n = cfg.num_steps, cfg.num_envs
    term = batch.terminated
    assert term.sum() >= 2, "short games should finish several times in 16 steps"

    # Non-terminal rows score exactly 0; terminal rows score -1, 0 (draw) or +1
    assert torch.all(batch.rewards[~term] == 0.0)
    assert set(batch.rewards[term].tolist()) <= {-1.0, 0.0, 1.0}
    assert torch.any(batch.rewards[term] != 0.0)

    # Per env (each env owns one Engine): game-over seen by the engine <=> terminated row,
    # turns never go backwards inside a game, and the next decision is in a new game.
    for i in range(n):
        eng_i = reward.learner_calls[i][3]
        env_log = [entry for entry in reward.log if entry[0] is eng_i]
        assert sum(over for *_, over in env_log) == int(term[:, i].sum())
        last_turn, ended_at = -1, None
        for _eng, is_learner, prev_turn, next_turn, over in env_log:
            if ended_at is not None:
                assert is_learner, "opening moves of a new game must not be rewarded"
                assert prev_turn < ended_at, "after game over, play must restart"
                ended_at = None
            else:
                assert prev_turn >= last_turn, "same game must continue"
            last_turn = next_turn
            if over:
                ended_at = next_turn

    # Opponent is told about each new game, one env at a time (§5)
    for call in opponent.reset_calls:
        assert isinstance(call, list) and len(call) == 1 and 0 <= call[0] < n
    reset_envs = {call[0] for call in opponent.reset_calls}
    assert {i for i in range(n) if term[:, i].any()} <= reset_envs

    assert torch.equal(batch.next_terminated, term[-1])
    assert not batch.next_truncated.any()


def test_collect_resumes_from_next_obs_and_is_seed_deterministic():
    """§2: the next rollout starts where the last one stopped (obs[0] == previous next_obs);
    the same seed reproduces everything, a different seed does not."""
    cfg = RunConfig(num_envs=2, num_steps=4, max_rounds=10, seed=42)

    def run(config):
        c = RolloutCollector(config, reward_fn=_RecordingReward(score=_terminal_reward))
        return [c.collect(_FirstLegalPolicy(), _FirstLegalOpponent()) for _ in range(3)]

    a, b = run(cfg), run(cfg)

    for prev, nxt in zip(a, a[1:]):
        assert torch.equal(nxt.obs[0], prev.next_obs)

    fields = ["obs", "action_masks", "actions", "rewards", "terminated", "next_obs"]
    for x, y in zip(a, b):
        for field in fields:
            assert torch.equal(getattr(x, field), getattr(y, field)), field

    other = run(RunConfig(num_envs=2, num_steps=4, max_rounds=10, seed=43))
    assert not torch.equal(a[0].obs, other[0].obs)
