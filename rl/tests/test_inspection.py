"""Known-answer tests for value and policy inspection (#68).

Expected numbers come from hand calculations and Guo et al. (2017) eq. 3, never from
running the implementation under test.
"""

import math

import pytest
import torch
from monopoly import Engine, RulesConfig
from monopoly.encode import encode_baseline

from slopoly_rl.config import RunConfig
from slopoly_rl.inspection import (
    DecisionRecord,
    GameTrace,
    compute_calibration,
    inspect_game,
    log_inspection_to_wandb,
)
from slopoly_rl.network import ActorCritic
from slopoly_rl.players import RandomPlayer
from slopoly_rl.probes import (
    NoOpponent,
    Probe3DelayedReward,
    Probe4ActionDependentReward,
    collector_kwargs,
)
from slopoly_rl.train import train_on_probe


def _probe_inspect_kwargs(probe_cls) -> dict:
    kw = collector_kwargs(probe_cls)
    kw.pop("n_seats")
    return kw


def test_probe3_trained_value_curve_and_entropy():
    """Probe 3 (2 steps, reward +1 at end, gamma=0.5): known curve V=[0.5, 1.0], H=[0, 0]."""
    gamma = 0.5
    policy = train_on_probe(
        Probe3DelayedReward, RunConfig(gamma=gamma, num_envs=8, num_steps=16)
    )
    trace = inspect_game(
        policy,
        NoOpponent(),
        seed=0,
        gamma=gamma,
        **_probe_inspect_kwargs(Probe3DelayedReward),
    )

    assert trace.outcome == "win"
    assert trace.total_reward == pytest.approx(1.0)
    assert len(trace.decisions) == 2
    assert trace.returns == pytest.approx([0.5, 1.0])
    assert trace.values[0] == pytest.approx(0.5, abs=0.1)
    assert trace.values[1] == pytest.approx(1.0, abs=0.1)
    for rec in trace.decisions:
        # Only action 0 is legal in Probe 3 -> probability 1.0, zero entropy.
        assert rec.action == 0
        assert list(rec.action_probs.keys()) == [0]
        assert rec.action_probs[0] == pytest.approx(1.0, abs=1e-5)
        assert rec.entropy == pytest.approx(0.0, abs=1e-5)
    assert trace.explained_variance > 0.8


def test_probe4_action_probabilities_and_entropy_formula():
    """Probe 4 (2 actions, +1 for action 1): policy puts high mass on action 1 and entropy matches -sum p log p."""
    policy = train_on_probe(
        Probe4ActionDependentReward, RunConfig(gamma=0.5, num_envs=8, num_steps=16)
    )
    trace = inspect_game(
        policy,
        NoOpponent(),
        seed=0,
        gamma=0.5,
        **_probe_inspect_kwargs(Probe4ActionDependentReward),
    )

    assert len(trace.decisions) == 1
    rec = trace.decisions[0]
    assert rec.action == 1
    assert set(rec.action_probs.keys()) == {0, 1}
    assert sum(rec.action_probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert rec.action_probs[1] > 0.8

    expected_entropy = -sum(
        p * math.log(p) for p in rec.action_probs.values() if p > 0.0
    )
    assert rec.entropy == pytest.approx(expected_entropy, abs=1e-4)


def test_compute_calibration_hand_calculated_ece_and_ev():
    """Hand-calculated check (check this one by hand in the PR):

    4 decisions across 2 games, 4 bins over [-1, 1] (width 0.5):
      - Bin [-0.5, 0.0]: preds [-0.4, -0.2] (mean -0.3), returns [-0.5, -0.5] (mean -0.5) -> |err| = 0.2
      - Bin [+0.5, +1.0]: preds [+0.6, +0.8] (mean +0.7), returns [+0.5, +0.9] (mean +0.7) -> |err| = 0.0
    ECE = (2/4)*0.2 + (2/4)*0.0 = 0.1
    Var(y) = 0.38, Var(y - v) = 0.02 -> EV = 1 - 0.02/0.38 = 18/19
    MAE = (0.1 + 0.3 + 0.1 + 0.1) / 4 = 0.15
    """
    trace_loss = GameTrace(
        seed=1,
        seat=0,
        opponent="bot",
        gamma=0.99,
        outcome="loss",
        total_reward=-1.0,
        decisions=[
            DecisionRecord(0, 1, 2, -0.4, 0.5, {2: 0.5, 3: 0.5}, 0.0, -0.5),
            DecisionRecord(1, 2, 2, -0.2, 0.3, {2: 0.5, 3: 0.5}, -1.0, -0.5),
        ],
    )
    trace_win = GameTrace(
        seed=2,
        seat=1,
        opponent="bot",
        gamma=0.99,
        outcome="win",
        total_reward=1.0,
        decisions=[
            DecisionRecord(0, 1, 2, 0.6, 0.4, {2: 0.8, 3: 0.2}, 0.0, 0.5),
            DecisionRecord(1, 2, 2, 0.8, 0.2, {2: 0.9, 3: 0.1}, 1.0, 0.9),
        ],
    )

    report = compute_calibration([trace_loss, trace_win], n_bins=4)

    assert report.n_games == 2
    assert report.n_decisions == 4
    assert (report.wins, report.losses, report.draws) == (1, 1, 0)
    assert len(report.bins) == 2
    assert report.bins[0].mean_predicted == pytest.approx(-0.3)
    assert report.bins[0].mean_actual == pytest.approx(-0.5)
    assert report.bins[1].mean_predicted == pytest.approx(0.7)
    assert report.bins[1].mean_actual == pytest.approx(0.7)
    assert report.ece == pytest.approx(0.1)
    assert report.explained_variance == pytest.approx(18.0 / 19.0)
    assert report.value_mae == pytest.approx(0.15)
    assert report.mean_entropy == pytest.approx(0.35)


def test_inspect_monopoly_game_legal_probs_and_discounting():
    """Real 2-player Monopoly game: legal probs sum to 1 and G_0 = gamma^(T-1) * R."""
    rules = RulesConfig(max_rounds=25, auto_single_action=True)
    obs_groups = ("core", "bank", "exposure")
    eng = Engine(rules)
    s0, _ = eng.reset_auto(0)
    obs_dim = encode_baseline(
        s0, 0, groups=obs_groups, max_rounds=rules.max_rounds
    ).shape[0]

    torch.manual_seed(0)
    policy = ActorCritic(obs_dim=obs_dim, num_actions=50, hidden_dim=64)
    policy.eval()

    gamma = 0.99
    trace = inspect_game(
        policy,
        RandomPlayer(seed=0),
        seed=42,
        seat=0,
        gamma=gamma,
        rules=rules,
        obs_groups=obs_groups,
    )

    assert len(trace.decisions) > 0
    for rec in trace.decisions:
        assert rec.action in rec.action_probs
        assert sum(rec.action_probs.values()) == pytest.approx(1.0, abs=1e-5)
        assert -1e-6 <= rec.entropy <= math.log(len(rec.action_probs)) + 1e-5

    # Sparse v1 reward only arrives at the last decision -> G_0 = gamma^(T-1) * total_reward.
    n = len(trace.decisions)
    assert trace.decisions[-1].discounted_return == pytest.approx(trace.total_reward)
    assert trace.decisions[0].discounted_return == pytest.approx(
        (gamma ** (n - 1)) * trace.total_reward
    )


def test_log_inspection_to_wandb_emits_expected_keys():
    """W&B logger emits scalar metrics, calibration plot, and per-game curves/tables."""
    trace = GameTrace(
        seed=7,
        seat=0,
        opponent="random",
        gamma=0.99,
        outcome="win",
        total_reward=1.0,
        decisions=[
            DecisionRecord(0, 1, 2, 0.2, 0.6, {2: 0.7, 3: 0.3}, 0.0, 0.99),
            DecisionRecord(1, 3, 2, 0.9, 0.2, {2: 0.95, 3: 0.05}, 1.0, 1.0),
        ],
    )
    report = compute_calibration([trace], n_bins=5)

    logged: dict = {}

    class _DummyRun:
        def log(self, data):
            logged.update(data)

    log_inspection_to_wandb(_DummyRun(), [trace], report, prefix="inspect")

    assert "inspect/ece" in logged
    assert "inspect/explained_variance" in logged
    assert "inspect/calibration_diagram" in logged
    assert "inspect/calibration_table" in logged
    assert "inspect/game_00_seed7_win/value_curve" in logged
    assert "inspect/game_00_seed7_win/entropy_curve" in logged
    assert "inspect/game_00_seed7_win/decisions" in logged
