"""Probe environments (#23), run through the real RolloutCollector.

Expected values come from the probe definitions in the ticket (Andy Jones, "Debugging RL
Systems"), never from the collector or probe code.
"""

import pytest
import torch

from slopoly_rl.collector import RolloutCollector
from slopoly_rl.config import RunConfig
from slopoly_rl.probes import (
    PROBES,
    NoOpponent,
    Probe1ConstantReward,
    Probe2ObsDependentReward,
    Probe3DelayedReward,
    Probe4ActionDependentReward,
    Probe5ObsAndActionReward,
    collector_kwargs,
)


class _RandomLegalPolicy:
    """Policy stub: uniform over legal actions, constant log_prob and value."""

    def __init__(self, seed: int = 0) -> None:
        self.g = torch.Generator().manual_seed(seed)

    def act(self, obs, action_mask, deterministic: bool = False):
        b = obs.shape[0]
        weights = action_mask.float()
        actions = torch.multinomial(weights, 1, generator=self.g).squeeze(1)
        zeros = torch.zeros(b)
        return actions, zeros, zeros, zeros


def _collect(probe_cls, num_envs=2, num_steps=4):
    cfg = RunConfig(num_envs=num_envs, num_steps=num_steps)
    collector = RolloutCollector(cfg, **collector_kwargs(probe_cls))
    return collector.collect(_RandomLegalPolicy(), NoOpponent())


def test_probe1_every_step_is_a_one_step_game_with_reward_one():
    batch = _collect(Probe1ConstantReward)
    assert batch.obs.shape == (4, 2, 1)
    assert torch.all(batch.obs == 0)
    assert torch.all(batch.rewards == 1)
    assert torch.all(batch.terminated)
    # only action 0 is legal, out of the usual 50
    assert batch.action_masks.shape == (4, 2, 50)
    assert torch.all(batch.action_masks[..., 0])
    assert not torch.any(batch.action_masks[..., 1:])


def test_probe3_reward_only_arrives_at_the_second_step():
    batch = _collect(Probe3DelayedReward)
    # per env over time: obs 0,1,0,1 / reward 0,1,0,1 / episode ends after every 2nd step
    for env in range(2):
        assert batch.obs[:, env, 0].tolist() == [0.0, 1.0, 0.0, 1.0]
        assert batch.rewards[:, env].tolist() == [0.0, 1.0, 0.0, 1.0]
        assert batch.terminated[:, env].tolist() == [False, True, False, True]


def test_probe5_reward_is_plus_one_exactly_when_action_matches_obs():
    batch = _collect(Probe5ObsAndActionReward, num_envs=4, num_steps=16)
    obs, actions, rewards = batch.obs[..., 0], batch.actions, batch.rewards
    assert set(obs.unique().tolist()) == {-1.0, 1.0}
    assert set(actions.unique().tolist()) == {0, 1}
    matches = (obs > 0) == (actions == 1)
    assert torch.equal(rewards, torch.where(matches, 1.0, -1.0))


# What a working PPO must learn on each probe. gamma = 0.5 so that discounting is visible:
# in probe 3 the first state is worth 0.5 * 1 = 0.5.
# Each case: (observation, expected value, best action or None if only one action).
GAMMA = 0.5
EXPECTED = {
    Probe1ConstantReward: [(0.0, 1.0, None)],
    Probe2ObsDependentReward: [(1.0, 1.0, None), (-1.0, -1.0, None)],
    Probe3DelayedReward: [(0.0, GAMMA, None), (1.0, 1.0, None)],
    Probe4ActionDependentReward: [(0.0, 1.0, 1)],
    Probe5ObsAndActionReward: [(1.0, 1.0, 1), (-1.0, 1.0, 0)],
}


@pytest.mark.skip(reason="activate in #24: needs the training loop")
@pytest.mark.parametrize("probe_cls", PROBES, ids=lambda c: c.__name__)
def test_ppo_learns_probe(probe_cls):
    # #24 provides a function that trains a fresh ActorCritic on one probe for a few
    # seconds and returns it. Adapt this import to whatever #24 names it.
    from slopoly_rl.train import train_on_probe

    policy = train_on_probe(probe_cls, RunConfig(gamma=GAMMA, num_envs=8, num_steps=16))
    n_actions = probe_cls.n_actions
    for obs_value, value, best_action in EXPECTED[probe_cls]:
        obs = torch.tensor([[obs_value]])
        mask = torch.zeros(1, 50, dtype=torch.bool)
        mask[0, :n_actions] = True
        assert abs(policy.get_value(obs).item() - value) < 0.1
        if best_action is not None:
            action, *_ = policy.act(obs, mask, deterministic=True)
            assert action.item() == best_action
