"""Known-answer tests for the actor-critic network (#19). Interface: docs/rl_interfaces.md, Policy.

Expected values come from hand calculations, not from the network itself.
"""

import math

import torch
from torch import nn

from slopoly_rl.network import ActorCritic

NUM_ACTIONS = 50


class FixedLogits(nn.Module):
    """Stand-in actor that always outputs the same logits, so the masked softmax can be checked by hand."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = logits

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(obs.shape[0], -1)


def mask_with(*legal: int, batch: int = 1) -> torch.Tensor:
    mask = torch.zeros(batch, NUM_ACTIONS, dtype=torch.bool)
    mask[:, list(legal)] = True
    return mask


def test_two_legal_actions_known_probabilities():
    # Hand check: legal actions 0 and 1 with logits 1.0 and 2.0. Action 5 is illegal but has the
    # largest logit (9.0), so it would win without masking.
    # softmax over the legal ones: p0 = e^1 / (e^1 + e^2) = 1 / (1 + e) ≈ 0.2689, p1 = e / (1 + e) ≈ 0.7311
    logits = torch.zeros(1, NUM_ACTIONS)
    logits[0, 0], logits[0, 1], logits[0, 5] = 1.0, 2.0, 9.0
    net = ActorCritic(obs_dim=4)
    net.actor = FixedLogits(logits)
    obs = torch.zeros(1, 4)
    mask = mask_with(0, 1)

    p0 = 1 / (1 + math.e)
    p1 = math.e / (1 + math.e)
    log_p0, _, _ = net.evaluate_actions(obs, mask, torch.tensor([0]))
    log_p1, entropy, _ = net.evaluate_actions(obs, mask, torch.tensor([1]))
    log_p5, _, _ = net.evaluate_actions(obs, mask, torch.tensor([5]))

    assert abs(log_p0.exp().item() - p0) < 1e-6
    assert abs(log_p1.exp().item() - p1) < 1e-6
    assert log_p5.exp().item() == 0.0
    assert (
        abs(entropy.item() - (-(p0 * math.log(p0) + p1 * math.log(p1)))) < 1e-6
    )  # ≈ 0.5822


def test_sampled_and_greedy_actions_are_always_legal():
    torch.manual_seed(0)
    batch = 64
    net = ActorCritic(obs_dim=8)
    obs = torch.randn(batch, 8)
    mask = torch.rand(batch, NUM_ACTIONS) < 0.1
    mask[:, 3] = True  # every row needs at least one legal action

    rows = torch.arange(batch)
    with torch.no_grad():
        for _ in range(20):
            actions, *_ = net.act(obs, mask)
            assert mask[rows, actions].all()
        greedy, *_ = net.act(obs, mask, deterministic=True)
    assert mask[rows, greedy].all()


def test_evaluate_actions_recomputes_the_same_masked_distribution():
    # The PPO ratio pi_new / pi_old must be exactly 1 when the weights have not changed,
    # and an illegal action must still get probability 0 during the recomputation.
    torch.manual_seed(1)
    net = ActorCritic(obs_dim=8)
    obs = torch.randn(16, 8)
    mask = mask_with(0, 2, 7, 30, batch=16)

    with torch.no_grad():
        actions, old_log_probs, old_entropy, old_values = net.act(obs, mask)
    new_log_probs, new_entropy, new_values = net.evaluate_actions(obs, mask, actions)

    assert torch.allclose((new_log_probs - old_log_probs).exp(), torch.ones(16))
    assert torch.allclose(new_entropy, old_entropy)
    assert torch.allclose(new_values, old_values)
    illegal = torch.full((16,), 1)
    assert (net.evaluate_actions(obs, mask, illegal)[0].exp() == 0).all()


def test_fresh_network_is_almost_uniform_over_legal_actions():
    # Actor head gain 0.01 -> logits start near 0 -> each of the k legal actions gets about 1/k,
    # and the entropy is close to its maximum log(k) (not log(50)).
    torch.manual_seed(2)
    net = ActorCritic(obs_dim=8)
    obs = torch.randn(32, 8)
    mask = mask_with(4, 9, 11, 20, batch=32)  # k = 4

    with torch.no_grad():
        _, _, entropy, _ = net.act(obs, mask)
    assert (entropy <= math.log(4) + 1e-6).all()
    assert (entropy > math.log(4) - 0.01).all()


def test_outputs_have_batch_shape():
    net = ActorCritic(obs_dim=8)
    obs = torch.zeros(5, 8)
    mask = mask_with(0, 1, batch=5)

    with torch.no_grad():
        actions, log_probs, entropy, values = net.act(obs, mask)
    assert actions.shape == log_probs.shape == entropy.shape == values.shape == (5,)
    assert actions.dtype == torch.int64
    assert net.get_value(obs).shape == (5,)
    assert all(t.shape == (5,) for t in net.evaluate_actions(obs, mask, actions))
