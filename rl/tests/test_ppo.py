import torch

from slopoly_rl.collector import RolloutBatch
from slopoly_rl.config import RunConfig, seed_everything
from slopoly_rl.network import ActorCritic
from slopoly_rl.ppo import _policy_loss, ppo_update


def test_clipped_objective_hand_check():
    # min(1.3 * 1, 1.2 * 1) = 1.2  ->  loss = -1.2
    cfg = RunConfig(norm_adv=False)  # keep the raw advantage of +1
    loss, clip_frac = _policy_loss(torch.tensor([1.3]), torch.tensor([1.0]), cfg)
    assert torch.isclose(loss, torch.tensor(-1.2))
    assert clip_frac.item() == 1.0  # |1.3 - 1| > 0.2, so the sample is clipped


def test_unclipped_inside_range():
    # ratio 0.9 is inside [0.8, 1.2]: min(0.9, 0.9) = 0.9 -> loss -0.9, not clipped
    cfg = RunConfig(norm_adv=False)
    loss, clip_frac = _policy_loss(torch.tensor([0.9]), torch.tensor([1.0]), cfg)
    assert torch.isclose(loss, torch.tensor(-0.9))
    assert clip_frac.item() == 0.0


def _fake_batch(M=4, N=2, D=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(M, N, D, generator=g)
    masks = torch.rand(M, N, 50, generator=g) > 0.3  # random legal masks
    masks[..., 0] = True  # guarantee at least one legal action
    actions = torch.argmax(masks.float(), dim=-1)  # a legal action per step
    return RolloutBatch(
        obs=obs,
        action_masks=masks,
        actions=actions,
        log_probs=torch.randn(M, N, generator=g) * 0.1,
        rewards=torch.randn(M, N, generator=g),
        terminated=torch.zeros(M, N, dtype=torch.bool),
        truncated=torch.zeros(M, N, dtype=torch.bool),
        values=torch.randn(M, N, generator=g),
        next_obs=torch.randn(N, D, generator=g),
        next_terminated=torch.zeros(N, dtype=torch.bool),
        next_truncated=torch.zeros(N, dtype=torch.bool),
        advantages=torch.randn(M, N, generator=g),
        returns=torch.randn(M, N, generator=g),
    )


def test_ppo_update_runs_and_returns_diagnostics():
    cfg = RunConfig(num_envs=2, num_steps=4, num_minibatches=2, update_epochs=2)
    seed_everything(cfg)
    policy = ActorCritic(obs_dim=10, num_actions=50, hidden_dim=32)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
    diags = ppo_update(policy, opt, _fake_batch(), cfg, torch.device("cpu"))
    for key in [
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "explained_variance",
    ]:
        assert key in diags and torch.isfinite(torch.tensor(diags[key]))
