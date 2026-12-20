"""Tests for the PPO training pipeline (#24): LR annealing, checkpoints, and Monopoly smoke test."""

import torch

from slopoly_rl.config import RunConfig
from slopoly_rl.network import ActorCritic
from slopoly_rl.train import (
    load_checkpoint,
    save_checkpoint,
    train,
    update_learning_rate,
)


def test_lr_annealing_known_values():
    # Hand check for lr = 1.0 over 4 updates:
    # update 1 -> 1.0 * (1 - 0/4) = 1.00
    # update 3 -> 1.0 * (1 - 2/4) = 0.50
    # update 4 -> 1.0 * (1 - 3/4) = 0.25
    policy = ActorCritic(obs_dim=4, num_actions=50, hidden_dim=16)
    opt = torch.optim.Adam(policy.parameters(), lr=1.0)

    cfg = RunConfig(learning_rate=1.0, anneal_lr=True)
    assert update_learning_rate(opt, cfg, update=1, num_updates=4) == 1.0
    assert update_learning_rate(opt, cfg, update=3, num_updates=4) == 0.5
    assert update_learning_rate(opt, cfg, update=4, num_updates=4) == 0.25
    assert opt.param_groups[0]["lr"] == 0.25

    cfg_fixed = RunConfig(learning_rate=1.0, anneal_lr=False)
    assert update_learning_rate(opt, cfg_fixed, update=4, num_updates=4) == 1.0


def test_checkpoint_roundtrip_preserves_weights_and_metadata(tmp_path):
    cfg = RunConfig(run_name="ckpt_test", hidden_dim=32, max_rounds=150)
    policy = ActorCritic(obs_dim=12, num_actions=cfg.num_actions, hidden_dim=32)
    obs = torch.randn(3, 12)
    with torch.no_grad():
        expected_v = policy.get_value(obs)

    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(ckpt_path, policy, cfg, obs_dim=12, update=5, global_step=640)
    loaded, meta = load_checkpoint(ckpt_path)

    with torch.no_grad():
        assert torch.allclose(loaded.get_value(obs), expected_v)
    assert meta["obs_dim"] == 12
    assert meta["obs_groups"] == list(cfg.obs_groups)
    assert meta["max_rounds"] == 150
    assert meta["engine_version"] == cfg.engine_version
    assert meta["update"] == 5


def test_monopoly_training_smoke(tmp_path):
    # One full iteration on real Monopoly + eval + checkpointing without W&B
    cfg = RunConfig(
        run_name="smoke",
        seed=42,
        num_envs=2,
        num_steps=8,
        total_timesteps=16,
        num_minibatches=2,
        update_epochs=2,
        eval_interval_updates=1,
        eval_episodes=2,
        eval_games=2,
    )
    policy, results = train(cfg, use_wandb=False, checkpoint_dir=tmp_path)

    assert len(results) == 3
    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()
    assert policy is not None
