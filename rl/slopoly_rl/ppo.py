"""PPO update step (#21). Interface: docs/rl_interfaces.md, Rollout batch + Policy."""

from collections import defaultdict

import torch
from torch.optim import Optimizer

from slopoly_rl.collector import RolloutBatch
from slopoly_rl.config import RunConfig
from slopoly_rl.network import ActorCritic


def ppo_update(
    policy: ActorCritic,
    optimizer: Optimizer,
    batch: RolloutBatch,
    cfg: RunConfig,
    device: torch.device,
) -> dict[str, float]:
    """One PPO update over a full rollout batch (docs §2), after GAE has filled advantages and returns. Returns averaged diagnostics."""
    flat = _flatten_batch(batch, device)
    obs, masks, actions = flat["obs"], flat["action_masks"], flat["actions"]
    old_logp, adv_all, ret_all, old_v_all = (
        flat["old_logp"],
        flat["advantages"],
        flat["returns"],
        flat["old_values"],
    )
    B = obs.shape[0]

    diagnostics: defaultdict[str, list[float]] = defaultdict(list)
    stop_early = False
    for _epoch in range(cfg.update_epochs):  # detail #6
        if stop_early:
            break
        indices = torch.randperm(B, device=device)  # fresh shuffle each epoch
        for start in range(0, B, cfg.minibatch_size):
            mb = indices[start : start + cfg.minibatch_size]

            new_logp, entropy, new_values = policy.evaluate_actions(
                obs[mb], masks[mb], actions[mb]
            )
            ratio = torch.exp(new_logp - old_logp[mb])

            policy_loss, clip_frac = _policy_loss(ratio, adv_all[mb], cfg)
            vf_loss = _value_loss(new_values, old_v_all[mb], ret_all[mb], cfg)
            loss = (
                policy_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy.mean()
            )  # detail #10

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), cfg.max_grad_norm
            )  # detail #11
            optimizer.step()

            with torch.no_grad():
                approx_kl = (
                    (ratio - 1) - (new_logp - old_logp[mb])
                ).mean()  # k3 estimator
            diagnostics["policy_loss"].append(policy_loss.item())
            diagnostics["value_loss"].append(vf_loss.item())
            diagnostics["entropy"].append(entropy.mean().item())
            diagnostics["approx_kl"].append(approx_kl.item())
            diagnostics["clip_fraction"].append(clip_frac.item())

            if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                stop_early = True  # detail #12: KL early-stop
                break

    with torch.no_grad():
        diagnostics["explained_variance"].append(
            _explained_variance(policy.get_value(obs), ret_all).item()
        )

    return {k: float(torch.tensor(v).mean()) for k, v in diagnostics.items()}


# --- helpers (one PPO "detail" each, unit-testable) ---


def _flatten_batch(
    batch: RolloutBatch, device: torch.device
) -> dict[str, torch.Tensor]:
    """Move the time-major (M, N, ...) buffers to device and flatten to (B, ...)."""
    if batch.advantages is None or batch.returns is None:
        raise ValueError(
            "RolloutBatch has no advantages/returns yet: run GAE before ppo_update"
        )
    B = batch.obs.shape[0] * batch.obs.shape[1]
    return {
        "obs": batch.obs.to(device).reshape(B, -1),
        "action_masks": batch.action_masks.to(device).reshape(B, -1),
        "actions": batch.actions.to(device).reshape(B),
        "old_logp": batch.log_probs.to(device).reshape(B),
        "advantages": batch.advantages.to(device).reshape(B),
        "returns": batch.returns.to(device).reshape(B),
        "old_values": batch.values.to(device).reshape(B),
    }


def _policy_loss(
    ratio: torch.Tensor, advantages: torch.Tensor, cfg: RunConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped surrogate objective (detail #8). Returns (loss, clip_fraction)."""
    adv = advantages
    if cfg.norm_adv:  # detail #7: normalize per minibatch
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
    loss = torch.max(pg1, pg2).mean()
    clip_frac = ((ratio - 1).abs() > cfg.clip_coef).float().mean()
    return loss, clip_frac


def _value_loss(
    new_values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    cfg: RunConfig,
) -> torch.Tensor:
    """Value function loss, optionally clipped (detail #9)."""
    if cfg.clip_vloss:
        v_clipped = old_values + torch.clamp(
            new_values - old_values, -cfg.clip_coef, cfg.clip_coef
        )
        return (
            0.5
            * torch.max((new_values - returns) ** 2, (v_clipped - returns) ** 2).mean()
        )
    return 0.5 * (new_values - returns).pow(2).mean()


def _explained_variance(values: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """1 - Var(returns - values) / Var(returns): how well V predicts the returns."""
    return 1 - torch.var(returns - values) / (torch.var(returns) + 1e-8)
