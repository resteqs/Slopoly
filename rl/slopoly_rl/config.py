"""Experiment config (#17). Interface: docs/rl_interfaces.md, Config."""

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
            raise ValueError(f"The number of eval episodes must be divisible by 2")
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
