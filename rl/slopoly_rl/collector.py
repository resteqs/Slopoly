"""Rollout collector. Interface: docs/rl_interfaces.md, Learner transition + Rollout batch."""

from dataclasses import dataclass
import torch
import numpy as np

from slopoly_rl.config import RunConfig
# from slopoly_rl.xxx import Player

from monopoly import RulesConfig, Engine
from monopoly.encode import encode_baseline


@dataclass
class LearnerTransition:
    """Dataclass storing information of one agent decision through any forced steps and opponent turns until agent is at decision again or the game ends"""

    obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_t, me)
    action_mask: np.ndarray  # shape: (50,), bool — eng.legal_mask(s_t)
    action: int  # scalar in [0, 49] chosen by learner at t
    log_prob: float  # log pi_old(action | obs) under masked distribution
    value: float  # V_old(obs) predicted at decision t
    reward: (
        float  # accumulated reward from t until learner's next decision (or game end)
    )
    terminated: bool  # True when eng.is_over(s_{t+1}) is True
    truncated: bool  # True only if externally cut off before eng.is_over(s_{t+1})
    next_obs: np.ndarray  # shape: (D,), float32 — encode_baseline(s_{t+1}, me)
    next_action_mask: (
        np.ndarray
    )  # shape: (50,), bool — eng.legal_mask(s_{t+1}) (all False if over)


@dataclass
class RolloutBatch:
    """Dataclass storing N game sequences of length M and necessary metadata"""

    # Populated by Collector — shape (M, N, ...)
    obs: torch.Tensor  # (M, N, D), float32
    action_masks: torch.Tensor  # (M, N, 50), bool
    actions: torch.Tensor  # (M, N), int64
    log_probs: torch.Tensor  # (M, N), float32
    rewards: torch.Tensor  # (M, N), float32
    terminated: torch.Tensor  # (M, N), bool
    truncated: torch.Tensor  # (M, N), bool
    values: torch.Tensor  # (M, N), float32

    # Bootstrap state after step M-1 — shape (N, ...)
    next_obs: torch.Tensor  # (N, D), float32
    next_terminated: torch.Tensor  # (N,), bool
    next_truncated: torch.Tensor  # (N,), bool

    # Populated by GAE — shape (M, N)
    advantages: torch.Tensor | None = (
        None  # (M, N), float32 (normalized per minibatch in Update)
    )
    returns: torch.Tensor | None = None  # (M, N), float32 (advantages + values)


class RolloutCollector:
    """Populates RolloutBatch"""

    def __init__(self, cfg: RunConfig, reward_fn):

        # Configure params that are fixed across collect steps
        self.cfg = cfg
        self.N = self.cfg.num_envs
        self.rules = RulesConfig(
            max_rounds=self.cfg.max_rounds,
            auto_single_action=self.cfg.auto_single_action,
        )
        self.engines = [Engine(self.rules) for _ in range(self.N)]
        self.reward_fn = reward_fn

        seeds = np.random.SeedSequence(self.cfg.seed).spawn(self.N)
        self.rngs = [np.random.default_rng(seed) for seed in seeds]

        # Start each env with a fresh game and random seat for the agent
        self.states = [
            self.engines[i].reset_auto(int(self.rngs[i].integers(0, 2**31)))[0]
            for i in range(self.N)
        ]
        self.me = [int(self.rngs[i].integers(0, 2)) for i in range(self.N)]

    def collect(self):
        pass

    def _advance_opponent(self, i: int, opponent, accumulate_reward: bool):
        """Performs all actions of the opponent until their turn ends"""

        # Set params
        reward = 0.0
        eng = self.engines[i]
        s = self.states[i]
        opp_seat = 1 - self.me[i]

        # Loop opponent's actions until either the game ends or it is not the opponent's turn anymore
        while not eng.is_over(s) and eng.current_player(s) != self.me[i]:
            # Encode game state to get a player observation
            opp_obs = encode_baseline(
                s, opp_seat, self.cfg.obs_groups, self.cfg.max_rounds
            ).reshape(1, -1)
            opp_mask = eng.legal_mask(s).reshape(1, -1)

            # Let the opponent select an action
            opp_action = int(opponent.select_actions(opp_obs, opp_mask)[0])

            # Save the current state for reward calculation later
            if accumulate_reward:
                prev_s = s.copy()

            # Let the environment calculate the outcome of the action
            s, events = eng.step_auto(s, opp_action)

            # Calculate the reward (from the agent's perspective)
            if accumulate_reward:
                reward += self.reward_fn(prev_s, opp_action, events, s, self.me[i], eng)

        # Update the state
        self.states[i] = s

        return reward

    def _reset_env(self, i: int, opponent):
        """Resets an environment"""

        opponent.reset([i])
        self.states[i], _ = self.engines[i].reset_auto(
            int(self.rngs[i].integers(0, 2**31))
        )
        self.me[i] = int(self.rngs[i].integers(0, 2))

        # Play all opponent's moves until it is the agent's turn (if any)
        self._advance_opponent(i, opponent, accumulate_reward=False)
