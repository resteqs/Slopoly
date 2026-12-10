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

    def __init__(
        self,
        cfg: RunConfig,
        reward_fn,
        env_factory=None,
        encode=None,
        n_seats: int = 2,
    ):
        """env_factory, encode and n_seats default to 2-player Monopoly. Probe
        environments (probes.py) pass their own: env_factory() returns an object with
        the Engine methods used here (reset_auto, step_auto, current_player, is_over,
        legal_mask), encode(state, seat) returns the (D,) float32 observation, and
        n_seats is how many seats the learner's seat is drawn from."""

        # Configure params that are fixed across collect steps
        self.cfg = cfg
        self.N = self.cfg.num_envs
        self.M = self.cfg.num_steps
        self.n_seats = n_seats

        self.rules = RulesConfig(
            max_rounds=self.cfg.max_rounds,
            auto_single_action=self.cfg.auto_single_action,
        )

        if env_factory is None:
            env_factory = lambda: Engine(self.rules)  # noqa: E731
        if encode is None:
            encode = lambda state, seat: encode_baseline(  # noqa: E731
                state, seat, self.cfg.obs_groups, self.cfg.max_rounds
            )
        self.encode = encode

        self.engines = [env_factory() for _ in range(self.N)]
        self.reward_fn = reward_fn

        seeds = np.random.SeedSequence(self.cfg.seed).spawn(self.N)
        self.rngs = [np.random.default_rng(seed) for seed in seeds]

        # Start each env with a fresh game and random seat for the agent
        self.states = [
            self.engines[i].reset_auto(int(self.rngs[i].integers(0, 2**31)))[0]
            for i in range(self.N)
        ]

        self.me = [int(self.rngs[i].integers(0, self.n_seats)) for i in range(self.N)]

        self.D = self.encode(self.states[0], self.me[0]).shape[0]

    def collect(self, policy, opponent) -> RolloutBatch:

        # Allocate buffers
        obs_buf = torch.zeros((self.M, self.N, self.D), dtype=torch.float32)
        action_masks_buf = torch.zeros(
            (self.M, self.N, self.cfg.num_actions), dtype=torch.bool
        )
        actions_buf = torch.zeros((self.M, self.N), dtype=torch.int64)
        log_probs_buf = torch.zeros((self.M, self.N), dtype=torch.float32)
        rewards_buf = torch.zeros((self.M, self.N), dtype=torch.float32)
        terminated_buf = torch.zeros((self.M, self.N), dtype=torch.bool)
        truncated_buf = torch.zeros((self.M, self.N), dtype=torch.bool)
        values_buf = torch.zeros((self.M, self.N), dtype=torch.float32)
        next_truncated_buf = torch.zeros((self.N), dtype=torch.bool)

        for i in range(self.N):
            # If the first turn is the opponent's, let them do all their actions
            if self.engines[i].current_player(self.states[i]) != self.me[i]:
                self._advance_opponent(i, opponent, accumulate_reward=False)
            # If the game ended without the agent deciding anything, reset
            if self.engines[i].is_over(self.states[i]):
                self._reset_env(i, opponent)

        # Main loop that iterates over player turns
        for t in range(self.M):
            # Batch all N learner observations and masks
            obs_batch = torch.from_numpy(
                np.stack(
                    [self.encode(self.states[i], self.me[i]) for i in range(self.N)]
                )
            )

            mask_batch = torch.from_numpy(
                np.stack(
                    [self.engines[i].legal_mask(self.states[i]) for i in range(self.N)]
                )
            )

            # Forward pass through actor-critic policy (no gradient)
            with torch.no_grad():
                act_batch, logp_batch, _entropy, val_batch = policy.act(
                    obs_batch, mask_batch
                )

            # Save to buffers
            obs_buf[t] = obs_batch
            action_masks_buf[t] = mask_batch
            actions_buf[t] = act_batch
            log_probs_buf[t] = logp_batch
            values_buf[t] = val_batch

            # Play all actions by the policy in each env (i.e. step through learner action transitions)
            for i in range(self.N):
                # Set params
                eng = self.engines[i]
                s = self.states[i]
                seat = self.me[i]
                action = act_batch[i].item()

                # Save the current state for reward calculation later
                prev_s = s.copy()

                # Let the environment calculate the outcome of the action
                s, events = eng.step_auto(s, action)

                # Calculate the reward
                r_total = self.reward_fn(prev_s, action, events, s, seat, eng)

                # Update the state
                self.states[i] = s

                # Let the opponent do their turn and add the reward to the total
                r_total += self._advance_opponent(i, opponent, accumulate_reward=True)

                # Check if the trajectory is finished (i.e. game is finished)
                terminated = eng.is_over(self.states[i])

                # Save to buffers
                rewards_buf[t, i] = r_total
                terminated_buf[t, i] = terminated

                # Reset this env if the game finished
                if terminated:
                    self._reset_env(i, opponent)

        # Setup state for step M-1 for next rollout collections
        next_terminated_buf = terminated_buf[self.M - 1]
        next_obs_buf = torch.from_numpy(
            np.stack([self.encode(self.states[i], self.me[i]) for i in range(self.N)])
        )

        return RolloutBatch(
            obs_buf,
            action_masks_buf,
            actions_buf,
            log_probs_buf,
            rewards_buf,
            terminated_buf,
            truncated_buf,
            values_buf,
            next_obs_buf,
            next_terminated_buf,
            next_truncated_buf,
        )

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
            opp_obs = self.encode(s, opp_seat).reshape(1, -1)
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

        while self.engines[i].is_over(self.states[i]):
            opponent.reset([i])
            self.states[i], _ = self.engines[i].reset_auto(
                int(self.rngs[i].integers(0, 2**31))
            )
            self.me[i] = int(self.rngs[i].integers(0, self.n_seats))

            # Play all opponent's moves until it is the agent's turn (if any)
            self._advance_opponent(i, opponent, accumulate_reward=False)
