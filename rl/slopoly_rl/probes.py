"""Probe environments for debugging the learner (#23). Interface: docs/rl_interfaces.md, Learner transition.

Five tiny games after Andy Jones, "Debugging RL Systems" (probe environments). Run the
pipeline on them in order; the first one that fails points at the broken component.

| Probe | Actions | Observation      | Steps | Reward                         | Tests                      |
|-------|---------|------------------|-------|--------------------------------|----------------------------|
| 1     | 1       | 0                | 1     | +1                             | value head, value loss     |
| 2     | 1       | random +1/-1     | 1     | = observation                  | backprop through network   |
| 3     | 1       | 0, then 1        | 2     | +1 at the end only             | discounting                |
| 4     | 2       | 0                | 1     | +1 for action 1, -1 for 0      | advantages, policy update  |
| 5     | 2       | random +1/-1     | 1     | +1 if action matches obs, else -1 | policy + value, batching |

"Action matches obs" in probe 5 means action 1 for obs +1 and action 0 for obs -1.

The probes speak the subset of the Engine API that RolloutCollector uses, emit the same
50-action masks (only the first one or two actions are legal) and have a single seat, so
there is no opponent. Unlike `Engine.step_auto`, they never skip single-action decisions:
in probes 1-3 every step is a learner decision. Plug them into the collector with
`collector_kwargs`:

    RolloutCollector(cfg, **collector_kwargs(Probe3DelayedReward)).collect(policy, NoOpponent())
"""

import numpy as np

NUM_ACTIONS = 50


class ProbeEnv:
    """Base class. State is a float32 array [t, obs]; the learner always sits in seat 0."""

    n_actions = 1  # legal actions are indices 0 .. n_actions-1
    length = 1  # learner decisions per episode

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    # --- Engine API used by RolloutCollector ---
    def reset_auto(self, seed: int):
        self.rng = np.random.default_rng(seed)
        return self._state(0), []

    def step_auto(self, state: np.ndarray, action: int):
        if not self.legal_mask(state)[action]:
            raise ValueError(f"illegal action {action} in state {state}")
        reward = self.reward(state, action)
        t = int(state[0]) + 1
        events = [{"type": "probe_reward", "value": reward}]
        return self._state(t), events

    def current_player(self, state: np.ndarray) -> int:
        return 0

    def is_over(self, state: np.ndarray) -> bool:
        return int(state[0]) >= self.length

    def legal_mask(self, state: np.ndarray) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if not self.is_over(state):
            mask[: self.n_actions] = True
        return mask

    # --- defined per probe ---
    def observe(self, t: int) -> float:
        return 0.0

    def reward(self, state: np.ndarray, action: int) -> float:
        raise NotImplementedError

    def _state(self, t: int) -> np.ndarray:
        obs = self.observe(t) if t < self.length else 0.0
        return np.array([t, obs], dtype=np.float32)


class Probe1ConstantReward(ProbeEnv):
    def reward(self, state, action):
        return 1.0


class Probe2ObsDependentReward(ProbeEnv):
    def observe(self, t):
        return float(self.rng.choice([-1.0, 1.0]))

    def reward(self, state, action):
        return float(state[1])


class Probe3DelayedReward(ProbeEnv):
    length = 2

    def observe(self, t):
        return float(t)

    def reward(self, state, action):
        return 1.0 if int(state[0]) == self.length - 1 else 0.0


class Probe4ActionDependentReward(ProbeEnv):
    n_actions = 2

    def reward(self, state, action):
        return 1.0 if action == 1 else -1.0


class Probe5ObsAndActionReward(ProbeEnv):
    n_actions = 2

    def observe(self, t):
        return float(self.rng.choice([-1.0, 1.0]))

    def reward(self, state, action):
        wanted = 1 if state[1] > 0 else 0
        return 1.0 if action == wanted else -1.0


PROBES = [
    Probe1ConstantReward,
    Probe2ObsDependentReward,
    Probe3DelayedReward,
    Probe4ActionDependentReward,
    Probe5ObsAndActionReward,
]


def encode(state: np.ndarray, seat: int) -> np.ndarray:
    """Observation of a probe state: shape (1,), float32."""
    return state[1:2].astype(np.float32)


def probe_reward(prev_state, action, events, next_state, seat, eng) -> float:
    """reward_fn with the collector's signature: the reward the probe put in its events."""
    return float(sum(e["value"] for e in events if e["type"] == "probe_reward"))


class NoOpponent:
    """Player stand-in for single-seat probes. It is reset but never asked to act."""

    name = "none"

    def reset(self, env_indices=None) -> None:
        pass

    def select_actions(self, obs, action_mask):
        raise RuntimeError("probe environments have no opponent turns")


def collector_kwargs(probe_cls) -> dict:
    """Keyword arguments that make RolloutCollector run on a probe instead of Monopoly."""
    return dict(reward_fn=probe_reward, env_factory=probe_cls, encode=encode, n_seats=1)
