import unittest

from monopoly import Engine, RulesConfig
from monopoly.actions import BUY, DECLINE_BUY, END_TURN, ROLL

from slopoly_rl import reward


class TestSparseReward(unittest.TestCase):
    def test_purchase_during_game_has_zero_reward(self):
        engine = Engine()
        state = engine.reset(seed=42)
        engine.force_dice([(1, 2)])  # Land on the unowned Turmstraße.
        engine.step(state, ROLL)
        before = state.copy()

        after, events = engine.step(state, BUY)

        self.assertEqual(
            reward.compute_reward(before, BUY, events, after, 0, engine), 0.0
        )

    def test_bankruptcy_rewards_each_seat_from_its_own_perspective(self):
        engine = Engine()
        state = engine.reset(seed=42)
        state.cash[0] = 1
        engine.force_dice([(1, 3)])  # Seat 0 lands on a €200 tax space.
        before = state.copy()

        after, events = engine.step(state, ROLL)

        for seat, expected in [(0, -1.0), (1, 1.0)]:
            with self.subTest(seat=seat):
                result = reward.compute_reward(
                    before, ROLL, events, after, seat, engine
                )
                self.assertEqual(result, expected)

    def test_draw_has_zero_reward(self):
        engine = Engine(RulesConfig(max_rounds=1))
        state = engine.reset(seed=42)
        engine.force_dice([(1, 2), (1, 2)])
        # Both seats decline the same street, ending the round with equal net worth.
        for action in (ROLL, DECLINE_BUY, END_TURN, ROLL, DECLINE_BUY):
            engine.step(state, action)
        before = state.copy()

        after, events = engine.step(state, END_TURN)

        result = reward.compute_reward(before, END_TURN, events, after, 0, engine)
        self.assertEqual(result, 0.0)
