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

    def test_turn_limit_is_a_draw_even_when_one_seat_is_richer(self):
        engine = Engine(RulesConfig(max_rounds=1))
        state = engine.reset(seed=42)
        # Seat 0 pays €200 tax, seat 1 declines a street: seat 1 ends the round richer.
        engine.force_dice([(1, 3), (1, 2)])
        for action in (ROLL, END_TURN, ROLL, DECLINE_BUY):
            engine.step(state, action)
        before = state.copy()

        after, events = engine.step(state, END_TURN)

        self.assertTrue(engine.is_over(after))
        # The engine still names a winner by net worth...
        self.assertEqual(after.winner, 1)
        # ...but the reward ignores it: a cut-off game is a draw for both seats.
        for seat in (0, 1):
            with self.subTest(seat=seat):
                result = reward.compute_reward(
                    before, END_TURN, events, after, seat, engine
                )
                self.assertEqual(result, 0.0)
