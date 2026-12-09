import numpy as np
import pytest

from monopoly import Engine, RulesConfig
from monopoly.actions import (
    BUILD_BASE,
    BUY,
    DECLINE_BUY,
    END_TURN,
    N_ACTIONS_V1,
    N_STREETS,
    PAY_JAIL_FINE,
    ROLL,
    SELL_BASE,
    USE_JAIL_CARD,
)
from monopoly.encode import encode_baseline
from slopoly_rl.evaluation import BuyAndBuildPlayer, BuyOnlyPlayer, RandomPlayer


def _dummy_obs(batch_size: int) -> np.ndarray:
    return np.zeros((batch_size, 1), dtype=np.float32)


def _mask_from_legal(*legal_groups: list[int]) -> np.ndarray:
    mask = np.zeros((len(legal_groups), N_ACTIONS_V1), dtype=bool)
    for row, actions in enumerate(legal_groups):
        mask[row, actions] = True
    return mask


def test_random_player_respects_mask_and_is_reproducible():
    mask = _mask_from_legal(
        [ROLL],
        [BUY, DECLINE_BUY],
        [END_TURN, BUILD_BASE + 3, SELL_BASE + 5],
    )
    obs = _dummy_obs(mask.shape[0])

    p1 = RandomPlayer(seed=123)
    p2 = RandomPlayer(seed=123)
    a1 = p1.select_actions(obs, mask)
    a2 = p2.select_actions(obs, mask)

    assert a1.shape == (3,)
    assert a1.dtype == np.int64
    assert np.array_equal(a1, a2)
    assert np.all(mask[np.arange(3), a1])
    assert a1[0] == ROLL

    # Repeated draws on a 2-action mask should eventually visit both legal actions.
    two_action_mask = _mask_from_legal([BUY, DECLINE_BUY])
    seen = {
        int(p1.select_actions(_dummy_obs(1), two_action_mask)[0]) for _ in range(50)
    }
    assert seen == {BUY, DECLINE_BUY}


def test_buy_only_player_priorities():
    mask = _mask_from_legal(
        [BUY, DECLINE_BUY],
        [ROLL, PAY_JAIL_FINE, USE_JAIL_CARD, BUILD_BASE],
        [ROLL, PAY_JAIL_FINE, BUILD_BASE],
        [END_TURN, BUILD_BASE, SELL_BASE],
    )
    actions = BuyOnlyPlayer().select_actions(_dummy_obs(mask.shape[0]), mask)

    assert actions.shape == (4,)
    assert actions.dtype == np.int64
    assert actions.tolist() == [BUY, USE_JAIL_CARD, ROLL, END_TURN]


def test_buy_and_build_player_greedy_priorities():
    highest_build = BUILD_BASE + N_STREETS - 1
    mask = _mask_from_legal(
        [BUY, DECLINE_BUY],
        [END_TURN, BUILD_BASE, highest_build, SELL_BASE],
        [ROLL, PAY_JAIL_FINE, USE_JAIL_CARD],
        [ROLL, PAY_JAIL_FINE],
        [ROLL, SELL_BASE],
    )
    actions = BuyAndBuildPlayer().select_actions(_dummy_obs(mask.shape[0]), mask)

    assert actions.shape == (5,)
    assert actions.dtype == np.int64
    assert actions.tolist() == [BUY, highest_build, USE_JAIL_CARD, PAY_JAIL_FINE, ROLL]


@pytest.mark.parametrize("player_cls", [RandomPlayer, BuyOnlyPlayer, BuyAndBuildPlayer])
def test_players_reject_empty_action_mask(player_cls):
    bad_mask = _mask_from_legal([ROLL], [])
    with pytest.raises(ValueError):
        player_cls().select_actions(_dummy_obs(2), bad_mask)


def test_scripted_players_complete_real_monopoly_game():
    rules = RulesConfig(max_rounds=200, auto_single_action=True)
    eng = Engine(rules)
    state, _ = eng.reset_auto(seed=7)

    players = [BuyAndBuildPlayer(), BuyOnlyPlayer()]
    for player in players:
        player.reset()

    while not eng.is_over(state):
        seat = eng.current_player(state)
        obs = encode_baseline(state, seat, max_rounds=rules.max_rounds).reshape(1, -1)
        mask = eng.legal_mask(state).reshape(1, -1)
        action = int(players[seat].select_actions(obs, mask)[0])
        assert mask[0, action]
        state, _ = eng.step_auto(state, action)

    assert state.winner in (0, 1, -2)
