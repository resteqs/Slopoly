"""Known-answer auction cases through the engine API."""

import pytest
from helpers import BUY, DECLINE, END_TURN, ROLL, fresh, place_and_roll, roll

from monopoly import RulesConfig
from monopoly.state import AUCTION, POST_ROLL

# Contract indices, kept literal so an accidental action remapping fails the tests.
DROP, BID_10, BID_50, BID_100 = 50, 51, 52, 53


def test_clockwise_bidding_skips_bankrupt_seats_and_resumes_original_doubles():
    engine, state = fresh(rules=RulesConfig(auctions=True), n_players=4)
    state.bankrupt[2] = 1
    roll(engine, state, 3, 3)  # Seat 0 lands on space 6 with doubles.
    engine.step(state, DECLINE)
    assert state.phase == AUCTION and state.auction_space == 6
    assert engine.current_player(state) == 1
    assert engine.legal_mask(state).nonzero()[0].tolist() == [50, 51, 52, 53]
    assert engine.actions.action(BID_50) == {"type": "AUCTION_BID_50"}

    engine.step(state, BID_50)
    assert state.current_bid == 50 and state.highest_bidder == 1
    assert engine.current_player(state) == 3
    engine.step(state, BID_10)
    assert (
        engine.current_player(state) == 0
    )  # Declining the list price keeps eligibility.
    engine.step(state, BID_100)
    engine.step(state, DROP)  # Seat 1.
    _, events = engine.step(state, DROP)  # Seat 3.

    assert state.owner[6] == 0
    assert state.cash.tolist() == [1340, 1500, 1500, 1500]
    assert events[-2:] == [
        {"type": "auction_end", "player": 0, "space": 6, "price": 160},
        {"type": "cash", "player": 0, "delta": -160, "reason": "auction"},
    ]
    assert state.phase == POST_ROLL and engine.current_player(state) == 0
    assert state.turn == 0 and engine.legal_list(state) == [ROLL]
    assert state.auction_space == state.highest_bidder == -1
    assert state.current_bid == 0 and not state.dropped.any()


@pytest.mark.parametrize("auto", [True, False])
def test_unaffordable_purchase_and_bids_follow_forced_action_setting(auto):
    engine, state = fresh(rules=RulesConfig(auctions=True, auto_single_action=auto))
    state.cash[:2] = [9, 50]
    place_and_roll(engine, state, 0, 2, 3)  # Station at space 5.
    assert engine.legal_list(state) == [DECLINE]
    if auto:
        assert [action for action, _ in engine.advance_forced(state)] == [DECLINE]
    else:
        assert list(engine.advance_forced(state)) == []
        engine.step(state, DECLINE)

    assert engine.current_player(state) == 1
    assert engine.legal_list(state) == [DROP, BID_10, BID_50]
    with pytest.raises(ValueError, match="illegal action"):
        engine.step(state, BID_100)
    engine.step(state, BID_50)
    assert state.phase == AUCTION and engine.legal_list(state) == [DROP]
    if auto:
        action, events = next(engine.advance_forced(state))
        assert action == DROP
    else:
        assert list(engine.advance_forced(state)) == []
        _, events = engine.step(state, DROP)
    assert state.phase == POST_ROLL and engine.current_player(state) == 0
    assert {"type": "auction_drop", "player": 0, "space": 5} in events
    assert state.owner[5] == 1 and state.cash[:2].tolist() == [9, 0]


def test_last_bidder_can_open_or_drop_after_all_others_drop():
    for last_action, winner, cash in [(DROP, -1, 1500), (BID_10, 0, 1490)]:
        engine, state = fresh(rules=RulesConfig(auctions=True), n_players=3)
        roll(engine, state, 2, 3)
        engine.step(state, DECLINE)
        engine.step(state, DROP)
        engine.step(state, DROP)

        assert state.phase == AUCTION and engine.current_player(state) == 0
        assert state.dropped.tolist() == [0, 1, 1, 0]
        engine.step(state, last_action)
        assert state.owner[5] == winner and state.cash[0] == cash
        assert engine.current_player(state) == 0
        assert engine.legal_list(state) == [END_TURN]


def test_list_price_purchase_does_not_start_auction_and_flag_defaults_off():
    engine, state = fresh(rules=RulesConfig(auctions=True))
    roll(engine, state, 2, 3)
    _, events = engine.step(state, BUY)
    assert [event["type"] for event in events] == ["buy", "cash"]
    assert state.phase == POST_ROLL and state.owner[5] == 0
    assert state.cash[0] == 1300

    engine, state = fresh()
    roll(engine, state, 2, 3)
    _, events = engine.step(state, DECLINE)
    assert engine.actions.n == 50 and engine.legal_mask(state).shape == (50,)
    with pytest.raises(ValueError, match="outside action space"):
        engine.step(state, DROP)
    assert events == [{"type": "decline", "player": 0, "space": 5}]
    assert state.phase == POST_ROLL and state.owner[5] == -1
