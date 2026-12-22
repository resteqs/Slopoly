"""3-4 player engine rules, turn order, cards, turn limit, and replay export (#6)."""

import json

import pytest
from helpers import (
    END_TURN,
    card_idx,
    fresh,
    own,
    place_and_roll,
    set_post_roll,
    stack,
)

from monopoly import Engine, RulesConfig
from monopoly.export_replay import main as export_main
from monopoly.random_play import main as play_main
from monopoly.random_play import play_game


def test_reset_accepts_2_to_4_players_and_rejects_invalid():
    eng = Engine(RulesConfig())
    for n in (2, 3, 4):
        s = eng.reset(0, n_players=n)
        assert s.n_players == n
        assert s.cash[:n].tolist() == [1500] * n
        assert s.cash[n:].tolist() == [0] * (4 - n)
        s_auto, _ = eng.reset_auto(0, n_players=n)
        assert s_auto.n_players == n

    for bad in (0, 1, 5):
        with pytest.raises(ValueError):
            eng.reset(0, n_players=bad)


def test_bankruptcy_skips_eliminated_seat_and_ends_when_one_left():
    eng, s = fresh(n_players=3)
    # Seat 0 ends turn -> seat 1's turn.
    set_post_roll(s)
    eng.step(s, END_TURN)
    assert s.current_player == 1

    # Seat 1 owns a built street, has 5 cash, lands on seat 2's monopoly (11,13,14) -> bankrupt.
    own(s, 2, [11, 13, 14])
    own(s, 1, [1, 3])
    s.buildings[1] = 2
    s.houses_left = 30
    s.cash[1] = 5
    ev = place_and_roll(eng, s, 4, 3, 4, p=1)

    assert s.bankrupt[1] == 1
    assert s.owner[1] == -1 and s.owner[3] == -1 and s.houses_left == 32
    assert s.phase == 0 and s.winner == -1
    assert s.current_player == 2  # turn advanced past bankrupt seat 1
    assert any(
        e["type"] == "bankrupt" and e["player"] == 1 and e["creditor"] == 2 for e in ev
    )

    # Seat 2 ends turn -> wraps to seat 0; seat 0 ends turn -> skips bankrupt seat 1 -> seat 2.
    set_post_roll(s)
    eng.step(s, END_TURN)
    assert s.current_player == 0
    set_post_roll(s)
    eng.step(s, END_TURN)
    assert s.current_player == 2

    # Advance to seat 0 and bankrupt seat 0 on tax -> only seat 2 left -> game over.
    set_post_roll(s)
    eng.step(s, END_TURN)
    assert s.current_player == 0
    s.cash[0] = 10
    ev = place_and_roll(eng, s, 1, 1, 2, p=0)  # space 4 Einkommensteuer (200)
    assert s.phase == 3 and s.winner == 2
    assert ev[-1]["type"] == "game_over" and ev[-1]["reason"] == "bankruptcy"
    assert ev[-1]["net_worth"][0] == 0 and ev[-1]["net_worth"][1] == 0
    assert ev[-1]["net_worth"][2] > 0


def test_each_player_cards_skip_bankrupt_and_handle_elimination():
    # 4-player game with seat 2 already bankrupt.
    eng, s = fresh(n_players=4)
    s.bankrupt[2] = 1

    # C15: pay 50 to each live player (seats 1 and 3 -> 100 total; seat 2 skipped).
    stack(s, "chance", card_idx("chance", "C15"))
    place_and_roll(eng, s, 0, 3, 4, p=0)
    assert s.cash[:4].tolist() == [1400, 1550, 1500, 1550]

    # G12: collect 10 from each live player. Seat 1 only has 5 cash -> seat 1 goes bankrupt;
    # seat 3 still pays 10; game continues with seats 0 and 3 alive.
    s.phase = 0
    s.doubles = 0
    s.cash[1] = 5
    stack(s, "community", card_idx("community", "G12"))
    ev = place_and_roll(eng, s, 0, 1, 1, p=0)
    assert s.bankrupt[1] == 1 and s.bankrupt[2] == 1
    assert s.cash[0] == 1410 and s.cash[3] == 1540
    assert s.phase != 3 and s.winner == -1
    assert any(
        e["type"] == "bankrupt" and e["player"] == 1 and e["creditor"] == 0 for e in ev
    )

    # C15 again when seat 0 only has 70 cash across 2 live opponents -> pays first, bankrupts on second.
    eng2, s2 = fresh(n_players=4)
    s2.bankrupt[2] = 1
    s2.cash[0] = 70
    stack(s2, "chance", card_idx("chance", "C15"))
    place_and_roll(eng2, s2, 0, 3, 4, p=0)
    assert s2.bankrupt[0] == 1
    assert s2.cash[1] == 1550 and s2.cash[3] == 1500
    assert s2.phase == 0 and s2.current_player == 1  # seats 1 and 3 still alive


def test_turn_limit_scales_with_n_players_and_excludes_bankrupt_seats():
    rules = RulesConfig(max_rounds=10)
    eng, s = fresh(rules=rules, n_players=4)

    # Turn 19 -> 20 is the 2-player limit (10*2), must NOT end a 4-player game.
    s.turn = 19
    set_post_roll(s)
    eng.step(s, END_TURN)
    assert s.turn == 20 and s.phase == 0 and s.winner == -1

    # Turn 39 -> 40 is the 4-player limit (10*4).
    # Bankrupt seat 2 still has leftover cash=900, higher than alive seats, but must get 0 net worth.
    s.bankrupt[2] = 1
    s.cash[:] = [100, 300, 900, 200]
    s.turn = rules.max_rounds * 4 - 1
    set_post_roll(s)
    _, ev = eng.step(s, END_TURN)
    assert s.phase == 3 and s.winner == 1
    assert ev[-1] == {
        "type": "game_over",
        "winner": 1,
        "reason": "turn_limit",
        "net_worth": [100, 300, 0, 200],
    }


@pytest.mark.parametrize("n_players", [3, 4])
def test_random_games_and_replay_export_for_3_and_4_players(tmp_path, n_players):
    # Full random games terminate with valid winner.
    eng = Engine(RulesConfig(max_rounds=60))
    for seed in range(5):
        acts, final = play_game(
            eng, seed, "sensible-random", return_state=True, n_players=n_players
        )
        assert final.phase == 3
        assert final.winner in (-2, *range(n_players))
        assert len(acts) > 0

    # Compact games.jsonl -> export_replay roundtrip preserves n_players.
    log = tmp_path / f"g{n_players}.games.jsonl"
    play_main(
        [
            "--games",
            "2",
            "--seed",
            "10",
            "--players",
            str(n_players),
            "--max-rounds",
            "40",
            "--out",
            str(log),
        ]
    )
    out = tmp_path / f"r{n_players}.replay.jsonl"
    export_main([str(log), "--index", "0", "--out", str(out)])
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines[0]["players"]) == n_players
    assert all(len(l["state"]["players"]) == n_players for l in lines[1:])
    assert lines[-1]["state"]["phase"] == "GAME_OVER"

    # --random shortcut with --players works end to end.
    out2 = tmp_path / f"rand{n_players}.replay.jsonl"
    export_main(
        [
            "--random",
            "--seed",
            "7",
            "--players",
            str(n_players),
            "--max-rounds",
            "40",
            "--out",
            str(out2),
        ]
    )
    lines2 = [json.loads(l) for l in out2.read_text(encoding="utf-8").splitlines()]
    assert len(lines2[0]["players"]) == n_players
    assert lines2[-1]["state"]["phase"] == "GAME_OVER"
