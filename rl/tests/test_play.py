"""Known-answer cases through the terminal play entry point (#64)."""

import io
import json
import sys

import pytest
import torch

from slopoly_rl.config import RunConfig
from slopoly_rl.network import ActorCritic
from slopoly_rl.play import main
from slopoly_rl.train import save_checkpoint


def _read_replay(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_terminal_game_retries_invalid_choice_and_records_forced_moves(
    tmp_path, monkeypatch, capsys
):
    out = tmp_path / "game.replay.jsonl"
    monkeypatch.setattr(sys, "stdin", io.StringIO("invalid\n1\n"))
    assert (
        main(
            [
                "--opponents",
                "buy_only",
                "--seed",
                "4",
                "--max-rounds",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    header, start, *steps = _read_replay(out)
    assert header["schema"] == "monopoly-replay/2"
    assert header["players"] == [
        {"name": "You", "kind": "human"},
        {"name": "buy_only", "kind": "bot"},
    ]
    assert start["action"] is None
    # Seed 4 starts with 2+3. Buy the station for 200, then the bot buys space 6 for 100.
    assert [(s["player"], s["action"]["type"], s["forced"]) for s in steps] == [
        (0, "ROLL", True),
        (0, "BUY", False),
        (0, "END_TURN", True),
        (1, "ROLL", True),
        (1, "BUY", False),
        (1, "END_TURN", True),
    ]
    assert [p["cash"] for p in steps[-1]["state"]["players"]] == [1300, 1400]
    assert steps[-1]["state"]["winner"] == -2
    output = capsys.readouterr().out
    assert "1. Buy Südbahnhof (200)" in output
    assert "Enter a number from 1 to 2" in output
    assert "Draw." in output


def test_quit_saves_a_partial_replay_for_four_seats(tmp_path, monkeypatch, capsys):
    out = tmp_path / "partial.replay.jsonl"
    monkeypatch.setattr(sys, "stdin", io.StringIO("q\n"))
    assert (
        main(
            [
                "--opponents",
                "random,buy_only,buy_and_build",
                "--seed",
                "4",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    header, _, roll = _read_replay(out)
    assert [p["name"] for p in header["players"]] == [
        "You",
        "random",
        "buy_only",
        "buy_and_build",
    ]
    assert roll["state"]["phase"] == "BUY_DECISION"
    assert "Game ended early." in capsys.readouterr().out


def test_local_checkpoint_can_play_at_a_three_seat_table(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "local.pt"
    # A two-input bank-only policy with zero logits picks the first legal action.
    # On seed 4 seat 1 lands on space 6, so its first choice is BUY for 100.
    cfg = RunConfig(obs_groups=("bank",), hidden_dim=4)
    policy = ActorCritic(obs_dim=2, hidden_dim=4)
    with torch.no_grad():
        for param in policy.parameters():
            param.zero_()
    save_checkpoint(checkpoint, policy, cfg, obs_dim=2, update=0, global_step=0)

    out = tmp_path / "local.replay.jsonl"
    monkeypatch.setattr(sys, "stdin", io.StringIO("1\n"))
    assert (
        main(
            [
                "--opponents",
                f"{checkpoint},buy_only",
                "--seed",
                "4",
                "--max-rounds",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    header, _, *steps = _read_replay(out)
    assert header["players"][1] == {"name": "local", "kind": "policy"}
    buy = next(s for s in steps if s["player"] == 1 and s["action"]["type"] == "BUY")
    assert buy["state"]["owner"][6] == 1 and buy["state"]["players"][1]["cash"] == 1400
    assert steps[-1]["state"]["phase"] == "GAME_OVER"
    assert "see only one opponent" in capsys.readouterr().out


def test_missing_local_file_is_reported_without_starting_a_game(tmp_path, capsys):
    out = tmp_path / "missing.replay.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["--opponents", str(tmp_path / "missing.pt"), "--out", str(out)])
    assert exc.value.code == 2
    assert "No checkpoint at" in capsys.readouterr().err
    assert not out.exists()
