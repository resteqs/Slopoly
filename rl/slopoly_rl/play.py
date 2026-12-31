"""Play a game against trained or scripted opponents and save a replay."""

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import wandb
from monopoly import Engine, RulesConfig, State
from monopoly.actions import BUY, DECLINE_BUY
from monopoly.encode import encode_baseline
from monopoly.export_replay import write_replay

from slopoly_rl.players import (
    BuyAndBuildPlayer,
    BuyOnlyPlayer,
    Player,
    PolicyPlayer,
    RandomPlayer,
)
from slopoly_rl.train import load_checkpoint

WANDB_PROJECT = "slopoly/slopoly-rl"
BEST_2P = "m1_ppo_seed44:best"


@dataclass(frozen=True)
class Opponent:
    player: Player
    obs_groups: tuple[str, ...] = ()
    kind: str = "bot"


def _load_opponent(
    spec: str, seed: int, engine: Engine, state: State, seat: int
) -> Opponent:
    if spec == "random":
        return Opponent(RandomPlayer(seed=seed + seat))
    if spec == "buy_only":
        return Opponent(BuyOnlyPlayer())
    if spec == "buy_and_build":
        return Opponent(BuyAndBuildPlayer())

    path = Path(spec).expanduser()
    if path.is_file():
        policy, meta = load_checkpoint(path)
        name = path.stem
    else:
        if (
            path.is_absolute()
            or spec.startswith(("./", "../", "~"))
            or path.suffix
            in (
                ".pt",
                ".pth",
            )
        ):
            raise FileNotFoundError(f"No checkpoint at {path}")
        ref = BEST_2P if spec == "best-2p" else spec
        if ref.count("/") < 2:
            prefix = WANDB_PROJECT if "/" not in ref else WANDB_PROJECT.split("/")[0]
            ref = f"{prefix}/{ref}"
        if ":" not in ref:
            ref += ":latest"
        artifact = wandb.Api().artifact(ref, type="model")
        with TemporaryDirectory(prefix="slopoly-checkpoint-") as directory:
            policy, meta = load_checkpoint(Path(artifact.file(root=directory)))
        name = spec

    groups = tuple(meta["obs_groups"])
    observation = encode_baseline(state, seat, groups=groups)
    if meta["num_actions"] != engine.n_actions or meta["obs_dim"] != observation.size:
        raise ValueError(
            "This checkpoint does not match the current game and observation format"
        )
    return Opponent(PolicyPlayer(policy, name=name), groups, "policy")


def _action_label(engine: Engine, state: State, index: int) -> str:
    action = engine.actions.action(index)
    label = action["type"].replace("_", " ").capitalize()
    if index == BUY:
        space = state.pending_space
        return f"Buy {engine.board.names[space]} ({engine.board.price_l[space]})"
    if index == DECLINE_BUY:
        return f"Pass on {engine.board.names[state.pending_space]}"
    if "space" in action:
        label += f" on {engine.board.names[action['space']]}"
    return label


def _show_table(engine: Engine, state: State, names: list[str]) -> None:
    print(f"\nRound {state.turn // state.n_players + 1}")
    for seat, name in enumerate(names):
        location = engine.board.names[state.position[seat]]
        properties = []
        for space, owner in enumerate(state.owner):
            if owner == seat:
                level = state.buildings[space]
                buildings = (
                    " (hotel)" if level == 5 else f" ({level} houses)" if level else ""
                )
                properties.append(engine.board.names[space] + buildings)
        status = (
            "bankrupt"
            if state.bankrupt[seat]
            else f"cash {state.cash[seat]}, at {location}"
        )
        if state.jail_turns[seat]:
            status += " (in jail)"
        print(f"  {name}: {status}. Properties: {', '.join(properties) or 'none'}")


def _choose_action(engine: Engine, state: State, legal: list[int]) -> int | None:
    for number, action in enumerate(legal, start=1):
        print(f"  {number}. {_action_label(engine, state, action)}")
    while True:
        answer = input("Your move (number or q to quit): ").strip()
        if answer.lower() == "q":
            return None
        try:
            number = int(answer)
        except ValueError:
            number = 0
        if 1 <= number <= len(legal):
            return legal[number - 1]
        print(f"Enter a number from 1 to {len(legal)} or q to quit.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opponents",
        required=True,
        help="1–3 comma-separated bots, local checkpoint paths, or W&B model references",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rounds", type=int, default=RulesConfig().max_rounds)
    parser.add_argument("--out", type=Path, help="path for the .replay.jsonl recording")
    args = parser.parse_args(argv)
    specs = [spec.strip() for spec in args.opponents.split(",")]
    if not 1 <= len(specs) <= 3 or not all(specs):
        parser.error("--opponents must contain one to three nonempty entries")
    if args.seed < 0 or args.max_rounds < 1:
        parser.error("--seed must be nonnegative and --max-rounds must be positive")

    rules = RulesConfig(max_rounds=args.max_rounds)
    engine = Engine(rules)
    state = engine.reset(args.seed, n_players=len(specs) + 1)
    opponents = []
    for seat, spec in enumerate(specs, start=1):
        try:
            opponent = _load_opponent(spec, args.seed, engine, state, seat)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            UnpicklingError,
            wandb.errors.Error,
        ) as exc:
            parser.error(f"Could not load {spec!r}: {exc}")
        opponent.player.reset([0])
        opponents.append(opponent)

    names = ["You"] + [
        f"Seat {seat + 1} ({opponent.player.name})"
        for seat, opponent in enumerate(opponents, start=1)
    ]
    players = [{"name": "You", "kind": "human"}] + [
        {"name": opponent.player.name, "kind": opponent.kind} for opponent in opponents
    ]
    if state.n_players > 2 and any(opponent.kind == "policy" for opponent in opponents):
        print("Trained two-player models see only one opponent at a time in this game.")

    actions: list[int] = []
    try:
        # Keep every action, including forced rolls, for the replay exporter.
        while not engine.is_over(state):
            seat = engine.current_player(state)
            legal = engine.legal_list(state)
            if len(legal) == 1:
                action = legal[0]
            elif seat == 0:
                _show_table(engine, state, names)
                action = _choose_action(engine, state, legal)
                if action is None:
                    break
            else:
                opponent = opponents[seat - 1]
                obs = encode_baseline(
                    state, seat, groups=opponent.obs_groups, max_rounds=rules.max_rounds
                )
                mask = engine.legal_mask(state)
                action = int(opponent.player.select_actions(obs[None], mask[None])[0])

            label = _action_label(engine, state, action)
            _, events = engine.step(state, action)
            actions.append(action)
            print(f"{names[seat]}: {label}")
            for event in events:
                if event["type"] == "dice":
                    print(f"  Rolled {event['d1']} + {event['d2']}")
                elif event["type"] == "move":
                    print(f"  Moved to {engine.board.names[event['to']]}")
                elif event["type"] == "cash":
                    print(
                        f"  {names[event['player']]}: {event['delta']:+d} cash ({event['reason']})"
                    )
                elif event["type"] == "card":
                    print(f"  Card: {event['label']}")
                elif event["type"] == "bankrupt":
                    print(f"  {names[event['player']]} went bankrupt.")
    except (EOFError, KeyboardInterrupt):
        print()

    if engine.is_over(state):
        _show_table(engine, state, names)
        print("Draw." if state.winner == -2 else f"Winner: {names[state.winner]}.")
    else:
        print("Game ended early.")
    out_path = (
        args.out
        or Path("replays") / f"terminal-{datetime.now():%Y%m%d-%H%M%S-%f}.replay.jsonl"
    )
    write_replay(out_path, rules, args.seed, actions, players=players)
    print(f"Replay saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
