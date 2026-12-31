"""Property auctions. The original turn resumes when the last challenger drops."""

from .actions import AUCTION_DROP, AUCTION_RAISES
from .state import AUCTION, POST_ROLL, State


def legal_actions(s: State) -> list[int]:
    cash = s.cash[s.current_player]
    return [AUCTION_DROP] + [
        action
        for action, raise_by in AUCTION_RAISES.items()
        if cash >= s.current_bid + raise_by
    ]


def start(s: State, events: list, player: int, space: int) -> None:
    s.phase = AUCTION
    s.auction_space = space
    s.auction_turn_player = player
    events.append({"type": "auction_start", "player": player, "space": space})
    _advance(s, events, player)


def act(s: State, events: list, player: int, action: int) -> None:
    space = s.auction_space
    if action == AUCTION_DROP:
        s.dropped[player] = 1
        events.append({"type": "auction_drop", "player": player, "space": space})
    else:
        s.current_bid += AUCTION_RAISES[action]
        s.highest_bidder = player
        events.append(
            {
                "type": "auction_bid",
                "player": player,
                "space": space,
                "amount": s.current_bid,
            }
        )
    _advance(s, events, player)


def _advance(s: State, events: list, previous: int) -> None:
    n_players = s.n_players
    winner = s.highest_bidder
    # The leader has already committed the bid and acts again only after being outbid.
    for offset in range(1, n_players):
        player = (previous + offset) % n_players
        if player != winner and not s.bankrupt[player] and not s.dropped[player]:
            s.current_player = player
            return

    space = s.auction_space
    price = s.current_bid
    if winner == -1:
        events.append({"type": "auction_end", "space": space, "price": 0})
    else:
        s.owner[space] = winner
        s.cash[winner] -= price
        events.append(
            {"type": "auction_end", "player": winner, "space": space, "price": price}
        )
        events.append(
            {"type": "cash", "player": winner, "delta": -price, "reason": "auction"}
        )
    s.current_player = s.auction_turn_player
    s.phase = POST_ROLL
    s.auction_space = s.auction_turn_player = s.highest_bidder = -1
    s.current_bid = 0
    s.dropped[:] = 0
