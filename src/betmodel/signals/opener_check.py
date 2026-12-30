"""Does Pinnacle's opener back a price the model likes? For the reader, never for a bet (D67).

Only for a league that bets the model's own odds. Where the opener is already pooled
into them (CSL) the comparison would count it twice, so those rows carry None.

Computed once, in the engine, and published: Telegram and the board both read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from betmodel.signals.ev import devig

#: A proven opener is on file.
OPEN = "open"
#: Pinnacle was looked at recently and had no price up.
NOT_OPEN = "not_open"
#: Neither can be said: no recent look, or a price nobody can show was the first.
UNKNOWN = "unknown"
STATUSES = (OPEN, NOT_OPEN, UNKNOWN)

#: How old an unpriced sighting may be and still say "not up". Pinnacle is asked every
#: 20 minutes, so a longer silence is a feed that is not answering.
FRESH = timedelta(hours=2)

SIDES = ("home", "draw", "away")


@dataclass(frozen=True)
class OpenerCheck:
    book: str
    status: str
    captured_at: str = ""
    #: Per side, Pinnacle's no-vig price; empty unless ``status`` is open.
    fair: dict[str, float] | None = None
    #: Per side, whether the best bettable price is above it; None with no such price.
    agrees: dict[str, bool | None] | None = None


def check(
    book: str,
    *,
    anchor_odds: tuple[float, float, float] | None,
    captured_at: str,
    best_odds: dict[str, float],
    on_file: bool,
    last_unpriced: datetime | None,
    now: datetime,
) -> OpenerCheck:
    """``anchor_odds`` is the proven opener; ``on_file`` is whether any price is held."""
    if anchor_odds is not None:
        fair = {side: 1.0 / p for side, p in zip(SIDES, devig(anchor_odds))}
        return OpenerCheck(
            book, OPEN, captured_at, fair,
            {side: best_odds[side] > fair[side] if side in best_odds else None
             for side in SIDES},
        )
    seen = not on_file and last_unpriced is not None and now - last_unpriced <= FRESH
    return OpenerCheck(book, NOT_OPEN if seen else UNKNOWN)
