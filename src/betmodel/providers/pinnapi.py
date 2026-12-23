"""PinnAPI: Pinnacle's own prematch feed, relayed (https://pinnapi.com/docs).

Liga MX's anchor reads its openers here (D49); the shadow watch (D48) still
compares it with The Odds API for CSL. It exists because The Odds API is late
with Pinnacle: on 2026-12-04 Pinnacle opened Guadalajara v
Monterrey at 09:31 UTC, The Odds API still listed it unpriced at 12:01, and the
opener was taken at 14:01 -- and certified `observed` on the strength of that
12:01 sighting, which was wrong.

**One request covers every league.** ``/kit/v1/prematch/fixtures?sport_id=1``
returns every prematch soccer event Pinnacle lists, about 2,600 of them and
5 MB, so a tick fetches it once and every league reads its own events out of the
same payload (`soccer_snapshot`).

**The allowance is per UTC day.** The free key has 100 requests a day, 100 an
hour, 20 a minute, and no expiry. Past the daily one every call is refused until
UTC midnight, so a refusal is surfaced as `RateLimited` with its window and is
never retried.

**No remaining-quota header.** Unlike The Odds API, nothing in a response says
how much is left, so spend is bounded by the caller's cadence, not checked.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from typing import Any

from betmodel.providers import http

log = logging.getLogger(__name__)

BASE_URL = "https://pinnapi.com"
KEY_ENV = "PINNAPI_KEY"
#: PinnAPI's own sport id for soccer (Pinnacle's is 29).
SOCCER = 1

#: Retry only what cannot have been billed: the gateway failing to answer. A 429
#: is an answer about the allowance, and a 503 here means the prematch ingester
#: is off, which a retry a second later will not change.
_RETRY = http.RetryPolicy(attempts=2, retry_statuses=frozenset({500, 502, 504}))


class RateLimited(RuntimeError):
    """The key's allowance is spent for ``window`` (minute, hour or day)."""

    def __init__(self, window: str, retry_after: str | None):
        super().__init__(f"rate limited for the {window}"
                         + (f", retry after {retry_after}s" if retry_after else ""))
        self.window = window
        self.retry_after = retry_after


class Unavailable(RuntimeError):
    """PinnAPI answered, but with no prematch feed that can be believed."""


#: A soccer listing shorter than this is an outage, not a quiet day. Healthy ones
#: held 1,495 to 2,600 events. On 2026-12-10/11 fifteen polls came back with none
#: at all and ``stale: false``: the flag says when prices last moved, and by its
#: own documentation an empty feed is never called stale.
MIN_SOCCER_EVENTS = 300


def require_healthy(payload: dict[str, Any]) -> None:
    """Raise :class:`Unavailable` if an absence from this payload proves nothing."""
    count = len(payload.get("events") or [])
    if payload.get("stale"):
        raise Unavailable(f"the prematch feed is stale (last change "
                          f"{payload.get('last_change')})")
    if count < MIN_SOCCER_EVENTS:
        raise Unavailable(f"the prematch listing holds {count} soccer events, "
                          f"under {MIN_SOCCER_EVENTS}; that is an outage")


def api_key(*, required: bool = True) -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if required and not key:
        raise RuntimeError(f"{KEY_ENV} is not set")
    return key


class PinnapiClient:
    def __init__(self, *, base_url: str = BASE_URL, timeout: float = 40.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = http.client("pinnapi", retry=_RETRY, timeout=timeout)
        #: Requests sent, billed or not. Counted before the call, as elsewhere:
        #: one that raises may still have been billed.
        self.requests = 0

    def prematch(self, sport_id: int = SOCCER) -> dict[str, Any]:
        """Every prematch event of a sport, with its full market tree."""
        self.requests += 1
        try:
            payload = self._http.json(
                f"{self.base_url}/kit/v1/prematch/fixtures",
                params={"sport_id": sport_id},
                headers={"x-portal-apikey": api_key()},
            )
        except http.HttpError as exc:
            if exc.status == 429:
                window = "unknown"
                try:
                    window = json.loads(exc.body or "{}").get("window") or window
                except ValueError:
                    pass
                retry_after = exc.headers.get("Retry-After") or exc.headers.get("retry-after")
                raise RateLimited(window, retry_after) from exc
            if exc.status == 503:
                raise Unavailable(exc.body or "prematch feed disabled") from exc
            raise
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise http.HttpError("pinnapi: prematch response has no event list")
        log.info("pinnapi: %d prematch events (stale=%s)",
                 len(payload["events"]), payload.get("stale"))
        return payload


#: One payload per tick, shared by every league the tick runs.
_SNAPSHOTS: dict[str, dict[str, Any]] = {}

#: Where a tick's separate steps share one payload. The capture workflow runs the
#: opens, the rescue and the shadow as separate processes, and at 72 polls a day
#: on a 100-a-day key a second request per tick does not fit.
SNAPSHOT_DIR_ENV = "PINNAPI_SNAPSHOT_DIR"
SNAPSHOT_TTL_SECONDS = 240


def _shared_path() -> str | None:
    folder = os.environ.get(SNAPSHOT_DIR_ENV, "").strip()
    return os.path.join(folder, "pinnapi_soccer.json") if folder else None


def _read_shared() -> dict[str, Any] | None:
    path = _shared_path()
    try:
        if not path or time.time() - os.path.getmtime(path) > SNAPSHOT_TTL_SECONDS:
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _write_shared(payload: dict[str, Any]) -> None:
    path = _shared_path()
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
    except OSError as exc:
        log.warning("pinnapi: could not share the snapshot: %s", exc)


def soccer_snapshot(now: datetime, *, client: PinnapiClient | None = None
                    ) -> tuple[dict[str, Any], int]:
    """The tick's soccer payload and the requests spent getting it (0 or 1).

    Keyed by the tick's minute, so ``betmodel all ...`` asks once for every
    league and a later tick in the same process asks again. Across the steps of
    one workflow run it is shared through a file (`SNAPSHOT_DIR_ENV`).
    """
    key = now.strftime("%Y-%m-%dT%H:%M")
    if key in _SNAPSHOTS:
        return _SNAPSHOTS[key], 0
    payload, spent = _read_shared(), 0
    if payload is None:
        client = client or PinnapiClient()
        payload, spent = client.prematch(SOCCER), 1
        _write_shared(payload)
    _SNAPSHOTS.clear()
    _SNAPSHOTS[key] = payload
    return payload, spent


def league_events(payload: dict[str, Any], *, league_id: int | None,
                  league_name: str | None) -> list[dict[str, Any]]:
    """The league's own matches, without their derived child events.

    Pinnacle lists Draw No Bet and Both Teams To Score as separate events that
    point at the match through ``parent_id``, and each carries a two-way
    ``money_line`` under the match's own team names. Read as matches they would
    be priced fixtures with no draw.
    """
    out = []
    for event in payload.get("events") or []:
        if event.get("parent_id") or event.get("special"):
            continue
        if league_id is not None:
            if event.get("league_id") != league_id:
                continue
        elif event.get("league_name") != league_name:
            continue
        out.append(event)
    return out


def moneyline(event: dict[str, Any]) -> tuple[float, float, float] | None:
    """Full-match 1X2, or ``None`` if any of the three is not quoted."""
    line = ((event.get("periods") or {}).get("num_0") or {}).get("money_line") or {}
    prices = (line.get("home"), line.get("draw"), line.get("away"))
    if not all(isinstance(p, (int, float)) and p > 1 for p in prices):
        return None
    return prices  # type: ignore[return-value]
