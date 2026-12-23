"""What Duel's price did between its opener and Pinnacle's, from odds-api.io's own record.

Read-only. Asks ``/odds/movements`` about openers already on file, stalest first, and
prints for each: our captured opener, the opening the provider reports, how many steps
of the path it kept, and the price standing when our Pinnacle opener landed.

Answers whether (1) the endpoint is open to this key, (2) it still answers for a
finished match, (3) our capture caught the true opener, and (4) the edge was still
there when a signal could first exist (D57). Spends one request per fixture.

    python scripts/probe_movements.py ligamx --limit 20
"""

from __future__ import annotations

import argparse

import pandas as pd

from betmodel import paths
from betmodel.config import load_league
from betmodel.odds import capture_store
from betmodel.providers import http, oddsapiio


def openers(league: str, book: str, anchor: str) -> pd.DataFrame:
    frame = capture_store.load_history(paths.for_league(league).capture_history_csv)
    frame = frame[frame["snapshot_type"] == "open"].copy()
    frame["at"] = pd.to_datetime(frame["fetched_at"], utc=True, format="ISO8601")
    key = ["home_team", "away_team", "commence_time"]
    first = frame.sort_values("at").drop_duplicates([*key, "bookmaker"])
    both = first[first["bookmaker"] == book].merge(
        first[first["bookmaker"] == anchor][[*key, "at"]], on=key, suffixes=("", "_anchor"))
    both["stale_h"] = (both["at_anchor"] - both["at"]).dt.total_seconds() / 3600
    return both


def standing(path: list[dict], when: pd.Timestamp) -> dict | None:
    before = [m for m in path if m.get("timestamp") and m["timestamp"] <= when.value // 10**6]
    return max(before, key=lambda m: m["timestamp"], default=None)


def show(price: dict | None) -> str:
    if not price:
        return "-"
    at = pd.to_datetime(price.get("timestamp"), unit="ms", utc=True, errors="coerce")
    return "/".join(str(price.get(s)) for s in ("home", "draw", "away")) + (
        "" if pd.isna(at) else at.strftime(" @%m-%d %H:%M"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("league")
    parser.add_argument("--book", default="duel")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    config = load_league(args.league)
    name = config.odds.book(args.book).provider_name
    provider = config.odds.providers["oddsapiio"]
    client = oddsapiio.OddsApiIoClient(
        provider.require("league_slugs"), credential=provider.get("credential", "default"),
        max_park_seconds=0.0)
    rows = openers(args.league, args.book, config.signals.debias.anchor_book)
    # Half stale, half recent: the first says if the edge survived, the second if the
    # endpoint answers at all for matches just played.
    half = args.limit // 2
    ask = pd.concat([rows.nlargest(half, "stale_h"), rows.nlargest(half, "at")])
    ask = ask.drop_duplicates("event_id")
    for r in ask.itertuples():
        label = f"{r.home_team} v {r.away_team} {r.commence_time[:10]}"
        try:
            doc = client.get("odds/movements", eventId=str(r.event_id).split(":")[-1],
                             bookmaker=name, market="ML")
        except oddsapiio.RateLimited as exc:
            print(f"stopped: {exc}")
            break
        except (http.HttpError, oddsapiio.EntitlementError) as exc:
            print(f"{label}: refused, {exc}")
            continue
        path = [m for m in (doc.get("movements") or []) if isinstance(m, dict)]
        path += [m for m in (doc.get("opening"),) if m]
        print(f"{label}: captured {r.home_odds}/{r.draw_odds}/{r.away_odds} @{r.at:%m-%d %H:%M}"
              f" | opening {show(doc.get('opening'))} | {len(path)} steps"
              f" | when Pinnacle landed ({r.stale_h:.1f}h later) "
              f"{show(standing(path, r.at_anchor))}")
    print(f"{client.requests} request(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
