"""A fixture discovery just added is asked about at once, not at the next interval.

The case that made this necessary: Liga MX's Apertura 2026 semifinal Monterrey v
Guadalajara reached the schedule at 11:31 on 2026-11-30 and Pinnacle was first
asked at 12:01, its next two-hourly slot. It was already priced, so its opener
could never be shown to be one, the anchor gate refused it and the fixture
published uncalibrated. Whether Pinnacle opened before 11:31 or inside that half
hour cannot be told from what was recorded; this closes the half hour (D46).

Keyed on discovery's own report, not on "no sighting yet": a fixture can also
lack a sighting because a book quotes it on another day or under an unmapped
name, and neither records one, so that rule would spend a request every tick.
"""

from __future__ import annotations

import pathlib

import yaml

from betmodel import cli
from betmodel.fixtures import discover as discover_module
from betmodel.odds import capture_open as co

WORKFLOW = pathlib.Path(__file__).parents[2] / ".github/workflows/capture.yml"


def _spy_opens(monkeypatch):
    calls = {}

    def fake(league, config, **kw):
        calls[league] = (kw["ignore_schedule"], kw["trigger"])
        return {}

    monkeypatch.setattr(co, "capture_opens", fake)
    return calls


def test_a_league_with_new_fixtures_asks_every_book_now(monkeypatch):
    calls = _spy_opens(monkeypatch)
    assert cli.main(["all", "capture-opens", "--new-fixtures-in", "ligamx"]) == 0
    assert calls["ligamx"] == (True, co.TRIGGER_SCHEDULE), (
        "asked now, and recorded as the scheduled capture it is, not a manual fetch"
    )
    assert calls["csl"] == (False, co.TRIGGER_SCHEDULE), "other leagues keep their pacing"


def test_several_leagues_can_be_named(monkeypatch):
    calls = _spy_opens(monkeypatch)
    assert cli.main(["all", "capture-opens", "--new-fixtures-in", "csl,ligamx"]) == 0
    assert calls["csl"][0] and calls["ligamx"][0]


def test_an_empty_list_changes_nothing(monkeypatch):
    calls = _spy_opens(monkeypatch)
    assert cli.main(["all", "capture-opens", "--new-fixtures-in", ""]) == 0
    assert not any(ignore for ignore, _ in calls.values())


def test_an_unknown_league_is_refused(monkeypatch):
    _spy_opens(monkeypatch)
    assert cli.main(["all", "capture-opens", "--new-fixtures-in", "epl"]) == 2


def test_a_manual_fetch_still_says_manual_when_the_league_also_gained_fixtures(monkeypatch):
    calls = _spy_opens(monkeypatch)
    cli.main(["all", "capture-opens", "--ignore-schedule-for", "ligamx",
              "--new-fixtures-in", "ligamx"])
    assert calls["ligamx"] == (True, co.TRIGGER_MANUAL)


# --------------------------------------------------------------------------- #
# discovery names the leagues it added to
# --------------------------------------------------------------------------- #

def _run_discover(monkeypatch, tmp_path, added_by_league, argv):
    monkeypatch.setattr(discover_module, "discover",
                        lambda league, config, **kw: {"scheduled": 4,
                                                      "added": added_by_league.get(league, 0)})
    out = tmp_path / "github_output"
    out.write_text("")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    cli.main(argv)
    return out.read_text()


def test_discovery_names_every_league_it_added_to_on_one_line(monkeypatch, tmp_path):
    """One line: a step output keeps only the last value written for a name."""
    text = _run_discover(monkeypatch, tmp_path, {"csl": 1, "ligamx": 2}, ["all", "discover"])
    assert text.count("discovered=") == 1
    assert "discovered=csl,ligamx" in text


def test_discovery_that_added_nothing_names_nothing(monkeypatch, tmp_path):
    assert "discovered" not in _run_discover(monkeypatch, tmp_path, {}, ["all", "discover"])


def test_a_dry_run_names_nothing(monkeypatch, tmp_path):
    text = _run_discover(monkeypatch, tmp_path, {"ligamx": 1}, ["all", "discover", "--dry-run"])
    assert "discovered" not in text


# --------------------------------------------------------------------------- #
# the workflow carries it from one step to the next
# --------------------------------------------------------------------------- #

def test_the_opens_step_reads_what_discovery_reported():
    spec = yaml.safe_load(WORKFLOW.read_text())
    steps = {s.get("name"): s for s in spec["jobs"]["capture"]["steps"]}
    assert steps["Discover new fixtures"]["id"] == "discover"
    opens = steps["Opening lines"]
    assert opens["env"]["DISCOVERED"] == "${{ steps.discover.outputs.discovered }}"
    assert '--new-fixtures-in "$DISCOVERED"' in opens["run"]
    names = list(steps)
    assert names.index("Discover new fixtures") < names.index("Opening lines")
