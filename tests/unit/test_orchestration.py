"""The parts of the pipeline that live in YAML.

Configuration and schedule are two halves of one decision here, and they are
written in different files by different tools. A test is the only thing that can
hold them together.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import yaml

from betmodel.config import available_leagues, load_league

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER = ROOT / "tools/capture-timer"


def _crons() -> list[str]:
    text = (WORKER / "wrangler.toml").read_text()
    match = re.search(r"crons\s*=\s*\[(.*?)\]", text, re.S)
    assert match, "the Worker declares no cron"
    return re.findall(r'"([^"]+)"', match.group(1))


def _cron_minutes(expression: str) -> int:
    match = re.match(r"\*/(\d+) ", expression)
    assert match, f"cannot read a cadence from {expression!r}"
    return int(match.group(1))


def test_the_trigger_is_fast_enough_for_the_close_window_every_league_configured():
    """The coupling that must not be broken by editing one file.

    Narrowing the close window without speeding the trigger leaves fixtures with
    no close at all, and a close missed is unrecoverable at any price. Measured
    before the change: a 60-minute window on a 10-minute trigger reached its
    target band on 27% of fixtures, worst case 33.6 minutes out. Three ticks per
    fixture is the floor.
    """
    cadence = min(_cron_minutes(c) for c in _crons())
    for league in available_leagues():
        close = load_league(league).odds.close
        ticks = close.window_minutes / cadence
        assert ticks >= 3, (
            f"{league}: a {close.window_minutes:.0f}-minute window on a "
            f"{cadence}-minute trigger is only {ticks:.1f} ticks per fixture"
        )


def test_the_close_window_is_the_same_for_every_league():
    """It differed only because one trigger was unreliable. That reason is gone."""
    windows = {load_league(l).odds.close.window_minutes for l in available_leagues()}
    assert len(windows) == 1, f"windows have diverged again: {windows}"


def test_the_worker_lead_is_wider_than_the_capture_window():
    """Firing early costs nothing, since the capture re-reads the window and
    declines. Firing late costs a close."""
    lead = int(re.search(r"CLOSE_LEAD_MINUTES\s*=\s*(\d+)",
                         (WORKER / "src/worker.js").read_text()).group(1))
    for league in available_leagues():
        assert lead >= load_league(league).odds.close.window_minutes


def test_the_worker_discovers_leagues_rather_than_listing_them():
    """Adding a league must not need a change here, which is only true if the
    manifest is read."""
    source = (WORKER / "src/worker.js").read_text()
    assert "public/index.json" in source
    for league in available_leagues():
        assert f'"{league}"' not in source, f"{league} is hardcoded in the Worker"


@pytest.mark.parametrize("workflow", ["capture", "refresh", "tests"])
def test_every_workflow_parses(workflow):
    yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())


def test_the_capture_workflow_republishes_only_when_a_price_landed():
    """Otherwise the published tree is rewritten several times an hour with an
    identical payload and a fresh timestamp.

    On `priced`, not `appended`. Every polled tick refreshes capture_watch.csv,
    so `appended` was true on almost every tick, and the rescue it also gated is
    a billed request: 240 of them in September, most with nothing to rescue.
    """
    text = (ROOT / ".github/workflows/capture.yml").read_text()
    assert "steps.opens.outputs.priced == 'true'" in text
    assert "steps.closes.outputs.priced == 'true'" in text
    assert "outputs.appended" not in text, "a gate still fires on a watch-only commit"


def _steps(workflow, job):
    spec = yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())
    return {s.get("name"): s for s in spec["jobs"][job]["steps"]}


def test_a_price_whose_publish_failed_is_published_on_a_later_tick():
    steps = _steps("capture", "capture")
    names = list(steps)
    assert names.index("Is a republish owed from an earlier tick") < names.index("Republish signals")
    for name in ("Republish signals", "Commit the published tree"):
        assert "steps.owed.outputs.due == 'true'" in steps[name]["if"]


def test_the_refresh_publishes_from_the_newest_main():
    """Its checkout is minutes old. Committing the data pulls; publishing before that
    would overwrite what a capture tick published meanwhile."""
    names = list(_steps("refresh", "refresh"))
    assert names.index("Commit the data") < names.index("Publish") < names.index("Commit")


@pytest.mark.parametrize("workflow,job,name", [
    ("capture", "capture", "Republish signals"), ("refresh", "refresh", "Publish")])
def test_one_leagues_publish_error_does_not_swallow_anothers_alert(workflow, job, name, tmp_path):
    """Run as the runner does, with a betmodel whose publish fails."""
    import re
    import subprocess

    fake = tmp_path / "betmodel"
    fake.write_text('#!/bin/sh\necho "$@" >> "$LOG"\ncase "$*" in *publish*) exit 1;; esac\n')
    fake.chmod(0o755)
    script = re.sub(r"\$\{\{.*?\}\}", "all", _steps(workflow, job)[name]["run"])
    done = subprocess.run(["bash", "-e", "-c", script], env={
        "PATH": f"{tmp_path}:/usr/bin:/bin", "LOG": str(tmp_path / "log")})
    assert (tmp_path / "log").read_text().split("\n")[:3] == ["all publish", "index", "all notify"]
    assert done.returncode == 1, "the failure must still redden the run"


def test_the_published_commit_does_not_skip_ci():
    """The alert reads the previously committed signals file as its baseline, so
    a commit that never lands leaves the next run comparing against a stale
    snapshot."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/capture.yml").read_text())
    steps = workflow["jobs"]["capture"]["steps"]
    publish = [s for s in steps if "public" in s.get("with", {}).get("paths", "").split()]
    assert publish, "no step commits the published tree"
    assert all(s["with"]["skip_ci"] == "false" for s in publish)


def test_the_alert_outbox_is_committed_with_the_signals_file():
    """The next run treats every bet in the committed signals file as alerted. The
    outbox is the only record that one never arrived, so a commit carrying the
    signals without it loses that alert for good."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/capture.yml").read_text())
    steps = workflow["jobs"]["capture"]["steps"]
    publish = [s for s in steps if "public" in s.get("with", {}).get("paths", "").split()]
    assert all("data/*/alert_outbox.json" in s["with"]["paths"].split() for s in publish)
    refresh = yaml.safe_load((ROOT / ".github/workflows/refresh.yml").read_text())
    commits = [s for s in refresh["jobs"]["refresh"]["steps"]
               if "public" in s.get("with", {}).get("paths", "").split()]
    assert commits and all("data" in s["with"]["paths"].split() for s in commits)


def test_the_capture_job_installs_only_what_capture_needs():
    """A conda solve here is the difference between reaching the API in forty-five
    seconds and four minutes, for a price that moves."""
    text = (ROOT / ".github/workflows/capture.yml").read_text()
    assert "--no-deps" in text
    assert "scipy" not in text and "penaltyblog" not in text


def test_the_residential_stages_are_the_ones_given_the_proxy():
    """Which stages need it is data, in the league config."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/refresh.yml").read_text())
    steps = workflow["jobs"]["refresh"]["steps"]
    proxied = {
        s["name"].lower() for s in steps
        if "SOFASCORE_PROXY_URL" in (s.get("env") or {})
    }
    needed = {
        stage for league in available_leagues()
        for stage in load_league(league).residential_stages
    }
    for stage in needed:
        assert any(stage in name for name in proxied), f"{stage} runs without the proxy"


def test_the_capture_install_does_not_strip_dependencies_from_pandas():
    """--no-deps must apply to this package alone.

    Listing it beside the runtime dependencies applied it to all of them, so
    pandas installed without numpy and every capture failed on import. The
    workflow reported it because the step does not swallow its exit code.
    """
    text = (ROOT / ".github/workflows/capture.yml").read_text()
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith("pip install")]
    assert lines, "no install line found"
    for line in lines:
        if "--no-deps" in line:
            assert "pandas" not in line, (
                "--no-deps is on the same command as pandas, which strips numpy"
            )


def test_the_staleness_check_runs_whatever_happened_before_it():
    """A monitor that only runs when the thing it monitors succeeded is silent
    exactly when it is needed. If the xG step fails or never runs, that IS the
    condition to alert on."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/refresh.yml").read_text())
    steps = workflow["jobs"]["refresh"]["steps"]
    check = [s for s in steps if "staleness" in s.get("name", "").lower()]
    assert check, "no staleness step in the refresh workflow"
    assert check[0].get("if") == "always()"
    # And it must sit after the stage it watches, or it measures the old state.
    names = [s.get("name", "") for s in steps]
    assert names.index(check[0]["name"]) > names.index("xG")


def test_every_data_file_has_something_that_writes_it():
    """A data file nobody writes is a snapshot pretending to be state.

    Six of them survived the migration: the old CSL schedule and xG tables, a
    market comparison, and three Liga MX research files. They sat in `data/`
    with plausible names and timestamps frozen at the migration, which is exactly
    what a live file looks like the moment its pipeline stops. One was asked about
    directly -- "does the workflow update this?" -- and the honest answer was no,
    and had been no since the day it was copied in.

    The check is against the path helpers rather than a list, so a file added
    later is covered without editing this test.
    """
    import glob
    import os
    import re

    from betmodel import paths
    from betmodel.config import load_all

    source = pathlib.Path(paths.__file__).read_text()
    known = set(re.findall(r'os\.path\.join\(self\.root, "([^"]+)"\)', source))
    assert "matches.csv" in known, "the pattern no longer reads paths.py"

    orphans = []
    for league, config in load_all().items():
        # An auxiliary table is named by the league's own config, not by a helper.
        named = known | {source.file for source in config.model.auxiliary}
        for path in glob.glob(os.path.join(paths.for_league(league).root, "*.csv")):
            if os.path.basename(path) not in named:
                orphans.append(f"{league}/{os.path.basename(path)}")
    assert not orphans, (
        "no path helper names these, so nothing in the pipeline writes them: "
        + ", ".join(sorted(orphans))
    )


# --------------------------------------------------------------------------- #
# the anchor rescue's position in the pipeline
# --------------------------------------------------------------------------- #

def _step_names(workflow: str, job: str) -> list[str]:
    spec = yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())
    return [s.get("name") or "" for s in spec["jobs"][job]["steps"]]


@pytest.mark.parametrize("workflow,job", [("capture", "capture"), ("refresh", "refresh")])
def test_the_anchor_is_fetched_before_anything_is_published(workflow, job):
    """Order is the whole design, not a detail.

    The engine refuses to fire an edge it could not calibrate, and the notifier
    warns about one. If publish ran before the rescue, every newly listed fixture
    would produce a warning first and a bet second -- two messages for one
    decision, the first of them wrong. Running the rescue first is what makes the
    warning mean "the fetch was tried and did not help" rather than "the fetch has
    not happened yet".
    """
    names = _step_names(workflow, job)
    anchor = next(i for i, n in enumerate(names) if "Anchor for a stranded edge" in n)
    publish = next(i for i, n in enumerate(names) if n in {"Publish", "Republish signals"})
    assert anchor < publish, f"{workflow}: the rescue must precede publish"


def test_the_rescue_is_bought_only_by_a_capture_that_priced():
    """Spend is bounded by the trigger. On an idle tick no price appeared, so
    nothing can have become stranded, and a metered provider must not be touched
    to discover that. A refreshed unpriced sighting is not a price."""
    spec = yaml.safe_load((ROOT / ".github/workflows/capture.yml").read_text())
    step = next(s for s in spec["jobs"]["capture"]["steps"]
                if "Anchor for a stranded edge" in (s.get("name") or ""))
    assert "steps.opens.outputs.priced == 'true'" in step["if"]


def test_a_tick_where_only_the_anchor_landed_still_republishes():
    """That tick is precisely the one that turns `unanchored` into a bet.

    Without the anchor step in the republish gate the rescue would write the
    anchor to disk and never publish the signal it unlocked, which is the whole
    point of fetching it.
    """
    text = (ROOT / ".github/workflows/capture.yml").read_text()
    republish = text.split("Republish signals", 1)[1].split("- name:", 1)[0]
    assert "steps.anchor.outputs.priced == 'true'" in republish


# --------------------------------------------------------------------------- #
# one dispatch per tick
# --------------------------------------------------------------------------- #

def test_the_worker_sends_one_capture_dispatch_a_tick():
    """The capture group keeps one pending run and each dispatch replaces it.

    One dispatch per league per kind -- up to four a tick -- meant a queued
    close was routinely replaced by the next open tick: 16 of 26 CSL and 34 of
    44 Liga MX close slots captured in September. One per tick makes the run
    that replaces another the same tick.
    """
    source = (WORKER / "src/worker.js").read_text()
    calls = re.findall(r"(?<!function )\bdispatch\(env,", source)
    assert len(calls) == 1, f"{len(calls)} capture dispatch sites in the Worker"
    assert '"tick"' in source


def test_the_capture_workflow_accepts_the_worker_s_tick():
    spec = yaml.safe_load((ROOT / ".github/workflows/capture.yml").read_text())
    triggers = spec.get("on", spec.get(True))  # PyYAML reads a bare `on` as True
    assert "tick" in triggers["repository_dispatch"]["types"]


def test_closes_run_before_opens():
    """Nothing downstream outranks a close: it has a hard deadline at kickoff."""
    names = _step_names("capture", "capture")
    assert names.index("Closing lines") < names.index("Opening lines")
