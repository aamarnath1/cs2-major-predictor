import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cs2p import live, watch
from cs2p.teams import STAGE1

NOON = datetime(2026, 11, 24, 12, tzinfo=UTC)
RIGHT, WRONG = STAGE1[0], STAGE1[8]


@pytest.fixture
def feed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """Serve one Stage 1 match whose winner the test sets (None: not on the page)."""
    page = {"winner": None}

    def stage(event: str, title: str, *maps: dict) -> dict:
        matches = [{"round": 1, "date": "2026-11-24", "team1": RIGHT[1], "team2": WRONG[1], "winner": page["winner"]}]
        return {"teams": [], "start_date": None,
                "matches": matches if title == live.STAGE_PAGES[1] and page["winner"] else []}

    monkeypatch.setattr(live, "fetch_pages", lambda *args, **kwargs: {live.PLAYOFF_PAGE: {"content": ""}})
    monkeypatch.setattr(live, "_team_maps", lambda: ({}, {}))
    monkeypatch.setattr(live, "parse_stage", stage)
    monkeypatch.setattr(live, "HELD", tmp_path / "held.json")
    monkeypatch.setattr(live, "PUBLISHED", tmp_path / "data.json")
    return page


def winners(minutes: int) -> list[str]:
    return [m["winner"] for m in live.confirmed_state(now=NOON + timedelta(minutes=minutes))[0][1]["matches"]]


def test_single_conflicting_read_is_held_back(feed: dict) -> None:
    feed["winner"] = WRONG[1]
    assert winners(0) == []
    feed["winner"] = RIGHT[1]
    assert winners(5) == []
    assert winners(19) == []  # 19 minutes after the first read, but only 14 with this winner
    assert winners(20) == [RIGHT[0]]


def test_result_that_disappears_starts_over(feed: dict) -> None:
    feed["winner"] = RIGHT[1]
    winners(0)
    feed["winner"] = None
    winners(5)
    feed["winner"] = RIGHT[1]
    assert winners(16) == []
    assert winners(31) == [RIGHT[0]]


def test_published_result_needs_no_second_read(feed: dict) -> None:
    feed["winner"] = RIGHT[1]
    match = {"round": 1, "date": "2026-11-24", "a": WRONG[0], "b": RIGHT[0], "winner": RIGHT[0]}
    live.PUBLISHED.write_text(json.dumps({"stages": [{"stage": 1, "matches": [match]}], "playoffs": {}}), encoding="utf-8")
    assert winners(0) == [RIGHT[0]]


def test_new_playoff_result_is_held_but_the_pairing_is_not() -> None:
    text = ("|R1M1={{Match|opponent1={{TeamOpponent|a}}|opponent2={{TeamOpponent|b}}|finished=true"
            "|date=December 10, 2026|map1={{Map|map=Nuke|finished=true|t1t=13|t2t=2}}}}")
    names = {"a": RIGHT[1], "b": WRONG[1]}
    held = live.parse_playoffs(text, names, {}, lambda scope, matches: [])
    assert held["slots"]["R1M1"] == {"a": RIGHT[0], "b": WRONG[0], "winner": None, "date": None}
    assert held["status"] == "upcoming"
    assert live.parse_playoffs(text, names, {})["slots"]["R1M1"]["winner"] == RIGHT[0]


def test_match_starts_reads_unfinished_matches() -> None:
    def match(date: str, more: str = "") -> str:
        return "{{Match|opponent1={{TeamOpponent|a}}|opponent2={{TeamOpponent|b}}|date=" + date + more + "}}"

    text = "\n".join([
        match("November 24, 2026 - 20:00 {{Abbr/SGT}}"),
        match("November 24, 2026 - 20:00 {{Abbr/CST}}"),  # US or China: can't tell
        match("November 24, 2026"),                        # no time published yet
        match("November 24, 2026 - 12:00 {{Abbr/SGT}}", "|finished=true"),
    ])
    assert watch.match_starts(text) == [NOON, None]


def test_next_wait() -> None:
    def wait(*starts: datetime | None, held: list[str] | None = None) -> int:
        return watch.next_wait(list(starts), held or [], NOON).seconds // 60

    at = lambda minutes: NOON + timedelta(minutes=minutes)
    assert wait() == 60
    assert wait(at(300)) == 60
    assert wait(at(40), at(300)) == 40
    assert wait(at(2)) == 5
    assert wait(at(-30), at(300)) == 5  # under way
    assert wait(None) == 5
    assert wait(at(300), held=["x"]) == 5
