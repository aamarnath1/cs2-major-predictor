"""Wait for new Major results, then refresh the forecasts once.

  python -m cs2p.watch

Reads the result pages every 5 minutes while a listed match is under way or a result is waiting to be
confirmed, and otherwise sleeps until the next listed start (an hour at most). When there is something
new to publish it runs `cs2p.run` and exits, so the caller can check, commit and start it again.
"""

import json
import re
import time
from datetime import UTC, datetime, timedelta, timezone

import requests

from cs2p import live, run
from cs2p.ingest_liquipedia import COMMENT, TRUE, fetch_pages, find_templates, parse_date, parse_matches, split_params

POLL = timedelta(minutes=5)
IDLE = timedelta(hours=1)
UTC_OFFSET = {"UTC": 0, "GMT": 0, "BST": 1, "CET": 1, "CEST": 2, "EET": 2, "EEST": 3, "MSK": 3, "SGT": 8, "KST": 9,
              "BRT": -3, "EDT": -4, "EST": -5, "CDT": -5, "PDT": -7, "PST": -8}  # CST is ambiguous, so left out


def match_starts(text: str) -> list[datetime | None]:
    """Listed start of every unfinished match with a time; None when its time zone is unknown."""
    text, out = COMMENT.sub("", text), []
    for _, _, inner in find_templates(text, "Match"):
        _, p = split_params(inner)
        when = p.get("date", "")
        day, clock = parse_date(when), re.search(r"\b(\d{1,2}):(\d{2})\b", when)
        if not (day and clock) or p.get("finished", "").lower() in TRUE or parse_matches("{{" + inner + "}}")[0]:
            continue
        zone = re.search(r"Abbr/(\w+)", when)
        offset = UTC_OFFSET.get(zone.group(1).upper()) if zone else None
        out.append(None if offset is None else datetime.fromisoformat(day).replace(
            hour=int(clock.group(1)), minute=int(clock.group(2)), tzinfo=timezone(timedelta(hours=offset))))
    return out


def next_wait(starts: list[datetime | None], held: list[str], now: datetime) -> timedelta:
    """Poll while a match is on, a result is held or a start can't be read; otherwise sleep to the next start."""
    if held or any(s is None or s <= now for s in starts):
        return POLL
    return max(POLL, min([IDLE, *(s - now for s in starts)]))


def pairings(slots: dict) -> set[tuple]:
    """Playoff matches with both teams known."""
    return {(slot, m["a"], m["b"]) for slot, m in slots.items() if m["a"] and m["b"]}


def has_news(state: dict) -> bool:
    """True when the state has a result or a playoff pairing that the site doesn't show yet."""
    results = {live.result_key(str(n), m) for n in live.STAGE_PAGES for m in state[n]["matches"]}
    slots = state["playoffs"]["slots"]
    results |= {live.result_key("P", {**m, "round": slot}) for slot, m in slots.items() if m["winner"]}
    shown = json.loads(live.PUBLISHED.read_text(encoding="utf-8"))["playoffs"].get("slots", {})
    return bool(results - live.published_results() or pairings(slots) - pairings(shown))


def main() -> None:
    pages = [*live.STAGE_PAGES.values(), live.PLAYOFF_PAGE]
    while True:
        try:
            state, held = live.confirmed_state(max_age_h=0)
        except (ValueError, requests.RequestException) as exc:  # a half-edited page or a network error
            print(f"{datetime.now(UTC):%H:%M} UTC read failed, trying again: {exc}", flush=True)
            time.sleep(POLL.total_seconds())
            continue
        if has_news(state):
            run.main()
            return
        if state["playoffs"]["status"] == "complete":
            print("The Major is over and the site is up to date.")
            return
        texts = [p["content"] or "" for p in fetch_pages(pages).values()]  # just cached by the read above
        wait = next_wait([s for t in texts for s in match_starts(t)], held, datetime.now(UTC))
        print(f"{datetime.now(UTC):%H:%M} UTC nothing new ({len(held)} held), next read in {wait}", flush=True)
        time.sleep(wait.total_seconds())


if __name__ == "__main__":
    main()
