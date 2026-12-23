"""Replay the refresh rule in cs2p.watch over the real Singapore page history (#33).

Serves the revision that was live at each simulated minute to the production code (`confirmed_state`,
`has_news`, `next_wait`) and checks two things: was every match forecast before its start, and was a
wrong result ever accepted? Writes research/watch_replay.json.
  python -m cs2p.watch_replay
"""

import contextlib
import functools
import io
import json
import tempfile
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path

from cs2p import ingest_liquipedia as ingest
from cs2p import live, watch
from cs2p.swiss import upcoming_round

PAGES = [*live.STAGE_PAGES.values(), live.PLAYOFF_PAGE]
START, END = datetime(2026, 11, 24, 3, tzinfo=UTC), datetime(2026, 12, 14, tzinfo=UTC)
GAPS = (0, 5, 10, 15, 20, 30)   # minutes two reads must agree over
REFRESH = (5, 10, 20)           # minutes from accepted result to logged forecast


def revisions(title: str) -> tuple[list[datetime], list[str]]:
    """Every revision of a page during the event, oldest first (cached after the first run)."""
    times, texts, cont = [], [], {}
    while True:
        d = ingest.cached_query({"prop": "revisions", "titles": title, "rvprop": "ids|timestamp|content",
                                 "rvslots": "main", "rvlimit": 50, "rvstart": "2026-11-22T00:00:00Z",
                                 "rvdir": "newer", "redirects": 1, **cont})
        for r in d["query"]["pages"][0].get("revisions", []):
            times.append(datetime.fromisoformat(r["timestamp"]))
            texts.append(r["slots"]["main"]["content"])
        if "continue" not in d:
            return times, texts
        cont = d["continue"]


def published_form(state: dict) -> str:
    """The parts of web/data.json that the watcher reads."""
    return json.dumps({"stages": [{"stage": n, "matches": state[n]["matches"]} for n in live.STAGE_PAGES],
                       "playoffs": state["playoffs"]})


def forecasts(state: dict) -> set[tuple]:
    """Matches a refresh would log odds for: the next Swiss round, and playoff pairings not yet played."""
    out = set()
    for n in live.STAGE_PAGES:
        seeds = state[n]["seeds"]
        nxt = upcoming_round(16, live.fixed_rounds(seeds, state[n]["matches"])) if seeds else None
        if nxt:
            out |= {(str(n), frozenset((seeds[a], seeds[b]))) for a, b, w in nxt[1] if w is None}
    slots = state["playoffs"]["slots"]
    return out | {("P", frozenset((a, b))) for s, a, b in watch.pairings(slots) if not slots[s]["winner"]}


def replay(gap: int, refresh: int) -> dict:
    history = {t: revisions(t) for t in PAGES}
    now = START

    def current(title: str) -> str:
        times, texts = history[title]
        return texts[max(0, bisect_right(times, now) - 1)]

    parse_stage, parse_playoffs = live.parse_stage, live.parse_playoffs
    tmap, lp = live._team_maps()

    @functools.lru_cache(maxsize=None)
    def stage_of(event: str, title: str, text: str) -> dict:
        ingest.fetch_page = lambda t: text
        return parse_stage(event, title, tmap, lp)

    starts_of = functools.lru_cache(maxsize=None)(watch.match_starts)
    live.fetch_pages = lambda titles, max_age_h=0: {t: {"content": current(t)} for t in titles}
    live.parse_stage = lambda event, title, *maps: stage_of(event, title, current(title))
    live.READ_GAP = timedelta(minutes=gap)
    logged: dict[tuple, datetime] = {}
    accepted: dict[str, datetime] = {}
    reads = refreshes = failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        live.HELD, live.PUBLISHED = Path(tmp) / "held.json", Path(tmp) / "data.json"
        state = live.fetch_state()  # the refresh before the event, which logs Stage 1 Round 1
        live.PUBLISHED.write_text(published_form(state), encoding="utf-8")
        logged.update(dict.fromkeys(forecasts(state), now))
        while now < END:
            reads += 1
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    state, held = live.confirmed_state(max_age_h=0, now=now)
            except ValueError:
                failed += 1
                now += watch.POLL
                continue
            if watch.has_news(state):
                refreshes += 1
                live.PUBLISHED.write_text(published_form(state), encoding="utf-8")
                for key in live.published_results():
                    accepted.setdefault(key, now)
                now += timedelta(minutes=refresh)
                for f in forecasts(state):
                    logged.setdefault(f, now)
            elif state["playoffs"]["status"] == "complete":
                break
            else:
                now += watch.next_wait([s for t in PAGES for s in starts_of(current(t))], held, now)
        now = END
        live.PUBLISHED.unlink()
        final = live.fetch_state()
        live.PUBLISHED.write_text(published_form(final), encoding="utf-8")
        truth = live.published_results()
    began = {}
    for t, scope in zip(PAGES, ("1", "2", "3", "P")):
        for _, _, inner in ingest.find_templates(ingest.COMMENT.sub("", current(t)), "Match"):
            _, p = ingest.split_params(inner)
            codes = [ingest.opponent(p.get(k, ""))[0] for k in ("opponent1", "opponent2")]
            if all(codes):
                pair = frozenset(live.DISPLAY.get(ingest.to_vrs(c, None, tmap, lp)[0].casefold()) for c in codes)
                # Reuse the production clock parser on the match with its result removed.
                began[scope, pair] = watch.match_starts("{{Match|date=" + p["date"] + "}}")[0]
    played = {(k.split("|")[0], frozenset(k.split("|")[3:5])) for k in truth}
    slack = {m: (began[m] - logged[m]).total_seconds() / 60 for m in played if m in logged}
    missed = sorted((m[0], *sorted(m[1])) for m in played if slack.get(m, -1) < 0)
    return {"gap_min": gap, "refresh_min": refresh, "matches": len(played), "logged_before_start": len(played) - len(missed),
            "missed": missed, "smallest_slack_min": round(min(slack.values()), 1),
            "never_played_pairings_logged": len(set(logged) - played),
            "wrong_results_accepted": sorted(set(accepted) - truth),
            "reads": reads, "refreshes": refreshes, "failed_reads": failed}


def main() -> None:
    for t in PAGES:
        revisions(t)  # fill the cache once, before the workers start
    grid = list(product(GAPS, REFRESH))
    with ProcessPoolExecutor(6, max_tasks_per_child=1) as pool:  # replay() patches modules, so never reuse a worker
        rows = list(pool.map(replay, *zip(*grid)))
    out = {"pages": PAGES, "poll_min": watch.POLL.seconds // 60, "production_gap_min": live.READ_GAP.seconds // 60, "runs": rows}
    (live.PROC.parents[1] / "research" / "watch_replay.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print({k: v for k, v in r.items() if k not in ("wrong_results_accepted", "missed")}, r["wrong_results_accepted"], r["missed"][:4])


if __name__ == "__main__":
    main()
