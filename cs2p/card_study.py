"""Swiss card strategies (#30, #31) replayed on every complete 16-team Swiss stage in the cache.

Pre-registered in research/card_strategy.md.
  python -m cs2p.card_study power   # simulations only: cards, threshold, minimum detectable effect
  python -m cs2p.card_study score   # score the saved cards against the real results
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd

from cs2p.elo import PROC, load_matches
from cs2p.ingest_liquipedia import _cache_path, parse_stage
from cs2p.map_model import cluster_ci
from cs2p.pickem import NEED, head_to_head, optimise, score, seed_picks
from cs2p.replay import MIN_HISTORY_MONTHS, actual_codes, correct, swiss_format
from cs2p.run import matchup_matrix
from cs2p.swiss import ADV, ADV_30, ELIM_03, simulate
from cs2p.tier_split import vrs_ranks

ROOT = PROC.parents[1]
RESEARCH = ROOT / "research"
MIN_MATCHES = 10
MAX_UNRANKED = 2
N_SIMS = 10_000
MAX_MDE = 0.10
ROUNDS = {1: 8, 2: 8, 3: 8, 4: 6, 5: 3}


def event_of(page: str) -> str:
    """Cluster label: a Major with its qualifiers and stages is one event; each CCT series is its own."""
    return page if page.startswith("CCT/") else "/".join(page.split("/")[:3])


def strong_advance(outcomes: np.ndarray) -> dict[int, list[int]]:
    """Strategy A: likeliest six to advance take the advance slots, then 3-0, then 0-3 from the rest."""
    p = {c: (outcomes == c).mean(0) for c in (ADV_30, ADV, ELIM_03)}
    adv = [int(t) for t in np.argsort(-(p[ADV_30] + p[ADV]), kind="stable")[:6]]
    top = [int(t) for t in np.argsort(-p[ADV_30], kind="stable") if t not in adv][:2]
    low = [int(t) for t in np.argsort(-p[ELIM_03], kind="stable") if t not in adv + top][:2]
    return {ADV_30: top, ELIM_03: low, ADV: adv}


def load_stages() -> list[dict]:
    """Every stage that meets the pre-registered inclusion rules, teams in seed order."""
    m = load_matches()
    lq = pd.read_csv(PROC / "matches_liquipedia.csv", usecols=["source_page"])
    tm = pd.read_csv(PROC / "liquipedia_team_map.csv")
    tmap = {c: (v if isinstance(v, str) else None) for c, v in zip(tm.code, tm.vrs_name)}
    names = dict(zip(tm.code, tm.liquipedia_name))
    stages = []
    for page, n in lq.source_page.value_counts(sort=False).items():
        if n < 33 or not _cache_path(page).exists():
            continue
        st = parse_stage(page, page, tmap, names)
        st["matches"] = [x for x in st["matches"] if x["round"] in ROUNDS]
        teams = sorted({t for x in st["matches"] for t in (x["team1"], x["team2"])})
        if Counter(x["round"] for x in st["matches"]) != ROUNDS or len(teams) != 16:
            continue
        start = pd.Timestamp(min(x["date"] for x in st["matches"]))
        if start < m.date.min() + pd.DateOffset(months=MIN_HISTORY_MONTHS):
            continue
        h = m[m.date < start]
        played = pd.concat([h.winner, h.loser]).str.casefold().value_counts()
        if min(played.get(t.casefold(), 0) for t in teams) < MIN_MATCHES:
            continue
        if st["seeding_verified"] and len(st["teams"]) == 16 and {t["name"] for t in st["teams"]} == set(teams):
            order, source = [t["name"] for t in sorted(st["teams"], key=lambda t: t["seed"])], "page"
        else:
            rank = vrs_ranks(pd.Series([start] * 16), pd.Series(teams, dtype=object))
            if np.isnan(rank).sum() > MAX_UNRANKED:
                continue
            order, source = [teams[i] for i in np.argsort(np.where(np.isnan(rank), np.inf, rank), kind="stable")], "vrs"
        wins = Counter(x["winner"] for x in st["matches"])
        games = Counter(t for x in st["matches"] for t in (x["team1"], x["team2"]))
        stages.append({"page": page, "event": event_of(page), "start": str(start.date()), "seed_source": source,
                       "major": bool(re.search(r"(Opening|Elimination) Stage$|Major.*/Stage \d$|Cologne/Stage \d$|Singapore/Stage \d$", page)),
                       "format": swiss_format({**st, "event": page}), "teams": order,
                       "round1": [[order.index(x["team1"]), order.index(x["team2"])] for x in st["matches"] if x["round"] == 1],
                       "records": [{"wins": wins[t], "losses": games[t] - wins[t]} for t in order]})
    return sorted(stages, key=lambda s: (s["start"], s["page"]))


def build_cards(st: dict) -> dict:
    """Choose each strategy's card on one set of simulations and evaluate it on another. No results used."""
    if "Singapore" in st["page"]:  # the forecast frozen before the stage, in the same seed order
        P = np.array(json.loads((ROOT / "outputs" / f"picks_stage{st['page'][-1]}.json").read_text(encoding="utf-8"))["p_bo3"])
    else:
        P = matchup_matrix(load_matches(), [(t, t) for t in st["teams"]], pd.Timestamp(st["start"]), {})[0].values
    return cards_from_matrix(P, st["format"] == "all_bo3", st["round1"])


def cards_from_matrix(P: np.ndarray, all_bo3: bool, round1: list) -> dict:
    fixed = [[(a, b, None) for a, b in round1]]
    pick_on, judge_on = (simulate(P, N_SIMS, seed=s, all_bo3=all_bo3, fixed_rounds=fixed, p_bo1=P) for s in (11, 12))
    cards = {"current": optimise(pick_on)[0], "A": strong_advance(pick_on), "seed": seed_picks()}
    passed = {k: score(judge_on, c) >= NEED for k, c in cards.items()}
    diff = lambda k: passed[k].astype(float) - passed["current"]  # noqa: E731
    return {"cards": {k: {str(c): ts for c, ts in v.items()} for k, v in cards.items()},
            "p_clear": {k: float(v.mean()) for k, v in passed.items()},
            "expected_correct": {k: float(score(judge_on, c).mean()) for k, c in cards.items()},
            "diff_var": {k: float(diff(k).var()) for k in ("A", "seed")},
            "vs_seed": head_to_head(judge_on, cards["current"], cards["seed"]),
            "p_3_0_of_3_0_picks": [float((judge_on[:, t] == ADV_30).mean()) for t in cards["current"][ADV_30]],
            "p_advance_of_3_0_picks": [float((judge_on[:, t] <= ADV).mean()) for t in cards["current"][ADV_30]]}


def fallback(cards: dict, threshold: float) -> str:
    """Strategy B: which card it plays."""
    return "seed" if cards["p_clear"]["current"] - cards["p_clear"]["seed"] < threshold else "current"


def power() -> None:
    stages = load_stages()
    with ProcessPoolExecutor(6) as pool:
        for st, built in zip(stages, pool.map(build_cards, stages)):
            st.update(built)
            st.pop("records")  # results stay out of this file
    study = [s for s in stages if "Singapore" not in s["page"]]
    edges = [s["p_clear"]["current"] - s["p_clear"]["seed"] for s in study]
    threshold = round(float(np.median(edges)), 2)
    for s in stages:
        s["B_plays"] = fallback(s, threshold)
    n = len(study)
    var = {"A": [s["diff_var"]["A"] for s in study],
           "B": [s["diff_var"]["seed"] if s["B_plays"] == "seed" else 0.0 for s in study]}
    mean = {"A": np.mean([s["p_clear"]["A"] - s["p_clear"]["current"] for s in study]),
            "B": np.mean([s["p_clear"][s["B_plays"]] - s["p_clear"]["current"] for s in study])}
    z = 2.2414 + 0.8416  # two-sided 2.5% and 80% power
    out = {"stages": n, "majors": sum(s["major"] for s in study), "events": len({s["event"] for s in study}),
           "fallback_threshold": threshold, "fallback_plays_seed": sum(s["B_plays"] == "seed" for s in study),
           "mde": {k: float(z * np.sqrt(np.sum(v)) / n) for k, v in var.items()},
           "model_expected_difference": {k: float(v) for k, v in mean.items()},
           "model_p_clear": {k: float(np.mean([s["p_clear"][k] for s in study])) for k in ("current", "A", "seed")}}
    out["rule_1"] = {k: "descriptive only" if v > MAX_MDE else "tested" for k, v in out["mde"].items()}
    out["inputs_sha256"] = {f: sha256((PROC / f).read_bytes()).hexdigest()
                            for f in ("matches.csv", "matches_liquipedia.csv", "liquipedia_team_map.csv", "vrs_points.csv")}
    print(json.dumps(out, indent=2))
    (RESEARCH / "card_power.json").write_text(json.dumps({**out, "cards": stages}, indent=1) + "\n")


def compare(rows: list[dict], key: str) -> dict:
    """Clearing rate and mean correct for one strategy minus the current card, clustered by event."""
    ev = np.array([r["event"] for r in rows])
    hit = np.array([(r["correct"][key] >= NEED) - float(r["correct"]["current"] >= NEED) for r in rows])
    pts = np.array([r["correct"][key] - r["correct"]["current"] for r in rows], dtype=float)
    return {"cleared_difference": float(hit.mean()), "ci_97.5": cluster_ci(hit, ev, 0.975),
            "better": int((hit > 0).sum()), "worse": int((hit < 0).sum()),
            "correct_difference": float(pts.mean()), "correct_ci_95": cluster_ci(pts, ev, 0.95)}


def summarise(rows: list[dict]) -> dict:
    keys = ("current", "A", "B", "seed")
    return {"stages": len(rows), "events": len({r["event"] for r in rows}),
            "cleared": {k: sum(r["correct"][k] >= NEED for r in rows) for k in keys},
            "mean_correct": {k: float(np.mean([r["correct"][k] for r in rows])) for k in keys},
            "model_expected_cleared": {k: float(sum(r["p_clear"][k] for r in rows)) for k in ("current", "A", "seed")},
            "three_zero_picks": {"picks": 2 * len(rows),
                                 "expected_3_0": float(sum(sum(r["p_3_0_of_3_0_picks"]) for r in rows)),
                                 "went_3_0": sum(r["three_zero"][0] for r in rows),
                                 "expected_advance": float(sum(sum(r["p_advance_of_3_0_picks"]) for r in rows)),
                                 "advanced": sum(r["three_zero"][1] for r in rows)}}


def add_results(cards: list[dict]) -> list[dict]:
    records = {s["page"]: s["records"] for s in load_stages()}
    for s in cards:
        actual = actual_codes(records[s["page"]])
        got = {k: correct({int(c): ts for c, ts in v.items()}, actual) for k, v in s["cards"].items()}
        s["correct"] = {**got, "B": got[s["B_plays"]]}
        top = actual[s["cards"]["current"][str(ADV_30)]]
        s["three_zero"] = [int((top == ADV_30).sum()), int((top <= ADV).sum())]
    return cards


def score_cards() -> None:
    saved = json.loads((RESEARCH / "card_power.json").read_text())
    rows = add_results(saved["cards"])
    study = [r for r in rows if "Singapore" not in r["page"]]
    out = {"rule_1": saved["rule_1"], "all": {**summarise(study), **{k: compare(study, k) for k in ("A", "B", "seed")}}}
    ok = {k: out["all"][k]["cleared_difference"] for k in ("A", "B")
          if saved["rule_1"][k] == "tested" and out["all"][k]["ci_97.5"][0] > 0}
    out["decision"] = f"Rule 2: {max(ok, key=ok.get)} ships." if ok else "No candidate ships. The current search stays."
    for name, flag in (("majors", True), ("other_events", False)):
        part = [r for r in study if r["major"] == flag]
        out[name] = {**summarise(part), **{k: compare(part, k) for k in ("A", "B", "seed")}}
    out["singapore"] = summarise([r for r in rows if "Singapore" in r["page"]])
    out["stage_scores"] = [{k: r[k] for k in ("page", "start", "seed_source", "correct", "B_plays")} for r in rows]
    (RESEARCH / "card_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "stage_scores"}, indent=1))


if __name__ == "__main__":
    {"power": power, "score": score_cards}[sys.argv[1]]()
