"""Phase 3: rate players, build each team from the five who play, forecast series.

Pre-registered in research/phase3_players.md.
  python -m cs2p.player_model develop     # tune on 2025, compare on Jan-May 2026, freeze up to two
  python -m cs2p.player_model holdout     # score each frozen candidate once on Jun-Dec 2026
  python -m cs2p.player_model secondary   # calibration and player-key collisions
"""

import json
import sys
from hashlib import sha256

import numpy as np
import pandas as pd

from cs2p.data_quality import calibration, liquipedia_series, lineup_section, link
from cs2p.elo import PROC, load_matches
from cs2p.lineups import player_key
from cs2p.map_model import HOLD, TUNE, VALID, candidate_probs, cluster_ci, ll, setup, window
from cs2p.zoo import logit, sig

ROOT = PROC.parents[1]
K_GRID = (8, 12, 16, 24, 32)
W_GRID = tuple(np.round(np.linspace(0, 1, 11), 2))
MAX_ROSTER_AGE = 21
MIN_GAMES, MIN_RATED = 10, 4
CHANGE_LOOKBACK = pd.Timedelta(days=60)
INIT, SCALE = 1500.0, 400.0
ALPHA_HOLDOUT = 0.05 / 3
M2_FROZEN = {"k": 16, "margin": True, "delta": 0.30720242200528763}  # phase 2, research/phase2_frozen.json


def nick(key: str) -> str:
    """Player key used here: case-folded nickname without a Liquipedia disambiguation suffix."""
    return player_key(key).split(" (")[0]


# ---------------------------------------------------------------- lineups known at forecast time
def forecast_lineups(H: pd.DataFrame) -> tuple[list, list, np.ndarray]:
    """Lineup per side of each history row: event lineup, else VRS roster public before match day
    and at most MAX_ROSTER_AGE days old, else None. Returns (a lineups, b lineups, source codes)."""
    lq = liquipedia_series()
    _, lq = lineup_section(pd.read_csv(PROC / "lineups.csv"), lq)
    idx = link(H, lq)
    tr = pd.read_csv(PROC / "team_rosters.csv", parse_dates=["effective", "available"])
    by_team = {t: (g.available.values, g.effective.values, g.roster.values) for t, g in tr.groupby("team")}

    def roster_before(team: str, day: pd.Timestamp) -> tuple | None:
        hit = by_team.get(team)
        if hit is None:
            return None
        j = np.searchsorted(hit[0], np.datetime64(day), side="left") - 1
        if j < 0 or (day - pd.Timestamp(hit[1][j])).days > MAX_ROSTER_AGE:
            return None
        return tuple(sorted({nick(p) for p in hit[2][j].split(",")}))

    la, lb, src = [], [], []
    for i, (d, a, b) in enumerate(zip(H.date, H.a, H.b)):
        ev_a = lq.w_lineup.iat[idx[i]] if idx[i] >= 0 else None
        ev_b = lq.l_lineup.iat[idx[i]] if idx[i] >= 0 else None
        sides, codes = [], []
        for ev, team in ((ev_a, a), (ev_b, b)):
            if isinstance(ev, str):
                sides.append(tuple(sorted({nick(p) for p in ev.split(",")}))); codes.append("event")
            else:
                r = roster_before(team, d)
                sides.append(r); codes.append("vrs" if r else "none")
        la.append(sides[0]); lb.append(sides[1]); src.append("/".join(codes))
    return la, lb, np.array(src)


# ---------------------------------------------------------------- player Elo, walk-forward
def run_player_elo(H: pd.DataFrame, la: list, lb: list, k: float) -> dict:
    """Per history row: P(a wins) from player ratings, whether the coverage rule holds, and whether
    either side's lineup changed against its known lineup at least 60 days earlier."""
    rating: dict[str, float] = {}
    games: dict[str, int] = {}
    seen: dict[str, list] = {}  # team -> [(date, lineup)] in date order
    n = len(H)
    p, covered, changed = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)

    def team_rating(lineup: tuple) -> float:
        rated = [rating[x] for x in lineup if x in rating]
        fill = float(np.mean(rated)) if rated else INIT
        return float(np.mean([rating.get(x, fill) for x in lineup]))

    def lineup_changed(team: str, lineup: tuple, day: pd.Timestamp) -> bool:
        old = [l for d, l in seen.get(team, []) if d <= day - CHANGE_LOOKBACK]
        return bool(old) and bool(set(lineup) - set(old[-1]))

    days = H.groupby("date", sort=True).indices
    for day in sorted(days):
        rows = days[day]
        for i in rows:  # forecasts: ratings from earlier days only
            a_l, b_l = la[i], lb[i]
            if not a_l or not b_l:
                continue
            ra, rb = team_rating(a_l), team_rating(b_l)
            p[i] = 1 / (1 + 10 ** ((rb - ra) / SCALE))
            covered[i] = all(sum(games.get(x, 0) >= MIN_GAMES for x in l) >= MIN_RATED for l in (a_l, b_l))
            changed[i] = lineup_changed(H.a.iat[i], a_l, day) or lineup_changed(H.b.iat[i], b_l, day)
        for i in rows:  # then this day's results, using the same forecast-time lineups
            a_l, b_l = la[i], lb[i]
            if not a_l or not b_l:
                continue
            for team, lineup in ((H.a.iat[i], a_l), (H.b.iat[i], b_l)):
                seen.setdefault(team, []).append((day, lineup))
                rated = [rating[x] for x in lineup if x in rating]
                for x in lineup:
                    rating.setdefault(x, float(np.mean(rated)) if rated else INIT)
            e = 1 / (1 + 10 ** ((team_rating(b_l) - team_rating(a_l)) / SCALE))  # a = winner
            for x in a_l:
                rating[x] += k * (1 - e); games[x] = games.get(x, 0) + 1
            for x in b_l:
                rating[x] -= k * (1 - e); games[x] = games.get(x, 0) + 1
    return {"p": p, "covered": covered, "changed": changed, "players": set(rating)}


# ---------------------------------------------------------------- evaluation
def history_frame() -> pd.DataFrame:
    m = load_matches()
    return pd.DataFrame({"date": m.date.values, "a": m.winner.str.casefold().values, "b": m.loser.str.casefold().values})


def to_features(S: dict, H: pd.DataFrame, run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map history-row outputs onto features rows (same day, same teams, same winner give the same forecast)."""
    key = {(d, a, b): i for i, (d, a, b) in enumerate(zip(H.date, H.a, H.b))}
    j = np.array([key.get((d, a, b), -1) for d, a, b in zip(S["F"].date, S["F"].a, S["F"].b)])
    ok = j >= 0
    cov = np.where(ok, run["covered"][j.clip(0)], False)
    p = np.where(cov, run["p"][j.clip(0)], S["pw"])
    chg = np.where(ok, run["changed"][j.clip(0)], False)
    return p, cov, chg


def improvement(S: dict, cand: np.ndarray, mask: np.ndarray, level: float = 0.95) -> dict:
    d = ll(S["pw"][mask]) - ll(cand[mask])
    return {"matches": int(mask.sum()), "clusters": int(len(np.unique(S["cluster"][mask]))),
            "production_logloss": float(ll(S["pw"][mask]).mean()), "candidate_logloss": float(ll(cand[mask]).mean()),
            "improvement": float(d.mean()), "ci": cluster_ci(d, S["cluster"][mask], level), "ci_level": level}


def blend(parts: list[tuple[float, np.ndarray]]) -> np.ndarray:
    return sig(sum(w * logit(p) for w, p in parts))


def build(S: dict, H: pd.DataFrame, la: list, lb: list, cfg: dict) -> np.ndarray:
    run = run_player_elo(H, la, lb, cfg["k"])
    p1, _, _ = to_features(S, H, run)
    if cfg["candidate"] == "P1":
        return p1
    if cfg["candidate"] == "P2":
        return blend([(1 - cfg["w"], S["pw"]), (cfg["w"], p1)])
    m2, _, _ = candidate_probs(S, M2_FROZEN["k"], M2_FROZEN["margin"], M2_FROZEN["delta"], None)
    return blend([(1 - cfg["w_p1"] - cfg["w_m2"], S["pw"]), (cfg["w_p1"], p1), (cfg["w_m2"], m2)])


def develop() -> None:
    S = setup()
    H = history_frame()
    la, lb, src = forecast_lineups(H)
    F, ranked = S["F"], S["ranked"]
    tune, valid = window(F, TUNE) & ranked, window(F, VALID) & ranked
    out = {"lineup_sources_history": pd.Series(src).value_counts(normalize=True).round(4).to_dict()}
    grid, runs = {}, {}
    for k in K_GRID:
        runs[k] = run_player_elo(H, la, lb, k)
        p1, cov, _ = to_features(S, H, runs[k])
        grid[k] = float(ll(p1[tune]).mean())
    k1 = min(grid, key=grid.get)
    p1, cov, chg = to_features(S, H, runs[k1])
    w2 = min(W_GRID, key=lambda w: ll(blend([(1 - w, S["pw"]), (w, p1)])[tune]).mean())
    m2, _, _ = candidate_probs(S, M2_FROZEN["k"], M2_FROZEN["margin"], M2_FROZEN["delta"], None)
    pairs = [(a, b) for a in W_GRID for b in W_GRID if a + b <= 1 + 1e-9]
    p3_ll = {(a, b): float(ll(blend([(1 - a - b, S["pw"]), (a, p1), (b, m2)])[tune]).mean()) for a, b in pairs}
    w3 = min(p3_ll, key=p3_ll.get)
    cfgs = {"P1": {"candidate": "P1", "k": k1},
            "P2": {"candidate": "P2", "k": k1, "w": float(w2)},
            "P3": {"candidate": "P3", "k": k1, "w_p1": float(w3[0]), "w_m2": float(w3[1])}}
    probs = {"P1": p1, "P2": blend([(1 - w2, S["pw"]), (w2, p1)]),
             "P3": blend([(1 - w3[0] - w3[1], S["pw"]), (w3[0], p1), (w3[1], m2)])}
    out["tuning"] = {"k_grid": {str(k): v for k, v in grid.items()}, "configs": cfgs}
    out["validation"] = {n: {**improvement(S, p, valid), "coverage": float(cov[valid].mean()),
                             "roster_change_subgroup": improvement(S, p, valid & chg),
                             "top32_subgroup": improvement(S, p, valid & S["top32"])} for n, p in probs.items()}
    gains = sorted(((out["validation"][n]["improvement"], n) for n in probs), reverse=True)
    frozen = [dict(cfgs[n], alpha=ALPHA_HOLDOUT) for g, n in gains if g > 0][:2]
    out["decision"] = ("Rule 1: no candidate improves on production in validation. Nothing goes to the holdout."
                       if not frozen else f"Rule 2: frozen for the holdout: {[f['candidate'] for f in frozen]}.")
    out["candidates_tried_in_development"] = 3
    out["inputs_sha256"] = {f: sha256((PROC / f).read_bytes()).hexdigest() for f in
                            ("matches.csv", "matches_liquipedia.csv", "lineups.csv", "team_rosters.csv", "vrs_points.csv")}
    (ROOT / "research" / "phase3_dev.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "research" / "phase3_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "tuning"}, indent=2))


def holdout() -> None:
    frozen = json.loads((ROOT / "research" / "phase3_frozen.json").read_text())
    if not frozen:
        raise SystemExit("No frozen candidate (rule 1 applied); the holdout stays sealed.")
    S = setup()
    H = history_frame()
    la, lb, _ = forecast_lineups(H)
    hold = window(S["F"], HOLD) & S["ranked"]
    run = run_player_elo(H, la, lb, frozen[0]["k"])
    _, cov, chg = to_features(S, H, run)
    res = {}
    for cfg in frozen:
        p = build(S, H, la, lb, cfg)
        r = {**improvement(S, p, hold, 1 - cfg["alpha"]), "coverage": float(cov[hold].mean()),
             "roster_change_subgroup": improvement(S, p, hold & chg, 1 - cfg["alpha"]),
             "top32_subgroup": improvement(S, p, hold & S["top32"], 1 - cfg["alpha"]), "frozen": cfg}
        r["passes"] = bool(r["ci"][0] > 0)
        r["decision"] = "Rule 2a: passes." if r["passes"] else "Rule 2b: not detected in the holdout."
        res[cfg["candidate"]] = r
    (ROOT / "research" / "phase3_holdout.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def secondary() -> None:
    frozen = json.loads((ROOT / "research" / "phase3_frozen.json").read_text())
    S = setup()
    H = history_frame()
    la, lb, _ = forecast_lineups(H)
    F, ranked = S["F"], S["ranked"]
    a_first = F.a.values <= F.b.values
    out = {}
    for cfg in frozen:
        p = build(S, H, la, lb, cfg)
        for wname, w in (("validation", VALID), ("holdout", HOLD)):
            m = window(F, w) & ranked
            out[f"calibration_{cfg['candidate']}_{wname}"] = calibration(
                np.where(a_first, p, 1 - p)[m], a_first[m].astype(float), S["cluster"][m])
    players = run_player_elo(H, la, lb, frozen[0]["k"] if frozen else 16)["players"]
    lp = set(",".join(pd.read_csv(PROC / "lineups.csv").players.dropna()).split(","))
    pages: dict[str, set] = {}
    for key in lp:
        pages.setdefault(key.split(" (")[0], set()).add(key)
    out["rated_players"] = len(players)
    out["rated_players_with_several_liquipedia_pages"] = sum(len(pages.get(x, ())) > 1 for x in players)
    (ROOT / "research" / "phase3_secondary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"develop": develop, "holdout": holdout, "secondary": secondary}[sys.argv[1]]()
