"""Phase 2: rate teams from maps and round scores, then forecast series.

Pre-registered in research/phase2_maps.md.
  python -m cs2p.map_model develop   # tune on 2025, compare on Jan-May 2026, freeze one candidate
  python -m cs2p.map_model holdout   # score the frozen candidate once on Jun-Dec 2026
"""

import json
import sys
from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cs2p.data_quality import cluster_mean_ci, liquipedia_series, link, team_map
from cs2p.elo import PROC, load_matches
from cs2p.tier_split import ensemble, features, tiers, vrs_ranks
from cs2p.zoo import logit, sig

ROOT = PROC.parents[1]
TUNE = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))
VALID = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-01"))
HOLD = (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-15"))
K_GRID = (8, 12, 16, 24, 32)
W_GRID = tuple(np.round(np.linspace(0, 1, 11), 2))
MIN_MAPS = 10
ALPHA_HOLDOUT = 0.05 / 3
INIT, SCALE = 1500.0, 400.0


# ---------------------------------------------------------------- map table
def map_table() -> pd.DataFrame:
    """One row per map in played order: series id, date, best_of, VRS-mapped teams, A won, round diff."""
    lq = pd.read_csv(PROC / "matches_liquipedia.csv", parse_dates=["date"])
    tm = team_map()
    rows = []
    for sid, r in enumerate(lq.itertuples(index=False)):
        if not isinstance(r.maps, str):
            continue
        w, l = tm.get(r.winner.casefold(), r.winner.casefold()), tm.get(r.loser.casefold(), r.loser.casefold())
        for k, part in enumerate(r.maps.split(";")):
            score = part.rpartition(":")[2]
            try:
                s1, s2 = (int(x) for x in score.split("-"))
            except ValueError:
                continue
            if s1 == s2:
                continue
            rows.append((sid, r.date, int(r.best_of), k, w, l, s1 > s2, abs(s1 - s2)))
    return pd.DataFrame(rows, columns=["series", "date", "best_of", "k", "w", "l", "series_winner_won", "diff"])


# ---------------------------------------------------------------- series odds from map odds
def series_prob(q: float, best_of: int, delta: float) -> float:
    """P(A wins the series) when A wins a fresh map with prob q and each map lead shifts log-odds by delta."""
    need = best_of // 2 + 1
    if best_of <= 1:
        return q
    base = logit(np.array([q]))[0]

    @lru_cache(maxsize=None)
    def win(a: int, b: int) -> float:
        if a == need:
            return 1.0
        if b == need:
            return 0.0
        p = sig(base + delta * (a - b))
        return p * win(a + 1, b) + (1 - p) * win(a, b + 1)

    return float(win(0, 0))


def fit_delta(maps: pd.DataFrame, q_series: dict[int, float]) -> float:
    """Maximum-likelihood shift per map lead, from Bo3 series in `maps` with pre-series map prob q."""
    y, base, lead = [], [], []
    for sid, g in maps[maps.best_of == 3].groupby("series"):
        if sid not in q_series or len(g) < 2:
            continue
        # Orient to the alphabetically first team. Orienting to the series winner would condition on
        # the outcome (a winner who lost map 1 must win the rest) and bias delta upward.
        a_is_winner = g.w.iloc[0] <= g.l.iloc[0]
        q = q_series[sid] if a_is_winner else 1 - q_series[sid]
        a = b = 0
        for won in g.sort_values("k").series_winner_won:
            won = won if a_is_winner else not won
            if a + b > 0:
                y.append(float(won)); base.append(logit(np.array([q]))[0]); lead.append(a - b)
            a, b = (a + 1, b) if won else (a, b + 1)
    y, base, lead = map(np.array, (y, base, lead))
    nll = lambda d: -np.mean(y * np.log(sig(base + d * lead)) + (1 - y) * np.log(1 - sig(base + d * lead)))  # noqa: E731
    return float(minimize_scalar(nll, bounds=(-2, 2), method="bounded").x)


# ---------------------------------------------------------------- map Elo, walk-forward
def run_map_elo(maps: pd.DataFrame, k: float, margin: bool, queries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Walk forward through days. Returns, per query row, P(a wins a map) and both teams' prior map counts,
    plus the pre-series map prob for each series (for fitting delta). Ratings use only earlier days."""
    rating: dict[str, float] = {}
    games: dict[str, int] = {}
    q_out = np.full(len(queries), np.nan)
    n_out = np.zeros((len(queries), 2), dtype=int)
    q_series: dict[int, float] = {}
    by_day_maps = {d: g for d, g in maps.groupby("date")}
    by_day_q = {d: g.index.values for d, g in queries.groupby("date")}
    for day in sorted(set(by_day_maps) | set(by_day_q)):
        for i in by_day_q.get(day, ()):  # forecasts first: only maps from earlier days count
            a, b = queries.at[i, "a"], queries.at[i, "b"]
            q_out[i] = 1 / (1 + 10 ** ((rating.get(b, INIT) - rating.get(a, INIT)) / SCALE))
            n_out[i] = games.get(a, 0), games.get(b, 0)
        g = by_day_maps.get(day)
        if g is None:
            continue
        for sid, s in g.groupby("series", sort=False):
            w, l = s.w.iloc[0], s.l.iloc[0]
            q_series[sid] = 1 / (1 + 10 ** ((rating.get(l, INIT) - rating.get(w, INIT)) / SCALE))
        for r in g.sort_values(["series", "k"]).itertuples(index=False):  # then update with this day's maps
            mw, ml = (r.w, r.l) if r.series_winner_won else (r.l, r.w)
            e = 1 / (1 + 10 ** ((rating.get(ml, INIT) - rating.get(mw, INIT)) / SCALE))
            step = k * (np.log1p(r.diff) / np.log(7) if margin else 1.0) * (1 - e)
            rating[mw] = rating.get(mw, INIT) + step
            rating[ml] = rating.get(ml, INIT) - step
            games[mw], games[ml] = games.get(mw, 0) + 1, games.get(ml, 0) + 1
    return q_out, n_out, q_series


# ---------------------------------------------------------------- evaluation
def ll(pw: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(pw, 1e-6, 1))


def setup() -> dict:
    history = load_matches()
    F = features(history)
    lq = liquipedia_series()
    idx = link(F, lq)
    week = F.date.dt.strftime("%G-W%V").to_numpy()
    cluster = np.array([f"event:{lq.event.iat[i]}" if i >= 0 else f"week:{w}" for i, w in zip(idx, week)])
    best_of = np.where(idx >= 0, lq.best_of.reindex(idx.clip(0)).to_numpy(), 3)
    best_of = np.where(np.isin(best_of, (1, 3, 5)), best_of, 3)
    ra, rb = vrs_ranks(F.date, F.a), vrs_ranks(F.date, F.b)
    return {"F": F, "pw": ensemble(F), "cluster": cluster, "best_of": best_of.astype(int), "linked": idx >= 0,
            "ranked": ~np.isnan(ra) & ~np.isnan(rb), "top32": tiers(ra, rb, 32) == "elite",
            "queries": F[["date", "a", "b"]].reset_index(drop=True), "maps": map_table()}


def window(F: pd.DataFrame, w: tuple) -> np.ndarray:
    return (F.date >= w[0]).values & (F.date < w[1]).values


def candidate_probs(S: dict, k: float, margin: bool, delta: float | None, tune_mask: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """P(winner wins) for every row: map-model series odds where both teams have MIN_MAPS maps, else production."""
    q, n, q_series = run_map_elo(S["maps"], k, margin, S["queries"])
    if delta is None:
        tm = S["maps"]
        delta = fit_delta(tm[(tm.date >= TUNE[0]) & (tm.date < TUNE[1])], q_series)
    covered = (n >= MIN_MAPS).all(1) & np.isfinite(q)
    series = np.array([series_prob(qi, bo, delta) if c else np.nan for qi, bo, c in zip(q, S["best_of"], covered)])
    return np.where(covered, series, S["pw"]), delta, covered


def improvement(S: dict, cand: np.ndarray, mask: np.ndarray, level: float = 0.95) -> dict:
    d = ll(S["pw"][mask]) - ll(cand[mask])  # positive = candidate better
    ci = cluster_ci(d, S["cluster"][mask], level)
    return {"matches": int(mask.sum()), "clusters": int(len(np.unique(S["cluster"][mask]))),
            "production_logloss": float(ll(S["pw"][mask]).mean()), "candidate_logloss": float(ll(cand[mask]).mean()),
            "improvement": float(d.mean()), "ci": ci, "ci_level": level}


def cluster_ci(x: np.ndarray, cluster: np.ndarray, level: float) -> list[float]:
    if level == 0.95:
        return cluster_mean_ci(x, cluster)
    ids, inv = np.unique(cluster, return_inverse=True)
    sums, counts = np.bincount(inv, weights=x), np.bincount(inv)
    pick = np.random.default_rng(0).integers(0, len(ids), (10_000, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    tail = 100 * (1 - level) / 2
    return [float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))]


def develop() -> None:
    S = setup()
    F, ranked = S["F"], S["ranked"]
    tune, valid = window(F, TUNE) & ranked, window(F, VALID) & ranked
    out = {"tuning": {}, "validation": {}}
    best = {}
    for name, margin in (("M1", False), ("M2", True)):
        grid = {}
        for k in K_GRID:
            p, delta, cov = candidate_probs(S, k, margin, None, tune)
            grid[k] = {"tune_logloss": float(ll(p[tune]).mean()), "delta": delta}
        k_best = min(grid, key=lambda k: grid[k]["tune_logloss"])
        p, delta, cov = candidate_probs(S, k_best, margin, grid[k_best]["delta"], tune)
        best[name] = {"k": k_best, "delta": delta, "p": p, "covered": cov}
        out["tuning"][name] = {"grid": {str(k): v for k, v in grid.items()}, "chosen_k": k_best, "delta": delta}
    # M3: M2 blended with production; weight chosen on the tuning window
    m2 = best["M2"]["p"]
    blends = {w: sig((1 - w) * logit(S["pw"]) + w * logit(m2)) for w in W_GRID}
    w_best = min(W_GRID, key=lambda w: ll(blends[w][tune]).mean())
    best["M3"] = {"w": float(w_best), "p": blends[w_best], "covered": best["M2"]["covered"]}
    out["tuning"]["M3"] = {"chosen_w": float(w_best), "grid": {str(w): float(ll(blends[w][tune]).mean()) for w in W_GRID}}
    for name, b in best.items():
        out["validation"][name] = {**improvement(S, b["p"], valid),
                                   "coverage": float(b["covered"][valid].mean()),
                                   "top32_subgroup": improvement(S, b["p"], valid & S["top32"])}
    vfmt = window(F, VALID) & ranked & S["linked"]
    out["validation_format_check"] = {"linked_matches": int(vfmt.sum()), "share_bo1": float((S["best_of"][vfmt] == 1).mean())}
    gains = {n: out["validation"][n]["improvement"] for n in best}
    chosen = max(gains, key=gains.get)
    if gains[chosen] <= 0:
        out["decision"] = "Rule 1: no candidate improves on production in validation. Nothing goes to the holdout."
        frozen = None
    else:
        out["decision"] = f"Rule 2: {chosen} has the largest validation improvement and is frozen for the holdout."
        b = best[chosen]
        frozen = {"candidate": chosen, "k": best["M2" if chosen == "M3" else chosen]["k"],
                  "margin": chosen != "M1", "delta": best["M2" if chosen == "M3" else chosen]["delta"],
                  "w": b.get("w"), "min_maps": MIN_MAPS, "alpha": ALPHA_HOLDOUT}
    out["candidates_tried_in_development"] = 3
    out["inputs_sha256"] = {f: sha256((PROC / f).read_bytes()).hexdigest()
                            for f in ("matches.csv", "matches_liquipedia.csv", "liquipedia_team_map.csv", "vrs_points.csv")}
    (ROOT / "research" / "phase2_dev.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "research" / "phase2_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "tuning"}, indent=2))


def holdout() -> None:
    frozen = json.loads((ROOT / "research" / "phase2_frozen.json").read_text())
    if frozen is None:
        raise SystemExit("No frozen candidate (rule 1 applied); the holdout stays sealed.")
    S = setup()
    F, ranked = S["F"], S["ranked"]
    hold = window(F, HOLD) & ranked
    p, _, cov = candidate_probs(S, frozen["k"], frozen["margin"], frozen["delta"], hold)
    if frozen["candidate"] == "M3":
        p = sig((1 - frozen["w"]) * logit(S["pw"]) + frozen["w"] * logit(p))
    level = 1 - frozen["alpha"]
    res = {**improvement(S, p, hold, level), "coverage": float(cov[hold].mean()),
           "top32_subgroup": improvement(S, p, hold & S["top32"], level), "frozen": frozen}
    res["passes"] = bool(res["ci"][0] > 0)
    res["decision"] = ("Rule 2a: passes." if res["passes"] else "Rule 2b: not detected in the holdout.")
    (ROOT / "research" / "phase2_holdout.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def secondary() -> None:
    """Pre-registered secondary measures (descriptive): calibration of the frozen candidate and map log-loss."""
    from cs2p.data_quality import calibration
    frozen = json.loads((ROOT / "research" / "phase2_frozen.json").read_text())
    S = setup()
    F, ranked = S["F"], S["ranked"]
    p, _, _ = candidate_probs(S, frozen["k"], frozen["margin"], frozen["delta"], None)
    p = sig((1 - frozen["w"]) * logit(S["pw"]) + frozen["w"] * logit(p))
    a_first = F.a.values <= F.b.values
    out = {}
    for wname, w in (("validation", VALID), ("holdout", HOLD)):
        m = window(F, w) & ranked
        y = a_first[m].astype(float)
        out[f"calibration_{wname}"] = {
            "candidate": calibration(np.where(a_first, p, 1 - p)[m], y, S["cluster"][m]),
            "production": calibration(np.where(a_first, S["pw"], 1 - S["pw"])[m], y, S["cluster"][m])}
    # Map log-loss in validation for M1 and M2 (production has no map forecasts), clustered by series.
    maps = S["maps"]
    vm = maps[(maps.date >= VALID[0]) & (maps.date < VALID[1])].reset_index(drop=True)
    q = vm[["date", "w", "l"]].rename(columns={"w": "a", "l": "b"})
    for name, margin in (("M1", False), ("M2", True)):
        qa, n, _ = run_map_elo(maps, 16, margin, q)
        keep = (n >= MIN_MAPS).all(1)
        pw_map = np.where(vm.series_winner_won, qa, 1 - qa)[keep]
        out[f"map_logloss_validation_{name}"] = {"maps": int(keep.sum()), "logloss": float(ll(pw_map).mean()),
                                                 "ci": cluster_mean_ci(ll(pw_map), vm.series.values[keep])}
    (ROOT / "research" / "phase2_secondary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"develop": develop, "holdout": holdout, "secondary": secondary}[sys.argv[1]]()
