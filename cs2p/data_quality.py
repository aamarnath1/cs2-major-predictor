"""Phase 1 data-quality report and earlier results recomputed with a cluster bootstrap.

Pre-registered in research/phase1_data.md (items 1-7). Reads data/processed/rosters_dated.csv and
lineups.csv (from cs2p.lineups) and writes research/data_quality.json. Descriptive only.
"""

import json
from hashlib import sha256

import numpy as np
import pandas as pd

from cs2p.elo import PROC, load_matches
from cs2p.lineups import player_key
from cs2p.tier_split import END, PRIMARY, ensemble, features, fit_vrs_scale, tiers, vrs_ranks
from cs2p.zoo import logit, sig

ROOT = PROC.parents[1]
DEV = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-09-01"))
HOLDOUT = (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-15"))
N_BOOT = 10_000
SEED = 0


# ---------------------------------------------------------------- statistics
def cluster_mean_ci(x: np.ndarray, cluster: np.ndarray, seed: int = SEED) -> list[float]:
    """95% interval for the mean of x, resampling whole clusters."""
    ids, inv = np.unique(cluster, return_inverse=True)
    sums, counts = np.bincount(inv, weights=x), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(ids), (N_BOOT, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def cluster_se(x: np.ndarray, cluster: np.ndarray, seed: int = SEED) -> float:
    ids, inv = np.unique(cluster, return_inverse=True)
    sums, counts = np.bincount(inv, weights=x), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(ids), (N_BOOT, len(ids)))
    return float((sums[pick].sum(1) / counts[pick].sum(1)).std(ddof=1))


def row_mean_ci(x: np.ndarray, seed: int = SEED) -> list[float]:
    means = x[np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def logistic_fit(x: np.ndarray, y: np.ndarray, iters: int = 25) -> np.ndarray:
    """Intercept and slope of a logistic regression of y on x (Newton's method)."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(iters):
        p = sig(X @ b)
        w = p * (1 - p)
        b = b + np.linalg.solve(X.T @ (X * w[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p))
    return b


def calibration(p: np.ndarray, y: np.ndarray, cluster: np.ndarray, n_boot: int = 2_000) -> dict:
    """Calibration intercept and slope on the forecast's log-odds, cluster-bootstrap intervals.

    Uses 2,000 resamples (not 10,000) because each one is a model fit; recorded in the output.
    """
    x = logit(p)
    est = logistic_fit(x, y)
    ids, inv = np.unique(cluster, return_inverse=True)
    rows = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(SEED)
    boots = np.array([logistic_fit(x[idx], y[idx]) for idx in
                      (np.concatenate([rows[k] for k in rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"intercept": float(est[0]), "intercept_ci": [float(lo[0]), float(hi[0])],
            "slope": float(est[1]), "slope_ci": [float(lo[1]), float(hi[1])], "resamples": n_boot}


def ll(pw: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(pw, 1e-6, 1))


def mde(se_dev: float, k_dev: int, k_hold: int) -> float:
    return float((1.96 + 0.84) * se_dev * np.sqrt(k_dev / k_hold))


# ---------------------------------------------------------------- links between sources
def team_map() -> dict[str, str]:
    t = pd.read_csv(PROC / "liquipedia_team_map.csv")
    return {lq.casefold(): (v if isinstance(v, str) and v else lq).casefold()
            for lq, v in zip(t.liquipedia_name, t.vrs_name)}


def liquipedia_series() -> pd.DataFrame:
    lq = pd.read_csv(PROC / "matches_liquipedia.csv", parse_dates=["date"])
    tm = team_map()
    lq["w_vrs"] = lq.winner.str.casefold().map(lambda n: tm.get(n, n))
    lq["l_vrs"] = lq.loser.str.casefold().map(lambda n: tm.get(n, n))
    return lq


def link(F: pd.DataFrame, lq: pd.DataFrame) -> np.ndarray:
    """Index into lq of the Liquipedia series for each features row (-1 if none within one day)."""
    table: dict[tuple, int] = {}
    for i, (d, w, l) in enumerate(zip(lq.date, lq.w_vrs, lq.l_vrs)):
        for shift in (-1, 0, 1):
            table.setdefault((d + pd.Timedelta(days=shift), w, l), i)
    return np.array([table.get((d, a, b), -1) for d, a, b in zip(F.date, F.a, F.b)])


# ---------------------------------------------------------------- report sections
def roster_section(rosters: pd.DataFrame) -> dict:
    m = pd.read_csv(PROC / "matches.csv", parse_dates=["date"]).drop_duplicates(["date", "winner", "loser"])
    m["key_w"], m["key_l"] = m.winner.str.casefold(), m.loser.str.casefold()
    j = m.merge(rosters, left_on=["date", "key_w", "key_l"], right_on=["date", "winner", "loser"],
                suffixes=("_stored", "_dated"))
    as_set = lambda s: frozenset(x.strip().casefold() for x in s.split(",")) if isinstance(s, str) else None  # noqa: E731
    differ = [as_set(a) != as_set(b) for a, b in zip(j.winner_roster_stored, j.winner_roster_dated)
              if isinstance(a, str) and isinstance(b, str)]
    gaps = pd.concat([rosters.winner_gap_days, rosters.loser_gap_days]).dropna()
    return {
        "matches": len(rosters),
        "both_sides_dated": float((rosters.winner_roster.notna() & rosters.loser_roster.notna()).mean()),
        "gap_days": {q: float(gaps.quantile(q / 100)) for q in (10, 25, 50, 75, 90)},
        "share_gap_at_most_21_days": float((gaps <= 21).mean()),
        "joined_to_matches_csv": len(j),
        "winner_roster_differs_from_stored": float(np.mean(differ)),
    }


def lineup_section(lineups: pd.DataFrame, lq: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    pages = {p: dict(zip(g.team_key, g.players)) for p, g in lineups.groupby("page")}

    def find(source: str, team: str) -> str | None:
        parts = str(source).split("/")
        for n in range(len(parts), 0, -1):
            hit = pages.get("/".join(parts[:n]), {}).get(team.casefold())
            if hit:
                return hit
        return None

    lq = lq.assign(w_lineup=[find(s, t) for s, t in zip(lq.source_page, lq.winner)],
                   l_lineup=[find(s, t) for s, t in zip(lq.source_page, lq.loser)])
    both = lq.w_lineup.notna() & lq.l_lineup.notna()
    by = lq.assign(both=both, year=lq.date.dt.year)
    return {
        "team_cards": len(lineups), "pages": int(lineups.page.nunique()),
        "cards_with_more_than_5": float((lineups.n_players > 5).mean()),
        "cards_with_fewer_than_5": float((lineups.n_players < 5).mean()),
        "series": len(lq), "series_with_both_lineups": float(both.mean()),
        "by_year": {str(k): float(v) for k, v in by.groupby("year").both.mean().items()},
        "by_tier": {str(k): float(v) for k, v in by.groupby("tier").both.mean().items()},
    }, lq


def identity_section(lineups: pd.DataFrame, rosters: pd.DataFrame) -> dict:
    lp_keys = set(",".join(lineups.players.dropna()).split(","))
    base = lambda k: k.split(" (")[0]  # noqa: E731  "snax (polish player)" -> "snax"
    by_nick: dict[str, set] = {}
    for k in lp_keys:
        by_nick.setdefault(base(k), set()).add(k)
    vrs = set(player_key(p) for r in pd.concat([rosters.winner_roster, rosters.loser_roster]).dropna() for p in r.split(","))
    collisions = {n: sorted(v) for n, v in by_nick.items() if len(v) > 1}
    return {"liquipedia_player_keys": len(lp_keys), "vrs_player_nicks": len(vrs),
            "vrs_nicks_found_on_liquipedia": float(np.mean([n in by_nick for n in vrs])),
            "nicks_with_several_liquipedia_pages": len(collisions),
            "collision_examples": dict(list(sorted(collisions.items()))[:10])}


def agreement_section(F: pd.DataFrame, idx: np.ndarray, lq: pd.DataFrame, rosters: pd.DataFrame) -> dict:
    """Players in common between the dated VRS roster (gap <= 21 days) and the Liquipedia lineup."""
    r = rosters.set_index(["date", "winner", "loser"])
    common = []
    for i, (d, a, b) in enumerate(zip(F.date, F.a, F.b)):
        if idx[i] < 0 or (d, a, b) not in r.index:
            continue
        rr = r.loc[(d, a, b)]
        row = lq.iloc[idx[i]]
        for roster, gap, lineup in ((rr.winner_roster, rr.winner_gap_days, row.w_lineup),
                                    (rr.loser_roster, rr.loser_gap_days, row.l_lineup)):
            if isinstance(roster, str) and isinstance(lineup, str) and gap <= 21:
                v = {player_key(p) for p in roster.split(",")}
                l_ = {k.split(" (")[0] for k in lineup.split(",")}
                common.append(len(v & l_))
    c = np.array(common)
    return {"compared": len(c), **{f"share_{k}_in_common": float((c == k).mean()) for k in (5, 4, 3)},
            "share_at_most_2_in_common": float((c <= 2).mean())}


def roster_before_section(F: pd.DataFrame, idx: np.ndarray, lq: pd.DataFrame) -> dict:
    """Added after pre-registration (rule 9): rosters public BEFORE the match, their age, and agreement."""
    tr = pd.read_csv(PROC / "team_rosters.csv", parse_dates=["effective", "available"])
    by_team = {t: (g.available.values, g.effective.values, g.roster.values) for t, g in tr.groupby("team")}
    ages, common = [], []
    for i, (d, a, b) in enumerate(zip(F.date, F.a, F.b)):
        for team, side in ((a, "w_lineup"), (b, "l_lineup")):
            hit = by_team.get(team)
            if hit is None:
                ages.append(np.nan); continue
            j = np.searchsorted(hit[0], np.datetime64(d), side="left") - 1
            if j < 0:
                ages.append(np.nan); continue
            age = (d - pd.Timestamp(hit[1][j])).days
            ages.append(age)
            lineup = lq.iloc[idx[i]][side] if idx[i] >= 0 else None
            if isinstance(lineup, str) and age <= 21:
                v = {player_key(p) for p in hit[2][j].split(",")}
                common.append(len(v & {k.split(" (")[0] for k in lineup.split(",")}))
    ages, c = np.array(ages, dtype=float), np.array(common)
    known = ~np.isnan(ages)
    return {"team_sides": len(ages), "share_with_roster_before": float(known.mean()),
            "age_days": {q: float(np.nanpercentile(ages, q)) for q in (10, 25, 50, 75, 90)},
            "share_age_at_most_21_days": float((ages[known] <= 21).mean()),
            "agreement_with_liquipedia": {"compared": len(c), **{f"share_{k}_in_common": float((c == k).mean()) for k in (5, 4, 3)},
                                          "share_at_most_2_in_common": float((c <= 2).mean())}}


def planning_alternatives(F: pd.DataFrame, pw: np.ndarray, cluster: np.ndarray) -> dict:
    """Added after pre-registration (rule 6 redesign): detectable effect for other endpoint and holdout choices."""
    ra, rb = vrs_ranks(F.date, F.a), vrs_ranks(F.date, F.b)
    slices = {"top32_pairs": tiers(ra, rb, 32) == "elite", "all_ranked_pairs": ~np.isnan(ra) & ~np.isnan(rb)}
    splits = {"holdout_sep_dec": pd.Timestamp("2026-09-01"), "holdout_jun_dec": pd.Timestamp("2026-06-01"),
              "holdout_mar_dec": pd.Timestamp("2026-03-01")}
    d_all = ll(F.elo_p.values) - ll(pw)
    out = {}
    for sname, sl in slices.items():
        for hname, cut in splits.items():
            dev = sl & (F.date >= DEV[0]).values & (F.date < cut).values
            hold = sl & (F.date >= cut).values & (F.date < HOLDOUT[1]).values
            se = cluster_se(d_all[dev], cluster[dev])
            k_dev, k_hold = len(np.unique(cluster[dev])), len(np.unique(cluster[hold]))
            out[f"{sname}/{hname}"] = {"dev_matches": int(dev.sum()), "holdout_matches": int(hold.sum()),
                                      "holdout_clusters": k_hold, "mde": mde(se, k_dev, k_hold)}
    return out


def map_section(lq: pd.DataFrame, F: pd.DataFrame, idx: np.ndarray, pw: np.ndarray) -> dict:
    maps = lq.maps.fillna("").str.split(";")
    n_maps = maps.map(lambda m: sum(":" in x for x in m))
    rounds = maps.map(lambda m: any(x.rpartition(":")[2].count("-") == 1 for x in m))
    # Bo3 map dependence. Team A = alphabetically first, so the test does not condition on the series winner.
    feat_for = {j: i for i, j in enumerate(idx) if j >= 0}
    y, x1, z, cl = [], [], [], []
    for j, row in lq[(lq.best_of == 3) & (n_maps >= 2)].iterrows():
        if j not in feat_for:
            continue
        parts = [p.rpartition(":")[2].split("-") for p in row.maps.split(";")[:2]]
        try:
            s = [(int(a), int(b)) for a, b in parts]
        except ValueError:
            continue
        if any(a == b for a, b in s):
            continue
        winner_won = [a > b for a, b in s]  # scores are from the series winner's view
        a_is_winner = row.winner.casefold() <= row.loser.casefold()
        a_won = [w if a_is_winner else not w for w in winner_won]
        p_winner = pw[feat_for[j]]
        z.append(logit(np.array([p_winner if a_is_winner else 1 - p_winner]))[0])
        x1.append(float(a_won[0])); y.append(float(a_won[1])); cl.append(row.event)
    y, x1, z, cl = map(np.array, (y, x1, z, cl))
    X = np.column_stack([np.ones_like(y), x1, z])

    def fit(rows: np.ndarray) -> np.ndarray:
        b = np.zeros(3)
        for _ in range(25):
            p = sig(X[rows] @ b); w = p * (1 - p)
            b = b + np.linalg.solve(X[rows].T @ (X[rows] * w[:, None]) + 1e-9 * np.eye(3), X[rows].T @ (y[rows] - p))
        return b

    est = fit(np.arange(len(y)))
    ids, inv = np.unique(cl, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(SEED)
    boots = np.array([fit(np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])) for _ in range(2_000)])
    lo, hi = np.percentile(boots[:, 1], [2.5, 97.5])
    return {"series": len(lq), "maps_per_series": {str(k): int(v) for k, v in n_maps.value_counts().sort_index().items()},
            "share_with_round_scores": float(rounds.mean()),
            "bo3_dependence": {"series": len(y), "events": len(ids), "map1_coefficient": float(est[1]),
                               "map1_coefficient_ci": [float(lo), float(hi)], "strength_coefficient": float(est[2]),
                               "resamples": 2_000}}


def recompute_section(F: pd.DataFrame, pw: np.ndarray, cluster: np.ndarray, week: np.ndarray) -> dict:
    out = {}
    # F1: zoo's top-tier set, both teams >= 1400 VRS points, from 2026-03-01; VRS scale fitted on the same set before.
    vd = (F.vrs_a - F.vrs_b).to_numpy(dtype=float)
    top = (F.vrs_a >= 1400).values & (F.vrs_b >= 1400).values
    pre, ev = top & (F.date < PRIMARY).values, top & (F.date >= PRIMARY).values
    scales = np.arange(200, 2001, 50)
    sc = scales[np.argmin([ll(sig(vd[pre] * np.log(10) / s)).mean() for s in scales])]
    out["F1"] = edge(ll(sig(vd * np.log(10) / sc)), ll(pw), ev, cluster, week)
    # F3-F5 and F7: tier_split's definitions.
    ra, rb = vrs_ranks(F.date, F.a), vrs_ranks(F.date, F.b)
    ranked = ~np.isnan(ra) & ~np.isnan(rb)
    primary = (F.date >= PRIMARY).values & ranked
    sc2 = fit_vrs_scale(vd, (F.date < PRIMARY).values & ranked)
    base = ll(sig(np.nan_to_num(vd) * np.log(10) / sc2))
    t16, t32 = tiers(ra, rb, 16), tiers(ra, rb, 32)
    out["F3"] = edge(base, ll(pw), primary & (t16 == "elite"), cluster, week)
    out["F4"] = edge(base, ll(pw), primary & (t32 == "elite"), cluster, week)
    out["F5"] = edge(base, ll(pw), primary & (t16 == "rest"), cluster, week)
    rest = primary & (t16 == "rest")
    a_first = (F.a.values <= F.b.values)  # orient each match to the alphabetically first team
    p_a = np.where(a_first, pw, 1 - pw)[rest]
    y_a = a_first[rest].astype(float)
    out["F7"] = {"matches": int(rest.sum()), **calibration(p_a, y_a, cluster[rest]),
                 "note": "Intercept is near 0 by construction: neither side is home, so orientation is arbitrary."}
    for k, v in out.items():
        if "diff" in v:
            v["status"] = "Measured" if v["cluster_ci"][0] > 0 or v["cluster_ci"][1] < 0 else "Not detected"
        else:
            v["status"] = "Measured" if not (v["slope_ci"][0] <= 1 <= v["slope_ci"][1]) else "Not detected"
    return out


def edge(base_ll: np.ndarray, model_ll: np.ndarray, mask: np.ndarray, cluster: np.ndarray, week: np.ndarray) -> dict:
    d = (base_ll - model_ll)[mask]
    return {"matches": int(mask.sum()), "clusters": int(len(np.unique(cluster[mask]))),
            "model_logloss": float(model_ll[mask].mean()), "baseline_logloss": float(base_ll[mask].mean()),
            "diff": float(d.mean()), "row_ci": row_mean_ci(d), "cluster_ci": cluster_mean_ci(d, cluster[mask]),
            "week_cluster_ci": cluster_mean_ci(d, week[mask])}


def planning_section(F: pd.DataFrame, pw: np.ndarray, cluster: np.ndarray) -> dict:
    ra, rb = vrs_ranks(F.date, F.a), vrs_ranks(F.date, F.b)
    elite32 = tiers(ra, rb, 32) == "elite"
    dev = elite32 & (F.date >= DEV[0]).values & (F.date < DEV[1]).values
    hold = elite32 & (F.date >= HOLDOUT[0]).values & (F.date < HOLDOUT[1]).values
    d = (ll(F.elo_p.values) - ll(pw))[dev]  # stand-in for a new model's paired difference
    se = cluster_se(d, cluster[dev])
    k_dev, k_hold = len(np.unique(cluster[dev])), len(np.unique(cluster[hold]))
    return {"endpoint": "series log-loss, both teams VRS top 32",
            "dev": {"matches": int(dev.sum()), "clusters": k_dev},
            "holdout": {"matches": int(hold.sum()), "clusters": k_hold},
            "se_paired_diff_dev_elo_vs_ensemble": se,
            "minimum_detectable_effect_holdout": mde(se, k_dev, k_hold)}


def main() -> None:
    history = load_matches()
    F = features(history)
    pw = ensemble(F)
    rosters = pd.read_csv(PROC / "rosters_dated.csv", parse_dates=["date"])
    lineups = pd.read_csv(PROC / "lineups.csv")
    lq = liquipedia_series()
    lineup_info, lq = lineup_section(lineups, lq)
    idx = link(F, lq)
    week = F.date.dt.strftime("%G-W%V").to_numpy()
    cluster = np.where(idx >= 0, lq.event.reindex(idx.clip(0)).to_numpy(dtype=object), week)
    cluster = np.array([f"event:{c}" if i >= 0 else f"week:{c}" for c, i in zip(cluster, idx)])
    in_window = (F.date < END).values
    links = pd.DataFrame({"year": F.date.dt.year, "linked": idx >= 0})[in_window]
    result = {
        "inputs_sha256": {f: sha256((PROC / f).read_bytes()).hexdigest()
                          for f in ("matches.csv", "matches_liquipedia.csv", "rosters_dated.csv", "lineups.csv",
                                    "liquipedia_team_map.csv", "vrs_points.csv")},
        "seed": SEED, "resamples": N_BOOT,
        "1_rosters": roster_section(rosters),
        "2_lineups": lineup_info,
        "3_identity": identity_section(lineups, rosters),
        "4_links": {"features_rows": int(in_window.sum()), "linked_to_liquipedia": float(links.linked.mean()),
                    "by_year": {str(k): float(v) for k, v in links.groupby("year").linked.mean().items()},
                    "roster_agreement": agreement_section(F, idx, lq, rosters)},
        "5_maps": map_section(lq, F, idx, pw),
        "1b_rosters_before_match": roster_before_section(F, idx, lq),
        "6_planning": planning_section(F, pw, cluster),
        "6b_planning_alternatives": planning_alternatives(F, pw, cluster),
        "7_recomputed": recompute_section(F, pw, cluster, week),
    }
    text = json.dumps(result, indent=2, default=str)
    (ROOT / "research" / "data_quality.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
