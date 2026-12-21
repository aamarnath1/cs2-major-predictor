"""Issue #29, round 2: does the model separate elite teams better than the Valve ranking does?

Pre-registered in research/top_tier_edge.md ("Round 2"). Every 2025-26 match gets a walk-forward
forecast from the four raters (as in cs2p.zoo). Matches are split by both teams' VRS rank, and
each tier is scored against a VRS baseline. Prints JSON and writes research/tier_split.json; it does
not touch the live forecast or data/processed.
"""

import json

import numpy as np
import pandas as pd

from cs2p.elo import PROC, EloParams, load_matches
from cs2p.event_benchmark import fit_slope
from cs2p.features import build_features
from cs2p.run import ALL_TEAMS
from cs2p.zoo import add_bt, logit, sig

ROOT = PROC.parents[1]
START = pd.Timestamp("2025-01-01")
PRIMARY = pd.Timestamp("2026-03-01")  # after the Jul 2025 - Feb 2026 tuning window
END = pd.Timestamp("2026-12-15")
N_BOOT = 10_000


def vrs_ranks(dates: pd.Series, teams: pd.Series) -> np.ndarray:
    """Each team's rank at the latest VRS snapshot strictly before the match (NaN if unranked)."""
    pts = pd.read_csv(PROC / "vrs_points.csv", parse_dates=["snapshot"])
    pts["team"] = pts.team.str.casefold()
    pts = pts.groupby(["snapshot", "team"]).points.max().reset_index()
    pts["rank"] = pts.groupby("snapshot").points.rank(ascending=False, method="min")
    table = {(s, t): r for s, t, r in pts[["snapshot", "team", "rank"]].itertuples(index=False)}
    snaps = np.sort(pts.snapshot.unique())
    idx = np.searchsorted(snaps, dates.values, side="left") - 1
    return np.array([table.get((pd.Timestamp(snaps[j]), t.casefold()), np.nan) if j >= 0 else np.nan
                     for j, t in zip(idx, teams)])


def ensemble(F: pd.DataFrame) -> np.ndarray:
    """P(winner wins): the four raters averaged in log-odds, as in production. Rows are winner = side a."""
    raters = [F.elo_p.values, F.glicko_p.values, F.ts_p.values, sig(F.bt_a.values - F.bt_b.values)]
    return sig(np.mean([logit(p) for p in raters], axis=0))


def features(history: pd.DataFrame, elo_params: EloParams | None = None, half_life: float | None = None) -> pd.DataFrame:
    F, _ = build_features(history, start=START, batch_by_day=True, elo_params=elo_params)
    btp = json.loads((PROC / "bt_params.json").read_text())
    add_bt(F, history, half_life or btp["half_life_days"], btp["prior"])
    return F[F.date < END].reset_index(drop=True)


def ll(pw: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(pw, 1e-6, 1))


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def boot_ci(x: np.ndarray, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    means = x[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def tiers(rank_a: np.ndarray, rank_b: np.ndarray, n: int) -> np.ndarray:
    both = ~np.isnan(rank_a) & ~np.isnan(rank_b)
    top_a, top_b = rank_a <= n, rank_b <= n
    out = np.full(len(rank_a), "", dtype=object)
    out[both & top_a & top_b] = "elite"
    out[both & (top_a ^ top_b)] = "mixed"
    out[both & ~top_a & ~top_b] = "rest"
    return out


def score(pw: np.ndarray, pv: np.ndarray) -> dict:
    model, base = ll(pw), ll(pv)
    return {
        "matches": len(pw),
        "model_logloss": float(model.mean()), "vrs_logloss": float(base.mean()),
        "edge": float((base - model).mean()), "edge_ci": boot_ci(base - model),
        "expected_logloss": float(entropy(pw).mean()),
        "gap": float((model - entropy(pw)).mean()), "gap_ci": boot_ci(model - entropy(pw)),
        "favourite_won": float((pw > .5).mean()), "vrs_favourite_won": float((pv > .5).mean()),
    }


def fit_vrs_scale(vd: np.ndarray, mask: np.ndarray) -> float:
    scales = np.arange(100, 2001, 25)
    return float(scales[np.argmin([ll(sig(vd[mask] * np.log(10) / s)).mean() for s in scales])])


def fit_blend(pw: np.ndarray, pv: np.ndarray) -> float:
    weights = np.linspace(0, 1, 101)
    return float(weights[np.argmin([ll(sig((1 - w) * logit(pw) + w * logit(pv))).mean() for w in weights])])


def compare(base: np.ndarray, cand: np.ndarray, tier: np.ndarray, window: np.ndarray) -> dict:
    out = {}
    for t in ("elite", "rest"):
        mask = window & (tier == t)
        d = ll(cand[mask]) - ll(base[mask])
        out[t] = {"logloss": float(ll(cand[mask]).mean()), "diff": float(d.mean()), "diff_ci": boot_ci(d)}
    e, r = out["elite"], out["rest"]
    out["passes"] = bool(e["diff"] <= -0.005 and e["diff_ci"][1] < 0 and r["diff"] <= 0.003)
    return out


def singapore_last_stages(F: pd.DataFrame) -> np.ndarray:
    """Row indices of Singapore's Stage 3 and playoff matches (feature names are casefolded)."""
    names = {k: v.casefold() for k, v in ALL_TEAMS}
    D = json.loads((ROOT / "web" / "data.json").read_text(encoding="utf-8"))
    games = [g for s in D["stages"] if s["stage"] == 3 for g in s["matches"]]
    games += [g for g in D["playoffs"]["slots"].values() if g.get("winner")]
    rows = []
    for g in games:
        w, l = names[g["winner"]], names[g["b"] if g["winner"] == g["a"] else g["a"]]
        near = (F.a == w) & (F.b == l) & ((F.date - pd.Timestamp(g["date"])).abs() <= pd.Timedelta(days=1))
        rows.append(int(F.index[near][0]))
    return np.array(rows)


def main() -> None:
    history = load_matches()
    F = features(history)
    ra, rb = vrs_ranks(F.date, F.a), vrs_ranks(F.date, F.b)
    ranked = ~np.isnan(ra) & ~np.isnan(rb)
    primary = (F.date >= PRIMARY).values & ranked
    fit = (F.date < PRIMARY).values & ranked
    vd = (F.vrs_a - F.vrs_b).to_numpy(dtype=float)
    scale = fit_vrs_scale(vd, fit)
    pv = sig(np.nan_to_num(vd) * np.log(10) / scale)
    pw = ensemble(F)

    result = {"matches": len(F), "ranked": int(ranked.sum()), "vrs_scale": scale, "windows": {}}
    for name, window in (("primary", primary), ("secondary", ranked)):
        result["windows"][name] = {
            f"top{n}": {t: score(pw[window & (tier == t)], pv[window & (tier == t)])
                        for t in ("elite", "mixed", "rest")}
            for n in (8, 16, 32) for tier in [tiers(ra, rb, n)]
        }
    tier16 = tiers(ra, rb, 16)
    sing = (F.date >= "2026-11-24").values & ranked
    result["singapore_window"] = {t: score(pw[sing & (tier16 == t)], pv[sing & (tier16 == t)])
                                  for t in ("elite", "mixed", "rest") if (sing & (tier16 == t)).any()}

    # Post hoc (not pre-registered): is the elite edge smaller than the rest edge, and what sample would tell?
    edge = ll(pv) - ll(pw)
    e_edge, r_edge = edge[primary & (tier16 == "elite")], edge[primary & (tier16 == "rest")]
    rng = np.random.default_rng(1)
    diff = (e_edge[rng.integers(0, len(e_edge), (N_BOOT, len(e_edge)))].mean(1)
            - r_edge[rng.integers(0, len(r_edge), (N_BOOT, len(r_edge)))].mean(1))
    se = e_edge.std(ddof=1) / np.sqrt(len(e_edge))
    result["post_hoc"] = {
        "elite_minus_rest_edge": float(e_edge.mean() - r_edge.mean()),
        "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "elite_edge_se": float(se),
        # elite matches needed for a 95% interval of +-0.007 on the elite edge
        "elite_matches_for_pm_0.007": int(np.ceil(len(e_edge) * (1.96 * se / 0.007) ** 2)),
        "elite_matches_per_year": float(len(e_edge) / ((END - PRIMARY).days / 365.25)),
    }
    last = singapore_last_stages(F)
    result["singapore_stage3_playoffs"] = score(pw[last], pv[last])
    elite_fit = fit & (tier16 == "elite")
    cands = {
        "R1": ensemble(features(history, half_life=90)),
        "R2": ensemble(features(history, half_life=60)),
        "R3": ensemble(features(history, EloParams(**{**json.loads((PROC / "elo_params.json").read_text()), "k": 36}))),
        "R4": ensemble(features(history, EloParams(**{**json.loads((PROC / "elo_params.json").read_text()), "decay_days": 365}))),
    }
    slope = fit_slope(logit(pw[elite_fit]))
    weight = fit_blend(pw[elite_fit], pv[elite_fit])
    elite = tier16 == "elite"
    cands["R5"] = np.where(elite, sig(slope * logit(pw)), pw)
    cands["R6"] = np.where(elite, sig((1 - weight) * logit(pw) + weight * logit(pv)), pw)
    result["fitted"] = {"R5_slope": slope, "R6_vrs_weight": weight}
    result["candidates"] = {k: compare(pw, v, tier16, primary) for k, v in cands.items()}

    text = json.dumps(result, indent=2)
    (ROOT / "research" / "tier_split.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
