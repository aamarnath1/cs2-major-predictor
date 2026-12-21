"""Issue #29: does the match edge vanish among top teams at past Majors, and can anything restore it?

Pre-registered in research/top_tier_edge.md. Prints JSON and writes research/top_tier_edge.json;
it does not touch the live forecast.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cs2p.elo import PROC, EloParams, load_matches
from cs2p.event_benchmark import fit_slope
from cs2p.replay import MIN_HISTORY_MONTHS
from cs2p.run import ALL_TEAMS, RATERS, logit, matchup_matrix

ROOT = PROC.parents[1]
TOP_STAGES = {"Elimination Stage", "Stage 3"}  # last Swiss stage: the invited top teams play
N_BOOT = 10_000


def tuned_elo(**change) -> EloParams:
    return EloParams(**{**json.loads((PROC / "elo_params.json").read_text()), **change})


def tuned_bt(**change) -> dict:
    return {**json.loads((PROC / "bt_params.json").read_text()), **change}


def candidates() -> dict:
    """C6 (tier temperature) is applied afterwards from C0's forecasts, so it needs no rebuild."""
    return {
        "C0": {},
        "C1": {"per_date": True},
        "C2": {"bt_params": tuned_bt(half_life_days=90)},
        "C3": {"bt_params": tuned_bt(half_life_days=60)},
        "C4": {"elo_params": tuned_elo(k=36)},
        "C5": {"elo_params": tuned_elo(decay_days=365)},
    }


def past_stages(history: pd.DataFrame) -> list[dict]:
    earliest = history.date.min() + pd.DateOffset(months=MIN_HISTORY_MONTHS)
    out = []
    for st in json.loads((PROC / "past_major_stages.json").read_text()):
        if pd.Timestamp(st["start_date"]) < earliest:
            continue
        out.append({
            "event": st["event"], "stage": st["stage"], "start": st["start_date"],
            "slice": "top" if st["stage"] in TOP_STAGES else "early",
            "teams": [t["name"] for t in st["teams"]],
            "matches": [{"date": m["date"], "a": m["team1"], "b": m["team2"], "winner": m["winner"],
                         "best_of": m["best_of"]} for m in st["matches"]],
        })
    return out


def singapore_holdout() -> list[dict]:
    """Singapore Stage 3 and playoffs, from the final report data."""
    D = json.loads((ROOT / "web" / "data.json").read_text(encoding="utf-8"))
    s3 = next(s for s in D["stages"] if s["stage"] == 3)
    po = [m for m in D["playoffs"]["slots"].values() if m.get("winner")]
    po_teams = sorted({t for m in po for t in (m["a"], m["b"])})
    return [
        {"event": "PGL Major Singapore 2026", "stage": "Stage 3", "start": s3["start_date"], "slice": "holdout",
         "teams": [t["team"] for t in s3["teams"]],
         "matches": [{**{k: m[k] for k in ("date", "a", "b", "winner")}, "best_of": 3} for m in s3["matches"]]},
        {"event": "PGL Major Singapore 2026", "stage": "Playoffs", "start": min(m["date"] for m in po), "slice": "holdout",
         "teams": po_teams,
         "matches": [{**{k: m[k] for k in ("date", "a", "b", "winner")}, "best_of": 3} for m in po]},
    ]


def forecast(history: pd.DataFrame, stage: dict, per_date: bool = False, **params) -> pd.DataFrame:
    """P(team a wins) for each match in the stage, from the ensemble and each rater."""
    names = dict(ALL_TEAMS) if stage["slice"] == "holdout" else {}  # Singapore display name -> history name
    roster = [(t, names.get(t, t)) for t in stage["teams"]]
    dates = sorted({m["date"] for m in stage["matches"]}) if per_date else [stage["start"]]
    built = {d: matchup_matrix(history, roster, pd.Timestamp(d), {}, **params) for d in dates}
    rows = []
    for m in stage["matches"]:
        P, per = built[m["date"] if per_date else stage["start"]]
        row = {"event": stage["event"], "stage": stage["stage"], "slice": stage["slice"], "best_of": m["best_of"],
               "a_won": m["winner"] == m["a"], "Ensemble": P.loc[m["a"], m["b"]]}
        row.update({r: per[r].loc[m["a"], m["b"]] for r in RATERS})
        rows.append(row)
    return pd.DataFrame(rows)


def winner_p(p: pd.Series, a_won: pd.Series) -> np.ndarray:
    return np.where(a_won, p, 1 - p).astype(float)


def ll(pw: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(pw, 1e-6, 1))


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def boot_ci(x: np.ndarray, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    means = x[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def diagnose(df: pd.DataFrame) -> dict:
    """Observed vs the model's own expected log-loss, raters alone and by format."""
    pw = winner_p(df.Ensemble, df.a_won)
    obs, exp = ll(pw), entropy(df.Ensemble.to_numpy())
    out = {
        "matches": len(df),
        "logloss": float(obs.mean()), "logloss_ci": boot_ci(obs),
        "expected_logloss": float(exp.mean()),
        "gap": float((obs - exp).mean()), "gap_ci": boot_ci(obs - exp),
        "favourite_won": float((pw > .5).mean()),
        "mean_abs_logit": float(np.abs(logit(df.Ensemble.to_numpy(dtype=float))).mean()),
        "raters": {r: float(ll(winner_p(df[r], df.a_won)).mean()) for r in RATERS},
        "by_format": {str(f): {"matches": len(g), "logloss": float(ll(winner_p(g.Ensemble, g.a_won)).mean()),
                               "expected_logloss": float(entropy(g.Ensemble.to_numpy()).mean())}
                      for f, g in df.groupby("best_of")},
    }
    return out


def tier_temperature(c0: pd.DataFrame) -> pd.Series:
    """C6: scale top-tier log-odds by a slope fitted only on earlier top-tier stages (walk-forward)."""
    p = c0.Ensemble.astype(float).copy()
    order = c0[c0.slice == "top"].drop_duplicates(["event", "stage"])[["event", "stage"]].values.tolist()
    seen: list[np.ndarray] = []
    for event, stage in order:
        mask = (c0.event == event) & (c0.stage == stage)
        slope = fit_slope(np.concatenate(seen)) if seen else 1.0
        p[mask] = 1 / (1 + np.exp(-slope * logit(c0.Ensemble[mask].to_numpy(dtype=float))))
        part = c0[mask]
        seen.append(logit(winner_p(part.Ensemble, part.a_won)))
    hold = c0.slice == "holdout"
    slope = fit_slope(np.concatenate(seen))
    p[hold] = 1 / (1 + np.exp(-slope * logit(c0.Ensemble[hold].to_numpy(dtype=float))))
    return p


def compare(c0: pd.DataFrame, p: pd.Series) -> dict:
    """Candidate minus C0 log-loss per slice, with a paired bootstrap interval on the top tier."""
    out = {}
    for sl in ("top", "early", "holdout"):
        mask = (c0.slice == sl).to_numpy()
        d = ll(winner_p(p[mask], c0.a_won[mask])) - ll(winner_p(c0.Ensemble[mask], c0.a_won[mask]))
        out[sl] = {"logloss": float(ll(winner_p(p[mask], c0.a_won[mask])).mean()), "diff": float(d.mean())}
        if sl == "top":
            out[sl]["diff_ci"] = boot_ci(d)
    t, e, h = out["top"], out["early"], out["holdout"]
    out["passes"] = bool(t["diff"] <= -0.005 and t["diff_ci"][1] < 0 and e["diff"] <= 0.003 and h["diff"] <= 0)
    return out


def tail_prob(df: pd.DataFrame, seed: int = 0, n: int = 100_000) -> dict:
    """Post hoc (not pre-registered): chance of log-loss at least this bad if the model's odds were right."""
    p = df.Ensemble.to_numpy(dtype=float)
    observed = float(ll(winner_p(df.Ensemble, df.a_won)).mean())
    a_won = np.random.default_rng(seed).random((n, len(p))) < p
    sim = np.where(a_won, -np.log(np.clip(p, 1e-6, 1)), -np.log(np.clip(1 - p, 1e-6, 1))).mean(1)
    return {"matches": len(p), "logloss": observed, "p_at_least_this_bad": float((sim >= observed).mean())}


def main() -> None:
    history = load_matches()
    stages = past_stages(history) + singapore_holdout()
    runs = {name: pd.concat([forecast(history, st, **kw) for st in stages], ignore_index=True)
            for name, kw in candidates().items()}
    c0 = runs["C0"]
    probs = {name: df.Ensemble.astype(float) for name, df in runs.items()}
    probs["C6"] = tier_temperature(c0)
    result = {
        "stages": [f"{s['event']} {s['stage']} ({s['slice']})" for s in stages],
        "diagnosis": {sl: diagnose(c0[c0.slice == sl]) for sl in ("top", "early", "holdout")},
        "by_stage": {f"{e} {s}": {"logloss": float(ll(winner_p(g.Ensemble, g.a_won)).mean()),
                                  "expected_logloss": float(entropy(g.Ensemble.to_numpy()).mean())}
                     for (e, s), g in c0.groupby(["event", "stage"], sort=False)},
        "candidates": {name: compare(c0, p) for name, p in probs.items() if name != "C0"},
        "post_hoc": {"singapore_top_tier_tail": tail_prob(c0[c0.slice == "holdout"]),
                     "past_stages_tail": {f"{e} {s}": tail_prob(g)["p_at_least_this_bad"]
                                          for (e, s), g in c0[c0.slice != "holdout"].groupby(["event", "stage"], sort=False)}},
    }
    text = json.dumps(result, indent=2)
    (ROOT / "research" / "top_tier_edge.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
