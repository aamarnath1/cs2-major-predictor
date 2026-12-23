"""Calibration study (#35): event-size power and recalibration of production on its own history.

Pre-registered in research/calibration.md.
  python -m cs2p.calibration power     # what an event-sized sample can tell us
  python -m cs2p.calibration develop   # candidates C1 and C2 on Jan-May 2026, freeze at most one
  python -m cs2p.calibration score 2027-MM-DD   # the prospective test, once, after the next Major's final
"""

import json
import sys
from hashlib import sha256

import numpy as np
import pandas as pd

from cs2p.data_quality import calibration, mde
from cs2p.elo import PROC
from cs2p.event_benchmark import fit_slope
from cs2p.map_model import HOLD, VALID, improvement, setup, window
from cs2p.zoo import logit, sig

ROOT = PROC.parents[1]
LOOKBACK = pd.Timedelta(days=180)
TRUE_SLOPES = (0.84, 1.00, 1.25)
EVENT_N = (40, 60, 100)
NEXT_N = 60
DRAWS = 10_000
BAR = 0.60
FROZEN = ROOT / "research" / "calibration_frozen.json"
RESULT = ROOT / "research" / "calibration_prospective.json"
# Production's rating parameters when C2 was frozen. The test compares C2 with that model.
PARAMS_SHA256 = {
    "elo_params.json": "e78b045bd658a26d3be67365f591b8b32899dea214c5c02cd6cc5411428d538c",
    "bt_params.json": "3456297a89c863d863e8d36d024ce78d45dfd872a8e0a18b025e6d8e2e55985c",
}


def rolling_slopes(dates: pd.Series, winner_logits: np.ndarray, fit_mask: np.ndarray, months: list) -> dict:
    """C1: for each month start, the slope fitted on fit_mask rows from the previous 180 days only."""
    d = dates.to_numpy()
    return {m: fit_slope(winner_logits[fit_mask & (d >= (m - LOOKBACK).to_datetime64()) & (d < m.to_datetime64())])
            for m in months}


def apply_monthly(dates: pd.Series, pw: np.ndarray, slopes: dict) -> np.ndarray:
    """Recalibrated P(winner wins); rows outside the fitted months keep production's odds."""
    out = pw.copy()
    period = dates.dt.to_period("M")
    for m, s in slopes.items():
        rows = (period == m.to_period("M")).to_numpy()
        out[rows] = sig(s * logit(pw[rows]))
    return out


def batch_slope(z: np.ndarray, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric slope for each row of winner logits z (draws x n), by Newton's method, with its Wald SE."""
    s = np.ones(len(z))
    for _ in range(iters):
        q = sig(-s[:, None] * z)  # 1 - P(winner wins)
        grad = -(z * q).sum(1)
        hess = (z ** 2 * q * (1 - q)).sum(1)
        s = np.clip(s - grad / np.maximum(hess, 1e-12), 0, 3)
    q = sig(-s[:, None] * z)
    return s, 1 / np.sqrt(np.maximum((z ** 2 * q * (1 - q)).sum(1), 1e-12))


def simulate(x_pool: np.ndarray, true_slope: float, n: int, rng: np.random.Generator) -> dict:
    """Fit a slope on n simulated event matches, then score it against raw odds on NEXT_N more."""
    x = x_pool[rng.integers(0, len(x_pool), (DRAWS, n + NEXT_N))]
    y = rng.random(x.shape) < sig(true_slope * x)
    z = np.where(y, x, -x)  # winner logits
    s, se = batch_slope(z[:, :n])
    zn = z[:, n:]
    gain = (np.logaddexp(0, -zn) - np.logaddexp(0, -s[:, None] * zn)).mean(1)  # raw minus fitted log-loss
    return {"median_slope_ci_width": float(np.median(2 * 1.96 * se)),
            "slope_5_95": [float(np.percentile(s, 5)), float(np.percentile(s, 95))],
            "p_improves_next": float((gain > 0).mean()), "mean_gain_next": float(gain.mean())}


def power() -> None:
    S = setup()
    F, pw = S["F"], S["pw"]
    dev = window(F, VALID) & S["ranked"]
    rng = np.random.default_rng(0)
    x_pool = logit(pw[dev]) * np.where(rng.random(dev.sum()) < 0.5, 1, -1)  # random side a
    out = {"pool": {"window": [str(VALID[0].date()), str(VALID[1].date())], "matches": int(dev.sum()),
                    "median_favourite_p": float(np.median(np.maximum(pw[dev], 1 - pw[dev])))},
           "draws": DRAWS, "next_matches": NEXT_N, "seed": 0, "results": {}}
    for t in TRUE_SLOPES:
        for n in EVENT_N:
            out["results"][f"slope_{t:.2f}_n{n}"] = {"true_slope": t, "n": n, **simulate(x_pool, t, n, rng)}
    at40 = [v["p_improves_next"] for v in out["results"].values() if v["n"] == 40]
    if min(at40) < BAR:
        out["decision"] = (f"Rule 1: at n = 40 the chance of improving the next {NEXT_N} matches is "
                           f"{min(at40):.2f} under the worst true slope, below {BAR}. No recalibration from "
                           "an event's own matches.")
    else:
        ok = [n for n in EVENT_N if all(v["p_improves_next"] >= BAR for v in out["results"].values() if v["n"] == n)]
        out["decision"] = f"Rule 1: recalibration from event matches may ship from n = {min(ok)}."
    (ROOT / "research" / "calibration_power.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def candidates(S: dict) -> tuple[dict, dict]:
    F, pw, ranked = S["F"], S["pw"], S["ranked"]
    z = logit(pw)
    months = list(pd.date_range(VALID[0], HOLD[1], freq="MS"))
    c1_slopes = rolling_slopes(F.date, z, ranked, months)
    s2 = fit_slope(z[ranked & (F.date.dt.year == 2025).to_numpy()])
    c2_slopes = {m: s2 for m in months}
    return ({"C1": apply_monthly(F.date, pw, c1_slopes), "C2": apply_monthly(F.date, pw, c2_slopes)},
            {"C1_monthly_slope": {str(m.date()): s for m, s in c1_slopes.items()}, "C2_slope": s2})


def develop() -> None:
    S = setup()
    F, pw = S["F"], S["pw"]
    cands, fitted = candidates(S)
    dev = window(F, VALID) & S["ranked"]
    hold = window(F, HOLD) & S["ranked"]
    rng = np.random.default_rng(0)
    flip = rng.random(len(pw)) < 0.5  # arbitrary orientation for the intercept in calibration()
    out = {"window": [str(VALID[0].date()), str(VALID[1].date())], "fitted": fitted, "development": {},
           "descriptive_jun_dec": {}, "calibration_development": {}}
    for name, p in cands.items():
        out["development"][name] = improvement(S, p, dev)
        out["descriptive_jun_dec"][name] = improvement(S, p, hold)
        out["calibration_development"][name] = calibration(np.where(flip, p, 1 - p)[dev], flip[dev], S["cluster"][dev])
    out["calibration_development"]["production"] = calibration(np.where(flip, pw, 1 - pw)[dev], flip[dev], S["cluster"][dev])
    ok = {k: v for k, v in out["development"].items() if v["improvement"] > 0 and v["ci"][0] > 0}
    if ok:
        chosen = max(ok, key=lambda k: ok[k]["improvement"])
        out["decision"] = (f"Rule 2: {chosen} has a positive development improvement with an interval above zero. "
                           "Frozen for the prospective test from 2026-12-15 to the end of the next Major.")
        frozen = {"candidate": chosen, "lookback_days": LOOKBACK.days if chosen == "C1" else None,
                  "slope": fitted["C2_slope"] if chosen == "C2" else None, "test_from": "2026-12-15"}
    else:
        out["decision"] = "Rule 2: neither candidate's development interval excludes zero. Nothing is frozen."
        frozen = None
    if frozen:
        d = out["development"][chosen]
        se = (d["ci"][1] - d["ci"][0]) / (2 * 1.96)
        out["prospective_mde"] = {"assumed_clusters": out["descriptive_jun_dec"][chosen]["clusters"],
                                  "mde": mde(se, d["clusters"], out["descriptive_jun_dec"][chosen]["clusters"]),
                                  "note": "Jun-Dec 2026 cluster count used as a stand-in for the prospective window"}
    out["candidates_tried_in_development"] = 2
    out["inputs_sha256"] = {f: sha256((PROC / f).read_bytes()).hexdigest()
                            for f in ("matches.csv", "matches_liquipedia.csv", "liquipedia_team_map.csv", "vrs_points.csv")}
    (ROOT / "research" / "calibration_dev.json").write_text(json.dumps(out, indent=2) + "\n")
    FROZEN.write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def prospective(S: dict, slope: float, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Score the frozen slope against production on ranked pairs from start to end, both included."""
    pw = S["pw"]
    cand = sig(slope * logit(pw))
    mask = window(S["F"], (start, end + pd.Timedelta(days=1))) & S["ranked"]
    flip = np.random.default_rng(0).random(len(pw)) < 0.5  # arbitrary orientation for the intercept in calibration()
    primary = improvement(S, cand, mask)
    ships = primary["improvement"] > 0 and primary["ci"][0] > 0
    return {"window": [str(start.date()), str(end.date())], "slope": slope, "primary": primary,
            "calibration": {k: calibration(np.where(flip, p, 1 - p)[mask], flip[mask], S["cluster"][mask])
                            for k, p in (("production", pw), ("C2", cand))},
            "ships": ships,
            "decision": "Rule 3: improvement above zero with an interval that excludes zero. C2 ships." if ships
                        else "Rule 3: no improvement with an interval above zero was detected. C2 does not ship."}


def score(end_date: str) -> None:
    """The prospective test. Runs once, after the window has closed, so there are no early looks."""
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    start, end = pd.Timestamp(frozen["test_from"]), pd.Timestamp(end_date)
    if RESULT.exists():
        sys.exit(f"The test has already been scored: {RESULT}")
    if end <= start or pd.Timestamp.now() < end + pd.Timedelta(days=1):
        sys.exit("The test window is still open. Score it after the day of the next Major's Grand Final.")
    if any(sha256((PROC / f).read_bytes()).hexdigest() != h for f, h in PARAMS_SHA256.items()):
        sys.exit("Production's rating parameters have changed since C2 was frozen. Score the model it was frozen against.")
    S = setup()
    if S["F"].date.max() < end:
        sys.exit(f"Match data stops at {S['F'].date.max().date()}. Run cs2p.ingest_vrs and cs2p.ingest_liquipedia first.")
    out = prospective(S, frozen["slope"], start, end)
    # The same computation on the development window. A gap from calibration_dev.json means the data or model moved.
    out["development_rerun"] = improvement(S, sig(frozen["slope"] * logit(S["pw"])), window(S["F"], VALID) & S["ranked"])
    out["inputs_sha256"] = {f: sha256((PROC / f).read_bytes()).hexdigest()
                            for f in ("matches.csv", "matches_liquipedia.csv", "liquipedia_team_map.csv", "vrs_points.csv")}
    RESULT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"power": power, "develop": develop, "score": score}[sys.argv[1]](*sys.argv[2:])
