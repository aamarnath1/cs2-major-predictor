"""How much the playoff card changes when each challenge counts separately (#32).

Descriptive, simulations only: the objective follows from how Valve scores the card, not from this result.
  python -m cs2p.playoff_objective   # writes research/playoff_objective.json
"""

import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cs2p.elo import PROC
from cs2p.playoffs import SEED_BRACKET, all_brackets, challenges_cleared, optimise_bracket, simulate_bracket

ROOT = PROC.parents[1]
LOCK_COMMIT = "7c429c0"  # the refresh that froze the Singapore playoff card, before any playoff match
N_SIMS = 5_000  # as in production
N_FIELDS = 500


def all_three_card(winners: np.ndarray) -> list[int]:
    """The previous objective: the chance of clearing all three challenges at once, then expected hits."""
    return max(all_brackets(), key=lambda b: (float(challenges_cleared(winners == np.array(b)).all(1).mean()),
                                              float((winners == np.array(b)).sum(1).mean())))


def compare(P: np.ndarray, seed: int = 0) -> dict:
    """Choose both cards on one set of simulations and judge them on another."""
    pick_on, judge_on = simulate_bracket(P, N_SIMS, seed), simulate_bracket(P, N_SIMS, seed + 100_000)
    out = {}
    for name, card in (("each", optimise_bracket(pick_on)[0]), ("all_three", all_three_card(pick_on))):
        c = challenges_cleared(judge_on == np.array(card))
        out[name] = {"card": card, "p_challenges": c.mean(0).tolist(), "expected_cleared": float(c.sum(1).mean()),
                     "p_all_three": float(c.all(1).mean())}
    return out


def show(path: str) -> str:
    return subprocess.run(["git", "show", f"{LOCK_COMMIT}:{path}"], cwd=ROOT, capture_output=True, check=True,
                          encoding="utf-8").stdout


def main() -> None:
    P = pd.read_csv(io.StringIO(show("outputs/matchups.csv")), index_col=0)
    P.columns = P.index
    locked = json.loads(show("web/data.json"))["playoffs"]
    seeds = locked["seeds"]
    slots = json.loads((ROOT / "web" / "data.json").read_text(encoding="utf-8"))["playoffs"]["slots"]
    actual = np.array([[seeds.index(slots[s]["winner"]) for s in ("R1M1", "R1M2", "R1M3", "R1M4", "R2M1", "R2M2", "R3M1")]])
    sg = compare(P.loc[seeds, seeds].values)
    judge_on = simulate_bracket(P.loc[seeds, seeds].values, N_SIMS, 100_000)  # the same draws compare() judges on
    for name, card in (("locked", [seeds.index(t) for t in locked["picks"]]), ("seed", SEED_BRACKET)):
        c = challenges_cleared(judge_on == np.array(card))
        sg[name] = {"card": card, "p_challenges": c.mean(0).tolist(), "expected_cleared": float(c.sum(1).mean()),
                    "p_all_three": float(c.all(1).mean())}
    for r in sg.values():
        hit = actual == np.array(r["card"])
        r.update(card=[seeds[i] for i in r["card"]], actual_correct=int(hit.sum()),
                 actual_challenges=int(challenges_cleared(hit).sum()))

    rng = np.random.default_rng(0)
    fields = [rng.permutation(len(P))[:8] for _ in range(N_FIELDS)]
    with ProcessPoolExecutor(6) as pool:
        runs = list(pool.map(compare, [P.values[np.ix_(f, f)] for f in fields], range(N_FIELDS), chunksize=10))
    gain = np.array([r["each"]["expected_cleared"] - r["all_three"]["expected_cleared"] for r in runs])
    differ = np.array([r["each"]["card"] != r["all_three"]["card"] for r in runs])
    out = {"lock_commit": LOCK_COMMIT, "sims": N_SIMS, "singapore": sg,
           "random_fields": {"n": N_FIELDS, "seed": 0, "share_different_card": float(differ.mean()),
                             "mean_gain": float(gain.mean()), "mean_gain_when_different": float(gain[differ].mean()),
                             "p95_gain": float(np.percentile(gain, 95))}}
    (ROOT / "research" / "playoff_objective.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
