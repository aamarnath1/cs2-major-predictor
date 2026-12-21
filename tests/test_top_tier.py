import numpy as np
import pandas as pd

from cs2p.top_tier import tail_prob, tier_temperature


def frame(slices, stages, p, a_won):
    return pd.DataFrame({"event": ["E"] * len(p), "stage": stages, "slice": slices,
                         "Ensemble": p, "a_won": a_won})


def test_tier_temperature_is_walk_forward():
    # First top stage keeps slope 1; early stages are never touched.
    df = frame(["early", "top", "top", "top", "top", "holdout"], ["S1", "S3a", "S3a", "S3b", "S3b", "H"],
               [.7, .8, .3, .8, .3, .8], [True, True, False, False, True, True])
    p = tier_temperature(df)
    assert p[0] == .7 and np.allclose(p[[1, 2]], [.8, .3])
    # The second top stage uses a slope fitted on the first, where every favourite won: odds sharpen.
    assert p[3] > .8 and p[4] < .3


def test_tail_prob_bounds():
    sure = frame(["holdout"] * 4, ["H"] * 4, [.9] * 4, [True] * 4)
    assert tail_prob(sure, n=2_000)["p_at_least_this_bad"] > .6  # the likeliest outcome is not a bad one
    upset = frame(["holdout"] * 4, ["H"] * 4, [.9] * 4, [False] * 4)
    assert tail_prob(upset, n=2_000)["p_at_least_this_bad"] < .01
