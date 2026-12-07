import json

from cs2p import run


def block(matches, nxt):
    return {"stage": 2, "seeds_known": True, "outcome_cols": ["A", "B", "C", "D"], "matches": matches,
            "next_round": nxt}


def test_log_keeps_first_forecast_and_attaches_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    nxt = {"round": 2, "matches": [{"a": "A", "b": "C", "p_a": 0.6, "winner": None}]}
    out = run.update_forecast_log([block([], nxt)])
    assert out == [{"stage": 2, "round": 2, "a": "A", "b": "C", "p_a": 0.6, "made_at": out[0]["made_at"], "winner": None}]
    # later run: ratings moved, but the logged pre-match odds must not change; result arrives
    nxt2 = {"round": 2, "matches": [{"a": "A", "b": "C", "p_a": 0.9, "winner": "C"}]}
    done = [{"round": 2, "a": "A", "b": "C", "winner": "C"}]
    out = run.update_forecast_log([block(done, nxt2)])
    assert len(out) == 1 and out[0]["p_a"] == 0.6 and out[0]["winner"] == "C"
    assert json.loads((tmp_path / "forecast_log.json").read_text())[0]["p_a"] == 0.6


def test_playoff_slots_logged_before_play_and_scored_after(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    po = {"slots": {"R1M1": {"a": "A", "b": "B", "p_a": 0.55, "winner": None},
                    "R2M1": {"a": None, "b": None, "winner": None}}}  # semi-final teams not known yet
    out = run.update_forecast_log([], po)
    assert [(e["stage"], e["round"], e["p_a"], e["winner"]) for e in out] == [("P", "R1M1", 0.55, None)]
    # after the match: odds moved and the result is in; the logged pre-match odds stay
    po2 = {"slots": {"R1M1": {"a": "A", "b": "B", "p_a": 0.7, "winner": "B"},
                     "R2M1": {"a": "B", "b": "C", "p_a": 0.4, "winner": None}}}
    out = run.update_forecast_log([], po2)
    assert [(e["round"], e["p_a"], e["winner"]) for e in out] == [("R1M1", 0.55, "B"), ("R2M1", 0.4, None)]


def test_playoff_slot_odds_use_bo5_for_the_final():
    import numpy as np
    import pandas as pd
    from cs2p.swiss import bo5_from_bo3

    P = pd.DataFrame([[0.5, 0.6], [0.4, 0.5]], index=["A", "B"], columns=["A", "B"])
    major = {"names": ["A", "B"], "playoff_seeds": np.array([[0, 1], [1, 0]]), "winners": np.zeros((2, 7), int)}
    po = {"status": "upcoming", "slots": {"R1M1": {"a": "A", "b": "B", "winner": None},
                                          "R3M1": {"a": "B", "b": "A", "winner": None},
                                          "R2M1": {"a": "A", "b": None, "winner": None}}}
    slots = run.playoff_block(major, po, P)["slots"]
    assert slots["R1M1"]["p_a"] == 0.6
    assert slots["R3M1"]["p_a"] == round(float(bo5_from_bo3(0.4)), 4)
    assert "p_a" not in slots["R2M1"]
