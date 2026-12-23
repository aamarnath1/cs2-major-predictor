import numpy as np

from cs2p.card_study import cards_from_matrix, event_of, fallback, strong_advance
from cs2p.pickem import head_to_head, seed_picks
from cs2p.swiss import ADV, ADV_30, ELIM, ELIM_03


def test_head_to_head_counts_each_simulation():
    row = np.full(16, ELIM)
    good = row.copy()
    good[[0, 1]] = ADV_30  # two seed picks land in the first simulation only
    out = np.array([good, row])
    other = {ADV_30: [8, 9], ADV: [2, 3, 4, 5, 6, 7], ELIM_03: [14, 15]}
    h = head_to_head(out, other, seed_picks())
    assert (h["p_more"], h["p_same"], h["p_fewer"], h["mean_diff"]) == (0.0, 0.5, 0.5, -1.0)


def test_strong_advance_keeps_the_best_teams_out_of_the_3_0_slots():
    rng = np.random.default_rng(0)
    strength = np.linspace(3, -3, 16)
    order = np.argsort(-(strength + rng.normal(0, 1, (2000, 16))), axis=1)
    codes = np.array([ADV_30] * 2 + [ADV] * 6 + [ELIM] * 6 + [ELIM_03] * 2)
    out = np.empty((2000, 16), int)
    np.put_along_axis(out, order, np.tile(codes, (2000, 1)), axis=1)
    c = strong_advance(out)
    assert sorted(c[ADV]) == [0, 1, 2, 3, 4, 5] and sorted(c[ADV_30]) == [6, 7] and sorted(c[ELIM_03]) == [14, 15]


def test_fallback_plays_seeds_only_below_the_threshold():
    cards = {"p_clear": {"current": 0.40, "seed": 0.36}}
    assert fallback(cards, 0.05) == "seed" and fallback(cards, 0.03) == "current"


def test_events_group_majors_but_not_cct_series():
    assert event_of("StarLadder/2025/Major/Stage 1") == event_of("StarLadder/2025/Major/Stage 3")
    assert event_of("CCT/Season 2/Europe/Series 7") != event_of("CCT/Season 2/Europe/Series 11")


def test_cards_are_valid_and_use_the_real_first_round(monkeypatch):
    monkeypatch.setattr("cs2p.card_study.N_SIMS", 200)
    s = np.linspace(1, -1, 16)
    P = 1 / (1 + np.exp(s[None, :] - s[:, None]))
    r = cards_from_matrix(P, True, [[i, 15 - i] for i in range(8)])
    for card in r["cards"].values():
        assert len({t for ts in card.values() for t in ts}) == 10
