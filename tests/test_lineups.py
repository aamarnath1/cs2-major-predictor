from pathlib import Path

import pandas as pd

from cs2p import lineups
from cs2p.data_quality import cluster_mean_ci, logistic_fit, mde
from cs2p.lineups import page_lineups, parse_participants, parse_teamcard, roster_before, templates


def test_teamcard_uses_link_and_keeps_order():
    body = "TeamCard\n|team=BIG\n|p1=tabseN\n|p2=Snax|p2link=Snax (Polish player)\n|p3=a\n|p4=b\n|p5=c\n|c=coach"
    card = parse_teamcard(body)
    assert card["team"] == "BIG"
    assert card["players"] == ["tabsen", "snax (polish player)", "a", "b", "c"]


def test_participants_skip_coach_and_nested_notes():
    text = ("{{TeamParticipants\n|{{Opponent|NiP\n|players={{Persons\n|{{Person|sjuush}}\n|{{Person|stavn|link=Stavn}}"
            "\n|{{Person|role=coach|Xizt}}\n}}\n|notes={{Notes|{{player|Snappi}}}}\n}}\n}}")
    assert parse_participants(text) == [{"team": "NiP", "players": ["sjuush", "stavn"]}]


def test_templates_are_brace_balanced():
    text = "x {{TeamCard|team=A|p1={{flag|se}}y}} z {{TeamCardToggleButton}}"
    assert templates(text, "TeamCard") == ["TeamCard|team=A|p1={{flag|se}}y"]


def test_page_lineups_reads_event_dates():
    text = "{{Infobox league\n|sdate=2026-11-24\n|edate=2026-12-13\n}}\n{{TeamCard\n|team=A\n|p1=x\n}}"
    row = page_lineups("Ev", text)[0]
    assert (row["sdate"], row["edate"], row["players"]) == ("2026-11-24", "2026-12-13", "x")


def test_dated_rosters_keep_the_earliest_snapshot(monkeypatch):
    # The same match appears in two snapshots with different rosters; the earlier one must win.
    snaps = {"2025_01_06": "a, b, c, d, e", "2025_03_03": "a, b, c, d, NEW"}
    monkeypatch.setattr(lineups, "parse_snapshot", lambda d: {"m1": {
        "date": "2025-01-02", "winner": "W", "loser": "L", "winner_roster": snaps[d.name], "loser_roster": None}})
    out = lineups.dated_rosters([Path("2025_03_03"), Path("2025_01_06")])
    assert out.winner_roster.iloc[0] == "a, b, c, d, e"
    assert out.winner_gap_days.iloc[0] == 4


def test_roster_before_ignores_rosters_published_on_or_after_match_day():
    r = pd.DataFrame({"team": ["t", "t"], "roster": ["old", "new"],
                      "effective": pd.to_datetime(["2025-01-01", "2025-02-01"]),
                      "available": pd.to_datetime(["2025-01-01", "2025-02-10"])})
    assert roster_before(r, "t", pd.Timestamp("2025-02-10")) == ("old", 40)
    assert roster_before(r, "t", pd.Timestamp("2025-02-11"))[0] == "new"
    assert roster_before(r, "t", pd.Timestamp("2025-01-01")) == (None, None)


def test_cluster_interval_is_wider_when_rows_share_clusters():
    import numpy as np
    rng = np.random.default_rng(0)
    shared = np.repeat(rng.normal(0, 1, 20), 50)  # 20 clusters, strongly correlated within
    ci_cluster = cluster_mean_ci(shared, np.repeat(np.arange(20), 50))
    ci_rows = cluster_mean_ci(shared, np.arange(1000))
    assert ci_cluster[1] - ci_cluster[0] > 3 * (ci_rows[1] - ci_rows[0])


def test_logistic_fit_recovers_slope_and_mde_scales():
    import numpy as np
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 20_000)
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(0.3 + 0.8 * x)))).astype(float)
    b = logistic_fit(x, y)
    assert abs(b[0] - 0.3) < 0.05 and abs(b[1] - 0.8) < 0.05
    assert mde(0.01, 100, 25) == (1.96 + 0.84) * 0.01 * 2
