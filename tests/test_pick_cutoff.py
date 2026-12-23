import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs2p import run
from cs2p.playoffs import all_brackets, challenges_cleared, optimise_bracket


def test_stale_feed_preserves_pre_cutoff_swiss_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cutoff = run.PICK_CUTOFFS[1]

    class Clock(datetime):
        current = cutoff - timedelta(seconds=1)

        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls.current

    monkeypatch.setattr(run, "datetime", Clock)
    monkeypatch.setattr(run, "OUT", tmp_path)
    teams = [f"T{i}" for i in range(16)]
    matrix = pd.DataFrame(0.5, index=teams, columns=teams)
    state = {"seeds": teams, "matches": [], "status": "upcoming", "start_date": None}
    before = run.stage_block(1, state, matrix, {}, {}, 100)
    path = tmp_path / "picks_stage1.json"
    snapshot = path.read_bytes()
    saved = json.loads(snapshot)
    assert datetime.fromisoformat(saved["frozen_at"]).tzinfo == UTC
    assert len(saved["round1"]) == 8 and len(saved["seed_picks"]["3-0"]) == 2

    Clock.current = cutoff
    after = run.stage_block(1, state, matrix, {}, {}, 100)
    assert after["pick_locked"] and after["picks"] == before["picks"]
    assert path.read_bytes() == snapshot
    assert after["vs_seed"] == before["vs_seed"] == saved["vs_seed"]
    assert 0 <= saved["vs_seed"]["p_more"] <= 1

    path.unlink()
    missing = run.stage_block(1, state, matrix, {}, {}, 100)
    assert missing["picks"] is None and missing["p_at_least_5"] is None
    assert missing["pick_status"] == {} and not path.exists()

    state["status"] = "live"
    state["matches"] = [{"a": teams[0], "b": teams[8], "round": 1, "winner": teams[8]}]
    live = run.stage_block(1, state, matrix, {}, {}, 100)
    assert live["picks"] is None and live["pick_status"] == {} and not path.exists()


def test_cutoff_is_rechecked_when_publishing_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cutoff = run.PICK_CUTOFFS[1]
    times = iter([cutoff - timedelta(microseconds=1), cutoff])

    class Clock(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return next(times)

    monkeypatch.setattr(run, "datetime", Clock)
    path = tmp_path / "picks.json"
    path.write_text("existing")
    assert not run.save_card(path, cutoff, {})
    assert path.read_text() == "existing" and list(tmp_path.iterdir()) == [path]


def test_invalid_playoff_card_is_withheld_and_seed_order_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cutoff = run.PICK_CUTOFFS["playoffs"]

    class Clock(datetime):
        current = cutoff - timedelta(minutes=1)

        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls.current

    monkeypatch.setattr(run, "datetime", Clock)
    monkeypatch.setattr(run, "OUT", tmp_path)
    seeds = np.array([[7, 2, 6, 0, 5, 3, 4, 1]])
    winners = seeds[:, all_brackets()[0]]
    names = [f"T{i}" for i in range(8)]
    major = {"names": names, "playoff_seeds": seeds, "winners": winners}
    state = {"status": "upcoming", "slots": {}}
    first = run.playoff_block(major, state)
    assert first["picks"] == [names[i] for i in winners[0]]
    assert first["p_challenges"] == [1.0, 1.0, 1.0]
    assert [c["picks"] for c in first["compare"]] == [[names[i] for i in [7, 0, 2, 6, 7, 2, 7]]]  # better seed each time

    path = tmp_path / "picks_playoffs.json"
    payload = json.loads(path.read_bytes())
    payload["picks"] = [names[0]] * 7
    path.write_text(json.dumps(payload))
    Clock.current = cutoff
    locked = run.playoff_block(major, state)
    assert locked["pick_locked"] and locked["picks"] is None


def test_expert_playoff_cards_are_scored_on_the_same_simulations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return run.PICK_CUTOFFS["playoffs"] - timedelta(hours=1)

    monkeypatch.setattr(run, "datetime", Clock)
    monkeypatch.setattr(run, "OUT", tmp_path / "outputs")
    run.OUT.mkdir()
    (tmp_path / "research").mkdir()
    names = [f"T{i}" for i in range(8)]
    brackets = np.array(all_brackets())
    winners = brackets[np.random.default_rng(1).choice(len(brackets), 200)]
    good, impossible = [names[i] for i in brackets[5]], [names[0]] * 7
    cards = [{"source": s, "url": "https://x", "published": "2026-12-09", "picks": p} for s, p in (("A", good), ("B", impossible))]
    (tmp_path / "research" / "pundits.json").write_text(json.dumps({"stages": {"P": cards}}))
    major = {"names": names, "playoff_seeds": np.tile(np.arange(8), (200, 1)), "winners": winners}
    compare = run.playoff_block(major, {"status": "upcoming", "slots": {}})["compare"]
    assert [c["source"] for c in compare] == ["Seed-order card", "A"]
    assert compare[1]["p_challenges"] == challenges_cleared(winners == brackets[5]).mean(0).tolist()
    assert "Skipped the playoff card from B" in capsys.readouterr().out


def test_challenges_are_scored_separately() -> None:
    correct = np.array([[1, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0, 0]], dtype=bool)
    assert challenges_cleared(correct).tolist() == [
        [True, False, False], [False, True, True], [True, False, False]]


def test_playoff_card_maximises_expected_challenges() -> None:
    brackets = np.array(all_brackets())
    winners = brackets[np.random.default_rng(3).choice(len(brackets), 71)]
    per_card = np.array([challenges_cleared(winners == card) for card in brackets])  # card, sim, challenge
    card, _ = optimise_bracket(winners)
    assert challenges_cleared(winners == card).sum(1).mean() == per_card.sum(2).mean(1).max()
    # the previous objective, clearing all three at once, picks a worse card on these outcomes
    all_three = brackets[per_card.all(2).mean(1).argmax()]
    assert challenges_cleared(winners == all_three).sum() < challenges_cleared(winners == card).sum()
