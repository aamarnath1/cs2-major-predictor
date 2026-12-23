import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEXT = re.search(r'<section id="next".*?</section>', (ROOT / "web" / "index.html").read_text(encoding="utf-8"), re.S).group(0)


def research(name: str) -> dict:
    return json.loads((ROOT / "research" / name).read_text(encoding="utf-8"))


def test_showcase_cards_match_the_research_output() -> None:
    sg = research("playoff_objective.json")["singapore"]
    for label, key in (("Our card", "locked"), ("Seed-order card", "seed")):
        cells = "".join(f'<td class="r num">{round(100 * p)}%</td>' for p in sg[key]["p_challenges"])
        assert f'<td>{label}</td>{cells}<td class="r num">{sg[key]["actual_challenges"]} of 3</td>' in NEXT


def test_showcase_replay_matches_the_research_output() -> None:
    runs = {r["refresh_min"]: r for r in research("watch_replay.json")["runs"] if r["gap_min"] == 15}
    assert all(runs[m]["logged_before_start"] == runs[m]["matches"] == 106 for m in (5, 10)) and "106 of 106" in NEXT
    assert len(runs[20]["missed"]) == 2 and "At 20 minutes, two matches would be missed" in NEXT
    assert not any(r["wrong_results_accepted"] for r in runs.values())
