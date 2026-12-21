"""Phase 1 data: correctly dated VRS rosters and Liquipedia event lineups.

Pre-registered in research/phase1_data.md. Writes data/processed/rosters_dated.csv and
data/processed/lineups.csv. Does not change matches.csv.
"""

import json
import re
from pathlib import Path

import pandas as pd

from cs2p.elo import PROC
from cs2p.ingest_vrs import VRS_DIR, _base, parse_detail, parse_snapshot

PAGES = PROC.parents[1] / "data" / "raw" / "liquipedia" / "pages"
NON_PLAYER_ROLES = {"coach", "c", "sub", "substitute", "former", "inactive", "analyst", "manager", "stand-in coach"}


# ---------------------------------------------------------------- dated VRS rosters
def snapshot_date(snap_dir: Path) -> pd.Timestamp:
    return pd.to_datetime(snap_dir.name, format="%Y_%m_%d")


def dated_rosters(snap_dirs: list[Path] | None = None) -> pd.DataFrame:
    """Each match's roster from the EARLIEST snapshot that lists it, with the gap in days.

    ingest_vrs.build_matches keeps the latest snapshot's roster instead (data issue D3).
    """
    dirs = sorted(snap_dirs if snap_dirs is not None else VRS_DIR.glob("*/details/*"), key=snapshot_date)
    first: dict[tuple, dict] = {}
    for snap_dir in dirs:
        snap = snapshot_date(snap_dir)
        for r in parse_snapshot(snap_dir).values():
            key = (r["date"], _base(r["winner"]), _base(r["loser"]))
            slot = first.setdefault(key, {})
            for side in ("winner", "loser"):
                roster = r.get(f"{side}_roster")
                if roster and f"{side}_roster" not in slot:  # earliest snapshot wins; never overwritten
                    slot[f"{side}_roster"] = roster
                    slot[f"{side}_gap_days"] = (snap - pd.Timestamp(r["date"])).days
    rows = [{"date": k[0], "winner": k[1], "loser": k[2], **v} for k, v in first.items()]
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["date", "winner", "loser"], kind="stable").reset_index(drop=True)


def team_rosters(manifest: Path | None = None) -> pd.DataFrame:
    """Every team's roster in every snapshot, with the date it became public.

    `available` is the later of the snapshot date and Valve's commit date from the publication
    manifest, when the manifest lists the snapshot. A forecast may only use rosters available
    before match day (methods standard, rule 9).
    """
    manifest = manifest or PROC.parents[1] / "research" / "vrs_snapshot_publication.json"
    published = {}
    if manifest.exists():
        for row in json.loads(manifest.read_bytes())["files"]:
            day = re.search(r"(\d{4}_\d{2}_\d{2})", row["file"])
            if day:
                published[day.group(1)] = pd.Timestamp(row["committed_at"]).tz_convert(None).normalize()
    rows = []
    for snap_dir in sorted(VRS_DIR.glob("*/details/*"), key=snapshot_date):
        eff = snapshot_date(snap_dir)
        avail = max(eff, published.get(snap_dir.name, eff))
        for f in snap_dir.glob("*.md"):
            team, roster, _ = parse_detail(f)
            rows.append({"team": _base(team), "roster": roster, "effective": eff, "available": avail})
    return pd.DataFrame(rows).drop_duplicates(["team", "effective"]).sort_values(["team", "available"]).reset_index(drop=True)


def roster_before(rosters: pd.DataFrame, team: str, day: pd.Timestamp) -> tuple[str | None, int | None]:
    """The team's latest roster that was public before `day`, and its age in days."""
    r = rosters[(rosters.team == team) & (rosters.available < day)]
    if r.empty:
        return None, None
    last = r.iloc[-1]
    return last.roster, int((day - last.effective).days)


# ---------------------------------------------------------------- Liquipedia lineups
def templates(text: str, name: str) -> list[str]:
    """Bodies of every {{name ...}} template, brace-balanced (nested templates kept inside)."""
    out, i = [], 0
    pat = re.compile(r"\{\{\s*" + re.escape(name) + r"\s*(\||\n|\}\})")
    while (m := pat.search(text, i)) is not None:
        depth, j = 0, m.start()
        while j < len(text):
            if text.startswith("{{", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("}}", j):
                depth, j = depth - 1, j + 2
                if depth == 0:
                    break
            else:
                j += 1
        out.append(text[m.start() + 2: j - 2])
        i = j
    return out


def top_level_params(body: str) -> list[str]:
    """Split a template body on '|' at nesting depth 0."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth, cur, i = depth + 1, cur + [two], i + 2
            continue
        if two in ("}}", "]]"):
            depth, cur, i = depth - 1, cur + [two], i + 2
            continue
        if body[i] == "|" and depth == 0:
            parts.append("".join(cur)); cur = []
        else:
            cur.append(body[i])
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts]


def named(params: list[str]) -> dict[str, str]:
    return {k.strip().lower(): v.strip() for p in params if "=" in p for k, v in [p.split("=", 1)]}


def player_key(name: str) -> str:
    return re.sub(r"\s+", " ", name.replace("_", " ")).strip().casefold()


def parse_teamcard(body: str) -> dict | None:
    """Old format: |team=X |p1=nick |p1link=page ... |c=coach."""
    kv = named(top_level_params(body))
    team = kv.get("team")
    if not team:
        return None
    players = []
    for n in range(1, 11):
        nick = kv.get(f"p{n}")
        if nick:
            players.append(player_key(kv.get(f"p{n}link") or nick))
    return {"team": team, "players": players}


def parse_participants(text: str) -> list[dict]:
    """New format: {{Opponent|Team |players={{Persons |{{Person|nick|link=..|role=..}} }} }}."""
    out = []
    for block in templates(text, "TeamParticipants"):
        for opp in templates(block, "Opponent"):
            params = top_level_params(opp)
            team = params[1] if len(params) > 1 and "=" not in params[1] else named(params).get("1")
            if not team:
                continue
            players = []
            for person in templates(opp, "Person"):
                pp = top_level_params(person)
                kv = named(pp)
                if kv.get("role", "").casefold() in NON_PLAYER_ROLES:
                    continue
                nick = pp[1] if len(pp) > 1 and "=" not in pp[1] else kv.get("1")
                if nick:
                    players.append(player_key(kv.get("link") or nick))
            out.append({"team": team.strip(), "players": players})
    return out


def page_lineups(title: str, text: str) -> list[dict]:
    info = named(top_level_params(templates(text, "Infobox league")[0])) if templates(text, "Infobox league") else {}
    cards = [c for c in (parse_teamcard(b) for b in templates(text, "TeamCard")) if c] + parse_participants(text)
    return [{"page": title, "sdate": info.get("sdate"), "edate": info.get("edate"), "team": c["team"],
             "team_key": c["team"].casefold(), "n_players": len(c["players"]),
             "players": ",".join(c["players"][:5])} for c in cards if c["players"]]


def all_lineups() -> pd.DataFrame:
    rows = []
    for f in sorted(PAGES.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("content"):
            rows += page_lineups(d["title"], d["content"])
    return pd.DataFrame(rows)


def lineup_for(lineups: pd.DataFrame, source_page: str, team: str) -> str | None:
    """The team's lineup on the series' page, or the nearest parent page that lists it."""
    by_page = lineups.groupby("page")
    parts = source_page.split("/")
    for n in range(len(parts), 0, -1):
        page = "/".join(parts[:n])
        if page in by_page.groups:
            hit = by_page.get_group(page)
            hit = hit[hit.team_key == team.casefold()]
            if len(hit):
                return hit.players.iloc[0]
    return None


def main() -> None:
    rosters = dated_rosters()
    rosters.to_csv(PROC / "rosters_dated.csv", index=False)
    lineups = all_lineups()
    lineups.to_csv(PROC / "lineups.csv", index=False)
    team_rosters().to_csv(PROC / "team_rosters.csv", index=False)
    print(f"dated rosters: {len(rosters)} matches; lineups: {len(lineups)} team cards on {lineups.page.nunique()} pages")


if __name__ == "__main__":
    main()
