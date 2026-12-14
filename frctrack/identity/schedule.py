"""Team schedule for a match (the 6 candidate team numbers)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from frctrack.harvest.manifest import Manifest, team_number

@dataclass(frozen=True)
class MatchSchedule:
    match_key: str
    red: tuple[int, ...]
    blue: tuple[int, ...]

    def teams(self, alliance: str) -> tuple[int, ...]:
        return self.red if alliance == "red" else self.blue


def own_record(data: Path, match_key: str) -> dict | None:
    """What the user said about a video of their own (app/own/<match>.json: name, year and optionally the six teams)."""
    f = Path(data) / "app" / "own" / f"{match_key}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    except (OSError, ValueError):
        return None


def set_own_teams(data: Path, match_key: str, red: list[int], blue: list[int], source: str) -> None:
    """Put the six teams read from the video's overlay into the record of an upload."""
    f = Path(data) / "app" / "own" / f"{match_key}.json"
    record = own_record(data, match_key) or {}
    record.update(red=[int(t) for t in red], blue=[int(t) for t in blue], teams_from=source)
    f.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def get_schedule(match_key: str, manifest: Manifest, tba=None, data: Path | None = None) -> MatchSchedule:
    """The six teams of an uploaded video (typed in, or read from its scoreboard); else from the manifest,
    falling back to the (cached) TBA API."""
    own = own_record(data, match_key) if data is not None else None
    if own is not None:
        red, blue = [int(t) for t in own.get("red") or []], [int(t) for t in own.get("blue") or []]
        if len(red) == 3 and len(blue) == 3:
            return MatchSchedule(match_key, tuple(red), tuple(blue))
        raise KeyError(f"the teams of {match_key} are not known yet")
    rows = manifest.query("SELECT red_teams, blue_teams FROM matches WHERE match_key=?", (match_key,))
    if rows and rows[0]["red_teams"]:
        return MatchSchedule(match_key, tuple(json.loads(rows[0]["red_teams"])), tuple(json.loads(rows[0]["blue_teams"])))
    if tba is None:
        raise KeyError(f"{match_key} not in manifest and no TBA client given")
    m = tba.get(f"/match/{match_key}/simple")
    al = m["alliances"]
    return MatchSchedule(match_key, tuple(team_number(t) for t in al["red"]["team_keys"]),
                         tuple(team_number(t) for t in al["blue"]["team_keys"]))
