"""Team schedule for a match (the 6 candidate team numbers)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from frctrack.harvest.manifest import Manifest, team_number


@dataclass(frozen=True)
class MatchSchedule:
    match_key: str
    red: tuple[int, ...]
    blue: tuple[int, ...]

    def teams(self, alliance: str) -> tuple[int, ...]:
        return self.red if alliance == "red" else self.blue


def get_schedule(match_key: str, manifest: Manifest, tba=None) -> MatchSchedule:
    """From the manifest, falling back to the (cached) TBA API."""
    rows = manifest.query("SELECT red_teams, blue_teams FROM matches WHERE match_key=?", (match_key,))
    if rows and rows[0]["red_teams"]:
        return MatchSchedule(match_key, tuple(json.loads(rows[0]["red_teams"])), tuple(json.loads(rows[0]["blue_teams"])))
    if tba is None:
        raise KeyError(f"{match_key} not in manifest and no TBA client given")
    m = tba.get(f"/match/{match_key}/simple")
    al = m["alliances"]
    return MatchSchedule(match_key, tuple(team_number(t) for t in al["red"]["team_keys"]),
                         tuple(team_number(t) for t in al["blue"]["team_keys"]))
