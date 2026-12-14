"""The few things a user sets in the app: kept in the data folder, never in the program folder."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _file(data: Path) -> Path:
    return Path(data) / "app" / "settings.json"


def load(data: Path) -> dict:
    try:
        d = json.loads(_file(data).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: Path, **changes) -> dict:
    """Write the given settings (a value of None removes one); returns all settings."""
    d = {**load(data), **changes}
    d = {k: v for k, v in d.items() if v is not None}
    f = _file(data)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    tmp.replace(f)
    return d


def tba_key(data: Path) -> str:
    """The Blue Alliance key: the one set in the app, else the environment's."""
    return str(load(data).get("tba_key") or os.environ.get("TBA_API_KEY") or "").strip()


def mask(key: str) -> str:
    return "" if not key else "…" + key[-4:] if len(key) > 8 else "set"


# --- where the data folder lives, when the app was installed (the launcher reads this file before it starts) -----
def launcher_file() -> Path | None:
    p = os.environ.get("SCOUT_LAUNCHER_FILE")
    return Path(p) if p else None


def set_data_folder(folder: str) -> Path:
    """Remember the folder to use from the next start on. Only an installed app has a launcher file to write."""
    f = launcher_file()
    if f is None:
        raise ValueError("This copy of the app takes its data folder from config.yaml.")
    target = Path((folder or "").strip().strip('"'))
    if not target.is_absolute():
        raise ValueError("Give the full path of the folder, like D:\\Scout data.")
    target.mkdir(parents=True, exist_ok=True)
    probe = target / ".write-test"
    try:
        probe.write_text("x")
        probe.unlink()
    except OSError as e:
        raise ValueError(f"That folder cannot be written to: {e.strerror or e}") from e
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"data": str(target)}, indent=2), encoding="utf-8")
    return target
