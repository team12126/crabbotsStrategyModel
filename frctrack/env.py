"""Process environment: cache dirs off C:, external tool checks, secrets."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_WINGET_IDS = {"ffmpeg": "Gyan.FFmpeg", "ffprobe": "Gyan.FFmpeg", "deno": "DenoLand.Deno"}


def _user_env(name: str) -> str | None:
    """Read a Windows user env var from the registry (covers shells started before `setx`)."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def setup(data_root: Path) -> None:
    cache = data_root / ".cache"
    for var, sub in (("TORCH_HOME", "torch"), ("YOLO_CONFIG_DIR", "ultralytics"),
                     ("XDG_CACHE_HOME", "xdg"), ("PIP_CACHE_DIR", "pip"), ("HF_HOME", "hf")):
        if not os.environ.get(var):
            os.environ[var] = str(cache / sub)
        Path(os.environ[var]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")   # never let ultralytics pip-install into the venv
    # Shells started before a winget install miss its PATH additions; merge the registry user PATH.
    current = os.environ["PATH"].split(os.pathsep)
    extra = [p for p in (_user_env("PATH") or "").split(os.pathsep)
             if p and os.path.expandvars(p) not in current]
    if extra:
        os.environ["PATH"] = os.pathsep.join(current + [os.path.expandvars(p) for p in extra])


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"'{name}' not found on PATH. Install it with:\n"
                         f"  winget install --id {_WINGET_IDS.get(name, name)} -e")
    return path


def tba_api_key() -> str:
    key = os.environ.get("TBA_API_KEY") or _user_env("TBA_API_KEY")
    if not key:
        raise SystemExit("TBA_API_KEY is not set. In PowerShell:\n"
                         "  [Environment]::SetEnvironmentVariable('TBA_API_KEY','<key>','User')")
    return key
