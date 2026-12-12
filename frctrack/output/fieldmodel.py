"""The real field for the 3D replay: each season's FIRST field CAD as a glTF model.

The models are the open "AdvantageScopeAssets" collection (BSD-3-Clause, Littleton Robotics), which is FIRST's field CAD
converted to .glb and published as GitHub release files. They are fetched once per season into
`<data>/.cache/web/fields/<year>/` (`model.glb` and `config.json`); the installed app ships them in its seed so it needs no
internet. Without a model the viewer draws plain shapes from the field config instead.

The model's own `config.json` says how it sits: glTF is Y-up and centred on the middle of the field, so its `rotations`
(applied in order about the fixed axes) stand it up, TURN puts the blue end at x = 0, and it is then moved to the middle
of the field. The page reads that file itself, and also the names of the game pieces the model has lying around at the
start (`gamePieces`), which it can hide or show.
"""
from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

BASE = "https://github.com/Mechanical-Advantage/AdvantageScopeAssets/releases/download/default-assets-v2/"
MODELS = {2025: "Field3d_2025FRCFieldWeldedV3", 2026: "Field3d_2026FRCFieldV2"}
# The models are set up the way their publisher's app wants them (the blue alliance's end at +x); the field configs have
# the blue end at x = 0, so every model is turned half a way round about the vertical axis on top of its own rotations.
# Checked against broadcast frames and the models' alliance colours: the 2025 reef's tape and top, the 2026 towers and
# ramps (a 2024 model that was tried came the same way round).
TURN = 180
FILES = ("model.glb", "config.json")
TYPES = {"model.glb": "model/gltf-binary", "config.json": "application/json"}


def folder(cache: Path, year: int) -> Path:
    return cache / "fields" / str(year)


def has(cache: Path, year: int) -> bool:
    return all((folder(cache, year) / n).is_file() for n in FILES)


def fetch(cache: Path, year: int, timeout: float = 60.0) -> bool:
    """Download and unpack one season's model. True when it is in the cache afterwards."""
    if year not in MODELS:
        return False
    if has(cache, year):
        return True
    url = BASE + MODELS[year] + ".zip"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = {Path(n).name: n for n in z.namelist() if Path(n).name in FILES}
            if set(members) != set(FILES):
                raise OSError(f"the archive has no {' and '.join(FILES)}")
            out = folder(cache, year)
            out.mkdir(parents=True, exist_ok=True)
            for name, member in members.items():
                tmp = out / (name + ".part")
                tmp.write_bytes(z.read(member))
                tmp.replace(out / name)                 # a half-written file is never taken for a model
        return True
    except (OSError, zipfile.BadZipFile) as e:
        log.warning("no 3D field model for %s (%s): the viewer will draw simple shapes", year, e)
        return False


def path_for(cache: Path, year: int, name: str, download: bool = True) -> Path | None:
    """The file to serve for /field/<year>/<name>: from the cache, fetched first if need be; None if there is none."""
    if name not in FILES or year not in MODELS:
        return None
    if not has(cache, year) and not (download and fetch(cache, year)):
        return None
    return folder(cache, year) / name

