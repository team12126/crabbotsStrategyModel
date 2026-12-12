"""The match visualizer: one HTML page (viewer.html) that plays recording.json files (output/recording.py).

The page carries three.js inlined, so it works offline, and a simple field (boxes for walls, obstacles, zones and AprilTag
structures; for 2025 brAIn's CAD-fitted primitives when `paths.brain` is set). Where the page is served it also loads the
season's real field model (output/fieldmodel.py) from /field/<year>/ and draws that instead. `frctrack viewer` writes the
page as a standalone file (recordings are dropped in or opened; simple field only); `frctrack serve` serves it with every
run's recording listed.
"""
from __future__ import annotations

import json
import logging
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from frctrack.calibration.field import Field
from frctrack.output import fieldmodel

log = logging.getLogger(__name__)
THREE_JS = [("three-r128.min.js", "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"),
            ("OrbitControls-r128.js", "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"),
            ("GLTFLoader-r128.js", "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js"),
            ("BufferGeometryUtils-r128.js", "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/utils/BufferGeometryUtils.js")]
RED, BLUE, GREY = 0xFF5A5A, 0x4C8DFF, 0x9AA3AE


def _box(c, half, color, opacity=1.0, rot: np.ndarray | None = None) -> list:
    q = Rotation.from_matrix(rot).as_quat() if rot is not None else np.array([0, 0, 0, 1.0])   # x, y, z, w
    return [*(round(float(v), 3) for v in c), *(round(float(v), 3) for v in half),
            round(float(q[3]), 5), round(float(q[0]), 5), round(float(q[1]), 5), round(float(q[2]), 5), color, opacity]


def brain_2025(brain: Path) -> dict | None:
    """brAIn's CAD-fitted REEFSCAPE field: coarse collision primitives + the REEF pipes."""
    d = brain / "frcsim2" / "fields" / "data"
    try:
        prims = json.loads((d / "reefscape2025_welded_coarse.json").read_text())["primitives"]
        pipes = json.loads((d / "reefscape2025_welded_semantics.json").read_text())["pipes"]
    except (OSError, KeyError, ValueError):
        return None

    def look(part: str) -> tuple[int, float]:
        if part.startswith("GE-25301"):
            return 0x7A4CC2, 1.0          # reef pipes
        if part.startswith("GE-25228"):
            return 0xE8E8F0, 0.4          # net
        if part.startswith("FE-"):
            return 0x9FB4C8, 0.35         # polycarbonate
        return 0xC9CED6, 1.0
    boxes = [_box(p["c"], p["h"], *look(p["part"]), rot=np.asarray(p["R"], float)) for p in prims if p["type"] == "box"]
    caps = [[*(round(v, 3) for v in p["a"]), *(round(v, 3) for v in p["b"]), round(p["r"], 4), *look(p.get("part", "GE-25301"))]
            for p in [q for q in prims if q["type"] == "capsule"] + [dict(q, part="GE-25301") for q in pipes
                                                                   if q.get("type", "capsule") == "capsule"]]
    return {"boxes": boxes, "caps": caps, "source": "brAIn (2025 field CAD)"}


def config_field(field: Field) -> dict:
    """Approximate field from the config: walls, obstacles (footprint, 1.2 m high), alliance zone tints,
    and a block behind each pair of AprilTags at the alliance walls (towers / stations)."""
    L, W = field.length, field.width
    b = [_box([L / 2, -0.03, 0.25], [L / 2, 0.03, 0.25], 0xC0CAD8, 0.35),
         _box([L / 2, W + 0.03, 0.25], [L / 2, 0.03, 0.25], 0xC0CAD8, 0.35),
         _box([-0.03, W / 2, 0.5], [0.03, W / 2, 0.5], BLUE, 0.45),
         _box([L + 0.03, W / 2, 0.5], [0.03, W / 2, 0.5], RED, 0.45)]
    for name, poly in field.obstacles.items():
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        col = RED if "red" in name else BLUE if "blue" in name else GREY
        b.append(_box([*(lo + hi) / 2, 0.6], [*(hi - lo) / 2, 0.6], col, 0.85))
    for alliance, kinds in field.zones.items():
        for kind, polys in kinds.items():
            for poly in polys:
                lo, hi = np.asarray(poly).min(axis=0), np.asarray(poly).max(axis=0)
                b.append(_box([*(lo + hi) / 2, 0.002], [*(hi - lo) / 2, 0.002], RED if alliance == "red" else BLUE,
                              0.12 if kind == "scoring" else 0.07))
    wall_tags = [(i, p) for i, p in field.apriltags.items() if p[0] < 0.3 or p[0] > L - 0.3]
    for i, p in wall_tags:
        if any(j < i and abs(q[1] - p[1]) < 0.6 and abs(q[0] - p[0]) < 0.3 for j, q in wall_tags):
            continue
        x = 0.15 if p[0] < L / 2 else L - 0.15
        b.append(_box([x, p[1] - 0.2 if p[1] > W / 2 else p[1] + 0.2, 0.55], [0.15, 0.45, 0.55], 0x737a85))
    return {"boxes": b, "caps": [], "source": "frctrack field config (approximate)"}


def field_models(fields: dict[int, Field], brain: Path | None, model_url: str | None = None) -> dict:
    """Per season the simple field; with `model_url` (where the server hands out /field/<year>/...) also the address of
    the season's real model, which the page fetches and prefers."""
    out = {}
    for year, f in fields.items():
        cad = brain_2025(brain) if brain is not None and year == 2025 else None
        out[str(year)] = cad or config_field(f)
        if model_url and year in fieldmodel.MODELS:
            out[str(year)]["model"] = f"{model_url}{year}/"
            out[str(year)]["turn"] = fieldmodel.TURN
    return out


def _three(cache: Path) -> str:
    """three.js + OrbitControls inlined (downloaded once into the cache); CDN tags if offline."""
    parts = []
    for name, url in THREE_JS:
        f = cache / name
        if not f.exists():
            try:
                cache.mkdir(parents=True, exist_ok=True)
                f.write_bytes(urllib.request.urlopen(url, timeout=30).read())
            except OSError as e:
                log.warning("could not cache %s (%s): the viewer will load it from the CDN", url, e)
                return "\n".join(f'<script src="{u}"></script>' for _, u in THREE_JS)
        parts.append(f.read_text(encoding="utf-8"))
    return "\n".join(f"<script>\n{p}\n</script>" for p in parts)


def page(models: dict, cache: Path, recordings: list[dict] | None = None, server: bool = False) -> str:
    html = (Path(__file__).with_name("viewer.html")).read_text(encoding="utf-8")
    dump = lambda o: json.dumps(o, separators=(",", ":")).replace("</", "<\\/")  # noqa: E731
    return (html.replace("__THREE__", _three(cache)).replace("__FIELDS__", dump(models))
            .replace("__RECORDINGS__", dump(recordings or [])).replace("__SERVER__", "true" if server else "false"))


def serve(html: str, runs: Path, port: int = 8765, open_browser: bool = True, profiles: Path | None = None,
          cache: Path | None = None) -> None:
    """http://localhost:port/ -> the viewer; api/recordings lists runs/<match>/analytics/recording.json;
    api/profiles serves the team profiles (frctrack profiles); field/<year>/ the real field models (fetched into `cache`
    the first time a season is asked for)."""
    import webbrowser

    body = html.encode("utf-8")

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(body, "text/html; charset=utf-8")
            elif self.path.startswith("/api/recordings"):
                recs = sorted(runs.glob("*/analytics/recording.json"))
                self._send(json.dumps([{"key": r.parents[1].name, "url": f"rec/{r.parents[1].name}"} for r in recs]).encode(),
                           "application/json")
            elif self.path.startswith("/api/profiles"):
                if profiles is None or not profiles.exists():
                    self.send_error(404)
                    return
                self._send(profiles.read_bytes(), "application/json")
            elif self.path.startswith("/field/") and cache is not None:
                year, _, name = self.path[7:].split("?")[0].partition("/")
                f = fieldmodel.path_for(cache, int(year), name) if year.isdigit() else None
                if f is None:
                    self.send_error(404)
                    return
                self._send(f.read_bytes(), fieldmodel.TYPES[name])
            elif self.path.startswith("/rec/"):
                f = runs / self.path[5:].split("?")[0] / "analytics" / "recording.json"
                if f.parent.parent.parent != runs or not f.exists():
                    self.send_error(404)
                    return
                self._send(f.read_bytes(), "application/json")
            else:
                self.send_error(404)

        def _send(self, data: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(runs)))
    url = f"http://localhost:{port}/"
    print(f"frctrack viewer at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
