"""Builds the Windows package of Crabbots Scout. Runs on the Windows PC, with the project's tested virtual environment:

    Y:\\crabbotsAI\\crabbotsStrategyModel\\.venv\\Scripts\\python.exe packaging\\build_windows.py

Output, in --out (default Y:\\crabbotsAI\\dist):

    CrabbotsScout\\                      the program folder (it is also the portable copy: unzip and start Crabbots Scout.exe)
        Crabbots Scout.exe              the launcher (packaging/launcher.cs)
        python\\                         the embeddable Python 3.11 with every package of the tested environment
        app\\ frctrack\\ config\\ config.yaml
        tools\\                          ffmpeg, ffprobe, deno
        seed\\                           the models, the event list and the 3D field files, copied into the user's data
                                        folder at the first start (app/seed.py)
    CrabbotsScout-<version>-Setup.exe + -Setup-N.bin   the installer (Inno Setup, installer.iss)
    CrabbotsScout-<version>-portable.zip
    README-WINDOWS.txt, SHA256SUMS.txt

and, in --download (default Y:\\crabbotsAI\\download), the one file to hand out:

    CrabbotsScout-<version>-Installer.exe   the installer parts packed into one self-unpacking file (single_file.cs)

Nothing of the user's work goes in: no videos, runs, calibration, frames, labels or datasets. The build checks that
(`forbidden`) and stops if it finds any. Re-running it only copies what changed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

PY_VERSION = "3.11.9"
PY_EMBED = f"python-{PY_VERSION}-embed-amd64.zip"
PY_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/{PY_EMBED}"
FOLDER = "CrabbotsScout"
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
ROOT = Path(__file__).resolve().parents[1]

# site-packages: what the tested environment has that the installed program does not need
SKIP_DIRS = ["__pycache__", ".pytest_cache", "pip", "pip-*.dist-info", "setuptools", "setuptools-*.dist-info", "_distutils_hack",
             "pytest", "_pytest", "pytest-*.dist-info", "pluggy", "pluggy-*.dist-info", "iniconfig", "iniconfig-*.dist-info",
             "frctrack-*.dist-info", "frctrack.egg-info"]
SKIP_FILES = ["*.lib", "*.pyc", "distutils-precedence.pth", "__editable__*", "__editable___*"]
VC_RUNTIME = ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
              "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll"]
PROJECT_SKIP_DIRS = ["__pycache__", "tests", ".pytest_cache"]
PROJECT_SKIP_FILES = ["*.pyc", "test_*.py"]

# nothing of the user's belongs in the package
VIDEO_SUFFIXES = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".mts", ".m2ts"}
USER_FOLDERS = {"runs", "data", "calib", "videos", "frames", "labels", "datasets", "crops", "survey", "review",
                "labeling", "splits", "tba_cache", "scratch", "exports"}
PACKAGE_SEASONS = (2025, 2026)          # the games the package supports: REEFSCAPE and REBUILT
SEED_TOP = {"models", ".cache", "manifest.db"}
SEED_MODELS = {"detector", "keypoints", "ocr", "appearance", "person", "roles"}
SEED_CACHE = {"easyocr", "web"}


def say(text: str) -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# small pure pieces (tested in app/test_packaging.py)
def version_of(root: Path) -> str:
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (root / "app" / "__init__.py").read_text(encoding="utf-8"))
    if not m:
        raise SystemExit("app/__init__.py has no __version__")
    return m.group(1)


def packaged_config(text: str) -> str:
    """config.yaml for the installed program: the data and results folders are relative (the launcher sets the real
    ones in the environment) and there is no brAIn checkout. Everything else, comments included, stays as tested."""
    out, in_paths, saw_data = [], False, False
    for line in text.splitlines():
        if re.match(r"^paths:\s*$", line):
            in_paths = True
            out.append(line)
            continue
        if in_paths and line.strip() and not line.startswith((" ", "\t")):
            in_paths = False
        if in_paths:
            key = line.strip().split(":", 1)[0]
            if key == "data":
                out.append("  data: data                    # an installed program: the launcher sets FRCTRACK_DATA")
                saw_data = True
                continue
            if key == "runs":
                out.append("  runs: runs                    # ... and FRCTRACK_RUNS")
                continue
            if key == "brain":
                continue
        out.append(line)
    if not saw_data:
        raise ValueError("config.yaml has no paths.data")
    return "\n".join(out) + "\n"


def pth_text() -> str:
    """python311._pth: the standard library, this folder, the packages and the program folder (one up), then `site`."""
    return "\r\n".join(["python311.zip", ".", r"Lib\site-packages", "..", "import site", ""])


def packaged_seasons(text: str, keep=PACKAGE_SEASONS) -> str:
    """config/seasons.yaml for the package: only the supported games."""
    import yaml

    raw = yaml.safe_load(text) or {}
    kept = {int(y): v for y, v in raw.items() if int(y) in keep}
    missing = [y for y in keep if y not in kept]
    if missing:
        raise ValueError(f"seasons.yaml has no entry for {missing}")
    head = ("# Written by packaging/build_windows.py: the games this program can process. A game needs its entry here and\n"
            "# its field description in config/fields/ (see docs/new-game.md).\n")
    return head + yaml.safe_dump({y: kept[y] for y in sorted(kept)}, sort_keys=False, default_flow_style=None)


def season_leaks(root: Path, keep=PACKAGE_SEASONS) -> list[str]:
    """Anything of a game the package does not support: a season in config/seasons.yaml or a field file in config/fields,
    a 3D field folder or a match of another year in the seed."""
    import yaml

    root, bad, allowed = Path(root), [], {str(y) for y in keep}
    seasons = root / "config" / "seasons.yaml"
    if seasons.is_file():
        bad += [f"config/seasons.yaml: {y}" for y in (yaml.safe_load(seasons.read_text(encoding="utf-8")) or {}) if str(y) not in allowed]
    fields = root / "config" / "fields"
    if fields.is_dir():
        bad += [f"config/fields/{f.name}" for f in fields.iterdir() if f.stem not in allowed]
    web = root / "seed" / ".cache" / "web" / "fields"
    if web.is_dir():
        bad += [f"seed/.cache/web/fields/{d.name}" for d in web.iterdir() if d.name not in allowed]
    db = root / "seed" / "manifest.db"
    if db.is_file():
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        try:
            bad += [f"seed/manifest.db: year {y}" for (y,) in con.execute("SELECT DISTINCT year FROM events UNION "
                    "SELECT DISTINCT year FROM matches") if str(y) not in allowed]
        finally:
            con.close()
    return sorted(set(bad))


def forbidden(root: Path) -> list[str]:
    """What must not be in the package: a video anywhere, one of the user's folders at the top of the program folder or
    of the seed, frames or result tables in the program's own folders, and anything in the seed that is not a model, the
    event list or a cache of the viewer and the reader."""
    root, bad = Path(root), []
    for d, _, files in os.walk(root):
        for f in files:
            if Path(f).suffix.lower() in VIDEO_SUFFIXES:
                bad.append((Path(d) / f).relative_to(root).as_posix())
    for base in (root, root / "seed"):
        if base.is_dir():
            bad += [p.relative_to(root).as_posix() for p in base.iterdir() if p.is_dir() and p.name.lower() in USER_FOLDERS]
    for name in ("app", "frctrack", "config", "seed", "tools"):
        for f in (root / name).rglob("*") if (root / name).is_dir() else []:
            if f.suffix.lower() in {".parquet", ".jpg", ".jpeg"}:
                bad.append(f.relative_to(root).as_posix())
    seed = root / "seed"
    if seed.is_dir():
        bad += [f"seed/{p.name}" for p in seed.iterdir() if p.name not in SEED_TOP]
        if (seed / "models").is_dir():
            bad += [f"seed/models/{p.name}" for p in (seed / "models").iterdir() if p.name not in SEED_MODELS]
        if (seed / ".cache").is_dir():
            bad += [f"seed/.cache/{p.name}" for p in (seed / ".cache").iterdir() if p.name not in SEED_CACHE]
    return sorted(set(bad))


RESET = {"selected": "0", "keep_video": "0", "frames_extracted": "0", "bytes_on_disk": "0", "attempts": "0",
         "quality_tier": "NULL", "tier_source": "NULL", "sharpness": "NULL", "last_error": "NULL", "notes": "NULL",
         "download_status": "CASE WHEN video_id IS NOT NULL AND video_id != '' THEN 'pending' ELSE 'no_video' END"}


def trimmed_manifest(src: Path, dst: Path, years: list[int]) -> dict:
    """The event and match list for the seasons the program can track, with every trace of this computer's downloads
    reset (nothing is on disk, nothing selected). Same tables as the full manifest; `frames` is empty."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.execute("ATTACH DATABASE ? AS src", (str(Path(src)),))
    for _, sql in con.execute("SELECT name, sql FROM src.sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
                              " ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END").fetchall():
        con.execute(sql)
    ys = ",".join(str(int(y)) for y in years)
    con.execute(f"INSERT INTO main.events SELECT * FROM src.events WHERE year IN ({ys})")
    cols = [r[1] for r in con.execute("PRAGMA src.table_info(matches)")]
    exprs = ", ".join(RESET.get(c, c) for c in cols)
    con.execute(f"INSERT INTO main.matches ({', '.join(cols)}) SELECT {exprs} FROM src.matches WHERE year IN ({ys})")
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM main.{t}").fetchone()[0] for t in ("events", "matches", "frames")}
    con.execute("DETACH DATABASE src")
    con.execute("VACUUM")
    con.close()
    dst.unlink(missing_ok=True)
    tmp.replace(dst)
    return counts


def manifest_years(db: Path) -> list[int]:
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        return sorted(y for (y,) in con.execute("SELECT DISTINCT year FROM matches"))
    except sqlite3.Error:
        return []
    finally:
        con.close()


def seed_plan(cfg, data: Path) -> list[tuple[Path, str]]:
    """(file on this computer, path inside seed/) for everything a first start needs: the models the configuration
    names, the bumper reader, the timer reader's models and the viewer's three.js and field files."""
    data, m = Path(data), Path(data) / "models"
    plan: list[tuple[Path, str]] = []

    def one(path: Path) -> None:
        plan.append((path, path.relative_to(data).as_posix()))

    def folder(path: Path, pattern: str = "*") -> None:
        for f in sorted(p for p in path.rglob(pattern) if p.is_file()):
            one(f)

    for w in str(cfg.detection.weights).split("+"):
        one(m / "detector" / w / "best.pt")
    if cfg.detection.person_model:
        one(m / cfg.detection.person_model)
    one(m / "keypoints" / cfg.calibration.keypoints / "best.pt")
    folder(m / "ocr" / cfg.identity.ocr_model)
    if cfg.identity.appearance_model:
        one(m / "appearance" / cfg.identity.appearance_model / "best.pt")
    roles = m / "roles" / cfg.roles.model
    if roles.is_dir():
        folder(roles)
    easyocr = data / ".cache" / "easyocr"
    if not easyocr.is_dir():
        easyocr = m / "easyocr"                     # older layout; copied to where the program looks
        for f in sorted(p for p in easyocr.glob("*") if p.is_file()):
            plan.append((f, f".cache/easyocr/{f.name}"))
    else:
        folder(easyocr)
    web = data / ".cache" / "web"
    if web.is_dir():
        for f in sorted(p for p in web.rglob("*") if p.is_file()):
            year = re.fullmatch(r"fields/(\d{4})/.*", f.relative_to(web).as_posix())
            if year is None or int(year[1]) in PACKAGE_SEASONS:                 # not the 3D field of another game
                one(f)
    missing = [str(p) for p, _ in plan if not p.is_file()]
    if missing:
        raise SystemExit("missing for the seed:\n  " + "\n  ".join(missing))
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# steps (Windows)
def robocopy(src: Path, dst: Path, skip_dirs=(), skip_files=()) -> None:
    cmd = ["robocopy", str(src), str(dst), "/MIR", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/MT:16", "/R:1", "/W:1"]
    if skip_dirs:
        cmd += ["/XD", *map(str, skip_dirs)]
    if skip_files:
        cmd += ["/XF", *skip_files]
    code = subprocess.run(cmd).returncode
    if code >= 8:
        raise SystemExit(f"robocopy {src} -> {dst} failed (code {code})")


def sync_file(src: Path, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime >= src.stat().st_mtime - 1:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def embed_python(out: Path, cache: Path) -> None:
    py = out / "python"
    zip_path = cache / PY_EMBED
    if not zip_path.is_file() or zip_path.stat().st_size < 5_000_000:
        cache.mkdir(parents=True, exist_ok=True)
        say(f"downloading {PY_URL}")
        urllib.request.urlretrieve(PY_URL, zip_path)
    if not (py / "python.exe").is_file():
        say("unpacking the embeddable Python")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(py)
    (py / "python311._pth").write_text(pth_text(), encoding="ascii")
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll in VC_RUNTIME:
        if (system / dll).is_file():
            sync_file(system / dll, py / dll)
        else:
            say(f"  note: {dll} is not in {system}")


def copy_site_packages(venv: Path, out: Path) -> None:
    src = venv / "Lib" / "site-packages"
    if not src.is_dir():
        raise SystemExit(f"no site-packages in {venv}")
    say("copying the packages (the first time takes a few minutes)")
    robocopy(src, out / "python" / "Lib" / "site-packages", skip_dirs=[*SKIP_DIRS, src / "torch" / "include"],
             skip_files=SKIP_FILES)


def copy_config(root: Path, out: Path) -> None:
    """config/: the field files and the seasons of the supported games only (the research seasons stay in the checkout)."""
    seasons = packaged_seasons((root / "config" / "seasons.yaml").read_text(encoding="utf-8"))
    shutil.rmtree(out / "config", ignore_errors=True)
    (out / "config" / "fields").mkdir(parents=True)
    for year in PACKAGE_SEASONS:
        shutil.copy2(root / "config" / "fields" / f"{year}.yaml", out / "config" / "fields" / f"{year}.yaml")
    (out / "config" / "seasons.yaml").write_text(seasons, encoding="utf-8")


def copy_project(root: Path, out: Path) -> None:
    for name in ("app", "frctrack"):
        robocopy(root / name, out / name, skip_dirs=PROJECT_SKIP_DIRS, skip_files=PROJECT_SKIP_FILES)
    copy_config(root, out)
    (out / "config.yaml").write_text(packaged_config((root / "config.yaml").read_text(encoding="utf-8")), encoding="utf-8")
    shutil.copy2(root / "packaging" / "LICENSES-THIRD-PARTY.txt", out / "LICENSES-THIRD-PARTY.txt")
    (out / "docs").mkdir(exist_ok=True)                     # the Guide points to it for a new game
    shutil.copy2(root / "docs" / "new-game.md", out / "docs" / "new-game.md")


def find_tool(name: str, pattern: str) -> Path:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    hits = sorted((local / "Microsoft" / "WinGet" / "Packages").glob(pattern))
    if hits:
        return hits[-1]
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    raise SystemExit(f"{name} not found: winget install {name}")


def copy_tools(out: Path) -> None:
    tools = out / "tools"
    ffmpeg = find_tool("ffmpeg", "Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe")
    ffprobe = ffmpeg.with_name("ffprobe.exe")
    deno = find_tool("deno", "DenoLand.Deno*/deno.exe")
    for f in (ffmpeg, ffprobe, deno):
        sync_file(f, tools / f.name)
    build = ffmpeg.parents[1]
    for name, label in (("LICENSE", "ffmpeg-LICENSE.txt"), ("README.txt", "ffmpeg-README.txt")):
        if (build / name).is_file():
            sync_file(build / name, tools / label)
    say(f"tools: {ffmpeg.parent}  and  {deno}")


def build_seed(root: Path, data: Path, out: Path) -> None:
    from frctrack.config import load_config, load_seasons

    cfg = load_config(root / "config.yaml")
    seed = out / "seed"
    plan = seed_plan(cfg, data)
    changed = sum(sync_file(src, seed / rel) for src, rel in plan)
    wanted = {rel for _, rel in plan} | {"manifest.db"}
    for f in [p for p in seed.rglob("*") if p.is_file()]:                 # a model taken out of the configuration
        if f.relative_to(seed).as_posix() not in wanted:
            f.unlink()
    for d in sorted((p for p in seed.rglob("*") if p.is_dir()), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    years = sorted(y for y, s in load_seasons(root / "config" / "seasons.yaml").items() if s.field and y in PACKAGE_SEASONS)
    source = data / "manifest.db"
    target = seed / "manifest.db"
    if not target.is_file() or target.stat().st_mtime < source.stat().st_mtime or manifest_years(target) != years:
        say(f"event list for {years}: {trimmed_manifest(source, target, years)}")
    size = sum(p.stat().st_size for p in seed.rglob("*") if p.is_file())
    say(f"seed: {len(plan)} files ({changed} copied), {size / 1e9:.2f} GB")


WEBVIEW2_VERSION = "1.0.4370.26"        # the Microsoft.Web.WebView2 SDK (NuGet): the window of the app is an embedded Edge


def webview2_sdk(cache: Path) -> Path:
    """The unpacked Microsoft.Web.WebView2 NuGet package (downloaded once into the cache)."""
    folder = cache / f"webview2-{WEBVIEW2_VERSION}"
    if (folder / "lib" / "net462" / "Microsoft.Web.WebView2.Core.dll").is_file():
        return folder
    nupkg = cache / f"microsoft.web.webview2.{WEBVIEW2_VERSION}.nupkg"
    if not nupkg.is_file():
        say(f"downloading the WebView2 SDK {WEBVIEW2_VERSION}")
        cache.mkdir(parents=True, exist_ok=True)
        url = (f"https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/{WEBVIEW2_VERSION}/"
               f"microsoft.web.webview2.{WEBVIEW2_VERSION}.nupkg")
        with urllib.request.urlopen(url, timeout=180) as r, open(nupkg.with_suffix(".part"), "wb") as f:
            shutil.copyfileobj(r, f)
        nupkg.with_suffix(".part").replace(nupkg)
    with zipfile.ZipFile(nupkg) as z:
        z.extractall(folder)
    return folder


# The engine that draws the window travels inside the program (Microsoft's "fixed version" package of the WebView2
# Runtime), so nothing has to be installed on the computer: no Edge, no runtime download. The addresses are on
# https://developer.microsoft.com/microsoft-edge/webview2/ (Fixed Version, x64).
WEBVIEW2_RUNTIME = "159.0.4402.55"
WEBVIEW2_CAB = ("https://msedge.sf.dl.delivery.mp.microsoft.com/filestreamingservice/files/"
                "23187849-6448-4ddb-a795-f73e2e5381e5/Microsoft.WebView2.FixedVersionRuntime.159.0.4402.55.x64.cab")
WEBVIEW2_CAB_SHA256 = "959cd7b6a485455e48c4434c8a91d41d35d2f46412ab4c9a75def82320be3fe4"


def webview2_runtime(cache: Path, out: Path) -> None:
    """The fixed-version WebView2 Runtime, copied to <program folder>\\webview2 (Crabbots Scout.exe starts it from there)."""
    name = f"Microsoft.WebView2.FixedVersionRuntime.{WEBVIEW2_RUNTIME}.x64"
    folder = cache / f"webview2-runtime-{WEBVIEW2_RUNTIME}"
    ready = folder / name / "msedgewebview2.exe"
    if not ready.is_file():
        cab = cache / f"{name}.cab"
        cache.mkdir(parents=True, exist_ok=True)
        if not cab.is_file():
            say(f"downloading the WebView2 Runtime {WEBVIEW2_RUNTIME} (about 200 MB)")
            with urllib.request.urlopen(WEBVIEW2_CAB, timeout=300) as r, open(cab.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            cab.with_suffix(".part").replace(cab)
        digest = sha256(cab)
        say(f"WebView2 Runtime package sha256 {digest}")
        if WEBVIEW2_CAB_SHA256 and digest != WEBVIEW2_CAB_SHA256:
            cab.unlink()
            raise SystemExit("the WebView2 Runtime download is not the one this build expects (sha256 differs)")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        r = subprocess.run(["expand.exe", f"-F:*", str(cab), str(folder)], capture_output=True, text=True)
        if r.returncode != 0 or not ready.is_file():
            raise SystemExit("the WebView2 Runtime package did not unpack:\n" + r.stdout + r.stderr)
    robocopy(folder / name, out / "webview2")
    say(f"window engine: WebView2 Runtime {WEBVIEW2_RUNTIME} in {out / 'webview2'}")


def compile_launcher(root: Path, out: Path, cache: Path) -> None:
    sdk = webview2_sdk(cache)
    lib = sdk / "lib" / "net462"
    loader = sdk / "runtimes" / "win-x64" / "native" / "WebView2Loader.dll"
    # next to the launcher, where .NET finds the managed files; the native loader where the WebView2 library looks for it
    for name in ("Microsoft.Web.WebView2.Core.dll", "Microsoft.Web.WebView2.WinForms.dll"):
        sync_file(lib / name, out / name)
    for target in (out / "WebView2Loader.dll", out / "x64" / "WebView2Loader.dll",
                   out / "runtimes" / "win-x64" / "native" / "WebView2Loader.dll"):
        sync_file(loader, target)
    for name, label in (("LICENSE.txt", "WebView2-LICENSE.txt"), ("NOTICE.txt", "WebView2-NOTICE.txt")):
        if (sdk / name).is_file():
            sync_file(sdk / name, out / label)
    exe = out / "Crabbots Scout.exe"
    cmd = [str(CSC), "/nologo", "/target:winexe", "/platform:x64", "/optimize+", f"/win32icon:{root / 'app' / 'icon.ico'}",
           f"/win32manifest:{root / 'packaging' / 'launcher.manifest'}",
           "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.Web.Extensions.dll",
           f"/r:{lib / 'Microsoft.Web.WebView2.Core.dll'}", f"/r:{lib / 'Microsoft.Web.WebView2.WinForms.dll'}",
           f"/out:{exe}", str(root / "packaging" / "launcher.cs")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not exe.is_file():
        raise SystemExit("the launcher did not compile:\n" + r.stdout + r.stderr)
    say(f"launcher: {exe} ({exe.stat().st_size // 1024} KB), WebView2 SDK {WEBVIEW2_VERSION}")


def readme(root: Path, out: Path, dist: Path, version: str) -> None:
    text = (root / "packaging" / "README-WINDOWS.txt").read_text(encoding="utf-8").replace("{version}", version)
    for f in (out / "README-WINDOWS.txt", dist / "README-WINDOWS.txt"):
        f.write_text(text, encoding="utf-8")


def smoke(out: Path) -> None:
    """The program's own Python must import everything a match needs (no bytecode is written into the folder)."""
    py = out / "python" / "python.exe"
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    code = ("import sys, torch, cv2, ultralytics, easyocr, transformers, pandas, pyarrow, scipy, sklearn, lightgbm, yt_dlp, "
            "shapely, skimage, matplotlib, app, frctrack, frctrack.__main__; "
            "from rapidocr_onnxruntime import RapidOCR; RapidOCR(); "
            "print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())")
    r = subprocess.run([str(py), "-c", code], cwd=out, env=env, capture_output=True, text=True)
    say("smoke: " + (r.stdout.strip() or r.stderr.strip()[-1500:]))
    if r.returncode != 0:
        raise SystemExit("the packaged Python cannot import the program")
    r = subprocess.run([str(py), "-m", "frctrack", "--help"], cwd=out, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("python -m frctrack --help failed:\n" + r.stderr[-1500:])


def iscc() -> Path:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    pf = [Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")), Path(os.environ.get("ProgramFiles", r"C:\Program Files"))]
    candidates = [local / "Programs" / "Inno Setup 6" / "ISCC.exe", *(p / "Inno Setup 6" / "ISCC.exe" for p in pf)]
    for c in candidates:
        if c.is_file():
            return c
    say("installing Inno Setup with winget")
    subprocess.run(["winget", "install", "--id", "JRSoftware.InnoSetup", "-e", "--silent",
                    "--accept-package-agreements", "--accept-source-agreements"], check=False)
    for c in candidates:
        if c.is_file():
            return c
    raise SystemExit("Inno Setup (ISCC.exe) not found; winget install JRSoftware.InnoSetup")


def make_installer(root: Path, out: Path, dist: Path, version: str) -> list[Path]:
    for old in dist.glob(f"{FOLDER}-*-Setup*"):
        old.unlink()
    cmd = [str(iscc()), f"/DAppVersion={version}", f"/DSourceDir={out}", f"/DOutputDir={dist}", f"/DRepoDir={root}",
           str(root / "packaging" / "installer.iss")]
    say("compiling the installer (several minutes)")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit("the installer did not compile")
    return sorted(dist.glob(f"{FOLDER}-{version}-Setup*"))


MAGIC = b"CSCOUT01"


def make_single(root: Path, parts: list[Path], target: Path) -> Path:
    """The installer as one file: a small program (packaging/single_file.cs) with the installer parts appended."""
    target.parent.mkdir(parents=True, exist_ok=True)
    stub = target.with_suffix(".stub.exe")
    cmd = [str(CSC), "/nologo", "/target:winexe", "/optimize+", f"/win32icon:{root / 'app' / 'icon.ico'}",
           "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", f"/out:{stub}", str(root / "packaging" / "single_file.cs")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not stub.is_file():
        raise SystemExit("the single-file installer did not compile:\n" + r.stdout + r.stderr)
    names = [p.name for p in parts]
    if not any(n.endswith("-Setup.exe") for n in names) or len(names) < 2:
        raise SystemExit("the installer parts are missing: " + ", ".join(names))
    say(f"writing {target.name}")
    table: list[tuple[str, int, int]] = []
    with open(target, "wb") as dst:
        with open(stub, "rb") as f:
            shutil.copyfileobj(f, dst, 8 << 20)
        for part in parts:
            # Every part keeps its name: Inno finds the .bin parts from the name of Setup.exe.
            name = part.name
            start = dst.tell()
            with open(part, "rb") as f:
                shutil.copyfileobj(f, dst, 8 << 20)
            table.append((name, start, dst.tell() - start))
        where = dst.tell()
        dst.write(struct.pack("<i", len(table)))
        for name, start, length in table:
            raw = name.encode("utf-8")
            dst.write(bytes([len(raw)]) + raw)  # .NET BinaryWriter string: 7-bit length prefix, names are short
            dst.write(struct.pack("<qq", start, length))
        dst.write(struct.pack("<q", where) + MAGIC)
    stub.unlink()
    return target


def make_zip(out: Path, zip_path: Path) -> None:
    say(f"writing {zip_path.name}")
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for f in sorted(p for p in out.rglob("*") if p.is_file()):
            z.write(f, Path(FOLDER, f.relative_to(out)).as_posix())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description="Build the Windows package of Crabbots Scout")
    p.add_argument("--root", type=Path, default=ROOT, help="the project folder to package (default: this checkout)")
    p.add_argument("--venv", type=Path, default=Path(r"Y:\crabbotsAI\crabbotsStrategyModel\.venv"))
    p.add_argument("--data", type=Path, default=Path(r"Y:\crabbotsAI\frctrack_data"), help="the data folder with the models")
    p.add_argument("--out", type=Path, default=Path(r"Y:\crabbotsAI\dist"))
    p.add_argument("--download", type=Path, default=Path(r"Y:\crabbotsAI\download"), help="where the one-file installer goes")
    p.add_argument("--wrap-only", action="store_true", help="only pack the installer parts already in --out into the one-file installer")
    p.add_argument("--no-installer", action="store_true")
    p.add_argument("--no-zip", action="store_true")
    p.add_argument("--no-smoke", action="store_true")
    a = p.parse_args()
    if os.name != "nt":
        raise SystemExit("this builds the Windows package and runs on Windows")
    root, dist = a.root.resolve(), a.out
    sys.path.insert(0, str(root))
    version = version_of(root)
    if a.wrap_only:
        parts = sorted(dist.glob(f"{FOLDER}-{version}-Setup*"))
        single = make_single(root, parts, a.download / f"{FOLDER}-{version}-Installer.exe")
        say(f"{single}  {single.stat().st_size / 1e9:.2f} GB  sha256 {sha256(single)}")
        return
    out = dist / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    say(f"Crabbots Scout {version}: {root} -> {out}")

    embed_python(out, dist / "_cache")
    copy_site_packages(a.venv, out)
    copy_project(root, out)
    copy_tools(out)
    build_seed(root, a.data, out)
    compile_launcher(root, out, dist / "_cache")
    webview2_runtime(dist / "_cache", out)
    readme(root, out, dist, version)

    bad = forbidden(out) + season_leaks(out)
    if bad:
        raise SystemExit("the package would carry files that belong to a user, not to the program:\n  " + "\n  ".join(bad[:40]))
    say(f"no videos, runs or datasets in the package; games: {', '.join(map(str, PACKAGE_SEASONS))} only")
    if not a.no_smoke:
        smoke(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    say(f"program folder: {size / 1e9:.2f} GB in {sum(1 for _ in out.rglob('*'))} entries")

    made: list[Path] = []
    if not a.no_installer:
        made += make_installer(root, out, dist, version)
        made.append(make_single(root, list(made), a.download / f"{FOLDER}-{version}-Installer.exe"))
    if not a.no_zip:
        z = dist / f"{FOLDER}-{version}-portable.zip"
        make_zip(out, z)
        made.append(z)
    if made:
        lines = [f"{sha256(f)}  {f.name}" for f in made]
        (dist / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        for f in made:
            say(f"{f}  {f.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
