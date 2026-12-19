# frctrack and Crabbots Scout

Give it the broadcast video of an FRC match. It gives back, for every frame, where each of the six robots
is on the field (in metres), which team it is, and which alliance it is on. On top of that it builds the
score over time, the paths robots drive in autonomous, heatmaps, and a profile for every team.

It uses only the main camera picture and runs on your own computer. Videos never leave it, and nothing is paid
for per match. Crabbots Scout can also share finished results (never video) with other teams, but only after you
sign in and turn that on in Settings; see [network.md](network.md).

How well it works, with charts and the history of the work: **[results.md](results.md)**.
The full technical description: [SPEC.md](SPEC.md).

## What comes out of a match

- `tracks.parquet` / `tracks.csv`: per frame and robot, team, alliance, field x and y (m), velocity,
  how sure the team number is.
- An annotated video: a ring on the carpet under each robot with its team number and recent path
  (dashed where the position is filled in).
- The score over time, read from the score counter in the broadcast picture.
- Autonomous paths, heatmaps, scoring zones, interactions between robots, team profiles and rankings.
- A 3D replay of the match on the season's real field: FIRST's field CAD (the open glTF models of the
  [AdvantageScopeAssets](https://github.com/Mechanical-Advantage/AdvantageScopeAssets) collection, BSD-3-Clause), fetched once and
  kept in the data folder (the installed app ships them). Without a model it draws plain shapes.

## How it works

1. Find the match clock and the start of the match in the video, and read the score counter.
2. Set up the camera: a model finds the field's known points, the camera is fitted to them, then refined
   against the printed AprilTags on the field.
3. Detect robots (two detectors combined, also run on flipped and resized copies of each frame) and remove people.
4. Choose one path per robot over the whole match, once the match is over.
5. Read the bumpers (a text-reading transformer fine-tuned on bumper crops), compare how the robots look
   (a picture model), and solve which team is which robot, using the match's six known teams.
6. Smooth the paths, fill short gaps, and leave a number off where the evidence is weak.

## Set-up

This was built and tested on Windows 11 with an NVIDIA RTX 5080, Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Install PyTorch first, so that `ultralytics` does not pull a CPU-only build. Check the GPU with
`python scripts/check_gpu.py`. You also need `ffmpeg` on the PATH. Downloading videos from YouTube needs
`yt-dlp` and `deno`; you can instead use video files you already have.

Not in this repository: the trained models (detector, camera-keypoint model, bumper reader, look model,
person model), the match videos, and the data folder. `config.yaml` has the paths and settings. A Blue
Alliance API key (`TBA_API_KEY`) is needed for matches that are not already in the local manifest.

## Use it

The Windows app (drop in any match video and name it, or pick matches from the event lists; process them, look at the results) comes as one installer file
(and a portable zip), built by `packaging/build_windows.py` (see [packaging/README-WINDOWS.txt](packaging/README-WINDOWS.txt)).
It carries the models and the field models for 2025 and 2026 and no videos. From a checkout:

```
python -m app
```

See [app/README.md](app/README.md) for its screens.

The command line (every command takes `--config PATH` and repeated `--set section.key=value`):

```
python -m frctrack run --match 2026casnd_qm14              # one match, from video to tracks
python -m frctrack add-video --match K --video FILE        # use your own video file for a match
python -m frctrack event --event 2026casnd                 # a whole event: download, set up camera, track
python -m frctrack score-paths --gt DIR --runs runs        # score runs against hand-tracked paths
python -m frctrack serve                                   # the visualizer
```

The full list is in section 5 of [SPEC.md](SPEC.md).

A new game (new season): `new-season` writes the field file and the season entry, `season-check` says what is
missing, and the camera model learns the new game from a few hand-marked events. One event was enough to find
the camera on 10 of 10 unseen events when 2025 was tried as a new game. See [docs/new-game.md](docs/new-game.md).

## Tests

```
python -m pytest
```

## Layout

```
frctrack/     the tracker (ingest, calibration, detection, tracking, identity, analytics, output, eval)
app/          Crabbots Scout, the desktop app
config/       per-season field descriptions and conventions; config.yaml has the settings
tests/        unit tests and a synthetic-match simulator
docs/results/ the data and script behind results.md
scripts/      small helper scripts
```

## Licence and what is needed before selling it

No licence has been chosen for this code yet.

- The detectors are Ultralytics YOLO models. Ultralytics software and the weights trained with it are
  AGPL-3.0. Shipping them in a closed-source product needs an Ultralytics Enterprise licence, or a switch to
  a permissively licensed detector.
- The models were trained on frames from FIRST's match broadcasts. Whether that is allowed for a
  commercial product is not settled and should be checked.
- Downloading from YouTube (`yt-dlp`) should not be part of a commercial app. Let users bring their own video files.
- The other libraries used (PyTorch, Transformers, OpenCV, NumPy, pandas, SciPy and the AprilTag library) have
  permissive licences. If `ffmpeg` is bundled, use an LGPL build.
