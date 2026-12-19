# Crabbots Scout

A Windows desktop app around the tracker: drop in any FRC match video (choose the year, competition and match), or pick matches of the
supported seasons from the event lists; process them and look at the results.
It runs on the user's own computer; videos are never uploaded. Sharing results with other teams is off until the user signs in and turns it on (the Network page; `app/sync.py`).

## Install (Windows 10 / 11, 64-bit)

Run `CrabbotsScout-<version>-Installer.exe`, one file of about 3 GB that unpacks itself into a temporary folder and opens
the installer. It installs for the current user, no administrator rights, asks where to keep the data (videos, results, models) and puts Crabbots
Scout in the Start menu and on the desktop. The first start copies the models into the data folder (a minute or two).
Without the installer: unzip `CrabbotsScout-<version>-portable.zip` and start `Crabbots Scout.exe`; the data then stays in
`data\` next to it. The package carries no videos, runs or example matches: users bring their own videos.

Needs an NVIDIA graphics card (driver 570 or newer) for normal speed; without one it runs on the processor, many times
slower. The window is the program's own; the engine that draws it travels inside the program, so nothing else is needed. Details: `packaging/README-WINDOWS.txt`.

## Start it from a checkout

Double-click **Crabbots Scout** on the PC's desktop, or from the repository root:

    .venv\Scripts\python.exe -m app

From a checkout it opens in a Chrome or Edge window without tabs or an address bar (or a native window if `pywebview` is
installed). The installed program does neither: `Crabbots Scout.exe` (packaging/launcher.cs) starts the program with
`--no-window` and shows it in a window of its own, with an embedded WebView2 control and its own copy of the engine (`webview2\`).
`python -m app --no-window --port 8770` only serves it. Without a console (a shortcut), everything it prints goes to
`<data>\app\app.log`.

## Screens

| Page | What it is for |
|---|---|
| Home | Counts, what to do next, the events and their progress, what needs attention, recent results, the checklist of components |
| Upload video | The main way in: drop any FRC match video on the window (or browse for it), choose the year, name it. The six team numbers are read from the scoreboard on the video; if it has none, type them (and when the match starts). The app sets up the camera for that video itself |
| Match directory | Pick a season and event, tick matches, process them (a match's video is downloaded, or give it your own file) |
| Queue | Progress, time left, cancel, log |
| Results | Per match: annotated video, 3D replay on the real field model, heatmap and paths (whole match or one hub shift), the score as the stream's counter showed it, a camera check, a table per robot, "Fix numbers" for swapped team numbers, the output folder |
| Teams | One team over all its processed matches: where it spends time, repeated drives, autonomous routines, favourite spots |
| Autonomous | The paths driven in autonomous: one team over its processed matches, or all six robots of one match |
| Rankings | All teams side by side, with a spreadsheet export |
| Settings | Components that are in place, the folders (open them), the data folder (installed app), the Blue Alliance key, "copy report for help" |
| Guide | How to read it, troubleshooting, and what it cannot do |

## What it needs

The tracker's own setup: the `.venv` (or the installed program's own Python), `config.yaml`, the models in the data folder, `ffmpeg`, and `deno` for video downloads. A Blue Alliance API key is only needed for matches that are not already in the local match list; it is typed into Settings and stored in the data folder.

Only seasons with a field description in `config/fields/` can be processed. For a new game, see `docs/new-game.md`.

## Where things live (installed)

| What | Where |
|---|---|
| Program | `%LOCALAPPDATA%\Programs\Crabbots Scout` (python, app, frctrack, tools, seed) |
| Data folder | chosen at install, kept in `%APPDATA%\Crabbots Scout\location.json`; changeable in Settings |
| Videos, runs, calibration, models, caches | inside the data folder (`runs\` holds the results) |
| Log | `<data>\app\app.log`, and one log per processing step in `<data>\app\logs\` |

`Crabbots Scout.exe` (the launcher, `packaging/launcher.cs`) sets `FRCTRACK_DATA` / `FRCTRACK_RUNS` to that folder,
`SCOUT_LAUNCHER_FILE` to the file above, switches off every online model lookup and starts the bundled Python with `-m app`.
`seed.py` copies `seed\` (models, event list, the 3D viewer's files) into the data folder once; a newer seed never
replaces the event list, which downloads update. Uninstalling never touches the data folder.

## Using it from another computer

The app only listens on the PC itself. To reach it from elsewhere, run on the PC

    .venv\Scripts\python.exe -m app --no-window --port 8770

then on the other computer forward the port over SSH (`ssh -L 8770:127.0.0.1:8770 <user>@<pc>`) and open http://127.0.0.1:8770.

## Building the Windows package

On the Windows PC, with the project's virtual environment:

    .venv\Scripts\python.exe packaging\build_windows.py            # program folder, installer, portable zip
    .venv\Scripts\python.exe packaging\build_windows.py --no-installer --no-zip   # just the program folder

It writes to `Y:\crabbotsAI\dist` (`--out` changes it): the program folder `CrabbotsScout\`, the installer
(`CrabbotsScout-<version>-Setup.exe` + `.bin` slices), the portable zip, `README-WINDOWS.txt` and `SHA256SUMS.txt`, and
the one file to hand out, `CrabbotsScout-<version>-Installer.exe` (the installer parts packed into one self-unpacking
program, `packaging/single_file.cs`), in `Y:\crabbotsAI\download` (`--download`). `--wrap-only` repacks that file from
the parts already in `--out`.
The embeddable Python is downloaded once into `dist\_cache`; the packages are copied from the venv; the models and the
viewer's files (`<data>\.cache\web`) come from the data folder; Inno Setup is installed with winget when missing. The
build stops if a video, a run or a dataset would end up in the package, and checks that the package's own Python
imports everything a match needs. `packaging/LICENSES-THIRD-PARTY.txt` lists the parts and their licences (note the
AGPL-3.0 of the detector library and the GPL ffmpeg build).

## Files

`library.py` reads matches and results, `jobs.py` runs the processing queue, `server.py` serves the screens, `ui.html` is the screens, `health.py` checks the components, `settings.py` keeps the user's settings, `seed.py` does the first-start copy, `__main__.py` opens the window; `test_app.py` and `test_packaging.py` test them (`python -m pytest app`).
