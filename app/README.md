# Crabbots Scout

A desktop app around the tracker: choose matches, process them, look at the results.

## Start it

Double-click **Crabbots Scout** on the PC's desktop, or from the repository root:

    .venv\Scripts\python.exe -m app

It opens in a Chrome or Edge window without tabs or an address bar. If `pywebview` is installed (`pip install pywebview`) it uses a native window instead.

## Screens

| Tab | What it is for |
|---|---|
| Home | Counts, the three steps, recent results |
| Matches | Pick a season and event, tick matches, process them; or give a match your own video file |
| Queue | Progress, time left, cancel, log |
| Results | Per match: annotated video, 3D replay, heatmap and paths (whole match or one hub shift), the score as the stream's counter showed it (over time and per part of the match), a camera check (field lines drawn over the picture), a table per robot, "Fix numbers" for swapped team numbers, the output folder |
| Autonomous | The paths driven in autonomous: one team over its processed matches, with repeated routines picked out, or all six robots of one match |
| Teams | One team over all its processed matches: where it spends time, repeated drives, autonomous routines, favourite spots; by part of the match or driver station |
| Rankings | All teams side by side: their alliance's points and record, how they drive; with a spreadsheet export |
| Guide | How to read it, and what it cannot do |

## What it needs

The tracker's own setup: the `.venv`, `config.yaml`, the models in the data folder, `ffmpeg`, and `deno` for video downloads. A Blue Alliance API key (`TBA_API_KEY`) is only needed for matches that are not already in the local match list.

Only seasons with a field description in `config/fields/` can be processed. For a new game, add the field file and its entry in `config/seasons.yaml`.

## Using it from another computer

The app only listens on the PC itself. To reach it from elsewhere, run on the PC

    .venv\Scripts\python.exe -m app --no-window --port 8770

then on the other computer forward the port over SSH (`ssh -L 8770:127.0.0.1:8770 <user>@<pc>`) and open http://127.0.0.1:8770.

## Files

`library.py` reads matches and results, `jobs.py` runs the processing queue, `server.py` serves the screens, `ui.html` is the screens, `test_app.py` tests the app's own logic (`python -m pytest app`).
