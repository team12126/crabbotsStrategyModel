# Results

<!-- updated:start -->
Last updated 2026-12-12.
<!-- updated:end -->

How well the tracker works, and how that has changed. Every number has a date, a test set and a source.
This file is updated at every major milestone (see the last section). The charts and the tables marked
*generated* come from `docs/results/milestones.json` through `docs/results/make_results.py`; the text
around them is written by hand.

## Where it stands

| Measure | Ours now | Competitor (published) | Measured on |
|---|---|---|---|
| Visible robots followed within 1 m | **95.3%** / **93.3%** | 86% | four hand-tracked matches (settings were tuned on them) / four never-seen matches |
| Right team number shown | **94.5%** / **87.9%** | 75% | same two sets |
| Wrong team number shown | **0.23%** / **0.29%** | about 1.1% | same two sets |
| Bumper number read right | 96.1% | about 92% | held-back crops, teams the reader never saw (theirs is measured differently) |
| Camera set-up right on a new event | 23 of 24 | not published | 24 random 2026 events |
| Autonomous period followed within 1 m | 88.9% (median error 0.33 m) | not published | four hand-tracked matches |
| Tracking a game it was just taught (2025), no hand labels | 91.2% placed (95.3% over the robots that played), 96.1% of that named | not published | four never-seen 2025 matches |
| Camera set-up on a new game, one hand-marked event | found on 10 of 10, within 0.5 m of the hand set-up on 8 of 10 | not published | 10 unseen 2025 events, 2025 treated as a new game |
| Time per match | 12 to 19 min with a free GPU (60 to 80 min when the GPU is shared) | 5 to 9 min | |
| Cameras used | one (the main picture) | three | |

Ahead on the three measures that compare directly (followed, right team, wrong team). Behind on speed,
on number of cameras, and on breadth (ball, shot and aim figures, event-wide ranking checks).

![Ours against the competitor's published figures](docs/results/versus_competitor.png)

### How far this can be trusted

- **The competitor's software was never run here.** Their figures are what they publish: 86% followed and
  75% right team on four hand-tracked matches with three cameras, and about 1.1% wrong. We score with our
  own version of their rules, so the definitions can differ in the details.
- **The four hand-tracked matches were used to choose settings**, so our numbers on them are optimistic.
  The four never-seen matches are the fairer test, but they were looked at while the camera-view bug
  was diagnosed, so they are no longer fully blind. The 19-match benchmark below has no hand labels at
  all; it only shows how much of each match is placed and named.
- Four matches per set is a small sample. One bad match moves the average by several points.
- The release bar set on 2026-12-10 is **not fully met**, see the table near the end.

## Test sets and measures

- **Followed**: of the moments (every 0.25 s) when a robot is visible on the broadcast, the share where
  the tracker puts a position within 1 m of the hand-tracked robot. A robot with no position is not followed.
- **Right team / wrong team**: of the same moments, the number shown is the robot's team, or another team.
  The remainder is left unnamed on purpose when the evidence is weak (a hidden name is better than a wrong one).
- **Four hand-tracked matches** (2025hop_qm2, 2026casnd_qm14, 2026cur_qm8, 2026hop_qm45): every robot
  tracked by hand for the whole match. Used for tuning.
- **Nine labelled matches**: hand-boxed robots on sampled frames, from events the detector never trained on.
- **Four never-seen matches** (2026cthar_qm35 Hartford, 2026nvlv_qm2 Las Vegas, 2026mxmo_qm13 Mexico,
  2026vagle_qm47 Virginia): hand-labelled before the changes that were measured on them.
- **19-match benchmark** with no hand labels: how much robot time gets a position, and how much of that a
  team number.

## Charts

### Whole-system results over time

![Four hand-tracked matches, 9 to 10 December](docs/results/hand_tracked_dec9.png)

On the four hand-tracked matches (main camera view only), 9 to 10 December: robots followed went
from 71.8% to 92.4%, the right team from 54.8% to 84.1%, and the wrong team from 17.4% to 5.0%. The first
big step was ending the calibrated view at the right place; the second, naming by elimination only when
both partners are firmly read; the third, the new bumper reader.

![Four hand-tracked matches, 10 to 11 December](docs/results/hand_tracked_dec10.png)

From 10 December every visible robot is scored (not only the main view). Followed went from 88.9% to
95.3%, right team from 81.3% to 94.5%, wrong team from 1.05% to 0.23%. The big step at "whole-match
paths" is the move from frame-by-frame tracking to choosing each path over the whole match, with the new
detector. The last point was re-scored on 2026-12-11 with the current code.

![Camera-view fix on four never-seen matches](docs/results/blind_four.png)

The camera-view fix (Virginia and Mexico): the calibrated view had been ending above the near wall, so
robots there were dropped. It lifted all four measures on four matches the fix was not tuned on.

![New detector on nine labelled matches](docs/results/nine_matches.png)

The detector retrained with 334 hand-labelled hard frames, mostly from low cameras. The worst single match
went from 14.3% to 11.4% with nothing on a visible robot.

### The parts

![Detector](docs/results/detector.png)

The detector, on the reviewed test frames (different thresholds, so the last two bars are not a like-for-like
climb; see the timeline).

![Bumper reader](docs/results/reader.png)

![Camera set-up](docs/results/camera_setup.png)

![Camera fit](docs/results/calibration.png)

![Autonomous paths](docs/results/autonomous.png)

Autonomous paths are followed well where the robot is detected (0.4% of positions more than 1 m off), and
badly where the position is filled in between detections (26.7%). The error is in the gaps.

### The 19-match benchmark (no hand labels)

![Benchmark](docs/results/benchmark.png)

## Adaptability

How well the system copes with a new game, and what it takes. Step by step: [docs/new-game.md](docs/new-game.md).
The 2025 numbers come from using 2025 as the stand-in for a new game; 2024, a game nothing had been trained on,
was run once, as the code stands.

**What carries over and what does not.** The robot detectors, the bumper reader, the identity solving, the smoothing
and the score (read from the stream's counter, not worked out from the rules) do not depend on the game. Three things
do: the field file (written in about a minute from the AprilTag layout, with the big tagged structures found from the
tag poses), where the broadcast puts its clock and score (checked by `season-check`), and the camera model, which has to
learn the new game's field points from a few hand-marked events. That last step is the only one that needs a person.

| Measure | Result | Test |
|---|---|---|
| Field file and season entry | about a minute; the reef (2025) and hub (2026) corners found from the tag poses match the hand-drawn outlines to within 1 mm | the real 2025 and 2026 layouts |
| Camera on a game with nothing marked | not set up (0 of 6), and the check says why and what to do | 2024, six matches |
| Camera after one hand-marked event | found on 10 of 10 unseen events, 8 within 0.5 m (median 0.25 m) | 2025 as the new game |
| Camera after seven hand-marked events | found on 10 of 10, 9 within 0.35 m (median 0.18 m) | same |
| Tracking events the models never trained on | 91.2% of robot-time placed (95.3% over the robots that were on the field), 96.1% of that named | 2025, four matches, no hand labels |
| Match clock on a game with nothing taught | read in 6 of 6 | 2024, six matches |
| Score counter on a game with nothing taught | read in 6 of 6, within the expected range of the official score in 4 of 6 | same |

### The camera model: how many hand-marked events

![New game camera test](docs/results/new_game.png)

*Generated from `docs/results/milestones.json`.*

<!-- newgame:start -->
2025 treated as a new game: the camera model starts from the 2026 events plus N hand-marked 2025 events (100 frames each), then sets up the camera on 10 held-out 2025 events from one frame-set each; floor error is the median distance (m) between the field points of this set-up and the hand set-up. null = no camera found. The AprilTag refinement that the real run adds afterwards is not included.

| Hand-marked 2025 events | Camera found | Within 0.5 m | Within 0.35 m | Median error | Worst event |
|---|---|---|---|---|---|
| 1 | 10 of 10 | 8 | 7 | 0.25 m | paca (1.1 m) |
| 2 | 9 of 10 | 8 | 7 | 0.26 m | txvic (1.2 m) |
| 4 | 10 of 10 | 9 | 8 | 0.21 m | txvic (3.2 m) |
| 7 | 10 of 10 | 9 | 9 | 0.18 m | txvic (1.7 m) |
<!-- newgame:end -->

Read it as a rough guide, not a precise curve: one training run per row, ten events, one match each. A
single event can swing the count (the camera on iacf was lost at 2 events and found again at 4), so the
rows are not a smooth trend. What is solid: with one hand-marked event the camera is found on all ten
unseen events and eight of them are within half a metre; more events mostly pull the middle in (0.25 m ->
0.18 m median) and do not remove the hard event (txvic, 0.5 to 3.2 m at every size). These are raw fits;
a real run adds the AprilTag refinement afterwards.

### A game the system has only just been taught (2025)

The four 2025 events the detector never trained on, through the whole path as the app runs it, with no hand
labels and nothing tuned for 2025. The camera model had seen four hand-marked 2025 events.

<!-- bench25:start -->
First columns: the production camera model (v3b). Last columns: a camera model trained afterwards on the 2026 events plus 15 hand-calibrated 2025 events (cada and paca held out), not yet the default. The four 2025 events the detector never trained on, one match each (the events have no other match video): the whole app path (add video, automatic camera set-up with the tag refinement, track, read bumpers), no hand labels, nothing tuned for 2025. Placed = share of robot-time with a position, over all six robots; on field = the same over the robots that were placed at all (a robot that never appears is a no-show). Named = share of the placed time with a team number.

| Match | Placed | Named | Robots placed at all | Placed, robots on the field | With the new camera model: placed | named | placed, robots on the field |
|---|---|---|---|---|---|---|---|
| 2025cada_qm33 | 91.2% | 93.7% | 6 of 6 | 91.2% | 92.7% | 99.1% | 92.7% |
| 2025ncash_qm27 | 98.0% | 99.7% | 6 of 6 | 98.0% | 98.0% | 99.7% | 98.0% |
| 2025ntwc_qm9 | 82.1% | 94.3% | 5 of 6 | 98.5% | 82.1% | 94.2% | 98.6% |
| 2025paca_qm30 | 93.3% | 96.8% | 6 of 6 | 93.3% | 92.9% | 97.6% | 92.9% |
| **mean of 4** | **91.2%** | **96.1%** | | **95.3%** | **91.4%** | **97.7%** | **95.6%** |
<!-- bench25:end -->

The last three columns use a camera model trained afterwards on the 2026 events plus 15 hand-calibrated 2025 events
(cada and paca were held out of it). Over the same four matches it gives 91.4% placed and 97.7% named: placed is flat,
named is up mostly on cada (93.7% to 99.1%), and paca is mixed (placed -0.4, named +0.8). Its raw camera fit on the
two held-out events with a hand set-up is closer (median floor error 0.07 m against 0.14 m on cada, 0.34 m against
0.51 m on paca). Four matches is a small sample, and it is not the default model: `v3b` stays the default, so the 2026
results above stand until the new model has been checked on 2026 events.

For comparison, the 2026 benchmark has a median of 94.5% placed and 98.6% named (mean 93.8% and 92.9%). 2025ncash
is as good as the best 2026 matches. In 2025ntwc one robot never appears in the video (red's third team is a no-show: two red robots in the frames I
checked), which is why its placed share is 82.1% over six robots and 98.5% over the five that played. The only
hand-tracked 2025 match is 2025hop_qm2 (91.0% followed, 89.5% right team, 0.07% wrong), above in the headline table.

### A game nothing has been taught (2024)

Run exactly as the code stands: no field points marked, no retraining, six matches from events the detector never
trained on. Lens type was set by eye before the results.

<!-- adapt24:start -->
2024 (Crescendo), a game nothing has been trained on for the camera, run exactly as the code stands (no field points marked, no retraining). Events are ones the detector never trained on. Lens: heavy fisheye or normal wide, set by eye before the results.

| Match | Lens | Clock read | Score counter (red-blue) | Official | Counter in range | Camera set up |
|---|---|---|---|---|---|---|
| 2024ohcl_qm27 | heavy fisheye | 8-162 s | 11-59 | 13-60 | yes | no |
| 2024oktu_qm25 | heavy fisheye | 14-167 s | 34-18 | 37-20 | yes | no |
| 2024tnkn_qm21 | heavy fisheye | 8-161 s | 50-36 | 51-41 | yes | no |
| 2024onwat_qm21 | normal wide | 6-157 s | 68-35 | 75-39 | yes | no |
| 2024txcle_qm44 | normal wide | 2-155 s | 55-30 | 52-43 | no | no |
| 2024txhou_qm20 | normal wide | 3-156 s | 10-66 | 25-72 | no | no |
| **heavy fisheye** | | 3 of 3 | | | 3 of 3 | 0 of 3 |
| **normal wide** | | 3 of 3 | | | 1 of 3 | 0 of 3 |
<!-- adapt24:end -->

The camera cannot be set up on any of the six, because the keypoint model has no classes for 2024; the check says so and
says what to do (mark a few events by hand, then build the dataset and train). It fails the same way on the fisheye
and the normal views, so the lens is not what stops it. Nothing can be tracked until that is done. The clock was read on
all six with the 2024 entry that was already in the season file (its bands were not touched for this test). The score counter was read on all six; on txcle and txhou it falls
outside the range the check expects (not above the official score, at least half of it). Crescendo adds endgame climbing
points after the buzzer, so that range, set from 2025, probably needs loosening for games with large endgame
points; it was not changed for this test.

### What to expect when the next game comes out

1. At kickoff: `new-season` from the published AprilTag layout (a minute). Add the zones from the manual.
2. At the first events: mark one or two events by hand (the camera test above says one is enough to start, four at
   different venues is a safer plan), build the dataset and train a new camera model from the base weights on all
   seasons plus the new one (about an hour and a half on the GPU), and set `calibration.keypoints` to it.
3. From then on every event is set up automatically; run `season-check` to see what else needs a change (clock and
   score bands, the counter range).
4. The bar for a new game: better than the competitor's published figures out of the box (86% followed, 75% right team,
   about 1.1% wrong); the 2026 level needs fine tuning for the game.

Not tested end to end on a game nothing had been taught: the marking and retraining step (done on 2025, whose seasons
the models had partly seen, not on 2024), and tracking on 2024. Fisheye broadcast views (2024) were not run past the
camera step; the 2025 and 2026 broadcasts are not fisheye.

## Timeline

*Generated from `docs/results/milestones.json`.*

<!-- timeline:start -->
| Date | Milestone | Result | Where it comes from |
|---|---|---|---|
| 2026-10-09 | Reviewed test set, harvest, first automatic camera set-up | 2,559 events / 220,587 matches crawled, 3,144 selected. 103 test frames with 479 robots boxed by two independent reviewers. Automatic camera set-up (keypoints v2): 7 of 7 held-out events, field position within 0.19 m (median) of the hand set-up. | SPEC.md results table |
| 2026-10-10 | Detector trained on the reviewed labels (vC2) | Robots found on the reviewed test frames: 49% -> 87%. | commit 0121f6c |
| 2026-10-11 | Detector vM1, fused with vA0; looser tracker thresholds | vM1 mAP50-95 0.677; robots found 89% (97% correct) at confidence 0.5. Fusing vM1+vA0: found 91% -> 96% at about 95% correct. Robots found in real match video: 87.2% -> 90.3%. | commits 344f48e, ae06c58, d85a3f7 |
| 2026-12-09 | Whole-match hand-tracked reference (4 matches, every robot, every 0.25 s) and the scorer for it | From here every change is scored on full matches, not on sparse boxes. First score: robots followed 71.8% (main view). | commits 3d5f968, 6ccf3ba |
| 2026-12-09 | Camera view: read the picture's bottom edge from the broadcast's panel seam | Four hand-tracked matches, main view: followed 75.9% -> 92.8%, right team 54.8% -> 77.6%, wrong team 17.4% -> 13.7%. | commit 6e0dbff |
| 2026-12-09 | No guessed positions for long gaps; names by elimination only when both partners are firm | Positions that are on a real robot 86.0% -> 91.7%. Wrong team 13.7% -> 10.9% (right 77.5% -> 76.0%, a trade made on purpose). | commits a31d16b, a511135 |
| 2026-12-10 | Bumper reader: a fine-tuned text transformer trained on repainted numbers (v5), then more crops (v6) | Reader accuracy on held-back crops 0.877 -> 0.935 -> 0.961. Four hand-tracked matches, main view: right team 76.0% -> 84.1%, wrong team 10.9% -> 5.0%. | commits 327a22e, 2bc1fbd |
| 2026-12-10 | Compare robots by how they look | 390 hand-labelled boxes from 10 matches: right team 91.3% -> 96.4%, wrong 4.1% -> 0.3%. Four hand-tracked matches: followed 88.9%, right 81.3%, wrong 1.05%. | commit 489d32e |
| 2026-12-10 | Camera refit to the end-wall tags | Field-position error (leave-one-out) median 6.4 cm -> 3.4 cm, 90th percentile 41 cm -> 14 cm. Four hand-tracked matches: followed 88.9% -> 90.2%, right 81.3% -> 82.5%, position error median 0.35 m -> 0.31 m. | commit 3701f69 |
| 2026-12-10 | Look model v2 (688 robots), extra detection pass, reader v6 | Four hand-tracked matches: right team 81.8% -> 86.4%, wrong team 1.05% -> 0.26%. | commit 2bc1fbd; email of 2026-12-10 |
| 2026-12-10 | Paths chosen over the whole match; boxes on people dropped; desktop app | Visible robot with nothing on it, five tuning matches: mean 6.9% -> 3.7% (worst 16.8% -> 10.0%). Two matches not used for tuning: 2.5% and 4.7%. | commit 4ffcac6, 6f4e1ec, 8561880 |
| 2026-12-11 | Camera set-up rebuilt (new keypoint model v3b) | 24 random 2026 events set up right: 12 -> 22 -> 23 (v3b). 18 confirmed on 8 or more printed field tags (v2: 16). | SPEC.md results table; email of 2026-12-11 |
| 2026-12-11 | Your own video files; score from the stream's counter | A 480p copy of a match from an event the app had never seen: right team 99.0% (720p original 99.7%), nothing on a visible robot 1.0% (0.3%), no mix-ups. Ball counting was removed on purpose. | SPEC.md; email of 2026-12-11 |
| 2026-12-11 | Detector vH2 (334 hand-labelled hard frames, mostly low cameras); short-gap fill | Nine labelled matches from events it never trained on: visible robot with nothing on it 5.5% -> 3.9%, right team 91.0% -> 92.9%, wrong 1.11% -> 0.84%. Four hand-tracked matches: followed 94.9% -> 95.3%, right 93.8% -> 94.5%. | SPEC.md results table; email of 2026-12-11 |
| 2026-12-11 | Camera view cut from the score banner (Virginia and Mexico fix) | Four never-seen matches pooled: nothing on a visible robot 10.93% -> 6.56%, right team 82.4% -> 88.0%, wrong 0.58% -> 0.29%, marker jumps 19 -> 11. Virginia alone: 12.78% -> 0.56%. | phaseJ notes; Breakthrough 6 email |
| 2026-12-11 | The detector's class decides the alliance (default alliance_min_p 0.8 -> 0.0) | Snohomish (blue-lit venue): robot-time placed 54.2% -> 92.5%. Sammamish 73.5% -> 81.7%. NJ-Ski 93.3% -> 94.5%. Nothing got worse on the nine labelled matches or the four never-seen ones. | phaseJ notes; Breakthrough 7 email |
| 2026-12-11 | Autonomous path accuracy measured against the hand-tracked paths | Followed within 1 m for 88.9% of the autonomous period, position error median 0.33 m (90th percentile 0.56 m), wrong team 0%. Detected positions are off by more than 1 m 0.4% of the time; filled-in positions 26.7%. | phaseJ notes |
| 2026-12-12 | Benchmark finished: the five most exposed matches rerun with the newest code | Robot-time placed went up in all five (ausc 92.3 -> 92.8, mnmi 97.0 -> 99.9, micmp2 98.7 -> 99.1, paben 94.2 -> 95.6, txbel 91.0 -> 92.9); the share named is about flat (mnmi 97.0 -> 98.2, txbel 77.6 -> 79.5, ausc 98.7 -> 99.3, micmp2 99.7 -> 99.5, paben 78.3 -> 77.5). 18-match benchmark now: placed median 94.5% (mean 93.8%), named median 98.6% (mean 92.9%); four low-camera matches are still under 80% named. | phaseM summary_roots_a0.txt |
| 2026-12-12 | New games: generator, season-check command and a test of how many hand-marked events a new game needs (2025 as the new game) | A new game needs its field file and season entry (new-season, a minute) and its field points taught to the camera model. With one hand-marked event the camera was found on 10 of 10 unseen 2025 events, 8 of them within 0.5 m of the hand set-up (median 0.25 m); with seven events 9 of 10 within 0.35 m (median 0.18 m). The same check on the real 2025 matches: clock read 5 of 6, stream score counter below the official score as expected (5 of 5 plausible), camera ready 6 of 6. | phaseN curve_eval.jsonl, season_check_2025b.json |
| 2026-12-12 | Adaptability: 2025 benchmark without hand labels, and the whole procedure on 2024 as it stands | 2025 (four events the detector never trained on, one match each, nothing tuned): robot-time placed 91.2% mean, 96.1% of that named (95.3% placed when a no-show robot is left out); a camera model trained on 15 hand-calibrated 2025 events then gave 91.4% placed and 97.7% named on the same four. 2024 (a game nothing has been trained on, six matches, no changes): clock read 6 of 6, score counter read 6 of 6 (4 of 6 within the expected range of the official score), camera set up 0 of 6: the camera model needs the new game's points taught from a few hand-marked events. | phaseM summary_roots25.txt, summary_roots25b.txt, phaseN season_check_2024.json |
| 2026-12-12 | Crabbots Scout desktop app finished and packaged for Windows; the 3D replay now uses the real field models | Windows installer (Setup.exe plus two .bin parts, about 3.2 GB) and a portable zip (4.3 GB) that carry their own Python, the detector and camera models and the 2025 and 2026 field files; the first run copies them into the data folder (8 s). The 3D replay loads the real REEFSCAPE and REBUILT field models (kept in the data folder and shipped in the installer) and falls back to simple shapes if they are missing. Checked on an installed copy with a fresh data folder: a video uploaded through the app was processed to the end (2026cur_qm8: robot-time placed 100%, all six teams followed), the 3D replay page serves and renders the field models, and uninstalling leaves the data folder alone. 218 tests pass. | app/, packaging/, frctrack/output/fieldmodel.py, tests/test_fieldmodel.py, app/test_packaging.py |
<!-- timeline:end -->

## Four hand-tracked matches, current code

*Generated.* The detections come from the earlier run of each match; names and paths were solved again with
today's code, so this is the identity and path stage of the current system, not a fresh video pass.

<!-- handnow:start -->
Scored 2026-12-11 23:00, current code re-solved on the cached detections of the four matches.

| Match | Visible robots followed | Right team | Wrong team |
|---|---|---|---|
| 2025hop_qm2 | 91.0% | 89.5% | 0.07% |
| 2026casnd_qm14 | 99.7% | 99.5% | 0.00% |
| 2026cur_qm8 | 92.7% | 91.7% | 0.71% |
| 2026hop_qm45 | 97.8% | 97.3% | 0.15% |
| **mean of the four** | **95.3%** | **94.5%** | **0.23%** |
| pooled over all samples | 95.4% | 94.7% | 0.23% |
<!-- handnow:end -->

## 19-match benchmark, per match

*Generated.*

<!-- benchmark:start -->
Robot-time placed = share of the match where a robot is shown at a position, averaged over the six robots. Named = share of that time with a team number. Both are measured without hand labels. Stage 1 is the run of 2026-12-11 midday (before the camera-view fix); stage 2 is the newest run on the PC.

| Match | Placed, first run | Placed, newest | Named, first run | Named, newest | Newest run |
|---|---|---|---|---|---|
| 2026ausc_qm13 | 92.3% | 92.8% | 98.7% | 99.3% | 2: view fix + class alliance |
| 2026cthar_qm35 | 94.7% | 94.7% | 99.8% | 99.8% | 1 |
| 2026ilpe_qm17 | 99.0% | 99.0% | 98.9% | 98.9% | 1 |
| 2026micmp2_qm60 | 98.7% | 99.1% | 99.7% | 99.5% | 2: view fix + class alliance |
| 2026mnmi_qm58 | 97.0% | 99.9% | 97.0% | 98.2% | 2: view fix + class alliance |
| 2026mnum_qm51 | 92.6% | 92.6% | 99.3% | 99.3% | 1 |
| 2026mxmo_qm13 | 77.0% | 79.1% | 62.6% | 67.7% | 2: view fix |
| 2026ncwak_qm38 | 98.6% | 98.6% | 91.1% | 90.7% | 2: view fix + class alliance |
| 2026njski_qm5 | 93.3% | 94.5% | 96.9% | 96.7% | 2: view fix + class alliance |
| 2026nvlv_qm2 | 94.5% | 94.5% | 99.8% | 99.8% | 1 |
| 2026paben_qm67 | 94.2% | 95.6% | 78.3% | 77.5% | 2: view fix + class alliance |
| 2026qcmo_qm33 | 93.1% | 93.1% | 99.3% | 99.3% | 1 |
| 2026txama_qm15 | 92.2% | 92.2% | 77.8% | 77.8% | 1 |
| 2026txbel_qm21 | 91.0% | 92.9% | 77.6% | 79.5% | 2: view fix + class alliance |
| 2026vabla_qm41 | 97.4% | 97.4% | 99.9% | 99.9% | 2: view fix + class alliance |
| 2026vagle_qm47 | 91.2% | 97.4% | 98.1% | 98.1% | 2: view fix |
| 2026wasam_qm8 | 73.5% | 81.7% | 99.2% | 99.6% | 2: view fix + class alliance |
| 2026wasno_qm21 | 54.2% | 92.5% | 78.0% | 89.8% | 2: view fix + class alliance |
| **mean of 18** | 90.2% | **93.8%** | 91.8% | **92.9%** | |

Not in the table: 2026gadal_qm34: automatic camera set-up failed (needs field points marked by hand once).
<!-- benchmark:end -->

## Release bar (set 2026-12-10, before the results)

| Check | Bar | Now | Met |
|---|---|---|---|
| Camera set-up on never-seen events | at least 9 of 10 | 23 of 24 | yes |
| Visible robot with nothing on it | at most 5% pooled, no match above 8% | hand-tracked four 4.6% pooled, worst match 9.0%; never-seen four 6.6% pooled, worst (Mexico) about 17%; nine labelled 3.9% pooled, worst 11.4% | **no** |
| Marker jumps to another robot | at most 5 per match (median) | 0.5 (never-seen four), 0 (nine labelled) | yes |
| Wrong team number | at most 3% | 0.29% (never-seen four), 0.84% (nine labelled) | yes |
| Finishes every match without crashing | no crashes | 18 of 19 benchmark matches processed; 2026gadal_qm34 stopped at camera set-up with a clear message | yes, with one stopped match |

What is left on "nothing on a visible robot": Mexico (a red robot parked behind a referee for a minute, robots
half hidden behind another), Hartford (one parked robot almost hidden at the near wall), and low cameras
generally.

## Tried and dropped

These were measured and did not help, so they are not in the code.

| Idea | Result |
|---|---|
| Carry a team number across the gap between two reads of the same team | one extra wrong number for every two to four extra right ones; never-seen four wrong 0.29% -> 0.44% (8 s) -> 1.75% (60 s) |
| Curved (cubic) gap fill instead of a straight line | filled positions over 1 m off 26.7% -> 23.7% on the hand-tracked paths, but wrong 0.29% -> 0.58% and jumps 11 -> 15 on the never-seen four |
| Keep a name for a moment after a robot leaves the picture | right +0.7 points, wrong 0.54% -> 0.77% |
| A stricter rule for hiding doubtful names | a little more right and a little more wrong |
| Stricter cut-offs for accepting a bumper read | no meaningful difference |
| Old and new look models combined; off-the-shelf image models | fewer right names |
| Visual following of robots the detector missed | 85% against 96% |
| Larger detector inputs (1920, 2560) for the Mexico match | no gain |
| Three- and four-model detector fusions, strict re-detection, two-stage association | no significant gain on the pipeline test (October) |
| Detector at confidence 0.05 with tiles | more boxes, more false ones, identity worse |
| Ball counting from the video | 85% of the stream counter on a match it was not tuned on; removed on purpose, scores now come only from the stream's counter |

## Weak spots

- **Low camera angles.** Bumpers are blurry strips with no readable digits, so naming is weak there:
  2026txbel, 2026paben, 2026txama and 2026mxmo have 20 to 32% of placed robot time unnamed (the names
  that are hidden are only about 70% right, so hiding them is correct).
- **Robots at the near wall** can be outside the main picture (the sixth robot in 2026wasam).
- **Filled-in positions** are not reliable in autonomous (26.7% more than 1 m off).
- **Speed**: about two to three times slower than the competitor on a free GPU, much slower on a shared one.
- **One camera.** No corner cameras are used.
- **No shot, aim or ball figures.**
- **2026gadal_qm34**: the automatic camera set-up fails there; it needs field points marked by hand once.
- **New games.** The camera model has to be taught each new game with hand-marked events (one is enough to start). A fit can look right in pixels and still be wrong on the floor: txvic had a 0.8 to 2.1 px fit error at every size and a floor error of 0.5 to 3.2 m, so `season-check` (which looks at the pixel error) cannot catch every bad fit; look at the overlay of an event or two before trusting it. The tests above stop before the AprilTag refinement that a real run adds, and have not been repeated on the held-back 2024 game.

## How to update this file

1. Add an entry to `timeline` in `docs/results/milestones.json` (date, milestone, result, evidence) and update
   any series the new result belongs to (`hand_visible`, `benchmark`, `versus`, ...).
2. On a machine with matplotlib, from the repository root: `python docs/results/make_results.py`.
3. Edit the headline table and the release-bar table above by hand if they changed.
4. Commit `results.md`, `docs/results/milestones.json` and the PNGs together.
