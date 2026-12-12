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

### Adding a new game

How many hand-marked events does the camera model need to learn a new game? Tested with 2025 as the
new game (2024 is held back for a last blind swap-out test). Step by step guide: [docs/new-game.md](docs/new-game.md).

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
0.18 m median) and do not remove the hard event (txvic, 0.5 to 3.2 m at every size).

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
