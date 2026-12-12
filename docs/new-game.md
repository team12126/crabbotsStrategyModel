# Adding a new game

Every year the game changes. Most of the system does not.

## What stays the same, and what changes

| Stays the same (no work) | Changes with the game |
|---|---|
| Finding robots (the two detectors) and removing people | The field file: size, AprilTag poses, painted lines, zones, obstacles |
| Reading bumper numbers, telling robots apart by looks, solving which team is which | The season entry: auto and teleop length, where the broadcast puts its clock and score |
| Smoothing, filling short gaps, writing tracks | The camera set-up: the model that finds the field's known points has to learn the new game's points |
| The score over time: it is read from the score counter in the broadcast, not worked out from the game | |

So there is no scoring rule to rewrite. The score comes from the number on screen. What the game changes is
where the camera can find its bearings on the field, and that is the one step that needs a person.

## The steps

1. **Field and season entry** (a minute). Download the game's AprilTag layout from WPILib, then

   ```
   python -m frctrack new-season --year 2027 --layout 2027-game.json --game NAME
   ```

   It writes `config/fields/2027.yaml` (tag poses, field size, corners and centre line as landmarks, each
   alliance's half as its scoring zone) and the season's entry in `config/seasons.yaml`, with the
   broadcast conventions of the newest season. It reads both WPILib layout formats and lists what looks wrong.

   **Big structures are found for you.** A structure with AprilTags on every side (the 2025 reef, the 2026 hub) is
   worked out from the tag poses alone: the walls the tags sit on meet at the structure's corners. Each one is
   written as an obstacle with its corners as landmarks (`structure_blue1_v1`, ...), which are the points the camera
   model finds best. On the 2025 and 2026 layouts this gives the hand-drawn outlines to within a millimetre, so there
   is no field drawing to read. A game whose structures are not tagged on every side gets a note to add them by hand.
   The corners of the field are also written; delete any you cannot see (the 2025 corners are cut off by the coral
   stations).

   Then edit by hand what only a person knows: the scoring and loading zones (from the game manual) and any painted
   lines worth marking as landmarks.
2. **Videos.** Harvest them (`harvest`, `keep`) or use your own files (`add-video`).
3. **Check it** before tracking anything:

   ```
   python -m frctrack season-check --year 2027
   ```

   For a handful of matches spread over the events it reads the match clock, reads the score counter and compares
   its last score with the official one, and tries to set up the camera. Each failure comes with what to change
   (see "What the check tells you" below).
4. **Teach the camera model the new game.** Mark a few events by hand: `calibrate --match K --t S`, then click the
   field's points on a frame; `refine-calibration` polishes the camera with the AprilTags. Then build the dataset
   and train:

   ```
   python -m frctrack keypoint-dataset --name kp2027            # all calibrated events, every season
   python -m frctrack train-keypoints --dataset kp2027 --name v5
   ```

   The model gets a class for every named point of every season (`2027:corner_nw` and so on), so the older games
   stay in it. Use the new weights with `--keypoints v5` (on `event`, `calibrate --auto` and `season-check`), or set
   `calibration.keypoints: v5` in `config.yaml` so the app and every command use them; every event after that is
   set up automatically.
5. **Run it.** `event --event E` (a whole event: download, set up the camera, track), or
   `run --match K` for one match whose camera is already set up.

## How many hand-marked events are enough

Tested with 2025 as the new game: the camera model started from the 2026 events plus the first N hand-marked
2025 events (at most 100 frames each), then had to set up the camera on ten 2025 events it had never seen, from
one match each. The score is the distance on the floor between its field points and the hand set-up of the same
event.

| Hand-marked 2025 events | Camera found | Within 0.5 m | Within 0.35 m | Median error |
|---|---|---|---|---|
| 0 | no (fails by construction: a 2025 field has only two points that borrow from 2026, a fit needs six) | | | |
| 1 | 10 of 10 | 8 | 7 | 0.25 m |
| 2 | 9 of 10 | 8 | 7 | 0.26 m |
| 4 | 10 of 10 | 9 | 8 | 0.21 m |
| 7 | 10 of 10 | 9 | 9 | 0.18 m |

![New game camera test](results/new_game.png)

What to take from it:

- **Start with one or two events.** Even one is enough for the camera to be found on nearly every unseen event
  (10 of 10 here), and eight of ten are then within half a metre. The AprilTag refinement that a real run adds
  should take it from there; that step was not part of this test.
- **Mark more where it fails, not everywhere.** More events pull the middle in a little (0.25 m to 0.18 m) but
  the hard event stays hard (txvic: 0.5 to 3.2 m at every size). Our suggestion, not measured: mark four events
  at different venues, then add one more for each event that fails.
- **It is noisy.** One training run per row, ten events. One event (iacf) was lost at 2 events and found
  again at 4, so do not read the rows as a smooth curve.
- **Do not trust the pixel error alone.** txvic had a fit error of 0.8 to 2.1 px at every size and was still
  0.5 to 3.2 m off on the floor. Look at the overlay of an event or two before trusting a new game's set-up.
- **Not tried:** borrowing a different season's calibration for the same venue. The broadcast camera is moved
  every season, even in the same hall, so it was rejected after looking at the pictures.

These figures are for the camera fit alone, from a single training run per row.

## What the check tells you

`season-check --year 2025` (six matches over six events, with the 2025 entry that was already in the repository):

- **Clock:** read in 5 of 6. The sixth (2025arli_qm40) uses other broadcast graphics. A clock failure on at most
  half of the matches is advice to run those with `--match-start-s`; on more than half it points at
  `overlay_timer_rois` in `config/seasons.yaml`.
- **Score counter:** the last score the counter shows is always a little below the official score (4 to 36 points
  below on the 2025 matches), because endgame and foul points are added after the counter stops. So the check is
  "not above the official score, and at least half of it", not "equal". All 5 matches passed.
- **Camera:** 6 of 6 ready (4 from stored calibrations, 2 set up automatically from the keypoint model).

A wider run of the same scoring check on 12 matches of 2025 read the clock in 10 and the score counter in all 10
of those. The two clock failures were 2025arli_qm40 and 2025cmptx_sf2m1, broadcasts with other graphics.

## What was tested

- **The generator** was run on the real 2025 layout: the tag poses it writes are identical to the ones already in
  `config/fields/2025.yaml`. Both WPILib formats (`tags`/`field` and `field-tags`/`field-dimensions`) are read.
  The structure finder gives the two reef hexagons of 2025 and the two hub squares of 2026 to within a millimetre of
  the outlines drawn by hand, and nothing else (tags on one wall only are not enclosed, so they are left out).
- **The check** was run on 2025 and has unit tests for the clock advice, the plausibility test and the
  camera step.
- **The camera test** above.
- **2024, a game nothing had been taught, run once with the code as it stands:** clock read on 6 of 6 matches, score
  counter read on 6 of 6 (4 of 6 within the expected range of the official score: Crescendo adds climbing points
  after the buzzer, so that range probably needs loosening for such games), camera set up on 0 of 6 with the message
  that the model has no 2024 classes. Half of the six were heavy fisheye views; the lens made no difference to the
  result, since the camera fails on all of them for the same reason.
- **Not yet done on 2024:** marking events by hand, retraining, and tracking. The 2025 stand-in covers those steps.
