# Handoff: frctrack vs a published reference project (2026-12-09)

Another FRC team has published an open-source project with the same goal as frctrack (the user will
paste its repo URL). Same pipeline: TBA video -> match clock -> AprilTag calibration -> YOLO -> 3+3
field tracker -> bumper reads limited to the match roster -> relabel after the match -> scouting.
Started 2026-05, ~800 commits, ~205k lines of Python (frctrack: ~10.5k). License AGPL-3.0:
re-implement ideas; copying its code or weights into frctrack would make frctrack AGPL when shared or
served.

Clone without the large Git LFS weights (not needed to read code):
`GIT_LFS_SKIP_SMUDGE=1 git clone <reference repo URL>`

## Reference results

- 4 hand-tracked matches (2026cur_qm8, 2026casnd_qm14, 2026hop_qm45, 2025hop_qm2): 86% of robot time
  tracked (within 1 m, while at least one camera sees the robot), right team on 75%, wrong ~1%; the rest
  is deliberately left unnamed.
- Whole 2026cur (138 matches, unattended): 137 processed, 86% tracked, 79% of that named, ~1% wrong.
- Rankings vs human scouting data: Spearman ~0.8 for auto cycles and defense.

Not directly comparable with frctrack's SPEC numbers (different denominators). Step 0 below fixes that.

## A paid model (Jev) is not needed

Jev is TypeSafe's hosted "pick one of these options" image model. The reference project's own A/Bs:

- 200-crop bumper bench: Jev 70/90 readable bumpers right, 0 wrong, 2% false positives. Free local
  Qwen3.5-4B with no fine-tuning: 70/90, 0 wrong, 2% FP, 0.9 s/crop.
- Relabel after the match: a free PARSeq reader ties Jev (right 52.5-53.7% vs 51.5-52.1%, same wrong
  rate), 4x faster.
- Lineup matching: a fine-tuned Gemma 4 E4B with LoRA.
- Jev's essential job was bulk-labelling ~455k training crops. Free substitute: local Qwen3.5-4B plus
  agreement with frctrack's confident tracklets; Claude only to judge a small gold test set.

## frctrack weaknesses the reference handles better

1. **No full-match ground truth.** frctrack's identity figure (92.8% of 306 boxes) uses sparse boxes
   drawn from the old v2 model's output. The reference hand-tracks whole robots, scores every 0.25 s,
   and runs each change twice on all 4 matches before adopting it.
2. **Main camera only.** `FrameCalibration.usable()` (frctrack/calibration/reference.py:88) drops any
   detection outside the calibrated view region, so the corner-camera insets add nothing. frctrack
   covers 65.2% of the 6 robot slots per in-play frame. The reference fuses the main and both corner
   cameras.
3. **Weak bumper reader.** CRNN: 70.9% on gold crops; only 27% of reads clear ocr_min_quality 0.2.
   Reference PARSeq: 92.3% right, 0.41% wrong on unseen events, trained on ~54k crops of 537 teams.
4. **No de-interlacing** of bumper crops. Reference: right-team time 47-50% -> 53%.
5. **Position bias.** Ground point is the bumper's bottom-centre (frctrack/detection/infer.py:28), the
   near edge, ~0.35 m from the robot centre. Reference centre push: robots within 1 m 58% -> 74%,
   median error 0.66 -> 0.39 m.
6. **Simple lens model** (one radial term k1, principal point fixed at the view centre:
   frctrack/calibration/camera.py). The reference fits full fisheye with tags at the frame edges.
   frctrack's leave-one-out p90 of 41 cm may be edge error. Unverified.
7. **Look-alike robots** are separated by an HSV histogram. The reference uses a fine-tuned DINOv3
   embedder: wrong-team seconds per match 10-13 -> 7.
8. **Always names a robot** (fill_by_elimination, lock_by_elimination in config.yaml). The reference
   leaves unsure robots unnamed: wrong 31-41% -> 5% combined with other identity fixes. frctrack is
   already ~3.4% wrong among matched robots, so expect a smaller gain; measure first.

The reference's gains were measured in its own pipeline, often on one match (qm8); ours will differ.

## Plan (no paid services)

| # | Change | Effort |
|---|---|---|
| 0 | Score frctrack on the reference's 4 hand-tracked matches with its rules | 1-2 days |
| 1 | Report the robot centre, not the bumper's near edge (~0.35 m away from the camera) | hours |
| 2 | De-interlace bumper crops before reading | ~1 day |
| 3 | Free labels (Qwen3.5-4B + tracklet agreement) -> train a PARSeq bumper reader | 1-2 weeks |
| 4 | Fine-tuned DINOv3 robot embedder instead of HSV histograms | ~1 week |
| 5 | Relabel after the match using this match's confident crops as a lineup card | ~1 week |
| 6 | Option to leave unsure robots unnamed | hours + tuning |
| 7 | Fuse the corner cameras | weeks |
| 8 | Optional: SAM 3 only where robots cross (24 GB GPU) | weeks |

Step 0 notes: the reference's ground truth is data/eval/ground_truth/<match>/<team>.json (keyframes
with frame, state, field_xy; 60 fps video; match_t0_frame); scoring rules are in
web/field/gt_scoring.py. Check its field coordinate convention against frctrack's before comparing.
Videos come from TBA.

## Open questions

- PC GPU model and VRAM (decides whether steps 3 and 8 are practical).
- vLLM (fast Qwen serving) needs WSL2 on Windows; plain PyTorch works natively, slower.
