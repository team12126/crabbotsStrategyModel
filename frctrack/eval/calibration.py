"""Calibration accuracy by leave-one-out: each observation group of a reference (one AprilTag's
centre and corners, or one named landmark) is dropped in turn, the camera is refitted from the rest,
and the dropped group's observed pixels are back-projected onto the horizontal plane at their known
height. The horizontal distance to the true position is the field-position error the calibration
would make at that place in the image."""
from __future__ import annotations

import cv2
import numpy as np

from frctrack.calibration.camera import Camera, fit_camera
from frctrack.calibration.homography import apply
from frctrack.calibration.reference import Reference


def plane_to_pixel(cam: Camera, z: float) -> np.ndarray:
    """Ideal (undistorted) homography from (x, y) on the plane at height z to pixels."""
    R, _ = cv2.Rodrigues(cam.rvec)
    H = cam.K @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * z + cam.tvec.ravel()])
    return H / H[2, 2]


def loo_errors(ref: Reference, known3d: dict[str, np.ndarray], min_groups: int = 4) -> list[dict]:
    """Per held-out group: horizontal error (m) and reprojection error (px) of its points."""
    groups: dict[str, list[str]] = {}
    for k in ref.points:
        if k in known3d:
            groups.setdefault(k.split("_")[0], []).append(k)
    if len(groups) < min_groups:
        return []
    centre = (ref.camera.cx, ref.camera.cy)
    middle = (ref.region.min(axis=0) + ref.region.max(axis=0)) / 2
    fitted = bool(np.abs(middle - centre).max() > 1.0)       # the principal point was solved for: solve again
    if fitted:
        centre = tuple(middle.tolist())
    width = float(np.ptp(ref.region[:, 0]))
    out = []
    for g, keys in groups.items():
        rest = {k: v for k, v in ref.points.items() if k.split("_")[0] != g}
        try:
            cam, _ = fit_camera(rest, known3d, ref.lines, centre, width_px=width, fit_centre=fitted)
        except ValueError:
            continue
        horiz, reproj = [], []
        for k in keys:
            X, px = known3d[k], np.asarray(ref.points[k], float)
            xy = apply(np.linalg.inv(plane_to_pixel(cam, float(X[2]))), cam.undistort(px[None]))[0]
            horiz.append(float(np.hypot(*(xy - X[:2]))))
            reproj.append(float(np.linalg.norm(cam.project(X[None])[0] - px)))
        out.append({"reference": ref.name, "group": g, "z_m": float(np.mean([known3d[k][2] for k in keys])),
                    "error_m": float(np.mean(horiz)), "reproj_px": float(np.mean(reproj))})
    return out


def summarize(rows: list[dict]) -> dict:
    e = np.array([r["error_m"] for r in rows])
    if not len(e):
        return {"n": 0}
    return {"n": int(len(e)), "median_m": float(np.median(e)), "mean_m": float(e.mean()),
            "p90_m": float(np.percentile(e, 90)),
            "median_reproj_px": float(np.median([r["reproj_px"] for r in rows]))}
