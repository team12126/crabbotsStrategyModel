"""Pinhole camera (with radial distortion) fit from mixed observations: known 3D points (e.g.
AprilTag centres/corners from the WPILib layout), floor landmarks and points along floor lines.

Unknowns are focal length, rotation, translation and one radial distortion term k1 (principal
point fixed at the centre of the calibrated view, square pixels). A wide lens bends more than one
term can follow out to the picture's corners (the model folds back on itself there), so such a
lens gets a second term k2. A few tags plus a couple of
floor lines determine the camera well even when the floor itself is barely visible. Pixel <->
floor mapping undistorts, then uses the exact floor homography K [r1 r2 t].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from frctrack.calibration.homography import apply, parse_line

TAG_SIZE_M = 0.1651


@dataclass
class Camera:
    f: float
    cx: float
    cy: float
    rvec: np.ndarray
    tvec: np.ndarray
    k1: float = 0.0
    k2: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0.0, 0.0, 0.0])

    def project(self, X: np.ndarray) -> np.ndarray:
        px, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), self.rvec, self.tvec, self.K, self.dist)
        return px.reshape(-1, 2)

    def undistort(self, px: np.ndarray) -> np.ndarray:
        """Distorted image pixels -> ideal (pinhole) pixels."""
        px = np.asarray(px, float).reshape(-1, 2)
        if self.k1 == 0.0 and self.k2 == 0.0:
            return px
        # Newton's method on the radius; OpenCV's few fixed-point steps do not converge for wide lenses.
        centre = np.array([self.cx, self.cy])
        d = (px - centre) / self.f
        rd = np.linalg.norm(d, axis=1)
        limit = self.fold_radius()
        r = np.minimum(rd, limit)
        for _ in range(30):
            r2 = r * r
            slope = 1 + 3 * self.k1 * r2 + 5 * self.k2 * r2 * r2
            r = np.clip(r - (r * (1 + self.k1 * r2 + self.k2 * r2 * r2) - rd) / np.maximum(slope, 0.05), 0.0, limit)
        return centre + d * np.divide(r, rd, out=np.ones_like(r), where=rd > 1e-12)[:, None] * self.f

    def fold_radius(self) -> float:
        """Undistorted radius (focal lengths from the principal point) at which the lens model turns back on
        itself, beyond which it describes nothing; infinite if it never does."""
        roots = np.roots([5 * self.k2, 3 * self.k1, 1.0])      # slope of r (1 + k1 r^2 + k2 r^4), in r^2
        real = [z.real for z in roots if abs(z.imag) < 1e-12 and z.real > 0]
        return float(np.sqrt(min(real))) if real else float("inf")

    def floor_homography(self) -> np.ndarray:
        """Ideal (undistorted) homography: field (x, y, z=0) -> pixel."""
        R, _ = cv2.Rodrigues(self.rvec)
        Hfp = self.K @ np.column_stack([R[:, 0], R[:, 1], self.tvec.ravel()])
        return Hfp / Hfp[2, 2]

    def floor_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return self.project(np.column_stack([xy, np.zeros(len(xy))]))

    def pixel_to_floor(self, px: np.ndarray) -> np.ndarray:
        return apply(np.linalg.inv(self.floor_homography()), self.undistort(px))

    def position(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(self.rvec)
        return (-R.T @ self.tvec.reshape(3)).ravel()

    def to_json(self) -> dict:
        d = {"f": self.f, "cx": self.cx, "cy": self.cy, "k1": self.k1,
             "rvec": np.asarray(self.rvec).ravel().tolist(), "tvec": np.asarray(self.tvec).ravel().tolist()}
        return d | {"k2": self.k2} if self.k2 else d

    @classmethod
    def from_json(cls, d: dict) -> "Camera":
        return cls(d["f"], d["cx"], d["cy"], np.asarray(d["rvec"], float), np.asarray(d["tvec"], float),
                   d.get("k1", 0.0), d.get("k2", 0.0))


@dataclass
class FloorMap:
    """Pixel <-> field mapping for one frame: `M` maps frame pixels onto the reference image whose
    camera is `cam` (identity for the reference frame itself)."""
    cam: Camera
    M: np.ndarray = field(default_factory=lambda: np.eye(3))

    def to_field(self, pts_px) -> np.ndarray:
        return self.cam.pixel_to_floor(apply(self.M, pts_px))

    def to_pixel(self, xy) -> np.ndarray:
        return apply(np.linalg.inv(self.M), self.cam.floor_to_pixel(xy))

    def point_to_pixel(self, xyz) -> np.ndarray:
        """3D field points (metres) -> frame pixels."""
        return apply(np.linalg.inv(self.M), self.cam.project(np.asarray(xyz, float).reshape(-1, 3)))

    def measurement(self, pt_px: np.ndarray, sigma_px: float, floor_m: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """Field position and covariance of a pixel observation with isotropic pixel noise
        (Jacobian by central differences)."""
        p = np.asarray(pt_px, float)
        e = 0.5
        pts = np.array([p, p + [e, 0], p - [e, 0], p + [0, e], p - [0, e]])
        f = self.to_field(pts)
        J = np.column_stack([(f[1] - f[2]) / (2 * e), (f[3] - f[4]) / (2 * e)])
        return f[0], J @ J.T * sigma_px ** 2 + np.eye(2) * floor_m ** 2


def tag_points(tags: dict[int, list[float]]) -> dict[str, np.ndarray]:
    """Named 3D points for each tag: centre and corners (bl, br, tr, tl as seen facing the tag).
    `tags`: id -> [x, y, z, qw, qx, qy, qz] (WPILib pose)."""
    out = {}
    for tid, (x, y, z, qw, qx, qy, qz) in tags.items():
        R = _quat_to_R(qw, qx, qy, qz)
        c = np.array([x, y, z])
        s = TAG_SIZE_M / 2
        out[f"tag{tid}"] = c
        # Tag frame: x out of the face, y to the viewer's right, z up.
        for name, (dy, dz) in {"bl": (-s, -s), "br": (s, -s), "tr": (s, s), "tl": (-s, s)}.items():
            out[f"tag{tid}_{name}"] = c + R @ np.array([0.0, dy, dz])
    return out


def _quat_to_R(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fit_camera_robust(points: dict[str, list[float]], known3d: dict[str, np.ndarray],
                      lines: dict[str, list[list[float]]], center: tuple[float, float], width_px: float = 1280,
                      max_iter: int = 4, min_groups: int = 3, fit_centre: bool = False) -> tuple[Camera, float, list[str]]:
    """fit_camera, then repeatedly drop the worst observation group (a tag's centre/corners, or a
    named landmark) while it is an outlier (> max(3 px, 3x median group residual)). Returns the
    camera, rms, and the names of dropped groups."""
    obs = dict(points)
    dropped: list[str] = []
    for _ in range(max_iter):
        cam, rms = fit_camera(obs, known3d, lines, center, width_px=width_px, fit_centre=fit_centre)
        groups: dict[str, list[float]] = {}
        for k, v in obs.items():
            if k in known3d:
                groups.setdefault(k.split("_")[0], []).append(
                    float(np.linalg.norm(cam.project(known3d[k][None])[0] - np.asarray(v, float))))
        if len(groups) <= min_groups:
            return cam, rms, dropped
        res = {g: float(np.mean(r)) for g, r in groups.items()}
        worst = max(res, key=res.get)
        if res[worst] <= max(3.0, 3 * float(np.median(list(res.values())))):
            return cam, rms, dropped
        dropped.append(worst)
        obs = {k: v for k, v in obs.items() if k.split("_")[0] != worst}
    cam, rms = fit_camera(obs, known3d, lines, center, width_px=width_px, fit_centre=fit_centre)
    return cam, rms, dropped


def fit_camera(points: dict[str, list[float]], known3d: dict[str, np.ndarray],
               lines: dict[str, list[list[float]]], center: tuple[float, float],
               f_guesses=(0.6, 0.9, 1.3, 1.9, 2.8, 4.0, 6.0), width_px: float = 1280,
               fit_k1: bool | None = None, fit_centre: bool = False) -> tuple[Camera, float]:
    """Least-squares camera fit; returns (camera, rms pixel residual). Initialisation tries a range
    of focal lengths with PnP on the point observations (line intersections included). k1 is fitted
    (lightly regularised towards 0) when there are >= 6 point observations, unless `fit_k1` says.

    `center` is the expected principal point. A broadcast view is often cut out of a larger camera
    picture, and assuming the principal point in its middle then bends the model the wrong way at the
    ends of the field: `fit_centre` solves for it too (weakly held to `center`). It needs accurate
    observations spread over the view, so only the tag refit asks for it."""
    obs = {k: np.asarray(v, float) for k, v in points.items() if k in known3d}
    lns = {k: (parse_line(k), np.asarray(v, float)) for k, v in lines.items() if len(v) >= 2}
    cx, cy = center
    fit_k1 = len(obs) >= 6 if fit_k1 is None else fit_k1
    fit_centre = fit_centre and fit_k1
    n_prior = int(fit_k1) + 2 * int(fit_centre)

    # Line-line intersections (x=a with y=b) give floor points for the PnP initialisation.
    init_X, init_x = [known3d[k] for k in obs], [obs[k] for k in obs]
    fitted = {k: _fit_img_line(v) for k, ((_, _), v) in lns.items()}
    for k1, ((a1, v1), _) in lns.items():
        for k2, ((a2, v2), _) in lns.items():
            if a1 == 0 and a2 == 1:
                p = np.cross(fitted[k1], fitted[k2])
                if abs(p[2]) > 1e-9:
                    init_X.append(np.array([v1, v2, 0.0]))
                    init_x.append(p[:2] / p[2])
    if len(init_X) < 4:
        raise ValueError("need >= 4 points (3D observations + floor line intersections) to initialise")
    init_X, init_x = np.array(init_X, float), np.array(init_x, float)
    X_obs = np.array([known3d[k] for k in obs]) if obs else np.zeros((0, 3))
    x_obs = np.array(list(obs.values())) if obs else np.zeros((0, 2))

    def unpack(p, wide=False):
        px, py = (float(p[8]), float(p[9])) if fit_centre else (cx, cy)
        return Camera(float(np.exp(p[0])), px, py, p[1:4].copy(), p[4:7].copy(), float(p[7]) if fit_k1 else 0.0,
                      float(p[-1]) if wide else 0.0)

    def residuals(p, wide=False):
        cam = unpack(p, wide)
        r = []
        if len(X_obs):
            r.append((cam.project(X_obs) - x_obs).ravel())
        if lns:
            Hfp = cam.floor_homography()
            for (axis, value), pts in lns.values():
                q = np.array([[value, 0, 1], [value, 10, 1]] if axis == 0 else [[0, value, 1], [10, value, 1]], float)
                a, b = (Hfp @ q.T).T
                ln = np.cross(a, b)
                ln /= np.hypot(ln[0], ln[1])
                und = cam.undistort(pts)
                r.append(np.hstack([und, np.ones((len(und), 1))]) @ ln)
        if fit_k1:
            r.append(np.array([p[7] * (5.0 if wide else 20.0)]))  # weak prior: k1 ~ 0 (k1 = 0.1 costs 2 px)
        if fit_centre:                              # ... and the principal point ~ center (200 px costs 2 px)
            r.append((p[8:10] - [cx, cy]) * 0.01)
        if wide:                                    # k2 ~ 0, but enough of it that the model never folds back
            r.append(np.array([p[-1] * 10.0, 300.0 * max(0.0, 0.46 * p[7] ** 2 - p[-1])]))
        return np.concatenate(r)

    best, best_x = None, None
    for g in f_guesses:
        f = g * width_px
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        flag = cv2.SOLVEPNP_ITERATIVE if len(init_X) >= 6 else cv2.SOLVEPNP_SQPNP
        try:
            ok, rvec, tvec = cv2.solvePnP(init_X, init_x, K, None, flags=flag)
        except cv2.error:              # degenerate configuration (e.g. one small tag)
            continue
        if not ok:
            continue
        p0 = np.concatenate([[np.log(f)], rvec.ravel(), tvec.ravel(), [0.0] if fit_k1 else []])
        # A view cut from the top or bottom of the picture puts the principal point far from its middle.
        for dy in ((0.0, 0.2, -0.2) if fit_centre else (None,)):
            start = p0 if dy is None else np.concatenate([p0, [cx, cy + dy * width_px * 0.5]])
            sol = least_squares(residuals, start, loss="soft_l1", f_scale=3.0)
            res = residuals(sol.x)[:-n_prior] if n_prior else residuals(sol.x)
            rms = float(np.sqrt(np.mean(res ** 2)))
            cam = unpack(sol.x)
            in_front = (cv2.Rodrigues(cam.rvec)[0] @ init_X.T + cam.tvec.reshape(3, 1))[2].min() > 0
            if in_front and plausible(cam) and abs(cam.k1) < 0.5 and (best is None or rms < best[1]):
                best, best_x = (cam, rms), sol.x
    if best is None:
        raise ValueError("camera fit failed (no plausible solution; add non-collinear observations)")
    if fit_k1 and len(obs) >= 8 and _folded(best[0], known3d, (cx, cy), width_px) > 0.005:
        sol = least_squares(residuals, np.append(best_x, 0.46 * best[0].k1 ** 2), loss="soft_l1", f_scale=3.0, args=(True,))
        res = residuals(sol.x, True)[:-(n_prior + 2)]
        wide, rms = unpack(sol.x, True), float(np.sqrt(np.mean(res ** 2)))
        in_front = (cv2.Rodrigues(wide.rvec)[0] @ init_X.T + wide.tvec.reshape(3, 1))[2].min() > 0
        if in_front and plausible(wide) and abs(wide.k1) < 0.7 and rms <= best[1] + 0.5:
            return wide, rms
    return best


def _folded(cam: Camera, known3d: dict[str, np.ndarray], centre: tuple[float, float], width_px: float) -> float:
    """Share of the field floor in the view (`width_px` wide, `centre` in its middle) that the lens model cannot
    describe: it has turned back on itself there, so pixels cannot be mapped to the floor."""
    lo, hi = np.array(list(known3d.values()))[:, :2].min(axis=0), np.array(list(known3d.values()))[:, :2].max(axis=0)
    floor = np.array([(x, y, 0.0) for x in np.linspace(lo[0], hi[0], 40) for y in np.linspace(lo[1], hi[1], 20)])
    c = floor @ cv2.Rodrigues(cam.rvec)[0].T + np.asarray(cam.tvec).reshape(3)
    px = cam.project(floor)
    seen = (c[:, 2] > 0.5) & (np.abs(px[:, 0] - centre[0]) < width_px / 2) & (px[:, 1] > 0) & (px[:, 1] < 2 * centre[1])
    beyond = np.hypot(c[:, 0], c[:, 1]) / np.maximum(c[:, 2], 1e-6) > 0.98 * cam.fold_radius()
    return float((seen & beyond).sum() / max(1, seen.sum()))


def plausible(cam: Camera, min_height: float = 2.0, max_height: float = 40.0, max_dist: float = 80.0) -> bool:
    """Broadcast cameras sit above the floor, off the carpet and within an arena's distance; this
    rejects degenerate fits (e.g. collinear tags) that reach a low residual anyway."""
    x, y, z = cam.position()
    over_carpet = 0.0 < x < 17.6 and 0.0 < y < 8.1       # broadcast cameras are never above the carpet
    return min_height <= z <= max_height and np.hypot(x - 8.5, y - 4.0) <= max_dist and not over_carpet


def _fit_img_line(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    n = np.array([-vt[0, 1], vt[0, 0]])
    return np.array([n[0], n[1], -n @ c])
