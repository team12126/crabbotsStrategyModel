"""Tag search by appearance and the principal-point fit, on a rendered view of the field's tags."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from frctrack.calibration.camera import Camera, _quat_to_R, fit_camera, tag_points
from frctrack.calibration.tag_search import _ORDER, _SRC, _template, refine, search_tags
from frctrack.calibration.field import load_field

REGION = np.array([[0, 0], [1280, 0], [1280, 480], [0, 480]], float)
CONFIG = Path(__file__).resolve().parents[1] / "config"


def look_at(pos, target, f=1000.0, k1=0.0) -> Camera:
    """Camera at `pos` looking at `target` (z up)."""
    fwd = np.subtract(target, pos).astype(float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.vstack([right, np.cross(fwd, right), fwd])
    return Camera(f, 640.0, 360.0, cv2.Rodrigues(R)[0].ravel(), -R @ np.asarray(pos, float), k1)


@pytest.fixture(scope="module")
def field():
    return load_field(CONFIG, 2026, "fields/2026.yaml")


def _camera(cy=400.0) -> Camera:
    """A wide broadcast camera whose view is the top of a taller picture: principal point low in it."""
    c = look_at([8.3, -6.0, 3.7], [8.3, 6.0, 0.0], f=880, k1=-0.2)
    return Camera(c.f, 640.0, cy, c.rvec, c.tvec, c.k1)


def _render(cam: Camera, tags: dict) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Grey image with every tag that faces the camera painted where the camera sees it."""
    up = 4
    img = np.full((480 * up, 1280 * up), 90, np.uint8)
    pts, seen = tag_points(tags), {}
    for tid, pose in tags.items():
        centre = np.array(pose[:3], float)
        view = cam.position() - centre
        if (_quat_to_R(*pose[3:]) @ [1.0, 0, 0]) @ view / np.linalg.norm(view) < 0.2:
            continue
        corners = np.stack([pts[f"tag{tid}_{k}"] for k in ("bl", "br", "tr", "tl")])
        quad = cam.project(centre + (corners - centre) * 1.25)
        px = cam.project(centre[None])[0]
        if not (20 < px[0] < 1260 and 20 < px[1] < 460):
            continue
        H = cv2.getPerspectiveTransform(_SRC, (quad[_ORDER] * up).astype(np.float32))
        tag = cv2.warpPerspective(_template(tid), H, (1280 * up, 480 * up))
        mask = cv2.warpPerspective(np.full((200, 200), 255, np.uint8), H, (1280 * up, 480 * up))
        img[mask > 127] = tag[mask > 127]
        seen[tid] = px
    img = cv2.resize(img, (1280, 480), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), seen


def _floor_error(cam: Camera, true: Camera, field) -> float:
    g = np.array([[x, y] for x in np.linspace(0.3, field.length - 0.3, 12) for y in np.linspace(0.3, field.width - 0.3, 6)])
    return float(np.linalg.norm(cam.pixel_to_floor(true.floor_to_pixel(g)) - g, axis=1).max())


def test_principal_point_is_solved_for_a_cut_view(field):
    true = _camera()
    seen = _render(true, field.apriltags)[1]
    obs = {f"tag{t}": px.tolist() for t, px in seen.items()}
    centred = fit_camera(obs, field.points3d, {}, (640.0, 240.0))[0]
    solved = fit_camera(obs, field.points3d, {}, (640.0, 240.0), fit_centre=True)[0]
    assert abs(solved.cy - 400.0) < 15
    # worst over the field, the far corners included (a pixel there is more than 10 cm of floor)
    assert _floor_error(solved, true, field) < 0.2
    assert _floor_error(centred, true, field) > 3 * _floor_error(solved, true, field)


def test_tags_are_found_and_the_camera_refitted_from_a_wrong_one(field):
    true = _camera()
    image, seen = _render(true, field.apriltags)
    assert len(seen) >= 12 and any(field.apriltags[t][0] < 0.1 for t in seen)       # end-wall tags included
    start = fit_camera({f"tag{t}": px.tolist() for t, px in seen.items() if 3 < field.apriltags[t][0] < 13},
                       field.points3d, {}, (640.0, 240.0))[0]          # as marked from the middle of the field
    found = search_tags(image, start, field.apriltags, REGION)
    assert len(found) >= 10
    assert max(np.linalg.norm(m.centre - seen[m.tag_id]) for m in found) < 2.0
    cam, rms, used = refine(image, start, field.apriltags, field.points3d, REGION)
    assert rms < 1.0 and len(used) >= 10
    assert _floor_error(cam, true, field) < 0.2
    assert _floor_error(start, true, field) > 3 * _floor_error(cam, true, field)


def test_no_refit_without_tags(field):
    blank = np.full((480, 1280, 3), 90, np.uint8)
    assert refine(blank, _camera(), field.apriltags, field.points3d, REGION) is None
