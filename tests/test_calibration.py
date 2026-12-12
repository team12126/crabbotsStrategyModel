from pathlib import Path

import cv2
import numpy as np
import pytest

from frctrack.calibration.camera import Camera, FloorMap, fit_camera, tag_points
from frctrack.calibration.field import load_field
from frctrack.calibration.homography import apply, parse_line

CONFIG = Path(__file__).resolve().parents[1] / "config"


def look_at(pos, target, f=1000.0, k1=0.0) -> Camera:
    """Camera at `pos` looking at `target` (z up), 1280x720 image."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])          # world -> camera
    rvec, _ = cv2.Rodrigues(R)
    return Camera(f, 640.0, 360.0, rvec.ravel(), -R @ pos, k1)


@pytest.fixture(scope="module")
def field():
    return load_field(CONFIG, 2026, "fields/2026.yaml")


def test_field_config(field):
    assert field.length == pytest.approx(16.541) and field.width == pytest.approx(8.069)
    assert len(field.apriltags) == 32
    assert field.contains(np.array([8.0, 4.0])) and not field.contains(np.array([-1.0, 4.0]))
    assert field.own_half(2.0, "blue") and field.own_half(14.0, "red")
    assert field.in_zone(np.array([2.0, 4.0]), "blue", "scoring")


def test_tag_corners_are_square_and_face_out(field):
    pts = tag_points({7: field.apriltags[7]})
    c = pts["tag7"]
    corners = np.array([pts[f"tag7_{k}"] for k in ("bl", "br", "tr", "tl")])
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    assert np.allclose(sides, 0.1651, atol=1e-6)
    assert np.allclose(corners.mean(axis=0), c)
    # Tag 7 faces +x (yaw 0): seen from +x, "br" is to the viewer's right, i.e. at larger y.
    assert pts["tag7_br"][1] > pts["tag7_bl"][1] and pts["tag7_tl"][2] > pts["tag7_bl"][2]


def test_parse_line():
    assert parse_line("x=8.27") == (0, 8.27) and parse_line("y=0") == (1, 0.0)
    with pytest.raises(ValueError):
        parse_line("z=1")


@pytest.mark.parametrize("k1", [0.0, -0.08])
def test_fit_recovers_floor_mapping(field, k1):
    true = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050, k1=k1)
    names = [f"tag{t}_{c}" for t in (5, 8, 18, 27, 17, 6) for c in ("bl", "br", "tr", "tl")]
    P3 = field.points3d
    rng = np.random.default_rng(0)
    obs = {n: (true.project(P3[n][None])[0] + rng.normal(0, 0.3, 2)).tolist() for n in names}
    cam, rms = fit_camera(obs, P3, {}, (640.0, 360.0))
    assert rms < 1.0
    grid = np.array([[x, y] for x in np.linspace(1, 15.5, 8) for y in np.linspace(0.5, 7.5, 6)])
    px = true.floor_to_pixel(grid)
    err = np.linalg.norm(FloorMap(cam).to_field(px) - grid, axis=1)
    assert np.median(err) < 0.05 and err.max() < 0.25


def test_floor_map_roundtrip_and_registration():
    cam = look_at([8.0, -8.0, 6.0], [8.0, 4.0, 0.0], k1=-0.05)
    M = np.array([[0.8, 0.02, 30.0], [-0.01, 0.82, 20.0], [0, 0, 1.0]])   # frame -> reference
    fm = FloorMap(cam, M)
    xy = np.array([[3.0, 2.0], [12.0, 6.5], [8.27, 4.0]])
    assert np.allclose(fm.to_field(fm.to_pixel(xy)), xy, atol=1e-3)
    z, R = fm.measurement(fm.to_pixel(xy[:1])[0], sigma_px=4.0)
    assert np.allclose(z, xy[0], atol=1e-3)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_far_points_have_larger_measurement_noise():
    fm = FloorMap(look_at([8.0, -8.0, 5.0], [8.0, 4.0, 0.0]))
    near = fm.measurement(fm.to_pixel(np.array([[8.0, 0.5]]))[0], 4.0)[1]
    far = fm.measurement(fm.to_pixel(np.array([[8.0, 7.5]]))[0], 4.0)[1]
    assert np.trace(far) > 3 * np.trace(near)


def test_apply_homography():
    H = np.array([[2.0, 0, 1], [0, 2.0, -1], [0, 0, 1]])
    assert np.allclose(apply(H, [[1, 1], [0, 0]]), [[3, 1], [1, -1]])


def test_obstacles(field):
    assert field.in_obstacle(np.array([4.6, 4.03]), shrink=0.15)        # blue hub centre
    assert not field.in_obstacle(np.array([3.9, 4.03]), shrink=0.15)    # just outside
    assert not field.in_obstacle(np.array([8.0, 4.0]))


def test_envelope_ratio_separates_robots_from_tall_structures():
    from frctrack.run import envelope_ratio

    fm = FloorMap(look_at([8.0, -9.0, 5.0], [8.0, 4.0, 0.0]))
    z = np.array([6.0, 3.0])
    g = fm.to_pixel(z[None])[0]

    def box_for(height, depth):
        u = (z - fm.cam.position()[:2]) / np.linalg.norm(z - fm.cam.position()[:2])
        top = min(fm.point_to_pixel([*(z + s * u), height])[0, 1] for s in np.linspace(0, depth, 5))
        return np.array([g[0] - 30, top, g[0] + 30, g[1]])

    assert envelope_ratio(fm, g, box_for(0.9, 0.9), z) < 1.0          # a typical robot
    assert envelope_ratio(fm, g, box_for(3.0, 1.2), z) > 1.7          # a 3 m structure


def test_leave_one_out_error_is_small_for_a_consistent_reference(field):
    from frctrack.calibration.reference import Reference
    from frctrack.eval.calibration import loo_errors, summarize

    true = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050)
    P3 = field.points3d
    names = [f"tag{t}_{c}" for t in (5, 8, 18, 27, 17, 6) for c in ("bl", "br", "tr", "tl")]
    pts = {n: true.project(P3[n][None])[0].tolist() for n in names}
    reg = np.array([[0, 0], [1280, 0], [1280, 720], [0, 720]], float)
    rows = loo_errors(Reference("synthetic", np.zeros((720, 1280, 3), np.uint8), true, 0.0, reg, pts, {}), P3)
    assert len(rows) == 6
    assert summarize(rows)["p90_m"] < 0.02


def test_keypoint_labels_only_tags_facing_the_camera(field):
    from frctrack.calibration.camera import FloorMap
    from frctrack.calibration.keypoints import fit_from_keypoints, frame_keypoints
    from frctrack.calibration.reference import FrameCalibration, Reference

    cam = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050)
    reg = np.array([[0, 0], [1280, 0], [1280, 720], [0, 720]], float)
    ref = Reference("synthetic", np.zeros((720, 1280, 3), np.uint8), cam, 0.0, reg, {}, {})
    kp = frame_keypoints(FrameCalibration(FloorMap(cam), ref), field, (1280, 720))
    yaw = {i: round(np.degrees(2 * np.arctan2(p[6], p[3]))) % 360 for i, p in field.apriltags.items()}
    tags = {int(k[3:]) for k in kp if k.startswith("tag")}
    assert tags and all(yaw[i] != 90 for i in tags)                 # +y-facing tags face away from a -y camera
    assert any(yaw[i] == 270 for i in tags) and "center_y0" in kp
    pts = {k: np.array(v) for k, v in kp.items()}
    cam2, rms, region, used = fit_from_keypoints(pts, field, (1280, 720))
    assert rms < 1.0 and np.linalg.norm(cam2.position() - cam.position()) < 0.2


def test_robot_centre_moves_away_from_the_camera():
    from frctrack.run import robot_centre

    cam = np.array([8.0, -9.0])
    assert np.allclose(robot_centre(np.array([8.0, 3.0]), cam, 0.4), [8.0, 3.4])
    z = np.array([2.0, 2.0])
    c = robot_centre(z, cam, 0.4)
    assert np.isclose(np.linalg.norm(c - z), 0.4)
    assert np.isclose(np.linalg.norm(c - cam), np.linalg.norm(z - cam) + 0.4)


def test_main_view_bottom_is_the_panel_seam_below_the_field_points():
    from frctrack.calibration.keypoints import main_view_bottom

    rng = np.random.default_rng(0)
    img = np.full((720, 1280, 3), 90, np.uint8)
    img += rng.integers(0, 8, img.shape, dtype=np.uint8)            # texture, no steps
    img[470:] = 200                                                  # inset panels below the main view
    assert main_view_bottom(img, 350.0) == pytest.approx(470, abs=2)
    assert main_view_bottom(img, 600.0) is None                      # field points below: a full-frame view
    img[496:] = 60                                                   # a border strip, then the panels
    assert main_view_bottom(img, 350.0) == pytest.approx(470, abs=2)
    img[470:] = 90
    assert main_view_bottom(img, 350.0) is None                      # no seam to read


def _banner_frame(seed=0):
    """A broadcast frame whose main view runs down to a plain dark banner over a bar with the scores."""
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), 90, np.uint8)
    img += rng.integers(0, 8, img.shape, dtype=np.uint8)            # field: texture, no steps
    img[551:600] = 30                                                # banner (the match name), plain and dark
    img[600:, :640] = (200, 90, 30)                                  # the bar: blue and red blocks
    img[600:, 640:] = (40, 40, 200)
    return img


def test_score_bar_top_is_the_banner_not_the_foot_of_the_near_wall():
    from frctrack.calibration.keypoints import main_view_bottom, score_bar_top

    img = _banner_frame()
    assert score_bar_top(img, 350.0) == pytest.approx(551, abs=2)
    img[500:551, :900] -= 40                                         # the near wall's foot: a step over most of the width
    assert main_view_bottom(img, 350.0) == pytest.approx(500, abs=2)             # which the plain seam rule takes for a seam
    assert main_view_bottom(img, 350.0, min_frac=0.9, rows=(354, 530)) is None   # but it is not an unmistakable one
    assert score_bar_top(img, 350.0) == pytest.approx(551, abs=2)
    assert score_bar_top(img, 560.0) is None                         # a field point inside the banner: not a banner
    plain = np.full((720, 1280, 3), 90, np.uint8)
    plain += np.random.default_rng(1).integers(0, 8, plain.shape, dtype=np.uint8)
    assert score_bar_top(plain, 350.0) is None                       # a frame without one
    textured = _banner_frame()
    textured[551:600] = np.random.default_rng(2).integers(0, 110, textured[551:600].shape, dtype=np.uint8)
    assert score_bar_top(textured, 350.0) is None                    # a busy band is not a banner


def test_a_banner_ends_the_view_at_the_banner_unless_another_cameras_panel_comes_first(field):
    from frctrack.calibration.keypoints import fit_from_keypoints

    cam = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050)
    pts = seen_points(field, cam)
    img = _banner_frame()
    img[500:551, :900] -= 40                                         # an edge inside the main view
    got = fit_from_keypoints(pts, field, (1280, 720), img)
    assert got is not None and got[2][2][1] == pytest.approx(551, abs=2)       # region polygon: down to the banner
    low = int(max(p[1] for p in pts.values()))
    img = _banner_frame()
    img[low + 20:551] = (60, 160, 60)                                # a panel of another camera right under the field
    got = fit_from_keypoints(pts, field, (1280, 720), img)
    assert got is not None and got[2][2][1] == pytest.approx(low + 20, abs=2)


def _stripes(seed):
    """A frame of vertical structure (columns of different brightness), the same all the way down."""
    cols = np.random.default_rng(seed).integers(40, 200, (1, 1280, 1)).astype(np.uint8)
    return np.repeat(np.repeat(cols, 720, axis=0), 3, axis=2)


def test_continuity_across_is_low_where_two_pictures_meet_and_high_where_one_goes_on():
    from frctrack.calibration.keypoints import continuity_across

    one = _stripes(0)
    assert continuity_across(one, 450) > 0.9
    two = one.copy()
    two[450:] = _stripes(1)[450:]                                    # another camera's picture below row 450
    assert abs(continuity_across(two, 450)) < 0.2
    assert continuity_across(two, 2) == 0.0                          # too near the edge to judge


def test_a_guessed_view_bottom_is_not_used_where_the_picture_goes_on(field):
    from frctrack.calibration.keypoints import fit_from_keypoints

    cam = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050)
    pts = seen_points(field, cam)
    low = max(p[1] for p in pts.values())
    guess = low + 0.05 * 720
    one = _stripes(0)
    got = fit_from_keypoints(pts, field, (1280, 720), one)
    assert got is not None and got[2][2][1] == 720                   # the view is the whole frame
    two = one.copy()
    two[int(guess):] = _stripes(1)[int(guess):]                      # a panel of another camera below the guess
    got = fit_from_keypoints(pts, field, (1280, 720), two)
    assert got is not None and got[2][2][1] in (720, pytest.approx(guess, abs=1))      # then it is a candidate again


def seen_points(field, cam, noise=0.5, seed=0):
    from frctrack.calibration.keypoints import season_points

    rng = np.random.default_rng(seed)
    out = {}
    for name, X in season_points(field).items():
        p = cam.project(X[None])[0]
        if 0 <= p[0] < 1280 and 0 <= p[1] < 720:
            out[name] = p + rng.normal(0, noise, 2)
    return out


def test_wrong_and_end_swapped_points_do_not_sink_the_set_up(field):
    from frctrack.calibration.keypoints import fit_from_keypoints, season_points, twins

    cam = look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0], f=1050)
    pts = seen_points(field, cam)
    names = sorted(pts)
    tw = twins(season_points(field), field.length, field.width)
    assert len(names) >= 14 and all(tw[tw[n]] == n for n in names)
    bad = dict(pts)
    for n in names[:3]:
        bad[n] = bad[n] + [150.0, -90.0]                        # wild predictions
    swapped = [n for n in names[3:] if tw[n] in names[3:] and n < tw[n]][:3]
    assert len(swapped) == 3
    for n in swapped:                                           # each named as its twin at the other end
        bad[n], bad[tw[n]] = pts[tw[n]], pts[n]
    cam2, rms, region, used = fit_from_keypoints(bad, field, (1280, 720))
    assert rms < 1.5 and np.linalg.norm(cam2.position() - cam.position()) < 0.4
    assert all(n not in used or np.linalg.norm(used[n] - pts[n]) < 5 for n in names if n in pts)


def test_a_camera_that_is_not_beside_the_field_is_refused(field):
    from frctrack.calibration.keypoints import main_camera

    assert main_camera(look_at([8.3, -9.0, 5.0], [8.3, 4.0, 0.0]), field)
    assert main_camera(look_at([9.5, 25.0, 9.0], [8.3, 4.0, 0.0]), field)
    assert not main_camera(look_at([-8.0, 70.0, 20.0], [8.3, 4.0, 0.0]), field)
    assert not main_camera(look_at([22.0, -6.0, 5.0], [8.3, 4.0, 0.0]), field)


def test_a_wide_lens_can_be_mapped_back_out_to_the_corners(field):
    from frctrack.calibration.keypoints import season_points

    true = look_at([8.3, -3.5, 4.0], [8.3, 4.0, 0.0], f=640)
    true.k1, true.k2 = -0.28, 0.07
    known = season_points(field)
    obs = {n: (true.project(X[None])[0]).tolist() for n, X in known.items()
           if 0 <= true.project(X[None])[0][0] < 1280 and 0 <= true.project(X[None])[0][1] < 720}
    cam, rms = fit_camera(obs, known, {}, (640.0, 360.0))
    assert rms < 1.0 and cam.fold_radius() > 2.0
    xy = np.array([[x, y] for x in np.linspace(1, 15.5, 12) for y in np.linspace(0.5, 7.5, 6)])
    px = true.floor_to_pixel(xy)
    inside = (px[:, 0] >= 0) & (px[:, 0] < 1280) & (px[:, 1] >= 0) & (px[:, 1] < 720)
    assert inside.sum() > 30
    assert np.abs(cam.pixel_to_floor(px[inside]) - xy[inside]).max() < 0.15


class _Video:
    duration_s = 200.0

    def __init__(self, view):
        self.view = view

    def frame_at(self, t):
        return type("F", (), {"image": self.view(t)})


def test_a_view_that_switches_cameras_is_not_steady():
    from frctrack.calibration.keypoints import steady_view

    scenes = [cv2.resize(np.random.default_rng(i).integers(0, 255, (9, 16, 3)).astype(np.uint8), (1280, 720))
              for i in range(40)]

    def fixed(t):                           # one scene, something small driving across it
        image = scenes[0].copy()
        cv2.circle(image, (int(100 + 5 * t), 300), 40, (0, 0, 255), -1)
        return image

    assert steady_view(_Video(fixed), 60.0)
    assert not steady_view(_Video(lambda t: scenes[int(t / 5) % 40]), 60.0)
