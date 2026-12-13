"""Unit tests for Phase 2 modules: analytics.py and belt_speed.py."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from analytics import ObjectAnalytics, PhysicalCalibrator, segments_intersect
from belt_speed import BeltSpeedEstimator
from config import BeltConfig, CalibrationConfig, CountingLineConfig, SpeedConfig
from detector_tracker import TrackedObject


def _make_obj(track_id: int, cx: float, cy: float, w: int = 40, h: int = 40) -> TrackedObject:
    x1 = int(round(cx - w / 2))
    y1 = int(round(cy - h / 2))
    return TrackedObject(
        track_id=track_id,
        bbox=(x1, y1, x1 + w, y1 + h),
        centroid=(cx, cy),
        class_id=0,
        class_name="box",
        confidence=0.9,
    )


def _make_textured_belt(height: int, width: int, seed: int = 42) -> np.ndarray:
    """Generate a synthetic textured conveyor belt image with crisp trackable features."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 65, dtype=np.uint8)
    for _ in range(350):
        x = int(rng.integers(5, width - 5))
        y = int(rng.integers(5, height - 5))
        r = int(rng.integers(2, 5))
        val = int(rng.integers(120, 240))
        cv2.circle(img, (x, y), r, (val, val, val), -1)
    # Periodic belt slats/ribs
    for x in range(0, width, 45):
        cv2.line(img, (x, 0), (x, height), (95, 95, 95), 2)
    return img


# ---------------------------------------------------------------------------
# Calibration tests
# ---------------------------------------------------------------------------


def test_two_point_and_scale_calibration() -> None:
    cfg = CalibrationConfig(
        mode="two_point",
        point_a=(100.0, 200.0),
        point_b=(400.0, 200.0),
        known_distance_meters=1.5,
    )
    cal = PhysicalCalibrator(cfg)
    assert cal.is_ready
    assert cal.pixels_per_meter == pytest.approx(200.0)
    assert cal.distance_meters((0.0, 0.0), (100.0, 0.0)) == pytest.approx(0.5)
    assert cal.to_world_meters((200.0, 400.0)) == pytest.approx((1.0, 2.0))

    cal.calibrate_scale(500.0)
    assert cal.mode == "scale"
    assert cal.distance_meters((0.0, 0.0), (250.0, 0.0)) == pytest.approx(0.5)


def test_uncalibrated_behavior() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="two_point"))
    assert not cal.is_ready
    with pytest.raises(RuntimeError):
        cal.to_world_meters((10.0, 20.0))


def test_homography_calibration_and_directional_scale() -> None:
    # Perspective trapezoid in image pixels mapped to a 2.0m x 1.0m belt plane
    img_pts = ((200.0, 100.0), (600.0, 100.0), (750.0, 400.0), (50.0, 400.0))
    world_pts = ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0))
    cal = PhysicalCalibrator(
        CalibrationConfig(
            mode="homography",
            image_points=img_pts,
            world_points_meters=world_pts,
        )
    )
    assert cal.is_ready
    assert cal.homography_matrix is not None

    # Corners should map back accurately to world meters
    for ip, wp in zip(img_pts, world_pts):
        wx, wy = cal.to_world_meters(ip)
        assert wx == pytest.approx(wp[0], abs=1e-4)
        assert wy == pytest.approx(wp[1], abs=1e-4)

    # Top edge is 400px = 2.0m, bottom edge is 700px = 2.0m
    assert cal.distance_meters(img_pts[0], img_pts[1]) == pytest.approx(2.0, abs=1e-4)
    assert cal.distance_meters(img_pts[3], img_pts[2]) == pytest.approx(2.0, abs=1e-4)

    # Horizontal belt direction in image at center maps to +X world direction
    dx, dy = cal.belt_world_direction((400.0, 250.0), (1.0, 0.0))
    assert dx == pytest.approx(1.0, abs=1e-3)
    assert dy == pytest.approx(0.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Line crossing & object speed tests
# ---------------------------------------------------------------------------


def test_segments_intersect_edge_cases() -> None:
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (4, 0), (5, -1), (5, 1))
    assert segments_intersect((0, 0), (5, 0), (5, -2), (5, 2))  # Endpoint on line


def test_line_crossing_unidirectional_once_per_id_and_occlusion() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.1), end=(0.5, 0.9), bidirectional=False),
        belt=BeltConfig(direction=(1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (200, 100)  # Line at x = 100

    # Object 1 moves forward (left->right) across x=100; Object 2 moves backward (right->left)
    analytics.update([_make_obj(1, 80, 50), _make_obj(2, 120, 50)], 0.0, frame_size)
    res = analytics.update([_make_obj(1, 115, 50), _make_obj(2, 85, 50)], 0.1, frame_size)
    assert res.total_count == 1
    assert res.newly_counted_ids == [1]

    # Object 1 jitters back and forth across the line: must NOT be counted again
    analytics.update([_make_obj(1, 90, 50)], 0.2, frame_size)
    res2 = analytics.update([_make_obj(1, 120, 50)], 0.3, frame_size)
    assert res2.total_count == 1
    assert res2.newly_counted_ids == []

    # Object 3 appears before the line, disappears (occlusion) for 3 frames, reappears past the line
    analytics.update([_make_obj(3, 85, 50)], 0.4, frame_size)
    analytics.update([], 0.5, frame_size)
    analytics.update([], 0.6, frame_size)
    res3 = analytics.update([_make_obj(3, 125, 50)], 0.7, frame_size)
    assert res3.total_count == 2
    assert res3.newly_counted_ids == [3]


def test_line_crossing_bidirectional() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=100.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0), bidirectional=True),
        belt=BeltConfig(direction=(1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (200, 100)
    analytics.update([_make_obj(10, 120, 50)], 0.0, frame_size)
    res = analytics.update([_make_obj(10, 80, 50)], 0.1, frame_size)
    assert res.total_count == 1
    assert res.newly_counted_ids == [10]


def test_object_speed_actual_timestamps_variable_dt() -> None:
    # 200 px/m; object moves at constant 0.60 m/s -> 120 px/s
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(),
        belt=BeltConfig(),
        speed=SpeedConfig(window_seconds=0.30, min_window_seconds=0.05, min_samples=3, ema_alpha=1.0),
    )
    frame_size = (800, 200)

    # Deliberately uneven timestamps (non-constant FPS)
    timestamps = [0.00, 0.03, 0.11, 0.14, 0.25, 0.30]
    last_speed = None
    for t in timestamps:
        x = 50.0 + 120.0 * t
        res = analytics.update([_make_obj(1, x, 100.0)], t, frame_size)
        last_speed = res.object_speeds_mps[1]

    assert last_speed is not None
    assert last_speed == pytest.approx(0.60, rel=1e-3)


def test_object_speed_long_occlusion_resets_stale_window() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(),
        belt=BeltConfig(),
        speed=SpeedConfig(window_seconds=0.30, min_window_seconds=0.05, min_samples=3, ema_alpha=1.0),
    )
    frame_size = (800, 200)

    for t in (0.0, 0.1, 0.2):
        analytics.update([_make_obj(1, 50.0 + 100.0 * t, 100.0)], t, frame_size)

    # Gap of 1.0s (> window_seconds=0.30) clears stale samples; speed unavailable until min_samples
    res_reappear = analytics.update([_make_obj(1, 300.0, 100.0)], 1.2, frame_size)
    assert res_reappear.object_speeds_mps[1] is None


# ---------------------------------------------------------------------------
# Optical flow belt speed tests
# ---------------------------------------------------------------------------


def test_belt_speed_textured_belt_and_object_masking() -> None:
    height, width = 240, 480
    belt_texture = _make_textured_belt(height, width * 2, seed=7)

    # Calibration: 200 px/m. True belt speed: 0.50 m/s = 100 px/s -> 4 px per 0.04s frame
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    belt_cfg = BeltConfig(
        roi=(0.05, 0.10, 0.95, 0.90),
        direction=(1.0, 0.0),
        ema_alpha=0.5,
        min_valid_features=12,
    )
    estimator = BeltSpeedEstimator(belt_cfg, cal)

    dt = 0.04
    speed_est = None
    for i in range(12):
        shift = i * 4  # Belt moves right by 4 px/frame -> shift crop left
        crop_start = 300 - shift
        frame = belt_texture[:, crop_start : crop_start + width].copy()

        # Draw a distracting textured foreground object moving OPPOSITE (left at 12 px/frame)
        obj_x1 = max(20, 320 - i * 12)
        obj_x2 = obj_x1 + 90
        cv2.rectangle(frame, (obj_x1, 60), (obj_x2, 180), (220, 220, 220), -1)
        for dx in range(10, 85, 15):
            cv2.circle(frame, (obj_x1 + dx, 120), 4, (20, 20, 20), -1)

        res = estimator.update(frame, timestamp=i * dt, object_bboxes=[(obj_x1, 60, obj_x2, 180)])
        if i == 0:
            assert not res.available
            assert res.reason == "initializing"
        else:
            assert res.available, f"Frame {i} unavailable: {res.reason}"
            assert res.signed_velocity_mps is not None and res.signed_velocity_mps > 0.0
            speed_est = res.speed_mps

    assert speed_est is not None
    assert speed_est == pytest.approx(0.50, abs=0.05)


def test_belt_speed_stopped_vs_low_texture() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    belt_cfg = BeltConfig(roi=(0.1, 0.1, 0.9, 0.9), min_valid_features=12)

    # 1. Stopped textured belt should report available=True and ~0.0 m/s
    static_belt = _make_textured_belt(240, 320, seed=11)
    est_static = BeltSpeedEstimator(belt_cfg, cal)
    est_static.update(static_belt, 0.0)
    res_static = est_static.update(static_belt, 0.05)
    assert res_static.available
    assert res_static.speed_mps == pytest.approx(0.0, abs=1e-3)

    # 2. Featureless uniform belt should report available=False (low texture)
    blank_belt = np.full((240, 320, 3), 120, dtype=np.uint8)
    est_blank = BeltSpeedEstimator(belt_cfg, cal)
    res1 = est_blank.update(blank_belt, 0.0)
    res2 = est_blank.update(blank_belt, 0.05)
    assert not res1.available
    assert res1.speed_mps is None
    assert res1.reason == "insufficient_texture"
    assert not res2.available
    assert res2.speed_mps is None
    assert res2.reason == "insufficient_texture"


def test_belt_speed_perspective_homography_directional_scale() -> None:
    # Build a world-space belt texture (100 px/m => 4.0m x 2.0m = 400 x 200 px)
    world_tex = _make_textured_belt(200, 400, seed=99)

    # Define a tilted camera homography mapping world meters -> image pixels (320x240)
    # World rectangle (0..2.0m, 0..1.0m) -> perspective trapezoid in 320x240 image
    world_quad = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    img_quad = np.array([[70.0, 40.0], [250.0, 40.0], [300.0, 210.0], [20.0, 210.0]], dtype=np.float64)
    H_world_to_img, _ = cv2.findHomography(world_quad, img_quad)
    assert H_world_to_img is not None

    cal = PhysicalCalibrator(
        CalibrationConfig(
            mode="homography",
            image_points=tuple(map(tuple, img_quad)),
            world_points_meters=tuple(map(tuple, world_quad)),
        )
    )
    belt_cfg = BeltConfig(
        roi=(0.22, 0.20, 0.78, 0.85),
        direction=(1.0, 0.0),
        ema_alpha=0.5,
        min_valid_features=12,
    )
    estimator = BeltSpeedEstimator(belt_cfg, cal)

    # Translate belt in world space at 0.80 m/s (0.04 m per 0.05s step = 4 world_tex px/step)
    dt = 0.05
    # Map world_tex pixel coords (100 px/m) -> meters -> image pixels
    T_tex_to_world = np.array([[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    speed_est = None
    for i in range(10):
        # Translate texture +x in world space by 0.04 * i meters (4 px/step in world_tex)
        M_img = H_world_to_img @ T_tex_to_world @ np.array(
            [[1.0, 0.0, 4.0 * i - 150.0], [0.0, 1.0, -50.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        warped = cv2.warpPerspective(world_tex, M_img, (320, 240))
        res = estimator.update(warped, timestamp=i * dt)
        if i >= 1:
            assert res.available, f"Frame {i} failed: {res.reason}"
            speed_est = res.speed_mps

    assert speed_est is not None
    assert speed_est == pytest.approx(0.80, abs=0.08)
