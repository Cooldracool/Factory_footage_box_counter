"""Regression tests for multi-object counting, class-wise counting, ID persistence, and belt speed reliability."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch
from ultralytics.trackers.byte_tracker import BYTETracker

from analytics import AnalyticsResult, ObjectAnalytics, PhysicalCalibrator
from belt_speed import BeltSpeedEstimator, BeltSpeedResult
from config import (
    BeltConfig,
    CalibrationConfig,
    ClassifierConfig,
    CountingLineConfig,
    DetectorConfig,
    SpeedConfig,
)
from detector_tracker import (
    AppearancePackageClassifier,
    DetectorTracker,
    TrackedObject,
)
from visualizer import Visualizer


def _make_obj(
    track_id: int,
    cx: float,
    cy: float,
    class_name: str = "box",
    confidence: float = 0.9,
) -> TrackedObject:
    x1 = int(round(cx - 20))
    y1 = int(round(cy - 20))
    return TrackedObject(
        track_id=track_id,
        bbox=(x1, y1, x1 + 40, y1 + 40),
        centroid=(cx, cy),
        class_id=0,
        class_name=class_name,
        confidence=confidence,
    )


def _make_textured_patch(height: int, width: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 80, dtype=np.uint8)
    for _ in range(300):
        x = int(rng.integers(4, width - 4))
        y = int(rng.integers(4, height - 4))
        val = int(rng.integers(140, 245))
        cv2.circle(img, (x, y), 3, (val, val, val), -1)
    return img


# ---------------------------------------------------------------------------
# 1. Multiple-object & class-wise counting
# ---------------------------------------------------------------------------


def test_multiple_objects_and_category_wise_counting() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0), bidirectional=False),
        belt=BeltConfig(direction=(1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (400, 300)  # Counting line at x = 200

    # 5 black, 3 printed, 2 white packages moving left -> right across x = 200
    specs = (
        [(i, "black_box", 60 + i * 30) for i in range(1, 6)]
        + [(i + 10, "printed_box", 50 + i * 40) for i in range(1, 4)]
        + [(i + 20, "white_box", 80 + i * 50) for i in range(1, 3)]
    )

    # Simulate 6 frames of steady belt movement (40 px/step)
    last_res = None
    for step in range(6):
        objs = [
            _make_obj(tid, 110.0 + step * 35.0, float(cy), class_name=cat, confidence=0.85)
            for tid, cat, cy in specs
        ]
        last_res = analytics.update(objs, timestamp=step * 0.1, frame_size=frame_size)

    assert last_res is not None
    assert last_res.total_count == 10
    assert last_res.category_counts == {
        "black_box": 5,
        "printed_box": 3,
        "white_box": 2,
    }
    assert sum(last_res.category_counts.values()) == last_res.total_count


def test_category_voting_stabilizes_noisy_frame_label() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=100.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (200, 100)

    # Frame 0 & 1: strong black_box; Frame 2 (at crossing): brief low-conf flicker
    analytics.update([_make_obj(1, 70, 50, "black_box", 0.90)], 0.0, frame_size)
    analytics.update([_make_obj(1, 90, 50, "black_box", 0.85)], 0.1, frame_size)
    res = analytics.update([_make_obj(1, 115, 50, "white_box", 0.25)], 0.2, frame_size)

    assert res.total_count == 1
    assert res.category_counts == {"black_box": 1}

    # Verify HUD renders category counts without error
    vis = Visualizer()
    canvas = vis.draw(
        np.zeros((240, 320, 3), dtype=np.uint8),
        [],
        res,
        BeltSpeedResult(None, None, False, 0, 0, "initializing"),
        CountingLineConfig(),
        BeltConfig(),
    )
    assert np.any(canvas != 0)


def _hsv_bgr_box(h: int, s: int, v: int, height: int = 80, width: int = 80) -> np.ndarray:
    hsv_img = np.full((height, width, 3), (h, s, v), dtype=np.uint8)
    return cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)


def test_appearance_package_classifier_and_custom_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ClassifierConfig(mode="appearance")
    clf = AppearancePackageClassifier(cfg)

    frame = np.full((200, 520, 3), 120, dtype=np.uint8)
    # Black box (20..100, 40..160)
    cv2.rectangle(frame, (20, 40), (100, 160), (20, 20, 20), -1)
    # White box (130..210, 40..160)
    cv2.rectangle(frame, (130, 40), (210, 160), (235, 235, 235), -1)
    # Brown cardboard box (240..340, 40..160) from synthetic HSV (H=17, S=125, V=185)
    frame[40:160, 240:340] = _hsv_bgr_box(17, 125, 185, 120, 100)
    # Ambiguous blue box (370..470, 40..160) -> other_box
    frame[40:160, 370:470] = _hsv_bgr_box(110, 210, 200, 120, 100)

    assert clf.classify(frame, (20, 40, 100, 160), "suitcase", 0.8) == "black_box"
    assert clf.classify(frame, (130, 40, 210, 160), "book", 0.8) == "white_box"
    assert clf.classify(frame, (240, 40, 340, 160), "box", 0.8) == "brown_box"
    assert clf.classify(frame, (370, 40, 470, 160), "box", 0.8) == "other_box"
    # Tiny box falls back to other_box rather than guessing
    assert clf.classify(frame, (0, 0, 6, 6), "box", 0.8) == "other_box"

    # Verify DetectorTracker forwards agnostic_nms and custom classifier hook
    fake_model = MagicMock()
    fake_model.names = {0: "suitcase"}
    fake_boxes = MagicMock()
    fake_boxes.__len__.return_value = 1
    fake_boxes.xyxy = torch.tensor([[20.0, 40.0, 100.0, 160.0]])
    fake_boxes.conf = torch.tensor([0.75])
    fake_boxes.cls = torch.tensor([0.0])
    fake_boxes.id = torch.tensor([4.0])
    fake_result = MagicMock()
    fake_result.boxes = fake_boxes
    fake_model.track.return_value = [fake_result]
    monkeypatch.setattr("detector_tracker.YOLO", lambda _: fake_model)

    tracker = DetectorTracker(
        DetectorConfig(device="cpu", agnostic_nms=True),
        classifier_config=cfg,
    )
    res = tracker.track(frame)
    assert res.tracked_objects[0].class_name == "black_box"
    assert fake_model.track.call_args.kwargs["agnostic_nms"] is True


# ---------------------------------------------------------------------------
# 2. ID persistence across low-confidence frames & occlusions
# ---------------------------------------------------------------------------


def test_bytetrack_id_persistence_during_low_confidence_dip() -> None:
    """Verify ByteTrack preserves track ID across low-confidence dips and brief dropouts."""

    class _DetBatch:
        def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
            self.xywh = xywh
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.conf)

        def __getitem__(self, mask: np.ndarray) -> "_DetBatch":
            return _DetBatch(self.xywh[mask], self.conf[mask], self.cls[mask])

    confs = [0.85, 0.80, 0.18, 0.16, 0.82, 0.84]  # Frames 2 & 3 dip below track_high_thresh

    # 1. With fuse_score=False, Step-3 second-stage association tracks continuously on every frame
    bt_continuous = BYTETracker(
        SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=30,
            match_thresh=0.80,
            fuse_score=False,
        )
    )
    continuous_ids = []
    for i, c in enumerate(confs):
        det = _DetBatch(
            xywh=np.array([[100.0 + i * 8.0, 100.0, 50.0, 50.0]], dtype=np.float32),
            conf=np.array([c], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
        )
        tracks = bt_continuous.update(det)
        assert len(tracks) == 1
        continuous_ids.append(int(tracks[0, 4]))
    assert len(set(continuous_ids)) == 1

    # 2. With default Ultralytics fuse_score=True, track maintains the exact same ID across the dip
    # (Ultralytics >=8.4.232 uses IoU-only in Step 3 so all 6 frames match; older 8.4.x drops & recovers)
    bt_default = BYTETracker(
        SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=30,
            match_thresh=0.80,
            fuse_score=True,
        )
    )
    recovered: list[tuple[int, int]] = []
    for i, c in enumerate(confs):
        det = _DetBatch(
            xywh=np.array([[100.0 + i * 8.0, 100.0, 50.0, 50.0]], dtype=np.float32),
            conf=np.array([c], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
        )
        tracks = bt_default.update(det)
        if len(tracks) == 1:
            recovered.append((i, int(tracks[0, 4])))
    tracked_frames = {idx for idx, _ in recovered}
    assert {0, 1, 4, 5}.issubset(tracked_frames)
    assert len(recovered) in (4, 6)
    assert len({tid for _, tid in recovered}) == 1


# ---------------------------------------------------------------------------
# 3. Belt speed reliability (stationary rail rejection, low-texture, mismatch)
# ---------------------------------------------------------------------------


def test_belt_speed_rejects_stationary_background_rails() -> None:
    height, width = 240, 480
    moving_tex = _make_textured_patch(100, width * 2, seed=21)
    rail_tex = _make_textured_patch(70, width, seed=99)

    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    # Wide ROI intentionally covers BOTH stationary top/bottom rails (140px) AND moving belt (100px)
    belt_cfg = BeltConfig(
        roi=(0.05, 0.05, 0.95, 0.95),
        direction=(1.0, 0.0),
        ema_alpha=0.5,
        min_valid_features=12,
    )
    estimator = BeltSpeedEstimator(belt_cfg, cal)

    dt = 0.04
    speed_est = None
    for i in range(10):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[0:70, :] = rail_tex
        frame[170:240, :] = rail_tex
        crop_x = 300 - i * 4  # 4 px/frame @ 25fps @ 200 px/m => 0.50 m/s
        frame[70:170, :] = moving_tex[:, crop_x : crop_x + width]

        res = estimator.update(frame, timestamp=i * dt)
        if i >= 1:
            assert res.available, f"Frame {i} unavailable: {res.reason}"
            speed_est = res.speed_mps

    assert speed_est is not None
    assert speed_est == pytest.approx(0.50, abs=0.06)


def test_belt_speed_reports_na_on_smooth_noisy_belt_and_direction_mismatch() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))

    # 1. Smooth belt with low-amplitude compression-like noise must report unavailable (not 0.01 m/s)
    rng = np.random.default_rng(7)
    est_noise = BeltSpeedEstimator(BeltConfig(min_corner_contrast_std=3.0), cal)
    for i in range(3):
        noisy_smooth = np.clip(
            120 + rng.normal(0.0, 1.0, size=(240, 320, 3)), 0, 255
        ).astype(np.uint8)
        res = est_noise.update(noisy_smooth, timestamp=i * 0.04)
        assert not res.available
        assert res.speed_mps is None

    # 2. Belt moving vertically while direction is configured horizontally -> direction_mismatch (N/A)
    tex_v = _make_textured_patch(480, 320, seed=55)
    est_dir = BeltSpeedEstimator(BeltConfig(direction=(1.0, 0.0), ema_alpha=0.5), cal)
    for i in range(4):
        crop_y = 200 - i * 5
        frame = tex_v[crop_y : crop_y + 240, :]
        res = est_dir.update(frame, timestamp=i * 0.04)
    assert not res.available
    assert res.speed_mps is None
    assert res.reason == "direction_mismatch"


def test_detector_tracker_no_half_deprecation_warning(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ensure real DetectorTracker.track does not trigger Ultralytics 'half' deprecation spam."""
    tracker = DetectorTracker(DetectorConfig(model_path="yolo11n.pt", imgsz=320, device="cpu"))
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    with caplog.at_level("WARNING"):
        tracker.track(frame)
        tracker.track(frame)
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "'half' is deprecated" not in combined
    assert not any("half" in rec.message and "deprecated" in rec.message for rec in caplog.records)


def test_appearance_classifier_handles_dark_tint_and_shaded_white_boxes() -> None:
    clf = AppearancePackageClassifier(ClassifierConfig(mode="appearance"))
    frame = np.full((200, 440, 3), 120, dtype=np.uint8)

    # Dark black box with warm tint (BGR 18, 22, 32 => high HSV S=111, low chroma=14)
    cv2.rectangle(frame, (20, 40), (120, 160), (18, 22, 32), -1)
    assert clf.classify(frame, (20, 40, 120, 160), "suitcase", 0.8) == "black_box"

    # White box with smooth lighting/shadow gradient across face
    for x in range(150, 260):
        v = int(165 + 75 * (x - 150) / 110.0)
        cv2.line(frame, (x, 40), (x, 160), (v, v, v), 1)
    assert clf.classify(frame, (150, 40, 260, 160), "book", 0.8) == "white_box"

    # Shadowed dark brown cardboard (HSV H=15, S=135, V=95)
    frame[40:160, 290:390] = _hsv_bgr_box(15, 135, 95, 120, 100)
    assert clf.classify(frame, (290, 40, 390, 160), "box", 0.8) == "brown_box"


def test_hsv_color_classifier_synthetic_samples_edges_and_voting() -> None:
    clf = AppearancePackageClassifier(ClassifierConfig(mode="appearance"))

    # 1. Pure HSV synthetic swatches across lighting variations
    assert clf.classify(_hsv_bgr_box(0, 10, 40), (0, 0, 80, 80), "box", 0.9) == "black_box"
    assert clf.classify(_hsv_bgr_box(0, 15, 220), (0, 0, 80, 80), "box", 0.9) == "white_box"
    assert clf.classify(_hsv_bgr_box(18, 120, 185), (0, 0, 80, 80), "box", 0.9) == "brown_box"

    # 2. Ambiguous colours (neutral mid-gray, bright green, 50/50 black-white split) -> other_box
    assert clf.classify(_hsv_bgr_box(0, 0, 120), (0, 0, 80, 80), "box", 0.9) == "other_box"
    assert clf.classify(_hsv_bgr_box(60, 200, 180), (0, 0, 80, 80), "box", 0.9) == "other_box"
    split = np.zeros((100, 100, 3), dtype=np.uint8)
    split[:, :50] = (15, 15, 15)
    split[:, 50:] = (235, 235, 235)
    assert clf.classify(split, (0, 0, 100, 100), "box", 0.9) == "other_box"

    # 3. Central region focus: bright blue border/background around a brown box center -> brown_box
    bordered = _hsv_bgr_box(110, 220, 210, 100, 100)  # Blue background border
    bordered[20:80, 20:80] = _hsv_bgr_box(17, 125, 180, 60, 60)  # Brown interior (60% central crop)
    assert clf.classify(bordered, (0, 0, 100, 100), "box", 0.9) == "brown_box"

    # 4. Per-track category voting keeps category stable despite a single ambiguous frame
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    ana = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (400, 200)
    ana.update([TrackedObject(1, (220, 60, 280, 120), (250.0, 90.0), 0, "brown_box", 0.9)], 0.0, frame_size)
    ana.update([TrackedObject(1, (195, 60, 255, 120), (225.0, 90.0), 0, "brown_box", 0.85)], 0.1, frame_size)
    res = ana.update([TrackedObject(1, (150, 60, 210, 120), (180.0, 90.0), 0, "other_box", 0.4)], 0.2, frame_size)
    assert res.total_count == 1
    assert res.category_counts == {"brown_box": 1}


def test_belt_speed_rejects_sparse_moving_conflict_and_handles_bright_rails() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))

    # 1. Stationary rails with only 5 sparse moving features (< min_valid_features=12)
    # must report low_flow_confidence (N/A) instead of falling back to stationary 0.01 m/s
    belt_base = _make_textured_patch(240, 480, seed=31)
    est_conflict = BeltSpeedEstimator(
        BeltConfig(roi=(0.05, 0.05, 0.95, 0.95), min_valid_features=12), cal
    )
    frame0 = belt_base.copy()
    # Keep top 85% static, shift only a tiny 30px strip on bottom
    frame1 = belt_base.copy()
    frame1[200:230, 10:] = belt_base[200:230, :-10]
    est_conflict.update(frame0, 0.0)
    res_conflict = est_conflict.update(frame1, 0.04)
    assert not res_conflict.available
    assert res_conflict.speed_mps is None
    assert res_conflict.reason == "low_flow_confidence"

    # 2. Bright high-contrast stationary rails on top/bottom + lower-contrast moving belt interior
    # Tiled Shi-Tomasi detection should still sample the moving belt interior accurately
    h, w = 240, 480
    rng = np.random.default_rng(77)
    subtle_belt = np.full((120, w * 2, 3), 90, dtype=np.uint8)
    for _ in range(400):
        x = int(rng.integers(4, w * 2 - 4))
        y = int(rng.integers(4, 116))
        val = int(rng.integers(108, 128))  # Subtle contrast vs bright rails
        cv2.circle(subtle_belt, (x, y), 3, (val, val, val), -1)

    bright_rail = np.full((60, w, 3), 40, dtype=np.uint8)
    for x in range(10, w, 24):
        cv2.rectangle(bright_rail, (x, 10), (x + 8, 50), (250, 250, 250), -1)

    est_tiled = BeltSpeedEstimator(
        BeltConfig(roi=(0.05, 0.05, 0.95, 0.95), ema_alpha=0.5, min_valid_features=12),
        cal,
    )
    speed_est = None
    for i in range(8):
        f = np.zeros((h, w, 3), dtype=np.uint8)
        f[0:60, :] = bright_rail
        f[180:240, :] = bright_rail
        crop_x = 300 - i * 4
        f[60:180, :] = subtle_belt[:, crop_x : crop_x + w]
        r = est_tiled.update(f, i * 0.04)
        if i >= 1:
            assert r.available, f"Frame {i} failed: {r.reason}"
            speed_est = r.speed_mps
    assert speed_est == pytest.approx(0.50, abs=0.06)


def test_belt_speed_high_res_roi_downscale_accuracy() -> None:
    # 1080p frame with max_flow_width=640; belt moves 8 px/frame @ 25 fps @ 200 px/m => 1.00 m/s
    h, w = 1080, 1920
    tex = _make_textured_patch(h, w + 200, seed=19)
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    est = BeltSpeedEstimator(BeltConfig(max_flow_width=640, ema_alpha=0.5), cal)

    speed_est = None
    for i in range(6):
        crop_x = 150 - i * 8
        frame = tex[:, crop_x : crop_x + w]
        res = est.update(frame, i * 0.04)
        if i >= 1:
            assert res.available, f"Frame {i} failed: {res.reason}"
            speed_est = res.speed_mps
    assert speed_est == pytest.approx(1.00, abs=0.08)


def test_object_speed_slow_fps_does_not_wipe_window() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(),
        belt=BeltConfig(),
        speed=SpeedConfig(window_seconds=0.40, min_window_seconds=0.08, min_samples=3, ema_alpha=1.0),
    )
    # Slow 2.0 FPS (dt=0.50s > window_seconds=0.40s, but <= max(2*0.40, 0.50)=0.80s)
    # Object moves at 100 px/s = 0.50 m/s
    last_speed = None
    for idx, t in enumerate((0.0, 0.5, 1.0)):
        res = analytics.update([_make_obj(1, 50.0 + 100.0 * t, 100.0)], t, (800, 200))
        last_speed = res.object_speeds_mps[1]
    assert last_speed == pytest.approx(0.50, rel=1e-3)


def test_default_counting_line_counts_right_to_left_packages_once() -> None:
    """Default CountingLineConfig must count right-to-left belt traffic without missing crossings."""
    from main import build_arg_parser, build_config_from_args

    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(),
        belt=BeltConfig(direction=(1.0, 0.0)),
        speed=SpeedConfig(),
    )
    frame_size = (400, 300)  # Line at x = 200

    # Three right-to-left packages crossing x=200
    for step in range(5):
        x = 260.0 - step * 30.0
        objs = [
            _make_obj(1, x, 90.0, "black_box"),
            _make_obj(2, x, 150.0, "white_box"),
            _make_obj(3, x, 210.0, "printed_box"),
        ]
        res = analytics.update(objs, step * 0.1, frame_size)

    assert res.total_count == 3
    assert res.category_counts == {"black_box": 1, "white_box": 1, "printed_box": 1}

    # Verify --unidirectional CLI flag sets bidirectional=False
    args = build_arg_parser().parse_args(["--unidirectional"])
    cfg = build_config_from_args(args)
    assert cfg.counting_line.bidirectional is False


# ---------------------------------------------------------------------------
# 4. Polygon ROI filtering & multi-frame movement confirmation
# ---------------------------------------------------------------------------


def _mock_yolo_sequence(monkeypatch: pytest.MonkeyPatch, frame_boxes_list: list[list[tuple[float, float, float, float, int]]]) -> None:
    """Mock YOLO.track() to emit a deterministic sequence of (x1, y1, x2, y2, track_id)."""
    fake_model = MagicMock()
    fake_model.names = {0: "box"}
    idx_iter = iter(frame_boxes_list)

    def _track(**_kwargs):
        items = next(idx_iter, [])
        res = MagicMock()
        if not items:
            res.boxes = None
            return [res]
        boxes = MagicMock()
        boxes.__len__.return_value = len(items)
        boxes.xyxy = torch.tensor([[x1, y1, x2, y2] for x1, y1, x2, y2, _ in items], dtype=torch.float32)
        boxes.conf = torch.tensor([0.85] * len(items), dtype=torch.float32)
        boxes.cls = torch.tensor([0.0] * len(items), dtype=torch.float32)
        boxes.id = torch.tensor([float(tid) for *_, tid in items], dtype=torch.float32)
        res.boxes = boxes
        return [res]

    fake_model.track.side_effect = _track
    monkeypatch.setattr("detector_tracker.YOLO", lambda _: fake_model)


def test_polygon_roi_filters_outside_detections_and_draws_hud() -> None:
    # Diagonal perspective polygon over 400x200 frame:
    # (0, 40), (400, 80), (400, 180), (0, 100)
    belt_cfg = BeltConfig(
        polygon_roi=((0.0, 0.20), (1.0, 0.40), (1.0, 0.90), (0.0, 0.50)),
        polygon_roi_normalized=True,
    )
    poly = belt_cfg.resolve_polygon_roi(400, 200)
    assert poly == ((0.0, 40.0), (400.0, 80.0), (400.0, 180.0), (0.0, 100.0))

    # Validation check for invalid polygon
    with pytest.raises(ValueError):
        BeltConfig(polygon_roi=((0.1, 0.1), (0.5, 0.5))).validate()

    # Verify Visualizer renders polygon ROI without error
    vis = Visualizer(show_roi=True)
    canvas = vis.draw(
        np.zeros((200, 400, 3), dtype=np.uint8),
        [],
        AnalyticsResult(0, [], {}, 0),
        BeltSpeedResult(None, None, False, 0, 0, "initializing"),
        CountingLineConfig(),
        belt_cfg,
    )
    assert np.any(canvas != 0)


def test_polygon_roi_and_movement_confirmation_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    # Frame 400x200, perspective polygon covering diagonal belt
    belt_cfg = BeltConfig(
        polygon_roi=((0.0, 0.20), (1.0, 0.40), (1.0, 0.90), (0.0, 0.50)),
        polygon_roi_normalized=True,
    )
    det_cfg = DetectorConfig(
        device="cpu",
        min_confirm_frames=4,
        min_confirm_movement_px=12.0,
        min_movement_consistency=0.55,
    )

    # Track 1: Moving package inside polygon (moves -6 px/frame across frames 0..4)
    # Track 2: Moving object OUTSIDE polygon (y=15, above top edge y=40..80)
    # Track 3: Stationary jittering false positive INSIDE polygon (oscillates +-2 px around x=200, y=100)
    # Track 4: Genuinely slow-moving package inside polygon (moves -2.0 px/frame across 7 frames -> 12 px total)
    seq = []
    for f in range(8):
        items = [
            (320.0 - f * 6.0, 80.0, 360.0 - f * 6.0, 120.0, 1),   # ID 1: moving inside
            (320.0 - f * 6.0, 5.0, 360.0 - f * 6.0, 25.0, 2),     # ID 2: outside polygon
            (180.0 + (2.0 if f % 2 == 0 else -2.0), 80.0, 220.0 + (2.0 if f % 2 == 0 else -2.0), 120.0, 3),  # ID 3: stationary jitter
            (260.0 - f * 2.0, 85.0, 300.0 - f * 2.0, 125.0, 4),   # ID 4: slow mover inside
        ]
        seq.append(items)

    _mock_yolo_sequence(monkeypatch, seq)
    tracker = DetectorTracker(det_cfg, belt_config=belt_cfg)
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    seen_ids_per_frame = []
    for _ in range(8):
        res = tracker.track(frame)
        seen_ids_per_frame.append([o.track_id for o in res.tracked_objects])

    # Frame 0..1: nothing confirmed yet
    assert seen_ids_per_frame[0] == []
    assert seen_ids_per_frame[1] == []
    # Frame 2 (3 observations): ID 1 has 12 px disp, needs min_confirm_frames=4 -> still unconfirmed
    assert 1 not in seen_ids_per_frame[2]
    # Frame 3 (4 observations, 18 px disp): ID 1 confirmed and retains ID 1
    assert 1 in seen_ids_per_frame[3]
    # Frame 6 (7 observations, 12 px disp): slow mover ID 4 confirmed and retains ID 4
    assert 4 in seen_ids_per_frame[6]
    assert 4 in seen_ids_per_frame[7]

    # Outside Track 2 and stationary jittering Track 3 are NEVER confirmed
    all_confirmed = {tid for ids in seen_ids_per_frame for tid in ids}
    assert 2 not in all_confirmed
    assert 3 not in all_confirmed
    assert all_confirmed == {1, 4}


def test_confirmed_track_survives_temporary_occlusion_without_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    belt_cfg = BeltConfig(polygon_roi=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    det_cfg = DetectorConfig(
        device="cpu",
        min_confirm_frames=3,
        min_confirm_movement_px=10.0,
        max_candidate_gap_frames=30,
    )

    # ID 10 confirms on frames 0..2, disappears for 5 frames (occlusion), reappears on frame 8
    seq = [
        [(300.0, 80.0, 340.0, 120.0, 10)],
        [(294.0, 80.0, 334.0, 120.0, 10)],
        [(288.0, 80.0, 328.0, 120.0, 10)],
        [],
        [],
        [],
        [],
        [],
        [(258.0, 80.0, 298.0, 120.0, 10)],  # Reappears after occlusion -> must stay confirmed immediately
    ]
    _mock_yolo_sequence(monkeypatch, seq)
    tracker = DetectorTracker(det_cfg, belt_config=belt_cfg)
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    outputs = [tracker.track(frame).tracked_objects for _ in range(9)]
    assert outputs[0] == []
    assert outputs[1] == []
    assert [o.track_id for o in outputs[2]] == [10]
    for f in range(3, 8):
        assert outputs[f] == []
    assert [o.track_id for o in outputs[8]] == [10]


def test_cli_polygon_roi_and_movement_args() -> None:
    from main import build_arg_parser, build_config_from_args

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--polygon-roi",
            "0.1",
            "0.2",
            "0.9",
            "0.3",
            "0.9",
            "0.8",
            "0.1",
            "0.6",
            "--min-confirm-movement",
            "18.5",
            "--min-confirm-frames",
            "5",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.belt.polygon_roi == ((0.1, 0.2), (0.9, 0.3), (0.9, 0.8), (0.1, 0.6))
    assert cfg.detector.min_confirm_movement_px == pytest.approx(18.5)
    assert cfg.detector.min_confirm_frames == 5

    args_off = parser.parse_args(["--no-polygon-roi"])
    cfg_off = build_config_from_args(args_off)
    assert cfg_off.belt.polygon_roi is None


# ---------------------------------------------------------------------------
# 5. Duplicate-count prevention (track fragmentation vs. distinct packages)
# ---------------------------------------------------------------------------


def test_duplicate_prevention_single_package_fragmented_and_simultaneous_ids() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    frame_size = (800, 400)  # Counting line at x = 400

    # Case A: Sequential ByteTrack ID fragmentation right around the counting line
    ana_frag = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )
    # ID 1 moves right-to-left across x=400 at t=0.2, disappears after t=0.25
    ana_frag.update([TrackedObject(1, (370, 150, 470, 250), (420.0, 200.0), 0, "printed_box", 0.9)], 0.0, frame_size)
    ana_frag.update([TrackedObject(1, (345, 150, 445, 250), (395.0, 200.0), 0, "printed_box", 0.9)], 0.2, frame_size)
    ana_frag.update([TrackedObject(1, (338, 150, 438, 250), (388.0, 200.0), 0, "printed_box", 0.9)], 0.25, frame_size)

    # Fragmented ID 2 spawns right on top of ID 1's box and jitters back across x=400
    ana_frag.update([TrackedObject(2, (342, 150, 442, 250), (392.0, 200.0), 0, "printed_box", 0.8)], 0.35, frame_size)
    res_frag = ana_frag.update(
        [TrackedObject(2, (356, 150, 456, 250), (406.0, 200.0), 0, "printed_box", 0.8)], 0.45, frame_size
    )
    assert res_frag.total_count == 1
    assert res_frag.category_counts == {"printed_box": 1}

    # Case B: Simultaneous duplicate YOLO detections (ID 10 & ID 11 on the exact same package)
    ana_dup = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )
    for step in range(4):
        cx = 430.0 - step * 20.0
        objs = [
            TrackedObject(10, (int(cx - 50), 150, int(cx + 50), 250), (cx, 200.0), 0, "white_box", 0.9),
            TrackedObject(11, (int(cx - 46), 154, int(cx + 52), 248), (cx + 3.0, 201.0), 0, "white_box", 0.7),
        ]
        res_dup = ana_dup.update(objs, step * 0.1, frame_size)
    assert res_dup.total_count == 1
    assert res_dup.category_counts == {"white_box": 1}


def test_separate_packages_close_together_and_overlapping_bboxes_both_counted() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    frame_size = (800, 400)  # Counting line at x = 400

    # Case A: Two separate packages travelling close together in sequence (20 px gap)
    ana_seq = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )
    for step in range(8):
        cx_a = 440.0 - step * 25.0
        cx_b = cx_a + 120.0  # 100px wide boxes with 20px gap
        objs = [
            TrackedObject(1, (int(cx_a - 50), 150, int(cx_a + 50), 250), (cx_a, 200.0), 0, "black_box", 0.9),
            TrackedObject(2, (int(cx_b - 50), 150, int(cx_b + 50), 250), (cx_b, 200.0), 0, "black_box", 0.9),
        ]
        res_seq = ana_seq.update(objs, step * 0.1, frame_size)
    assert res_seq.total_count == 2
    assert res_seq.category_counts == {"black_box": 2}

    # Case B: Two side-by-side packages with partially overlapping bounding boxes (~20% IoU)
    ana_ov = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(start=(0.5, 0.0), end=(0.5, 1.0)),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )
    for step in range(4):
        cx = 430.0 - step * 25.0
        objs = [
            TrackedObject(1, (int(cx - 50), 120, int(cx + 50), 220), (cx, 170.0), 0, "plain_box", 0.9),
            TrackedObject(2, (int(cx - 50), 190, int(cx + 50), 290), (cx, 240.0), 0, "plain_box", 0.9),
        ]
        res_ov = ana_ov.update(objs, step * 0.1, frame_size)
    assert res_ov.total_count == 2
    assert res_ov.category_counts == {"plain_box": 2}


def test_legitimate_package_shortly_after_another_within_dedup_window() -> None:
    cal = PhysicalCalibrator(CalibrationConfig(mode="scale", pixels_per_meter=200.0))
    frame_size = (800, 400)  # Counting line at x = 400
    analytics = ObjectAnalytics(
        calibrator=cal,
        counting_line=CountingLineConfig(
            start=(0.5, 0.0), end=(0.5, 1.0), dedup_window_seconds=2.0
        ),
        belt=BeltConfig(direction=(-1.0, 0.0)),
        speed=SpeedConfig(),
    )

    # Package 1 crosses at t=0.10s and continues downstream to x=220 by t=0.40s
    analytics.update([TrackedObject(1, (370, 150, 470, 250), (420.0, 200.0), 0, "white_box", 0.9)], 0.0, frame_size)
    analytics.update([TrackedObject(1, (330, 150, 430, 250), (380.0, 200.0), 0, "white_box", 0.9)], 0.1, frame_size)

    # Package 2 enters upstream at x=440 at t=0.20s and crosses x=400 at t=0.30s (only 0.20s after Package 1!)
    analytics.update(
        [
            TrackedObject(1, (270, 150, 370, 250), (320.0, 200.0), 0, "white_box", 0.9),
            TrackedObject(2, (390, 150, 490, 250), (440.0, 200.0), 0, "white_box", 0.9),
        ],
        0.2,
        frame_size,
    )
    res = analytics.update(
        [
            TrackedObject(1, (210, 150, 310, 250), (260.0, 200.0), 0, "white_box", 0.9),
            TrackedObject(2, (330, 150, 430, 250), (380.0, 200.0), 0, "white_box", 0.9),
        ],
        0.3,
        frame_size,
    )
    assert res.total_count == 2
    assert res.category_counts == {"white_box": 2}
