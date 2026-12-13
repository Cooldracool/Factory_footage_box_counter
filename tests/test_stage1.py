"""Tests for config.py and detector_tracker.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from config import (
    BeltConfig,
    CalibrationConfig,
    CountingLineConfig,
    DetectorConfig,
    SpeedConfig,
    SystemConfig,
)
from detector_tracker import DetectionResult, DetectorTracker, TrackedObject


def test_system_config_defaults_and_validation() -> None:
    cfg = SystemConfig()
    cfg.validate()

    line_px = cfg.counting_line.resolve(1280, 720)
    assert line_px == ((640.0, 72.0), (640.0, 648.0))

    roi_px = cfg.belt.resolve_roi(1000, 500)
    assert roi_px == (100, 75, 900, 425)

    ux, uy = BeltConfig(direction=(3.0, 4.0)).unit_direction
    assert ux == pytest.approx(0.6)
    assert uy == pytest.approx(0.8)


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        DetectorConfig(conf_threshold=0.0).validate()

    with pytest.raises(ValueError):
        CalibrationConfig(mode="scale", pixels_per_meter=-10.0).validate()

    with pytest.raises(ValueError):
        CalibrationConfig(
            mode="two_point",
            point_a=(10.0, 20.0),
            point_b=(10.0, 20.0),
            known_distance_meters=1.0,
        ).validate()

    with pytest.raises(ValueError):
        CalibrationConfig(
            mode="homography",
            image_points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
            world_points_meters=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
        ).validate()

    with pytest.raises(ValueError):
        CountingLineConfig(start=(0.5, 0.5), end=(0.5, 0.5)).validate()

    with pytest.raises(ValueError):
        BeltConfig(direction=(0.0, 0.0)).validate()

    with pytest.raises(ValueError):
        SpeedConfig(min_window_seconds=1.0, window_seconds=0.5).validate()


def test_calibration_is_configured_modes() -> None:
    assert not CalibrationConfig(mode="scale", pixels_per_meter=None).is_configured
    assert CalibrationConfig(mode="scale", pixels_per_meter=250.0).is_configured

    assert not CalibrationConfig(mode="two_point", point_a=(0.0, 0.0)).is_configured
    assert CalibrationConfig(
        mode="two_point",
        point_a=(0.0, 0.0),
        point_b=(100.0, 0.0),
        known_distance_meters=0.5,
    ).is_configured

    pts = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))
    world = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    assert CalibrationConfig(
        mode="homography", image_points=pts, world_points_meters=world
    ).is_configured


def test_system_config_json_roundtrip(tmp_path: Path) -> None:
    cfg = SystemConfig(
        source="sample.mp4",
        detector=DetectorConfig(target_classes=(39, 41)),
        calibration=CalibrationConfig(
            mode="two_point",
            point_a=(100.0, 200.0),
            point_b=(400.0, 200.0),
            known_distance_meters=1.2,
        ),
    )
    out = tmp_path / "config.json"
    cfg.to_json(out)
    loaded = SystemConfig.from_json(out)
    assert loaded.source == "sample.mp4"
    assert loaded.detector.target_classes == (39, 41)
    assert loaded.calibration.point_a == (100.0, 200.0)
    assert loaded.calibration.known_distance_meters == pytest.approx(1.2)
    assert json.loads(out.read_text(encoding="utf-8"))["belt"]["direction"] == [1.0, 0.0]


def test_detector_tracker_input_validation_and_mocked_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = MagicMock()
    fake_model.names = {0: "person", 39: "bottle"}

    fake_boxes = MagicMock()
    fake_boxes.__len__.return_value = 2
    fake_boxes.xyxy = torch.tensor([[10.2, 20.4, 50.6, 80.8], [-5.0, 10.0, 30.0, 40.0]])
    fake_boxes.conf = torch.tensor([0.91, 0.77])
    fake_boxes.cls = torch.tensor([39.0, 0.0])
    fake_boxes.id = torch.tensor([7.0, 12.0])

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes
    fake_model.track.return_value = [fake_result]

    monkeypatch.setattr("detector_tracker.YOLO", lambda _: fake_model)

    tracker = DetectorTracker(DetectorConfig(device="cpu", half=True))
    assert tracker.use_half is False  # Disabled cleanly on CPU

    with pytest.raises(ValueError):
        tracker.track(np.empty((0, 0, 3), dtype=np.uint8))

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    out = tracker.track(frame)

    assert isinstance(out, DetectionResult)
    assert len(out.tracked_objects) == 2
    assert len(out.all_bboxes) == 2

    obj0 = out.tracked_objects[0]
    assert obj0 == TrackedObject(
        track_id=7,
        bbox=(10, 20, 51, 81),
        centroid=(30.5, 50.5),
        class_id=39,
        class_name="bottle",
        confidence=pytest.approx(0.91, rel=1e-5),
    )
    # Second bbox x1=-5.0 should be clamped to 0
    assert out.tracked_objects[1].bbox == (0, 10, 30, 40)


def test_detector_tracker_untracked_boxes_still_mask_belt(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = MagicMock()
    fake_model.names = {39: "bottle"}

    fake_boxes = MagicMock()
    fake_boxes.__len__.return_value = 1
    fake_boxes.xyxy = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    fake_boxes.conf = torch.tensor([0.85])
    fake_boxes.cls = torch.tensor([39.0])
    fake_boxes.id = None

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes
    fake_model.track.return_value = [fake_result]

    monkeypatch.setattr("detector_tracker.YOLO", lambda _: fake_model)

    tracker = DetectorTracker(DetectorConfig(device="cpu"))
    out = tracker.track(np.zeros((100, 100, 3), dtype=np.uint8))
    assert out.tracked_objects == []
    assert out.all_bboxes == [(10, 20, 50, 60)]


def test_detector_tracker_real_yolo_bytetrack_smoke() -> None:
    """Real end-to-end smoke test with YOLO nano + ByteTrack on a synthetic frame."""
    tracker = DetectorTracker(DetectorConfig(model_path="yolo11n.pt", imgsz=320, device="cpu"))
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    res1 = tracker.track(frame)
    res2 = tracker.track(frame)
    assert isinstance(res1, DetectionResult)
    assert isinstance(res2, DetectionResult)
    tracker.reset()
    res3 = tracker.track(frame)
    assert isinstance(res3, DetectionResult)
