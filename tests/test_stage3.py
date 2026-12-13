"""Unit and end-to-end integration tests for visualizer.py and main.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from analytics import AnalyticsResult
from belt_speed import BeltSpeedResult
from config import BeltConfig, CalibrationConfig, CountingLineConfig, DetectorConfig, SystemConfig
from detector_tracker import TrackedObject
from main import (
    FrameTimestampProvider,
    build_arg_parser,
    build_config_from_args,
    is_live_source,
    parse_source,
    run_pipeline,
)
from visualizer import Visualizer


def test_visualizer_draw_available_and_unavailable_hud() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    vis = Visualizer(show_roi=True, show_flow=True, flash_frames=3)

    obj = TrackedObject(
        track_id=5,
        bbox=(100, 80, 150, 140),
        centroid=(125.0, 110.0),
        class_id=39,
        class_name="bottle",
        confidence=0.88,
    )
    ana = AnalyticsResult(
        total_count=3,
        newly_counted_ids=[5],
        object_speeds_mps={5: 0.45},
        active_tracks=1,
    )
    belt_ok = BeltSpeedResult(
        speed_mps=0.52,
        signed_velocity_mps=0.52,
        available=True,
        num_features=30,
        num_inliers=28,
        reason="ok",
        prev_points_px=np.array([[40.0, 60.0], [80.0, 90.0]], dtype=np.float32),
        curr_points_px=np.array([[44.0, 60.0], [84.0, 90.0]], dtype=np.float32),
    )

    out1 = vis.draw(
        frame,
        [obj],
        ana,
        belt_ok,
        CountingLineConfig(),
        BeltConfig(),
        fps=24.5,
        copy=True,
    )
    assert out1.shape == frame.shape
    assert np.all(frame == 0)  # copy=True does not mutate input frame
    assert np.any(out1 != 0)

    belt_na = BeltSpeedResult(
        speed_mps=None,
        signed_velocity_mps=None,
        available=False,
        num_features=0,
        num_inliers=0,
        reason="insufficient_texture",
    )
    out2 = vis.draw(
        frame,
        [],
        AnalyticsResult(total_count=3, newly_counted_ids=[], object_speeds_mps={}, active_tracks=0),
        belt_na,
        CountingLineConfig(),
        BeltConfig(),
        fps=None,
        copy=True,
    )
    assert out2.shape == frame.shape
    assert np.any(out2 != 0)


def test_source_parsing_and_live_detection() -> None:
    assert parse_source("0") == 0
    assert parse_source(" 1 ") == 1
    assert parse_source(0) == 0
    assert parse_source("videos/belt.mp4") == "videos/belt.mp4"
    with pytest.raises(ValueError):
        parse_source(-1)
    with pytest.raises(ValueError):
        parse_source("   ")

    assert is_live_source(0)
    assert is_live_source("rtsp://192.168.1.10/stream")
    assert not is_live_source("belt.mp4")


def test_frame_timestamp_provider_monotonic_with_fallback() -> None:
    # Video file with stale/duplicate POS_MSEC falls back cleanly to 1/nominal_fps
    cap = MagicMock()
    cap.get.side_effect = [0.0, 0.0, 0.0, 120.0, 120.0]

    provider = FrameTimestampProvider(is_live=False, nominal_fps=25.0)
    ts = [provider.next_timestamp(cap) for _ in range(5)]
    assert ts[0] == pytest.approx(0.0)
    assert ts[1] == pytest.approx(0.04)
    assert ts[2] == pytest.approx(0.08)
    assert ts[3] == pytest.approx(0.12)
    assert ts[4] == pytest.approx(0.16)

    # Live mode stays strictly increasing
    live_provider = FrameTimestampProvider(is_live=True)
    t_a = live_provider.next_timestamp()
    t_b = live_provider.next_timestamp()
    assert t_b > t_a


def test_build_config_from_args_pixel_coords_safety() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--source",
            "belt.mp4",
            "--point-a",
            "100",
            "200",
            "--point-b",
            "400",
            "200",
            "--known-distance",
            "1.5",
            "--line",
            "300",
            "50",
            "300",
            "450",
            "--pixel-coords",
            "--no-display",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.source == "belt.mp4"
    assert cfg.calibration.mode == "two_point"
    assert cfg.calibration.is_configured
    assert cfg.counting_line.normalized is False
    assert cfg.belt.roi_normalized is True  # Must remain normalized since --belt-roi was omitted
    assert cfg.display is False


def test_run_pipeline_missing_file_raises() -> None:
    cfg = SystemConfig(source="nonexistent_belt_video.mp4", display=False)
    with pytest.raises(FileNotFoundError):
        run_pipeline(cfg)


def test_run_pipeline_end_to_end_synthetic_video(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic_belt.mp4"
    out_path = tmp_path / "annotated_out.mp4"
    width, height = 320, 240
    fps = 25.0

    # Create a textured synthetic conveyor belt video moving right at 4 px/frame (100 px/s)
    rng = np.random.default_rng(123)
    tex = np.full((height, width * 2, 3), 70, dtype=np.uint8)
    for _ in range(300):
        x = int(rng.integers(5, width * 2 - 5))
        y = int(rng.integers(5, height - 5))
        val = int(rng.integers(130, 240))
        cv2.circle(tex, (x, y), 3, (val, val, val), -1)

    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    for i in range(6):
        crop_x = 200 - i * 4
        frame = tex[:, crop_x : crop_x + width]
        writer.write(frame)
    writer.release()

    cfg = SystemConfig(
        source=str(video_path),
        detector=DetectorConfig(model_path="yolo11n.pt", imgsz=320, device="cpu"),
        calibration=CalibrationConfig(mode="scale", pixels_per_meter=200.0),
        display=False,
        save_output_path=str(out_path),
    )

    summary = run_pipeline(cfg, show_flow=True)
    assert summary["frames_processed"] == 6
    assert summary["belt_speed_available"] is True
    assert summary["last_belt_speed_mps"] == pytest.approx(0.50, abs=0.06)
    assert out_path.is_file()
    assert out_path.stat().st_size > 0
