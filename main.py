"""CLI entry point and real-time pipeline for the Conveyor Belt Monitoring System."""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from analytics import ObjectAnalytics, PhysicalCalibrator
from belt_speed import BeltSpeedEstimator
from config import SystemConfig
from detector_tracker import DetectorTracker
from visualizer import Visualizer

logger = logging.getLogger("conveyor_monitor")

_STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


def parse_source(raw: Union[str, int]) -> Union[int, str]:
    """Parse video source into a webcam integer index or file/stream path."""
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"Camera index must be >= 0, got {raw}.")
        return raw
    text = str(raw).strip()
    if not text:
        raise ValueError("Source must not be empty.")
    if text.isdigit():
        return int(text)
    return text


def is_live_source(source: Union[int, str]) -> bool:
    """Return True if the source is a webcam index or live network stream."""
    if isinstance(source, int):
        return True
    return str(source).lower().startswith(_STREAM_PREFIXES)


class FrameTimestampProvider:
    """Produces strictly increasing frame timestamps (seconds) for files and live feeds."""

    def __init__(self, is_live: bool, nominal_fps: float = 30.0) -> None:
        self.is_live = is_live
        self.nominal_fps = (
            nominal_fps if math.isfinite(nominal_fps) and nominal_fps > 0.0 else 30.0
        )
        self._start_perf = time.perf_counter()
        self._paused_total = 0.0
        self._last_ts: Optional[float] = None

    def add_paused_duration(self, seconds: float) -> None:
        if seconds > 0.0:
            self._paused_total += seconds

    def next_timestamp(self, cap: Optional[cv2.VideoCapture] = None) -> float:
        """Return the timestamp in seconds for the most recently read frame."""
        if self.is_live:
            ts = time.perf_counter() - self._start_perf - self._paused_total
            if self._last_ts is not None and ts <= self._last_ts:
                ts = self._last_ts + 1e-4
            self._last_ts = ts
            return ts

        pos_msec = float("nan")
        if cap is not None:
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))

        if self._last_ts is None:
            ts = pos_msec / 1000.0 if math.isfinite(pos_msec) and pos_msec >= 0.0 else 0.0
            self._last_ts = ts
            return ts

        if math.isfinite(pos_msec) and (pos_msec / 1000.0) > self._last_ts + 1e-6:
            ts = pos_msec / 1000.0
        else:
            ts = self._last_ts + (1.0 / self.nominal_fps)

        self._last_ts = ts
        return ts


def interactive_two_point_calibration(
    frame: np.ndarray, known_distance_meters: Optional[float] = None
) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    """Let the user click two points on ``frame`` to calibrate physical scale."""
    points: List[Tuple[int, int]] = []
    window_name = "Calibration: Click 2 Points (r=reset, Enter=confirm, Esc=cancel)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            preview = frame.copy()
            for idx, pt in enumerate(points):
                cv2.circle(preview, pt, 6, (0, 255, 255), -1)
                cv2.putText(
                    preview,
                    f"P{idx + 1}",
                    (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
            if len(points) == 2:
                cv2.line(preview, points[0], points[1], (0, 255, 120), 2, cv2.LINE_AA)
                px_dist = math.hypot(
                    points[1][0] - points[0][0], points[1][1] - points[0][1]
                )
                msg = f"Span: {px_dist:.1f} px | Press Enter to confirm, 'r' to reset"
            else:
                msg = f"Click point {len(points) + 1} of 2 on the belt plane"

            cv2.putText(
                preview, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q")):
                raise RuntimeError("Interactive calibration cancelled by user.")
            if key == ord("r"):
                points.clear()
            elif key in (13, 10, 32) and len(points) == 2:
                break
    finally:
        cv2.destroyWindow(window_name)

    dist_m = known_distance_meters
    while dist_m is None or dist_m <= 0.0:
        raw = input("Enter known physical distance between P1 and P2 in meters: ").strip()
        try:
            dist_m = float(raw)
            if dist_m <= 0.0:
                print("Distance must be > 0.")
        except ValueError:
            print("Invalid number. Please enter a positive numeric value.")

    return (
        (float(points[0][0]), float(points[0][1])),
        (float(points[1][0]), float(points[1][1])),
        float(dist_m),
    )


def _open_video_writer(
    output_path: str, frame_w: int, frame_h: int, fps: float
) -> cv2.VideoWriter:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc_str = "XVID" if out.suffix.lower() == ".avi" else "mp4v"
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(out), fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for '{output_path}'.")
    return writer


def run_pipeline(
    config: SystemConfig,
    max_frames: Optional[int] = None,
    interactive_calibrate: bool = False,
    show_flow: bool = False,
    confirm_movement: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute the end-to-end conveyor belt monitoring pipeline."""
    config.validate()
    source = parse_source(config.source)

    if isinstance(source, str) and not is_live_source(source):
        if not Path(source).is_file():
            raise FileNotFoundError(f"Video source file not found: '{source}'")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source!r}")

    writer: Optional[cv2.VideoWriter] = None
    window_name = "Conveyor Belt Monitoring System"

    try:
        ret, first_frame = cap.read()
        if not ret or first_frame is None or first_frame.size == 0:
            raise RuntimeError(f"Failed to read initial frame from source: {source!r}")

        frame_h, frame_w = first_frame.shape[:2]
        live = is_live_source(source)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        nominal_fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 30.0

        calibrator = PhysicalCalibrator(config.calibration)
        if interactive_calibrate:
            pa, pb, dist_m = interactive_two_point_calibration(
                first_frame, config.calibration.known_distance_meters
            )
            ppm = calibrator.calibrate_two_point(pa, pb, dist_m)
            logger.info("Two-point calibration completed: %.2f px/m", ppm)
        elif not calibrator.is_ready:
            logger.warning(
                "No physical calibration configured; speeds will display N/A. "
                "Use --pixels-per-meter, --calibrate, or --config."
            )

        detector = DetectorTracker(
            config.detector,
            classifier_config=config.classifier,
            belt_config=config.belt,
            confirm_movement=confirm_movement,
        )
        analytics = ObjectAnalytics(
            calibrator=calibrator,
            counting_line=config.counting_line,
            belt=config.belt,
            speed=config.speed,
        )
        belt_estimator = BeltSpeedEstimator(config.belt, calibrator)
        visualizer = Visualizer(show_roi=True, show_flow=show_flow)
        ts_provider = FrameTimestampProvider(is_live=live, nominal_fps=nominal_fps)

        if config.save_output_path:
            writer = _open_video_writer(
                config.save_output_path, frame_w, frame_h, nominal_fps
            )

        if config.display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        frames_processed = 0
        last_belt_speed: Optional[float] = None
        last_belt_available = False
        last_total_count = 0
        last_category_counts: Dict[str, int] = {}
        fps_ema: Optional[float] = None
        run_start = time.perf_counter()

        current_frame: Optional[np.ndarray] = first_frame
        paused = False
        pause_started = 0.0

        while True:
            if max_frames is not None and frames_processed >= max_frames:
                break

            if not paused:
                if current_frame is None:
                    ret, current_frame = cap.read()
                    if not ret or current_frame is None:
                        break

                loop_t0 = time.perf_counter()
                timestamp = ts_provider.next_timestamp(cap)

                det_res = detector.track(current_frame)
                ana_res = analytics.update(
                    det_res.tracked_objects, timestamp, (frame_w, frame_h)
                )
                belt_res = belt_estimator.update(
                    current_frame, timestamp, det_res.all_bboxes
                )

                proc_dt = max(1e-6, time.perf_counter() - loop_t0)
                inst_fps = 1.0 / proc_dt
                fps_ema = (
                    inst_fps
                    if fps_ema is None
                    else 0.2 * inst_fps + 0.8 * fps_ema
                )

                annotated = visualizer.draw(
                    current_frame,
                    det_res.tracked_objects,
                    ana_res,
                    belt_res,
                    config.counting_line,
                    config.belt,
                    fps=fps_ema,
                    copy=False,
                )

                if writer is not None:
                    writer.write(annotated)

                frames_processed += 1
                last_total_count = ana_res.total_count
                last_category_counts = ana_res.category_counts
                last_belt_speed = belt_res.speed_mps
                last_belt_available = belt_res.available
                current_frame = None

                if config.display:
                    cv2.imshow(window_name, annotated)
            elif config.display:
                # Keep UI responsive while paused
                pass

            if config.display:
                key = cv2.waitKey(30 if paused else 1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("p"), 32):
                    if not paused:
                        paused = True
                        pause_started = time.perf_counter()
                    else:
                        paused = False
                        ts_provider.add_paused_duration(
                            time.perf_counter() - pause_started
                        )
                        if live:
                            belt_estimator.reset()
                elif key == ord("f"):
                    visualizer.show_flow = not visualizer.show_flow

        elapsed = max(1e-6, time.perf_counter() - run_start)
        summary = {
            "frames_processed": frames_processed,
            "total_count": last_total_count,
            "category_counts": last_category_counts,
            "last_belt_speed_mps": last_belt_speed,
            "belt_speed_available": last_belt_available,
            "avg_fps": frames_processed / elapsed,
        }
        logger.info(
            "Finished: frames=%d, objects_passed=%d, categories=%s, belt_speed=%s, avg_fps=%.1f",
            summary["frames_processed"],
            summary["total_count"],
            summary["category_counts"],
            f"{last_belt_speed:.2f} m/s" if last_belt_speed is not None else "N/A",
            summary["avg_fps"],
        )
        return summary
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if config.display:
            cv2.destroyAllWindows()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conveyor Belt Monitoring System (YOLO + ByteTrack + Lucas-Kanade)"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Video file path, stream URL, or webcam index (e.g., 0).",
    )
    parser.add_argument("--config", default=None, help="Path to JSON SystemConfig file.")
    parser.add_argument("--model", default=None, help="YOLO weights path (e.g., yolo11n.pt).")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold.")
    parser.add_argument(
        "--no-agnostic-nms",
        action="store_true",
        help="Disable class-agnostic NMS.",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO inference image size.")
    parser.add_argument("--device", default=None, help="Inference device (auto, cpu, cuda).")
    parser.add_argument(
        "--classifier",
        choices=("detector", "appearance"),
        default=None,
        help="Package categorization mode ('detector' model labels or 'appearance' visual features).",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="Optional COCO class IDs to detect/track.",
    )
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=None,
        help="Direct scale calibration in px/m (orthographic camera only).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run interactive two-point calibration on the first frame.",
    )
    parser.add_argument(
        "--point-a",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="First pixel coordinate for two-point calibration.",
    )
    parser.add_argument(
        "--point-b",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Second pixel coordinate for two-point calibration.",
    )
    parser.add_argument(
        "--known-distance",
        type=float,
        default=None,
        help="Physical distance in meters between calibration points.",
    )
    parser.add_argument(
        "--line",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Counting line coordinates (normalized [0,1] by default).",
    )
    dir_group = parser.add_mutually_exclusive_group()
    dir_group.add_argument(
        "--bidirectional",
        action="store_true",
        help="Count line crossings in both directions (default).",
    )
    dir_group.add_argument(
        "--unidirectional",
        action="store_true",
        help="Count only crossings moving along --belt-direction.",
    )
    parser.add_argument(
        "--belt-roi",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Rectangular conveyor belt ROI box for optical flow (normalized [0,1] by default).",
    )
    parser.add_argument(
        "--polygon-roi",
        type=float,
        nargs="+",
        metavar="COORD",
        default=None,
        help="Polygon ROI vertices as x1 y1 x2 y2 x3 y3 ... (normalized [0,1] by default).",
    )
    parser.add_argument(
        "--no-polygon-roi",
        action="store_true",
        help="Disable polygon ROI package filtering.",
    )
    parser.add_argument(
        "--min-confirm-movement",
        type=float,
        default=None,
        help="Minimum net centroid displacement (px) required to confirm a moving package.",
    )
    parser.add_argument(
        "--min-confirm-frames",
        type=int,
        default=None,
        help="Minimum tracked observations required before confirming a package candidate.",
    )
    parser.add_argument(
        "--no-movement-confirm",
        action="store_true",
        help="Disable multi-frame movement confirmation for tracked candidates.",
    )
    parser.add_argument(
        "--belt-direction",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=None,
        help="Belt movement vector (e.g., 1 0 for left-to-right).",
    )
    parser.add_argument(
        "--pixel-coords",
        action="store_true",
        help="Interpret --line and --belt-roi as pixel coordinates instead of normalized.",
    )
    parser.add_argument("--save-output", default=None, help="Optional output video path.")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV GUI window (headless mode).",
    )
    parser.add_argument(
        "--show-flow",
        action="store_true",
        help="Overlay Lucas-Kanade optical flow vectors.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process.",
    )
    return parser


def build_config_from_args(args: argparse.Namespace) -> SystemConfig:
    """Build and validate a SystemConfig from parsed CLI arguments."""
    cfg = SystemConfig.from_json(args.config) if args.config else SystemConfig()

    if args.source is not None:
        cfg.source = parse_source(args.source)
    if args.model is not None:
        cfg.detector.model_path = args.model
    if args.conf is not None:
        cfg.detector.conf_threshold = args.conf
    if args.iou is not None:
        cfg.detector.iou_threshold = args.iou
    if args.no_agnostic_nms:
        cfg.detector.agnostic_nms = False
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz
    if args.device is not None:
        cfg.detector.device = args.device
    if args.classes is not None:
        cfg.detector.target_classes = tuple(args.classes)
    if args.classifier is not None:
        cfg.classifier.mode = args.classifier

    if args.pixels_per_meter is not None:
        cfg.calibration.mode = "scale"
        cfg.calibration.pixels_per_meter = args.pixels_per_meter
    if args.point_a is not None:
        cfg.calibration.mode = "two_point"
        cfg.calibration.point_a = (float(args.point_a[0]), float(args.point_a[1]))
    if args.point_b is not None:
        cfg.calibration.mode = "two_point"
        cfg.calibration.point_b = (float(args.point_b[0]), float(args.point_b[1]))
    if args.known_distance is not None:
        cfg.calibration.known_distance_meters = float(args.known_distance)

    if args.line is not None:
        cfg.counting_line.start = (float(args.line[0]), float(args.line[1]))
        cfg.counting_line.end = (float(args.line[2]), float(args.line[3]))
        if args.pixel_coords:
            cfg.counting_line.normalized = False
    if args.bidirectional:
        cfg.counting_line.bidirectional = True
    elif args.unidirectional:
        cfg.counting_line.bidirectional = False

    if args.belt_roi is not None:
        cfg.belt.roi = tuple(float(v) for v in args.belt_roi)  # type: ignore[assignment]
        if args.pixel_coords:
            cfg.belt.roi_normalized = False
    if args.no_polygon_roi:
        cfg.belt.polygon_roi = None
    elif args.polygon_roi is not None:
        coords = [float(v) for v in args.polygon_roi]
        if len(coords) < 6 or len(coords) % 2 != 0:
            raise ValueError("--polygon-roi requires an even number >= 6 of coordinates (x y pairs).")
        cfg.belt.polygon_roi = tuple(
            (coords[i], coords[i + 1]) for i in range(0, len(coords), 2)
        )
        if args.pixel_coords:
            cfg.belt.polygon_roi_normalized = False
    if args.min_confirm_movement is not None:
        cfg.detector.min_confirm_movement_px = args.min_confirm_movement
    if args.min_confirm_frames is not None:
        cfg.detector.min_confirm_frames = args.min_confirm_frames
    if args.belt_direction is not None:
        cfg.belt.direction = (float(args.belt_direction[0]), float(args.belt_direction[1]))

    if args.save_output is not None:
        cfg.save_output_path = args.save_output
    if args.no_display:
        cfg.display = False

    cfg.validate()
    return cfg


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        cfg = build_config_from_args(args)
        run_pipeline(
            cfg,
            max_frames=args.max_frames,
            interactive_calibrate=args.calibrate,
            show_flow=args.show_flow,
            confirm_movement=(False if args.no_movement_confirm else None),
        )
        return 0
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        return 0
    except Exception as exc:
        logger.error("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
