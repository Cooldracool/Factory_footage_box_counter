"""Configuration dataclasses and validation for the Conveyor Belt Monitoring System."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Tuple, Union

CalibrationMode = Literal["scale", "two_point", "homography"]


@dataclass
class DetectorConfig:
    """Settings for YOLO detection and ByteTrack multi-object tracking."""

    model_path: str = "yolo11n.pt"
    tracker_config: str = "bytetrack.yaml"
    conf_threshold: float = 0.15
    iou_threshold: float = 0.55
    agnostic_nms: bool = True
    imgsz: int = 640
    device: str = "auto"  # "auto", "cpu", "cuda", "0", etc.
    half: bool = False
    target_classes: Optional[Tuple[int, ...]] = None
    max_det: int = 100
    min_confirm_frames: int = 4
    min_confirm_movement_px: float = 12.0
    min_movement_consistency: float = 0.55
    max_candidate_gap_frames: int = 30

    def validate(self) -> None:
        if not self.model_path:
            raise ValueError("DetectorConfig.model_path must not be empty.")
        if not self.tracker_config:
            raise ValueError("DetectorConfig.tracker_config must not be empty.")
        if not (0.0 < self.conf_threshold <= 1.0):
            raise ValueError("DetectorConfig.conf_threshold must be in (0, 1].")
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError("DetectorConfig.iou_threshold must be in (0, 1].")
        if self.imgsz <= 0:
            raise ValueError("DetectorConfig.imgsz must be positive.")
        if self.max_det <= 0:
            raise ValueError("DetectorConfig.max_det must be positive.")
        if self.target_classes is not None and any(c < 0 for c in self.target_classes):
            raise ValueError("DetectorConfig.target_classes cannot contain negative IDs.")
        if self.min_confirm_frames < 1:
            raise ValueError("DetectorConfig.min_confirm_frames must be >= 1.")
        if self.min_confirm_movement_px < 0.0:
            raise ValueError("DetectorConfig.min_confirm_movement_px must be >= 0.")
        if not (0.0 <= self.min_movement_consistency <= 1.0):
            raise ValueError("DetectorConfig.min_movement_consistency must be in [0, 1].")
        if self.max_candidate_gap_frames < 1:
            raise ValueError("DetectorConfig.max_candidate_gap_frames must be >= 1.")


ClassifierMode = Literal["detector", "appearance"]


@dataclass
class ClassifierConfig:
    """Configuration for package category classification.

    - ``detector``: Use the loaded YOLO model's class names directly (recommended
      when running a custom-trained package category model).
    - ``appearance``: Use central-crop HSV colour distributions to categorize
      packages into ``black_box``, ``white_box``, ``brown_box``, or ``other_box``.
    """

    mode: ClassifierMode = "detector"
    inner_crop_ratio: float = 0.60
    min_crop_size_px: int = 12
    black_v_max: float = 85.0
    black_s_max: float = 110.0
    max_chroma_neutral: float = 35.0
    white_v_min: float = 155.0
    white_s_max: float = 60.0
    brown_h_min: int = 5
    brown_h_max: int = 28
    brown_s_min: int = 60
    brown_v_min: float = 65.0
    brown_v_max: float = 240.0
    min_color_confidence: float = 0.45
    min_confidence_margin: float = 0.12

    def validate(self) -> None:
        if self.mode not in ("detector", "appearance"):
            raise ValueError(f"Unsupported classifier mode: {self.mode!r}")
        if not (0.2 <= self.inner_crop_ratio <= 1.0):
            raise ValueError("ClassifierConfig.inner_crop_ratio must be in [0.2, 1.0].")
        if self.min_crop_size_px < 4:
            raise ValueError("ClassifierConfig.min_crop_size_px must be >= 4.")
        if not (0.0 <= self.black_v_max < self.white_v_min <= 255.0):
            raise ValueError("ClassifierConfig must satisfy 0 <= black_v_max < white_v_min <= 255.")
        if not (0.0 <= self.black_s_max <= 255.0) or not (0.0 <= self.white_s_max <= 255.0):
            raise ValueError("ClassifierConfig saturation limits must be in [0, 255].")
        if self.max_chroma_neutral <= 0.0:
            raise ValueError("ClassifierConfig.max_chroma_neutral must be > 0.")
        if not (0 <= self.brown_h_min <= self.brown_h_max <= 179):
            raise ValueError("ClassifierConfig brown hue range must be in [0, 179].")
        if not (0 <= self.brown_s_min <= 255):
            raise ValueError("ClassifierConfig.brown_s_min must be in [0, 255].")
        if not (0.0 <= self.brown_v_min < self.brown_v_max <= 255.0):
            raise ValueError("ClassifierConfig brown value range must satisfy 0 <= min < max <= 255.")
        if not (0.0 < self.min_color_confidence <= 1.0):
            raise ValueError("ClassifierConfig.min_color_confidence must be in (0, 1].")
        if not (0.0 <= self.min_confidence_margin < 1.0):
            raise ValueError("ClassifierConfig.min_confidence_margin must be in [0, 1).")


@dataclass
class CalibrationConfig:
    """Physical calibration settings supporting scale, two-point, and homography modes.

    - "scale": Use a single ``pixels_per_meter`` scalar (valid only for top-down /
      orthographic cameras parallel to the belt plane).
    - "two_point": Derive ``pixels_per_meter`` from two pixel coordinates and their
      known physical distance in meters (same orthographic assumption).
    - "homography": Project image points onto the belt plane (meters) via a 2D
      homography matrix estimated from 4+ (image_points, world_points_meters) pairs.
    """

    mode: CalibrationMode = "two_point"
    pixels_per_meter: Optional[float] = None
    point_a: Optional[Tuple[float, float]] = None
    point_b: Optional[Tuple[float, float]] = None
    known_distance_meters: Optional[float] = None
    image_points: Optional[Tuple[Tuple[float, float], ...]] = None
    world_points_meters: Optional[Tuple[Tuple[float, float], ...]] = None

    @property
    def is_configured(self) -> bool:
        """Return True when sufficient parameters are set for the active mode."""
        if self.mode == "scale":
            return self.pixels_per_meter is not None and self.pixels_per_meter > 0.0
        if self.mode == "two_point":
            return (
                self.point_a is not None
                and self.point_b is not None
                and self.known_distance_meters is not None
                and self.known_distance_meters > 0.0
                and math.hypot(
                    self.point_b[0] - self.point_a[0],
                    self.point_b[1] - self.point_a[1],
                )
                > 1e-6
            )
        if self.mode == "homography":
            return (
                self.image_points is not None
                and self.world_points_meters is not None
                and len(self.image_points) >= 4
                and len(self.image_points) == len(self.world_points_meters)
            )
        return False

    def validate(self) -> None:
        if self.mode not in ("scale", "two_point", "homography"):
            raise ValueError(f"Unsupported calibration mode: {self.mode!r}")

        if self.pixels_per_meter is not None and self.pixels_per_meter <= 0.0:
            raise ValueError("CalibrationConfig.pixels_per_meter must be > 0.")

        if self.known_distance_meters is not None and self.known_distance_meters <= 0.0:
            raise ValueError("CalibrationConfig.known_distance_meters must be > 0.")

        if self.point_a is not None and self.point_b is not None:
            px_dist = math.hypot(
                self.point_b[0] - self.point_a[0],
                self.point_b[1] - self.point_a[1],
            )
            if px_dist <= 1e-6:
                raise ValueError("Calibration point_a and point_b must be distinct.")

        if self.image_points is not None or self.world_points_meters is not None:
            if self.image_points is None or self.world_points_meters is None:
                raise ValueError(
                    "Both image_points and world_points_meters must be provided together."
                )
            if len(self.image_points) != len(self.world_points_meters):
                raise ValueError(
                    "image_points and world_points_meters must have the same length."
                )
            if self.mode == "homography" and len(self.image_points) < 4:
                raise ValueError("Homography calibration requires at least 4 point pairs.")


@dataclass
class CountingLineConfig:
    """Virtual line segment used to count passing objects."""

    start: Tuple[float, float] = (0.5, 0.1)
    end: Tuple[float, float] = (0.5, 0.9)
    normalized: bool = True
    bidirectional: bool = True
    dedup_window_seconds: float = 2.0
    dedup_iou_threshold: float = 0.45
    dedup_max_center_dist_ratio: float = 0.45
    dedup_min_center_dist_px: float = 40.0

    def validate(self) -> None:
        if self.start == self.end:
            raise ValueError("CountingLineConfig.start and end must not be identical.")
        if self.normalized:
            for name, pt in (("start", self.start), ("end", self.end)):
                if not (0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0):
                    raise ValueError(
                        f"Normalized CountingLineConfig.{name} must be in [0, 1], got {pt}."
                    )
        if self.dedup_window_seconds < 0.0:
            raise ValueError("CountingLineConfig.dedup_window_seconds must be >= 0.")
        if not (0.0 < self.dedup_iou_threshold <= 1.0):
            raise ValueError("CountingLineConfig.dedup_iou_threshold must be in (0, 1].")
        if self.dedup_max_center_dist_ratio <= 0.0:
            raise ValueError("CountingLineConfig.dedup_max_center_dist_ratio must be > 0.")
        if self.dedup_min_center_dist_px < 0.0:
            raise ValueError("CountingLineConfig.dedup_min_center_dist_px must be >= 0.")

    def resolve(self, frame_width: int, frame_height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return line endpoints in pixel coordinates for the given frame dimensions."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        if not self.normalized:
            return self.start, self.end
        return (
            (self.start[0] * frame_width, self.start[1] * frame_height),
            (self.end[0] * frame_width, self.end[1] * frame_height),
        )


@dataclass
class BeltConfig:
    """Conveyor belt ROI, travel direction, and Lucas-Kanade optical flow settings."""

    roi: Optional[Tuple[float, float, float, float]] = (0.10, 0.15, 0.90, 0.85)
    roi_normalized: bool = True
    polygon_roi: Optional[Tuple[Tuple[float, float], ...]] = (
        (0.0, 0.18),
        (1.0, 0.36),
        (1.0, 0.85),
        (0.0, 0.44),
    )
    polygon_roi_normalized: bool = True
    direction: Tuple[float, float] = (1.0, 0.0)
    object_mask_padding_px: int = 12
    max_corners: int = 100
    feature_quality: float = 0.01
    min_feature_distance_px: int = 12
    min_valid_features: int = 12
    max_lk_error: float = 20.0
    fb_max_error_px: float = 1.5
    min_corner_contrast_std: float = 3.0
    min_moving_disp_px: float = 0.35
    max_flow_width: int = 640
    ema_alpha: float = 0.30

    @property
    def unit_direction(self) -> Tuple[float, float]:
        """Unit vector pointing along the conveyor belt movement direction."""
        dx, dy = self.direction
        norm = math.hypot(dx, dy)
        if norm <= 1e-9:
            raise ValueError("BeltConfig.direction must be a non-zero vector.")
        return (dx / norm, dy / norm)

    def validate(self) -> None:
        _ = self.unit_direction
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"BeltConfig.roi must satisfy x2 > x1 and y2 > y1, got {self.roi}.")
            if self.roi_normalized and not (
                0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
            ):
                raise ValueError(f"Normalized BeltConfig.roi must lie within [0, 1], got {self.roi}.")
        if self.polygon_roi is not None:
            if len(self.polygon_roi) < 3:
                raise ValueError("BeltConfig.polygon_roi must contain at least 3 vertices.")
            for pt in self.polygon_roi:
                if len(pt) != 2:
                    raise ValueError(f"Each polygon_roi vertex must be (x, y), got {pt}.")
                if self.polygon_roi_normalized and not (
                    0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0
                ):
                    raise ValueError(
                        f"Normalized BeltConfig.polygon_roi vertex must be in [0, 1], got {pt}."
                    )
        if self.object_mask_padding_px < 0:
            raise ValueError("BeltConfig.object_mask_padding_px must be >= 0.")
        if self.max_corners <= 0:
            raise ValueError("BeltConfig.max_corners must be > 0.")
        if not (0.0 < self.feature_quality < 1.0):
            raise ValueError("BeltConfig.feature_quality must be in (0, 1).")
        if self.min_feature_distance_px <= 0:
            raise ValueError("BeltConfig.min_feature_distance_px must be > 0.")
        if self.min_valid_features <= 0:
            raise ValueError("BeltConfig.min_valid_features must be > 0.")
        if self.max_lk_error <= 0.0:
            raise ValueError("BeltConfig.max_lk_error must be > 0.")
        if self.fb_max_error_px <= 0.0:
            raise ValueError("BeltConfig.fb_max_error_px must be > 0.")
        if self.min_corner_contrast_std < 0.0:
            raise ValueError("BeltConfig.min_corner_contrast_std must be >= 0.")
        if self.min_moving_disp_px <= 0.0:
            raise ValueError("BeltConfig.min_moving_disp_px must be > 0.")
        if self.max_flow_width <= 0:
            raise ValueError("BeltConfig.max_flow_width must be > 0.")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("BeltConfig.ema_alpha must be in (0, 1].")

    def resolve_roi(self, frame_width: int, frame_height: int) -> Tuple[int, int, int, int]:
        """Return clamped (x1, y1, x2, y2) integer ROI bounds in pixel coordinates."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        if self.roi is None:
            return (0, 0, frame_width, frame_height)
        x1, y1, x2, y2 = self.roi
        if self.roi_normalized:
            px1 = int(round(x1 * frame_width))
            py1 = int(round(y1 * frame_height))
            px2 = int(round(x2 * frame_width))
            py2 = int(round(y2 * frame_height))
        else:
            px1, py1, px2, py2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        px1 = max(0, min(px1, frame_width - 1))
        py1 = max(0, min(py1, frame_height - 1))
        px2 = max(px1 + 1, min(px2, frame_width))
        py2 = max(py1 + 1, min(py2, frame_height))
        return (px1, py1, px2, py2)

    def resolve_polygon_roi(
        self, frame_width: int, frame_height: int
    ) -> Optional[Tuple[Tuple[float, float], ...]]:
        """Return polygon ROI vertices in pixel coordinates, or None if disabled."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        if self.polygon_roi is None:
            return None
        if not self.polygon_roi_normalized:
            return tuple((float(x), float(y)) for x, y in self.polygon_roi)
        return tuple(
            (float(x) * frame_width, float(y) * frame_height)
            for x, y in self.polygon_roi
        )


@dataclass
class SpeedConfig:
    """Sliding-window object speed estimation settings using actual timestamps."""

    window_seconds: float = 0.40
    min_window_seconds: float = 0.08
    min_samples: int = 3
    history_maxlen: int = 30
    ema_alpha: float = 0.35

    def validate(self) -> None:
        if self.window_seconds <= 0.0:
            raise ValueError("SpeedConfig.window_seconds must be > 0.")
        if self.min_window_seconds <= 0.0 or self.min_window_seconds > self.window_seconds:
            raise ValueError("SpeedConfig.min_window_seconds must be in (0, window_seconds].")
        if self.min_samples < 2:
            raise ValueError("SpeedConfig.min_samples must be >= 2.")
        if self.history_maxlen < self.min_samples:
            raise ValueError("SpeedConfig.history_maxlen must be >= min_samples.")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("SpeedConfig.ema_alpha must be in (0, 1].")


@dataclass
class SystemConfig:
    """Top-level configuration aggregating all subsystem configs."""

    source: Union[str, int] = 0
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    counting_line: CountingLineConfig = field(default_factory=CountingLineConfig)
    belt: BeltConfig = field(default_factory=BeltConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    display: bool = True
    save_output_path: Optional[str] = None

    def validate(self) -> None:
        self.detector.validate()
        self.classifier.validate()
        self.calibration.validate()
        self.counting_line.validate()
        self.belt.validate()
        self.speed.validate()

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "SystemConfig":
        """Load a SystemConfig from a JSON file and validate all sections."""
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(
            source=raw.get("source", 0),
            detector=_build_subconfig(DetectorConfig, raw.get("detector", {})),
            classifier=_build_subconfig(ClassifierConfig, raw.get("classifier", {})),
            calibration=_build_subconfig(CalibrationConfig, raw.get("calibration", {})),
            counting_line=_build_subconfig(CountingLineConfig, raw.get("counting_line", {})),
            belt=_build_subconfig(BeltConfig, raw.get("belt", {})),
            speed=_build_subconfig(SpeedConfig, raw.get("speed", {})),
            display=raw.get("display", True),
            save_output_path=raw.get("save_output_path"),
        )
        cfg.validate()
        return cfg

    def to_json(self, path: Union[str, Path]) -> None:
        """Serialize configuration to a readable JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _build_subconfig(cls_type: type, data: dict[str, Any]) -> Any:
    """Convert JSON lists back into tuples for tuple-typed fields."""
    converted: dict[str, Any] = {}
    for key, val in data.items():
        if isinstance(val, list):
            if val and isinstance(val[0], list):
                converted[key] = tuple(tuple(item) for item in val)
            else:
                converted[key] = tuple(val)
        else:
            converted[key] = val
    return cls_type(**converted)
