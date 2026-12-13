"""YOLO nano detector and ByteTrack multi-object tracker wrapper."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from config import BeltConfig, ClassifierConfig, DetectorConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackedObject:
    """Single tracked detection for the current video frame."""

    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) clamped pixel coordinates
    centroid: Tuple[float, float]
    class_id: int
    class_name: str
    confidence: float


@dataclass(frozen=True)
class DetectionResult:
    """Output of a single detect-and-track pass."""

    tracked_objects: List[TrackedObject]
    all_bboxes: List[Tuple[int, int, int, int]]


class PackageClassifier(Protocol):
    """Extensible interface for categorizing detected packages."""

    def classify(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        det_class_name: str,
        det_confidence: float,
    ) -> str:
        """Return a category label for the package inside ``bbox``."""


class AppearancePackageClassifier:
    """HSV colour-based package classifier using the central region of each bbox.

    Classifies packages into ``black_box``, ``white_box``, ``brown_box``, or
    ``other_box`` using pixel-wise HSV thresholds with confidence and margin checks
    to handle shadows, lighting variations, and ambiguous/mixed colours.
    """

    def __init__(self, config: ClassifierConfig) -> None:
        config.validate()
        self.config = config

    def classify(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        det_class_name: str,
        det_confidence: float,
    ) -> str:
        if frame.ndim != 3 or frame.shape[2] != 3:
            return "other_box"

        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < self.config.min_crop_size_px or bh < self.config.min_crop_size_px:
            return "other_box"

        # Sample central interior to avoid edge background and conveyor belt leakage
        margin_x = int(round(0.5 * (1.0 - self.config.inner_crop_ratio) * bw))
        margin_y = int(round(0.5 * (1.0 - self.config.inner_crop_ratio) * bh))
        cx1 = min(x2 - 1, x1 + margin_x)
        cy1 = min(y2 - 1, y1 + margin_y)
        cx2 = max(cx1 + 1, x2 - margin_x)
        cy2 = max(cy1 + 1, y2 - margin_y)

        patch = frame[cy1:cy2, cx1:cx2]
        if patch.size == 0 or min(patch.shape[:2]) < 4:
            return "other_box"

        # Downscale large crops to bound CPU cost
        ph, pw = patch.shape[:2]
        if max(ph, pw) > 64:
            scale = 64.0 / float(max(ph, pw))
            patch = cv2.resize(
                patch,
                (max(4, int(round(pw * scale))), max(4, int(round(ph * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Absolute BGR chroma avoids false colour classification on dark tinted shadows
        chroma = np.max(patch, axis=2).astype(np.int16) - np.min(patch, axis=2).astype(np.int16)

        black_mask = (v <= self.config.black_v_max) & (
            (s <= self.config.black_s_max) | (chroma <= self.config.max_chroma_neutral)
        )
        white_mask = (v >= self.config.white_v_min) & (s <= self.config.white_s_max)
        brown_mask = (
            (~black_mask)
            & (~white_mask)
            & (h >= self.config.brown_h_min)
            & (h <= self.config.brown_h_max)
            & (s >= self.config.brown_s_min)
            & (v >= self.config.brown_v_min)
            & (v <= self.config.brown_v_max)
        )

        scores = sorted(
            (
                ("black_box", float(np.mean(black_mask))),
                ("white_box", float(np.mean(white_mask))),
                ("brown_box", float(np.mean(brown_mask))),
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        best_label, best_score = scores[0]
        second_score = scores[1][1]

        if (
            best_score >= self.config.min_color_confidence
            and (best_score - second_score) >= self.config.min_confidence_margin
        ):
            return best_label
        return "other_box"


@dataclass
class _CandidateTrack:
    first_centroid: Tuple[float, float]
    last_centroid: Tuple[float, float]
    path_length_px: float
    observations: int
    last_seen_frame: int
    confirmed: bool = False


class DetectorTracker:
    """Wraps Ultralytics YOLO nano detection with persistent ByteTrack IDs."""

    def __init__(
        self,
        config: DetectorConfig,
        classifier_config: Optional[ClassifierConfig] = None,
        classifier: Optional[PackageClassifier] = None,
        belt_config: Optional[BeltConfig] = None,
        confirm_movement: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.belt_config = belt_config
        if belt_config is not None:
            belt_config.validate()
        self._confirm_movement = (
            bool(belt_config is not None)
            if confirm_movement is None
            else bool(confirm_movement)
        )
        self._candidates: Dict[int, _CandidateTrack] = {}
        self._frame_index: int = 0
        self._cached_poly_size: Optional[Tuple[int, int]] = None
        self._cached_poly_arr: Optional[np.ndarray] = None

        self.device = self._resolve_device(config.device)
        self.use_half = bool(config.half and self.device != "cpu")

        if classifier is not None:
            self.classifier: Optional[PackageClassifier] = classifier
        elif classifier_config is not None:
            classifier_config.validate()
            self.classifier = (
                AppearancePackageClassifier(classifier_config)
                if classifier_config.mode == "appearance"
                else None
            )
        else:
            self.classifier = None

        if config.half and self.device == "cpu":
            logger.warning("FP16 half-precision requested on CPU; disabling half-precision.")

        try:
            self.model = YOLO(config.model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model from '{config.model_path}': {exc}"
            ) from exc

        names = getattr(self.model, "names", {})
        self.class_names: Dict[int, str] = (
            {int(k): str(v) for k, v in names.items()}
            if isinstance(names, dict)
            else {i: str(v) for i, v in enumerate(names)}
        )
        self._classes_filter = (
            list(config.target_classes) if config.target_classes is not None else None
        )
        # Ultralytics >= 8.4.x deprecates `half=` in favor of `quantize=`; adapt once at init
        self._precision_kwargs: Dict[str, object] = (
            {"quantize": 16 if self.use_half else None}
            if "quantize" in DEFAULT_CFG_DICT
            else {"half": self.use_half}
        )

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return requested

    def track(self, frame: np.ndarray) -> DetectionResult:
        """Run object detection and ByteTrack tracking on a BGR frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")
        if frame.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D frame, got shape {frame.shape}.")

        frame_h, frame_w = frame.shape[:2]
        self._frame_index += 1
        poly_arr = self._get_polygon_array(frame_w, frame_h)

        try:
            results = self.model.track(
                source=frame,
                tracker=self.config.tracker_config,
                persist=True,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                agnostic_nms=self.config.agnostic_nms,
                imgsz=self.config.imgsz,
                device=self.device,
                classes=self._classes_filter,
                max_det=self.config.max_det,
                verbose=False,
                **self._precision_kwargs,
            )
        except Exception as exc:
            raise RuntimeError(f"YOLO/ByteTrack inference failed: {exc}") from exc

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return DetectionResult(tracked_objects=[], all_bboxes=[])

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        tracked_objects: List[TrackedObject] = []
        all_bboxes: List[Tuple[int, int, int, int]] = []

        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[idx]
            ix1 = max(0, min(int(round(float(x1))), frame_w - 1))
            iy1 = max(0, min(int(round(float(y1))), frame_h - 1))
            ix2 = max(ix1 + 1, min(int(round(float(x2))), frame_w))
            iy2 = max(iy1 + 1, min(int(round(float(y2))), frame_h))
            bbox = (ix1, iy1, ix2, iy2)
            all_bboxes.append(bbox)

            if track_ids is None:
                continue

            tid = int(track_ids[idx])
            cx = 0.5 * (ix1 + ix2)
            cy = 0.5 * (iy1 + iy2)

            if poly_arr is not None:
                if cv2.pointPolygonTest(poly_arr, (cx, cy), False) < 0.0:
                    continue

            if self._confirm_movement and not self._update_candidate_confirmation(tid, (cx, cy)):
                continue

            cls_id = int(clss[idx])
            det_conf = float(confs[idx])
            raw_label = self.class_names.get(cls_id, str(cls_id))
            label = (
                self.classifier.classify(frame, bbox, raw_label, det_conf)
                if self.classifier is not None
                else raw_label
            )

            tracked_objects.append(
                TrackedObject(
                    track_id=tid,
                    bbox=bbox,
                    centroid=(cx, cy),
                    class_id=cls_id,
                    class_name=label,
                    confidence=det_conf,
                )
            )

        if self._confirm_movement:
            self._prune_candidates()

        return DetectionResult(tracked_objects=tracked_objects, all_bboxes=all_bboxes)

    def _get_polygon_array(self, frame_w: int, frame_h: int) -> Optional[np.ndarray]:
        if self.belt_config is None or self.belt_config.polygon_roi is None:
            return None
        if self._cached_poly_size != (frame_w, frame_h):
            pts = self.belt_config.resolve_polygon_roi(frame_w, frame_h)
            self._cached_poly_arr = (
                np.array(pts, dtype=np.float32) if pts is not None else None
            )
            self._cached_poly_size = (frame_w, frame_h)
        return self._cached_poly_arr

    def _update_candidate_confirmation(
        self, tid: int, centroid: Tuple[float, float]
    ) -> bool:
        cand = self._candidates.get(tid)
        if cand is None:
            cand = _CandidateTrack(
                first_centroid=centroid,
                last_centroid=centroid,
                path_length_px=0.0,
                observations=1,
                last_seen_frame=self._frame_index,
                confirmed=False,
            )
            self._candidates[tid] = cand
        else:
            step = math.hypot(
                centroid[0] - cand.last_centroid[0],
                centroid[1] - cand.last_centroid[1],
            )
            cand.path_length_px += step
            cand.last_centroid = centroid
            cand.observations += 1
            cand.last_seen_frame = self._frame_index

        if cand.confirmed:
            return True

        if cand.observations < self.config.min_confirm_frames:
            return False

        min_move = self.config.min_confirm_movement_px
        if min_move <= 0.0:
            cand.confirmed = True
            return True

        net_disp = math.hypot(
            centroid[0] - cand.first_centroid[0],
            centroid[1] - cand.first_centroid[1],
        )
        if net_disp < min_move:
            return False

        consistency = (
            net_disp / cand.path_length_px if cand.path_length_px > 1e-6 else 0.0
        )
        if consistency >= self.config.min_movement_consistency:
            cand.confirmed = True
            return True
        return False

    def _prune_candidates(self) -> None:
        unconfirmed_gap = self.config.max_candidate_gap_frames
        confirmed_gap = max(unconfirmed_gap, 60)
        stale = [
            tid
            for tid, cand in self._candidates.items()
            if (self._frame_index - cand.last_seen_frame)
            > (confirmed_gap if cand.confirmed else unconfirmed_gap)
        ]
        for tid in stale:
            del self._candidates[tid]

    def reset(self) -> None:
        """Reset ByteTrack and movement-confirmation state between streams."""
        self._candidates.clear()
        self._frame_index = 0
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for t in predictor.trackers:
                if hasattr(t, "reset"):
                    t.reset()
            if not predictor.trackers:
                delattr(predictor, "trackers")
