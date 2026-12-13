"""Physical calibration, virtual line crossing counting, and object speed estimation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import BeltConfig, CalibrationConfig, CountingLineConfig, SpeedConfig
from detector_tracker import TrackedObject


class PhysicalCalibrator:
    """Converts pixel coordinates and displacements to physical meters.

    Supports:
    - ``scale``: single ``pixels_per_meter`` scalar (valid for orthographic/top-down views).
    - ``two_point``: derives ``pixels_per_meter`` from two points with a known physical distance.
    - ``homography``: projects image points onto the belt plane (in meters) using a 3x3
      perspective homography matrix.
    """

    def __init__(self, config: CalibrationConfig) -> None:
        config.validate()
        self.config = config
        self._pixels_per_meter: Optional[float] = None
        self._homography: Optional[np.ndarray] = None

        if config.is_configured:
            self._build_from_config(config)

    @property
    def is_ready(self) -> bool:
        """Return True when physical-to-pixel calibration is initialized."""
        return self._pixels_per_meter is not None or self._homography is not None

    @property
    def mode(self) -> str:
        return self.config.mode

    @property
    def pixels_per_meter(self) -> Optional[float]:
        """Scalar scale in px/m when operating in scale or two_point mode."""
        return self._pixels_per_meter

    @property
    def homography_matrix(self) -> Optional[np.ndarray]:
        """Copy of the 3x3 image-to-world (meters) homography matrix, if active."""
        return None if self._homography is None else self._homography.copy()

    def _build_from_config(self, config: CalibrationConfig) -> None:
        if config.mode == "scale":
            assert config.pixels_per_meter is not None
            self.calibrate_scale(config.pixels_per_meter)
        elif config.mode == "two_point":
            assert config.point_a is not None
            assert config.point_b is not None
            assert config.known_distance_meters is not None
            self.calibrate_two_point(
                config.point_a, config.point_b, config.known_distance_meters
            )
        elif config.mode == "homography":
            assert config.image_points is not None
            assert config.world_points_meters is not None
            self.calibrate_homography(config.image_points, config.world_points_meters)

    def calibrate_scale(self, pixels_per_meter: float) -> float:
        """Set direct pixels-per-meter calibration (orthographic camera geometry only)."""
        if pixels_per_meter <= 0.0 or not math.isfinite(pixels_per_meter):
            raise ValueError("pixels_per_meter must be a positive finite number.")
        self._homography = None
        self._pixels_per_meter = float(pixels_per_meter)
        self.config.mode = "scale"
        self.config.pixels_per_meter = self._pixels_per_meter
        return self._pixels_per_meter

    def calibrate_two_point(
        self,
        point_a: Tuple[float, float],
        point_b: Tuple[float, float],
        known_distance_meters: float,
    ) -> float:
        """Calibrate scale from two image points separated by a known physical distance."""
        if known_distance_meters <= 0.0 or not math.isfinite(known_distance_meters):
            raise ValueError("known_distance_meters must be a positive finite number.")
        pixel_dist = math.hypot(point_b[0] - point_a[0], point_b[1] - point_a[1])
        if pixel_dist <= 1e-6:
            raise ValueError("Calibration points must be distinct.")

        ppm = pixel_dist / float(known_distance_meters)
        self._homography = None
        self._pixels_per_meter = ppm
        self.config.mode = "two_point"
        self.config.point_a = (float(point_a[0]), float(point_a[1]))
        self.config.point_b = (float(point_b[0]), float(point_b[1]))
        self.config.known_distance_meters = float(known_distance_meters)
        self.config.pixels_per_meter = ppm
        return ppm

    def calibrate_homography(
        self,
        image_points: Sequence[Tuple[float, float]],
        world_points_meters: Sequence[Tuple[float, float]],
    ) -> np.ndarray:
        """Estimate a 3x3 image-to-belt-plane homography (meters) from >= 4 point pairs."""
        if len(image_points) < 4 or len(image_points) != len(world_points_meters):
            raise ValueError(
                "Homography calibration requires >= 4 matching (image, world) point pairs."
            )

        src = np.asarray(image_points, dtype=np.float64)
        dst = np.asarray(world_points_meters, dtype=np.float64)
        method = 0 if len(image_points) == 4 else cv2.RANSAC
        homography, _ = cv2.findHomography(src, dst, method=method)
        if homography is None or not np.all(np.isfinite(homography)):
            raise ValueError("Failed to compute a valid homography matrix from point pairs.")
        if abs(float(np.linalg.det(homography))) < 1e-12:
            raise ValueError("Computed homography matrix is singular/degenerate.")

        self._pixels_per_meter = None
        self._homography = homography
        self.config.mode = "homography"
        self.config.image_points = tuple((float(p[0]), float(p[1])) for p in image_points)
        self.config.world_points_meters = tuple(
            (float(p[0]), float(p[1])) for p in world_points_meters
        )
        return homography.copy()

    def to_world_meters(self, point_px: Tuple[float, float]) -> Tuple[float, float]:
        """Map a single (x, y) pixel coordinate into belt-plane coordinates in meters."""
        if not self.is_ready:
            raise RuntimeError("PhysicalCalibrator is not calibrated.")

        if self._homography is not None:
            pts = np.array([[point_px[0], point_px[1]]], dtype=np.float64)
            world = self.points_to_world_meters(pts)
            return (float(world[0, 0]), float(world[0, 1]))

        assert self._pixels_per_meter is not None
        inv_ppm = 1.0 / self._pixels_per_meter
        return (float(point_px[0]) * inv_ppm, float(point_px[1]) * inv_ppm)

    def points_to_world_meters(self, points_px: np.ndarray) -> np.ndarray:
        """Vectorized conversion of shape (N, 2) pixel coordinates to (N, 2) world meters."""
        if not self.is_ready:
            raise RuntimeError("PhysicalCalibrator is not calibrated.")

        pts = np.asarray(points_px, dtype=np.float64)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"Expected shape (N, 2), got {pts.shape}.")

        if self._homography is not None:
            transformed = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self._homography)
            out = transformed.reshape(-1, 2)
            if not np.all(np.isfinite(out)):
                raise RuntimeError("Homography projection produced non-finite coordinates.")
            return out

        assert self._pixels_per_meter is not None
        return pts / self._pixels_per_meter

    def distance_meters(
        self, point_a_px: Tuple[float, float], point_b_px: Tuple[float, float]
    ) -> float:
        """Physical Euclidean distance in meters between two image pixel coordinates."""
        if self._homography is not None:
            pts = np.array([point_a_px, point_b_px], dtype=np.float64)
            world = self.points_to_world_meters(pts)
            return float(math.hypot(world[1, 0] - world[0, 0], world[1, 1] - world[0, 1]))

        if self._pixels_per_meter is None:
            raise RuntimeError("PhysicalCalibrator is not calibrated.")
        return math.hypot(
            point_b_px[0] - point_a_px[0], point_b_px[1] - point_a_px[1]
        ) / self._pixels_per_meter

    def belt_world_direction(
        self,
        reference_px: Tuple[float, float],
        image_direction_unit: Tuple[float, float],
        step_px: float = 10.0,
    ) -> Tuple[float, float]:
        """Return the unit belt movement vector in world-meter coordinates.

        In orthographic modes, this matches ``image_direction_unit``. In homography
        mode, a local step along ``image_direction_unit`` at ``reference_px`` is
        projected onto the belt plane so directional scale accounts for perspective.
        """
        if not self.is_ready:
            raise RuntimeError("PhysicalCalibrator is not calibrated.")

        ux, uy = image_direction_unit
        if self._homography is None:
            norm = math.hypot(ux, uy)
            if norm <= 1e-9:
                raise ValueError("image_direction_unit must be non-zero.")
            return (ux / norm, uy / norm)

        p0 = (float(reference_px[0]), float(reference_px[1]))
        p1 = (p0[0] + ux * step_px, p0[1] + uy * step_px)
        world = self.points_to_world_meters(np.array([p0, p1], dtype=np.float64))
        wx = float(world[1, 0] - world[0, 0])
        wy = float(world[1, 1] - world[0, 1])
        norm = math.hypot(wx, wy)
        if norm <= 1e-9:
            raise RuntimeError("Degenerate belt direction under homography projection.")
        return (wx / norm, wy / norm)


@dataclass(frozen=True)
class _TrackSample:
    x_m: float
    y_m: float
    timestamp: float


@dataclass
class _TrackState:
    first_centroid_px: Tuple[float, float]
    first_bbox: Tuple[int, int, int, int]
    first_seen_ts: float
    last_centroid_px: Tuple[float, float]
    last_bbox: Tuple[int, int, int, int]
    last_seen_ts: float
    samples: Deque[_TrackSample]
    observations: int = 1
    ema_speed_mps: Optional[float] = None
    category_votes: Dict[str, float] = field(default_factory=dict)


@dataclass
class _CountedRecord:
    track_id: int
    cross_ts: float
    cross_centroid_px: Tuple[float, float]
    cross_bbox: Tuple[int, int, int, int]
    last_seen_ts: float
    last_centroid_px: Tuple[float, float]
    last_bbox: Tuple[int, int, int, int]
    velocity_px_per_s: Tuple[float, float]
    category: str


def _bbox_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _shift_bbox(
    bbox: Tuple[int, int, int, int], dx: float, dy: float
) -> Tuple[float, float, float, float]:
    return (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)


@dataclass(frozen=True)
class AnalyticsResult:
    """Per-frame analytics summary."""

    total_count: int
    newly_counted_ids: List[int]
    object_speeds_mps: Dict[int, Optional[float]]
    active_tracks: int
    category_counts: Dict[str, int] = field(default_factory=dict)


def _cross_2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_on_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = 1e-6
) -> bool:
    if (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    ):
        return abs(_cross_2d(bx - ax, by - ay, px - ax, py - ay)) <= eps * max(
            1.0, math.hypot(bx - ax, by - ay)
        )
    return False


def segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Return True if closed 2D line segments p1->p2 and q1->q2 intersect."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2

    # Fast bounding-box rejection
    if (
        max(x1, x2) + eps < min(x3, x4)
        or max(x3, x4) + eps < min(x1, x2)
        or max(y1, y2) + eps < min(y3, y4)
        or max(y3, y4) + eps < min(y1, y2)
    ):
        return False

    dx12, dy12 = x2 - x1, y2 - y1
    dx34, dy34 = x4 - x3, y4 - y3

    o1 = _cross_2d(dx12, dy12, x3 - x1, y3 - y1)
    o2 = _cross_2d(dx12, dy12, x4 - x1, y4 - y1)
    o3 = _cross_2d(dx34, dy34, x1 - x3, y1 - y3)
    o4 = _cross_2d(dx34, dy34, x2 - x3, y2 - y3)

    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True

    # Collinear / endpoint touching cases
    if _point_on_segment(x3, y3, x1, y1, x2, y2, eps):
        return True
    if _point_on_segment(x4, y4, x1, y1, x2, y2, eps):
        return True
    if _point_on_segment(x1, y1, x3, y3, x4, y4, eps):
        return True
    if _point_on_segment(x2, y2, x3, y3, x4, y4, eps):
        return True
    return False


class ObjectAnalytics:
    """Handles virtual line crossing counting and smoothed timestamped object speeds."""

    def __init__(
        self,
        calibrator: PhysicalCalibrator,
        counting_line: CountingLineConfig,
        belt: BeltConfig,
        speed: SpeedConfig,
        stale_track_timeout_s: float = 10.0,
    ) -> None:
        counting_line.validate()
        belt.validate()
        speed.validate()
        if stale_track_timeout_s <= 0.0:
            raise ValueError("stale_track_timeout_s must be > 0.")

        self.calibrator = calibrator
        self.counting_line = counting_line
        self.belt = belt
        self.speed = speed
        self.stale_track_timeout_s = stale_track_timeout_s

        self._belt_unit_dir = belt.unit_direction
        self._counted_ids: set[int] = set()
        self._suppressed_duplicate_ids: set[int] = set()
        self._counted_records: Dict[int, _CountedRecord] = {}
        self._category_counts: Dict[str, int] = {}
        self._tracks: Dict[int, _TrackState] = {}
        self._last_timestamp: Optional[float] = None

    @property
    def total_count(self) -> int:
        return len(self._counted_ids)

    @property
    def counted_ids(self) -> set[int]:
        return set(self._counted_ids)

    @property
    def category_counts(self) -> Dict[str, int]:
        return dict(self._category_counts)

    def reset(self) -> None:
        """Clear all object counts and track histories."""
        self._counted_ids.clear()
        self._suppressed_duplicate_ids.clear()
        self._counted_records.clear()
        self._category_counts.clear()
        self._tracks.clear()
        self._last_timestamp = None

    def update(
        self,
        tracked_objects: Sequence[TrackedObject],
        timestamp: float,
        frame_size: Tuple[int, int],
    ) -> AnalyticsResult:
        """Update line crossing counts and per-object speeds for the current frame.

        Args:
            tracked_objects: Detections with persistent ByteTrack IDs.
            timestamp: Actual frame timestamp in seconds (monotonically increasing).
            frame_size: ``(frame_width, frame_height)`` in pixels.
        """
        if not math.isfinite(timestamp):
            raise ValueError(f"Timestamp must be finite, got {timestamp}.")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError(
                f"Timestamps must be non-decreasing ({timestamp} < {self._last_timestamp})."
            )
        self._last_timestamp = timestamp

        frame_w, frame_h = frame_size
        line_start, line_end = self.counting_line.resolve(frame_w, frame_h)

        newly_counted: List[int] = []
        object_speeds: Dict[int, Optional[float]] = {}

        for obj in tracked_objects:
            tid = obj.track_id
            curr_px = obj.centroid
            curr_bbox = obj.bbox
            label = obj.class_name.strip() if obj.class_name else "unclassified"
            vote_weight = max(float(obj.confidence), 1e-3)
            state = self._tracks.get(tid)

            if state is None:
                samples: Deque[_TrackSample] = deque(maxlen=self.speed.history_maxlen)
                if self.calibrator.is_ready:
                    wx, wy = self.calibrator.to_world_meters(curr_px)
                    samples.append(_TrackSample(x_m=wx, y_m=wy, timestamp=timestamp))
                self._tracks[tid] = _TrackState(
                    first_centroid_px=curr_px,
                    first_bbox=curr_bbox,
                    first_seen_ts=timestamp,
                    last_centroid_px=curr_px,
                    last_bbox=curr_bbox,
                    last_seen_ts=timestamp,
                    samples=samples,
                    observations=1,
                    category_votes={label: vote_weight},
                )
                object_speeds[tid] = None
                continue

            state.category_votes[label] = state.category_votes.get(label, 0.0) + vote_weight
            state.observations += 1

            # 1. Virtual line crossing check using previous known position -> current position.
            # Retaining last_centroid_px across missed frames lets crossings survive brief occlusions.
            prev_px = state.last_centroid_px
            if (
                tid not in self._counted_ids
                and tid not in self._suppressed_duplicate_ids
                and prev_px != curr_px
            ):
                if segments_intersect(prev_px, curr_px, line_start, line_end):
                    crossed = self.counting_line.bidirectional
                    if not crossed:
                        move_x = curr_px[0] - prev_px[0]
                        move_y = curr_px[1] - prev_px[1]
                        dot_dir = (
                            move_x * self._belt_unit_dir[0]
                            + move_y * self._belt_unit_dir[1]
                        )
                        crossed = dot_dir > 0.0

                    if crossed:
                        best_cat = max(
                            state.category_votes.items(), key=lambda kv: kv[1]
                        )[0]
                        if self._is_duplicate_of_counted(
                            state, curr_px, curr_bbox, timestamp, best_cat
                        ):
                            self._suppressed_duplicate_ids.add(tid)
                        else:
                            self._counted_ids.add(tid)
                            newly_counted.append(tid)
                            self._category_counts[best_cat] = (
                                self._category_counts.get(best_cat, 0) + 1
                            )
                            vel_px = self._estimate_velocity_px(state, curr_px, timestamp)
                            self._counted_records[tid] = _CountedRecord(
                                track_id=tid,
                                cross_ts=timestamp,
                                cross_centroid_px=curr_px,
                                cross_bbox=curr_bbox,
                                last_seen_ts=timestamp,
                                last_centroid_px=curr_px,
                                last_bbox=curr_bbox,
                                velocity_px_per_s=vel_px,
                                category=best_cat,
                            )

            state.last_centroid_px = curr_px
            state.last_bbox = curr_bbox
            state.last_seen_ts = timestamp

            if tid in self._counted_records:
                rec = self._counted_records[tid]
                rec.last_seen_ts = timestamp
                rec.last_centroid_px = curr_px
                rec.last_bbox = curr_bbox
                rec.velocity_px_per_s = self._estimate_velocity_px(
                    state, curr_px, timestamp
                )

            # 2. Timestamped sliding-window speed estimation in physical meters/second.
            if not self.calibrator.is_ready:
                object_speeds[tid] = None
                continue

            wx, wy = self.calibrator.to_world_meters(curr_px)
            # Clear stale history after a genuine occlusion gap longer than max(2*window, 0.5s)
            occlusion_gap_limit = max(2.0 * self.speed.window_seconds, 0.5)
            if state.samples and (timestamp - state.samples[-1].timestamp) > occlusion_gap_limit:
                state.samples.clear()
                state.ema_speed_mps = None

            # Only append if timestamp actually advanced to avoid dt == 0 samples
            if not state.samples or timestamp > state.samples[-1].timestamp:
                state.samples.append(_TrackSample(x_m=wx, y_m=wy, timestamp=timestamp))

            cutoff = timestamp - self.speed.window_seconds - 1e-6
            while len(state.samples) > self.speed.min_samples and state.samples[0].timestamp < cutoff:
                state.samples.popleft()

            object_speeds[tid] = self._compute_windowed_speed(state)

        self._prune_stale_tracks(timestamp)

        return AnalyticsResult(
            total_count=len(self._counted_ids),
            newly_counted_ids=newly_counted,
            object_speeds_mps=object_speeds,
            active_tracks=len(tracked_objects),
            category_counts=dict(self._category_counts),
        )

    def _compute_windowed_speed(self, state: _TrackState) -> Optional[float]:
        if len(state.samples) < self.speed.min_samples:
            return state.ema_speed_mps

        oldest = state.samples[0]
        newest = state.samples[-1]
        dt = newest.timestamp - oldest.timestamp
        if dt < self.speed.min_window_seconds:
            return state.ema_speed_mps

        dist_m = math.hypot(newest.x_m - oldest.x_m, newest.y_m - oldest.y_m)
        raw_speed = dist_m / dt

        alpha = self.speed.ema_alpha
        if state.ema_speed_mps is None:
            state.ema_speed_mps = raw_speed
        else:
            state.ema_speed_mps = alpha * raw_speed + (1.0 - alpha) * state.ema_speed_mps
        return state.ema_speed_mps

    def _prune_stale_tracks(self, current_ts: float) -> None:
        stale_ids = [
            tid
            for tid, st in self._tracks.items()
            if (current_ts - st.last_seen_ts) > self.stale_track_timeout_s
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        dedup_win = self.counting_line.dedup_window_seconds
        stale_records = [
            tid
            for tid, rec in self._counted_records.items()
            if (current_ts - rec.cross_ts) > dedup_win
            and (current_ts - rec.last_seen_ts) > dedup_win
        ]
        for tid in stale_records:
            del self._counted_records[tid]

    @staticmethod
    def _estimate_velocity_px(
        state: _TrackState, curr_px: Tuple[float, float], timestamp: float
    ) -> Tuple[float, float]:
        dt = timestamp - state.first_seen_ts
        if dt <= 1e-3:
            return (0.0, 0.0)
        return (
            (curr_px[0] - state.first_centroid_px[0]) / dt,
            (curr_px[1] - state.first_centroid_px[1]) / dt,
        )

    def _is_duplicate_of_counted(
        self,
        state: _TrackState,
        curr_px: Tuple[float, float],
        curr_bbox: Tuple[int, int, int, int],
        timestamp: float,
        best_cat: str,
    ) -> bool:
        dedup_win = self.counting_line.dedup_window_seconds
        if dedup_win <= 0.0 or not self._counted_records:
            return False

        iou_thresh = self.counting_line.dedup_iou_threshold
        dist_ratio = self.counting_line.dedup_max_center_dist_ratio
        min_dist_px = self.counting_line.dedup_min_center_dist_px

        cur_w = max(1, curr_bbox[2] - curr_bbox[0])
        cur_h = max(1, curr_bbox[3] - curr_bbox[1])
        max_dist = max(min_dist_px, dist_ratio * float(min(cur_w, cur_h)))

        cur_dx = curr_px[0] - state.first_centroid_px[0]
        cur_dy = curr_px[1] - state.first_centroid_px[1]
        cur_norm = math.hypot(cur_dx, cur_dy)

        for rec in self._counted_records.values():
            if (timestamp - rec.cross_ts) > dedup_win and (
                timestamp - rec.last_seen_ts
            ) > dedup_win:
                continue

            # Two coexisting multi-frame tracks with distinct categories are distinct packages
            coexisted = rec.last_seen_ts >= state.first_seen_ts
            if coexisted and state.observations >= 3 and best_cat != rec.category:
                continue

            # Candidate comparisons: live/extrapolated at crossing, and at fragment spawn
            comparisons = []
            dt_cross = max(0.0, timestamp - rec.last_seen_ts)
            vx, vy = rec.velocity_px_per_s
            extrap_dx = vx * dt_cross
            extrap_dy = vy * dt_cross
            comparisons.append(
                (
                    (float(curr_bbox[0]), float(curr_bbox[1]), float(curr_bbox[2]), float(curr_bbox[3])),
                    _shift_bbox(rec.last_bbox, extrap_dx, extrap_dy),
                    curr_px,
                    (rec.last_centroid_px[0] + extrap_dx, rec.last_centroid_px[1] + extrap_dy),
                )
            )
            if dt_cross > 0.05:
                # Track fragmentation: also compare candidate's initial spawn against rec's last box
                comparisons.append(
                    (
                        (
                            float(state.first_bbox[0]),
                            float(state.first_bbox[1]),
                            float(state.first_bbox[2]),
                            float(state.first_bbox[3]),
                        ),
                        (
                            float(rec.last_bbox[0]),
                            float(rec.last_bbox[1]),
                            float(rec.last_bbox[2]),
                            float(rec.last_bbox[3]),
                        ),
                        state.first_centroid_px,
                        rec.last_centroid_px,
                    )
                )

            # Check directional compatibility (allow opposite jitter only on extreme IoU overlap)
            rec_norm = math.hypot(vx, vy)
            opposite_dir = False
            if cur_norm > 5.0 and rec_norm > 5.0:
                cos_sim = (cur_dx * vx + cur_dy * vy) / (cur_norm * rec_norm)
                opposite_dir = cos_sim < -0.5

            for box_a, box_b, c_a, c_b in comparisons:
                iou = _bbox_iou(box_a, box_b)
                dist = math.hypot(c_a[0] - c_b[0], c_a[1] - c_b[1])
                if iou >= 0.75:
                    return True
                if not opposite_dir and iou >= iou_thresh and dist <= max_dist:
                    return True

        return False
