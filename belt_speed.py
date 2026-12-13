"""Lucas-Kanade sparse optical flow conveyor belt speed estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from analytics import PhysicalCalibrator
from config import BeltConfig


@dataclass(frozen=True)
class BeltSpeedResult:
    """Output of a single belt speed estimation step."""

    speed_mps: Optional[float]
    signed_velocity_mps: Optional[float]
    available: bool
    num_features: int
    num_inliers: int
    reason: str
    prev_points_px: Optional[np.ndarray] = None  # shape (M, 2), full-frame coords
    curr_points_px: Optional[np.ndarray] = None  # shape (M, 2), full-frame coords


class BeltSpeedEstimator:
    """Estimates conveyor belt surface speed via ROI-cropped, masked Lucas-Kanade optical flow."""

    def __init__(self, config: BeltConfig, calibrator: PhysicalCalibrator) -> None:
        config.validate()
        self.config = config
        self.calibrator = calibrator
        self._unit_dir = config.unit_direction

        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None  # shape (N, 1, 2), flow-ROI float32
        self._prev_timestamp: Optional[float] = None
        self._ema_speed_mps: Optional[float] = None

    def reset(self) -> None:
        """Reset optical flow history and EMA smoothing state."""
        self._prev_gray = None
        self._prev_pts = None
        self._prev_timestamp = None
        self._ema_speed_mps = None

    def update(
        self,
        frame: np.ndarray,
        timestamp: float,
        object_bboxes: Sequence[Tuple[int, int, int, int]] = (),
    ) -> BeltSpeedResult:
        """Estimate conveyor belt speed (m/s) for the current frame.

        Args:
            frame: Current BGR or grayscale frame.
            timestamp: Actual frame timestamp in seconds.
            object_bboxes: Detected foreground object boxes ``(x1, y1, x2, y2)`` to mask out.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")
        if not math.isfinite(timestamp):
            raise ValueError(f"Timestamp must be finite, got {timestamp}.")

        frame_h, frame_w = frame.shape[:2]
        roi = self.config.resolve_roi(frame_w, frame_h)
        rx1, ry1, rx2, ry2 = roi

        roi_gray, flow_scale = self._extract_roi_gray(frame, roi)
        flow_h, flow_w = roi_gray.shape
        mask = self._build_roi_mask(flow_h, flow_w, roi, flow_scale, object_bboxes)

        if not self.calibrator.is_ready:
            self._ema_speed_mps = None
            self._store_state(roi_gray, self._detect_features(roi_gray, mask, flow_scale), timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=0 if self._prev_pts is None else len(self._prev_pts),
                num_inliers=0,
                reason="uncalibrated",
            )

        # Initialize on first frame or if ROI / flow resolution changed
        if self._prev_gray is None or self._prev_gray.shape != roi_gray.shape:
            pts = self._detect_features(roi_gray, mask, flow_scale)
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            n_pts = 0 if pts is None else len(pts)
            reason = (
                "insufficient_texture"
                if n_pts < self.config.min_valid_features
                else "initializing"
            )
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=n_pts,
                num_inliers=0,
                reason=reason,
            )

        assert self._prev_timestamp is not None
        dt = timestamp - self._prev_timestamp
        if dt <= 1e-6:
            raise ValueError(
                f"Timestamps must strictly increase ({timestamp} <= {self._prev_timestamp})."
            )

        # If previous frame lacked enough features, try seeding fresh ones now
        if self._prev_pts is None or len(self._prev_pts) < self.config.min_valid_features:
            pts = self._detect_features(roi_gray, mask, flow_scale)
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            n_pts = 0 if pts is None else len(pts)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=n_pts,
                num_inliers=0,
                reason="insufficient_texture"
                if n_pts < self.config.min_valid_features
                else "initializing",
            )

        # Forward and backward Lucas-Kanade tracking within the ROI
        next_pts, st_fwd, err_fwd = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, roi_gray, self._prev_pts, None, **self._lk_params
        )
        if next_pts is None or st_fwd is None or err_fwd is None:
            pts = self._detect_features(roi_gray, mask, flow_scale)
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=0,
                num_inliers=0,
                reason="flow_failed",
            )

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            roi_gray, self._prev_gray, next_pts, None, **self._lk_params
        )

        prev_2d = self._prev_pts.reshape(-1, 2)
        next_2d = next_pts.reshape(-1, 2)
        valid_mask = (st_fwd.reshape(-1) == 1) & (
            err_fwd.reshape(-1) <= self.config.max_lk_error
        )
        if back_pts is not None and st_bwd is not None:
            fb_err = np.linalg.norm(prev_2d - back_pts.reshape(-1, 2), axis=1)
            valid_mask &= (
                (st_bwd.reshape(-1) == 1)
                & np.isfinite(fb_err)
                & (fb_err <= self.config.fb_max_error_px)
            )

        # Ensure tracked points remain finite, inside ROI, and outside current object boxes
        finite_mask = np.isfinite(next_2d).all(axis=1)
        valid_mask &= finite_mask
        if np.any(valid_mask):
            ix = np.clip(np.round(next_2d[:, 0]).astype(int), 0, flow_w - 1)
            iy = np.clip(np.round(next_2d[:, 1]).astype(int), 0, flow_h - 1)
            in_bounds = (
                (next_2d[:, 0] >= 0.0)
                & (next_2d[:, 0] < flow_w)
                & (next_2d[:, 1] >= 0.0)
                & (next_2d[:, 1] < flow_h)
            )
            valid_mask &= in_bounds & (mask[iy, ix] > 0)

        good_prev = prev_2d[valid_mask]
        good_next = next_2d[valid_mask]

        if len(good_next) < self.config.min_valid_features:
            pts = self._replenish_features(roi_gray, mask, good_next, flow_scale)
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=len(good_next),
                num_inliers=0,
                reason="insufficient_tracked_features",
            )

        # Separate moving belt features from stationary background/rail features
        disp_px = good_next - good_prev
        ux, uy = self._unit_dir
        signed_disp_px = disp_px[:, 0] * ux + disp_px[:, 1] * uy
        perp_disp_px = -disp_px[:, 0] * uy + disp_px[:, 1] * ux

        min_mov = self.config.min_moving_disp_px
        moving_mask = (np.abs(signed_disp_px) >= min_mov) & (
            np.abs(signed_disp_px) >= np.abs(perp_disp_px)
        )
        moving_count = int(np.sum(moving_mask))

        # Flag perpendicular flow if coherent motion runs orthogonal to configured belt.direction
        strong_perp = (np.abs(perp_disp_px) >= max(1.0, min_mov)) & (
            np.abs(perp_disp_px) > 2.0 * np.maximum(np.abs(signed_disp_px), 0.25)
        )
        if (
            int(np.sum(strong_perp)) >= self.config.min_valid_features
            and moving_count < self.config.min_valid_features
        ):
            pts = self._replenish_features(roi_gray, mask, good_next, flow_scale)
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=len(good_next),
                num_inliers=0,
                reason="direction_mismatch",
            )

        suppress_pts: Optional[np.ndarray] = None
        if moving_count >= self.config.min_valid_features:
            # Coherent moving belt cluster found; exclude stationary rail/background points
            suppress_pts = good_next[~moving_mask]
            active_prev = good_prev[moving_mask]
            active_next = good_next[moving_mask]
        elif moving_count >= 3:
            # Conflicting stationary background and sparse moving points -> report unavailable
            pts = self._replenish_features(
                roi_gray,
                mask,
                good_next[moving_mask],
                flow_scale,
                suppress_pts_2d=good_next[~moving_mask],
            )
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=len(good_next),
                num_inliers=moving_count,
                reason="low_flow_confidence",
            )
        else:
            active_prev = good_prev
            active_next = good_next

        # Map flow-ROI points back to full-frame pixel coordinates before physical calibration
        active_prev_full = self._to_full_frame(active_prev, rx1, ry1, flow_scale)
        active_next_full = self._to_full_frame(active_next, rx1, ry1, flow_scale)

        prev_world = self.calibrator.points_to_world_meters(active_prev_full)
        curr_world = self.calibrator.points_to_world_meters(active_next_full)
        roi_center = (0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2))
        d_world = self.calibrator.belt_world_direction(roi_center, self._unit_dir)
        d_vec = np.array(d_world, dtype=np.float64)

        delta_world = curr_world - prev_world
        signed_disp_m = delta_world @ d_vec

        # Robust MAD filtering along the belt direction to reject inconsistent/noisy tracks
        med_disp = float(np.median(signed_disp_m))
        abs_dev = np.abs(signed_disp_m - med_disp)
        mad_sigma = 1.4826 * float(np.median(abs_dev))

        p_ref = roi_center
        p_step = (roi_center[0] + ux / flow_scale, roi_center[1] + uy / flow_scale)
        meters_per_flow_px = self.calibrator.distance_meters(p_ref, p_step)
        inlier_band = max(3.0 * mad_sigma, 1.5 * meters_per_flow_px)
        inlier_mask = abs_dev <= inlier_band
        num_inliers = int(np.sum(inlier_mask))
        inlier_ratio = num_inliers / len(signed_disp_m)

        if num_inliers < self.config.min_valid_features or inlier_ratio < 0.5:
            pts = self._replenish_features(
                roi_gray, mask, active_next[inlier_mask], flow_scale, suppress_pts_2d=suppress_pts
            )
            self._ema_speed_mps = None
            self._store_state(roi_gray, pts, timestamp)
            return BeltSpeedResult(
                speed_mps=None,
                signed_velocity_mps=None,
                available=False,
                num_features=len(active_next),
                num_inliers=num_inliers,
                reason="low_flow_confidence",
            )

        inlier_disp_m = float(np.median(signed_disp_m[inlier_mask]))
        signed_vel_mps = inlier_disp_m / dt
        instant_speed_mps = abs(signed_vel_mps)

        alpha = self.config.ema_alpha
        if self._ema_speed_mps is None:
            self._ema_speed_mps = instant_speed_mps
        else:
            self._ema_speed_mps = (
                alpha * instant_speed_mps + (1.0 - alpha) * self._ema_speed_mps
            )

        inlier_prev_full = active_prev_full[inlier_mask]
        inlier_curr_full = active_next_full[inlier_mask]

        pts = self._replenish_features(
            roi_gray, mask, active_next[inlier_mask], flow_scale, suppress_pts_2d=suppress_pts
        )
        self._store_state(roi_gray, pts, timestamp)

        return BeltSpeedResult(
            speed_mps=self._ema_speed_mps,
            signed_velocity_mps=signed_vel_mps,
            available=True,
            num_features=len(active_next),
            num_inliers=num_inliers,
            reason="ok",
            prev_points_px=inlier_prev_full,
            curr_points_px=inlier_curr_full,
        )

    def _extract_roi_gray(
        self, frame: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, float]:
        rx1, ry1, rx2, ry2 = roi
        crop = frame[ry1:ry2, rx1:rx2]
        roi_h, roi_w = crop.shape[:2]
        max_w = self.config.max_flow_width
        flow_scale = 1.0

        if roi_w > max_w:
            scale = max_w / float(roi_w)
            new_w = max(16, int(round(roi_w * scale)))
            new_h = max(16, int(round(roi_h * scale)))
            flow_scale = new_w / float(roi_w)
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if crop.ndim == 2:
            return crop, flow_scale
        if crop.ndim == 3 and crop.shape[2] == 3:
            return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), flow_scale
        if crop.ndim == 3 and crop.shape[2] == 1:
            return crop[:, :, 0], flow_scale
        raise ValueError(f"Unsupported frame shape for grayscale conversion: {frame.shape}.")

    @staticmethod
    def _to_full_frame(
        pts_2d: np.ndarray, rx1: int, ry1: int, flow_scale: float
    ) -> np.ndarray:
        out = pts_2d.astype(np.float64) / flow_scale
        out[:, 0] += float(rx1)
        out[:, 1] += float(ry1)
        return out

    def _build_roi_mask(
        self,
        flow_h: int,
        flow_w: int,
        roi: Tuple[int, int, int, int],
        flow_scale: float,
        object_bboxes: Sequence[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        mask = np.full((flow_h, flow_w), 255, dtype=np.uint8)
        rx1, ry1, _rx2, _ry2 = roi
        pad = self.config.object_mask_padding_px

        for x1, y1, x2, y2 in object_bboxes:
            mx1 = max(0, int(math.floor((int(x1) - pad - rx1) * flow_scale)))
            my1 = max(0, int(math.floor((int(y1) - pad - ry1) * flow_scale)))
            mx2 = min(flow_w, int(math.ceil((int(x2) + pad - rx1) * flow_scale)))
            my2 = min(flow_h, int(math.ceil((int(y2) + pad - ry1) * flow_scale)))
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = 0
        return mask

    def _detect_features(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        flow_scale: float,
        max_corners: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        limit = self.config.max_corners if max_corners is None else max_corners
        if limit <= 0 or not np.any(mask):
            return None

        h, w = gray.shape
        min_dist = max(4, int(round(self.config.min_feature_distance_px * flow_scale)))

        # Use 2x3 spatial tiles when ROI is large enough so bright rails at ROI borders
        # cannot starve interior belt surface corners via global qualityLevel scaling.
        if h >= 48 and w >= 72 and limit >= 12:
            rows, cols = 2, 3
            per_tile = max(2, math.ceil(limit / (rows * cols)))
            tiles: List[np.ndarray] = []
            for r in range(rows):
                ty1 = (r * h) // rows
                ty2 = ((r + 1) * h) // rows
                for c in range(cols):
                    tx1 = (c * w) // cols
                    tx2 = ((c + 1) * w) // cols
                    tile_mask = mask[ty1:ty2, tx1:tx2]
                    if not np.any(tile_mask):
                        continue
                    tpts = cv2.goodFeaturesToTrack(
                        gray[ty1:ty2, tx1:tx2],
                        maxCorners=per_tile,
                        qualityLevel=self.config.feature_quality,
                        minDistance=min_dist,
                        mask=tile_mask,
                        blockSize=7,
                    )
                    if tpts is not None and len(tpts) > 0:
                        tpts[:, 0, 0] += float(tx1)
                        tpts[:, 0, 1] += float(ty1)
                        tiles.append(tpts)
            if not tiles:
                return None
            pts = np.vstack(tiles)[:limit]
        else:
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=limit,
                qualityLevel=self.config.feature_quality,
                minDistance=min_dist,
                mask=mask,
                blockSize=7,
            )

        if pts is None or len(pts) == 0 or self.config.min_corner_contrast_std <= 0.0:
            return pts
        return self._filter_by_local_contrast(gray, pts)

    def _filter_by_local_contrast(
        self, gray: np.ndarray, pts: np.ndarray
    ) -> Optional[np.ndarray]:
        """Reject weak compression-noise corners on smooth, low-texture belts."""
        h, w = gray.shape
        r = 3
        min_std = self.config.min_corner_contrast_std
        keep = []
        for idx, pt in enumerate(pts.reshape(-1, 2)):
            cx = int(round(float(pt[0])))
            cy = int(round(float(pt[1])))
            x1 = max(0, cx - r)
            y1 = max(0, cy - r)
            x2 = min(w, cx + r + 1)
            y2 = min(h, cy + r + 1)
            if x2 > x1 and y2 > y1 and float(np.std(gray[y1:y2, x1:x2])) >= min_std:
                keep.append(idx)
        if not keep:
            return None
        return pts[keep]

    def _replenish_features(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        existing_pts_2d: np.ndarray,
        flow_scale: float,
        suppress_pts_2d: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        if len(existing_pts_2d) >= int(0.6 * self.config.max_corners):
            return existing_pts_2d.reshape(-1, 1, 2).astype(np.float32)

        needed = self.config.max_corners - len(existing_pts_2d)
        if len(existing_pts_2d) == 0 and (suppress_pts_2d is None or len(suppress_pts_2d) == 0):
            return self._detect_features(gray, mask, flow_scale, max_corners=needed)

        replenish_mask = mask.copy()
        radius = max(4, int(round(self.config.min_feature_distance_px * flow_scale)))
        for pt in existing_pts_2d:
            cv2.circle(
                replenish_mask,
                (int(round(float(pt[0]))), int(round(float(pt[1])))),
                radius,
                0,
                -1,
            )
        if suppress_pts_2d is not None:
            for pt in suppress_pts_2d:
                cv2.circle(
                    replenish_mask,
                    (int(round(float(pt[0]))), int(round(float(pt[1])))),
                    radius,
                    0,
                    -1,
                )

        new_pts = self._detect_features(gray, replenish_mask, flow_scale, max_corners=needed)
        existing_reshaped = existing_pts_2d.reshape(-1, 1, 2).astype(np.float32)
        if new_pts is None or len(new_pts) == 0:
            return existing_reshaped if len(existing_reshaped) > 0 else None
        if len(existing_reshaped) == 0:
            return new_pts
        return np.vstack([existing_reshaped, new_pts])

    def _store_state(
        self, gray: np.ndarray, pts: Optional[np.ndarray], timestamp: float
    ) -> None:
        self._prev_gray = gray
        self._prev_pts = pts
        self._prev_timestamp = timestamp
