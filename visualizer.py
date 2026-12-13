"""Lightweight OpenCV visualization overlays for conveyor belt monitoring."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from analytics import AnalyticsResult
from belt_speed import BeltSpeedResult
from config import BeltConfig, CountingLineConfig
from detector_tracker import TrackedObject


class Visualizer:
    """Renders bounding boxes, tracks, counting line, belt ROI/flow, and HUD metrics."""

    def __init__(
        self,
        show_roi: bool = True,
        show_flow: bool = False,
        flash_frames: int = 8,
    ) -> None:
        self.show_roi = show_roi
        self.show_flow = show_flow
        self.flash_frames = max(1, int(flash_frames))
        self._flash_remaining = 0

    def reset(self) -> None:
        self._flash_remaining = 0

    def draw(
        self,
        frame: np.ndarray,
        tracked_objects: Sequence[TrackedObject],
        analytics_result: AnalyticsResult,
        belt_result: BeltSpeedResult,
        counting_line: CountingLineConfig,
        belt_config: BeltConfig,
        fps: Optional[float] = None,
        copy: bool = True,
    ) -> np.ndarray:
        """Annotate a BGR frame with tracking, counting, and speed overlays."""
        canvas = frame.copy() if copy else frame
        frame_h, frame_w = canvas.shape[:2]

        if analytics_result.newly_counted_ids:
            self._flash_remaining = self.flash_frames
        elif self._flash_remaining > 0:
            self._flash_remaining -= 1

        if self.show_roi:
            self._draw_belt_roi(canvas, belt_config, frame_w, frame_h)

        if self.show_flow:
            self._draw_flow_vectors(canvas, belt_result)

        self._draw_counting_line(
            canvas, counting_line, belt_config, frame_w, frame_h
        )
        self._draw_objects(canvas, tracked_objects, analytics_result)
        self._draw_hud(canvas, analytics_result, belt_result, fps)
        return canvas

    def _draw_belt_roi(
        self, canvas: np.ndarray, belt_config: BeltConfig, frame_w: int, frame_h: int
    ) -> None:
        poly_pts = belt_config.resolve_polygon_roi(frame_w, frame_h)
        if poly_pts is not None:
            pts_arr = np.round(np.array(poly_pts, dtype=np.float32)).astype(np.int32)
            cv2.polylines(
                canvas,
                [pts_arr.reshape(-1, 1, 2)],
                isClosed=True,
                color=(200, 160, 40),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            for px, py in pts_arr:
                cv2.circle(canvas, (int(px), int(py)), 3, (200, 160, 40), -1)
            label_x = max(6, int(np.min(pts_arr[:, 0])) + 8)
            label_y = max(18, int(np.min(pts_arr[:, 1])) + 20)
            anchor_x = int(np.clip(np.mean(pts_arr[:, 0]), 30, frame_w - 40))
            anchor_y = int(np.clip(np.mean(pts_arr[:, 1]), 30, frame_h - 30))
            label = "BELT POLYGON ROI"
        else:
            rx1, ry1, rx2, ry2 = belt_config.resolve_roi(frame_w, frame_h)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (200, 160, 40), 1, cv2.LINE_AA)
            label_x = rx1 + 6
            label_y = max(16, ry1 + 18)
            anchor_x = max(rx1 + 25, rx2 - 45)
            anchor_y = min(ry2 - 20, ry1 + 25)
            label = "BELT ROI"

        # Draw belt movement direction arrow inside ROI
        ux, uy = belt_config.unit_direction
        end_x = int(round(anchor_x + ux * 26))
        end_y = int(round(anchor_y + uy * 26))
        cv2.arrowedLine(
            canvas,
            (int(anchor_x), int(anchor_y)),
            (end_x, end_y),
            (200, 160, 40),
            2,
            tipLength=0.35,
        )
        cv2.putText(
            canvas,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 160, 40),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_flow_vectors(canvas: np.ndarray, belt_result: BeltSpeedResult) -> None:
        if (
            not belt_result.available
            or belt_result.prev_points_px is None
            or belt_result.curr_points_px is None
        ):
            return
        for p0, p1 in zip(belt_result.prev_points_px, belt_result.curr_points_px):
            x0, y0 = int(round(float(p0[0]))), int(round(float(p0[1])))
            # Magnify short inter-frame flow vectors slightly so direction is visible
            dx = float(p1[0] - p0[0]) * 3.0
            dy = float(p1[1] - p0[1]) * 3.0
            x1 = int(round(float(p0[0]) + dx))
            y1 = int(round(float(p0[1]) + dy))
            cv2.circle(canvas, (x0, y0), 2, (0, 220, 255), -1)
            cv2.line(canvas, (x0, y0), (x1, y1), (0, 220, 255), 1, cv2.LINE_AA)

    def _draw_counting_line(
        self,
        canvas: np.ndarray,
        counting_line: CountingLineConfig,
        belt_config: BeltConfig,
        frame_w: int,
        frame_h: int,
    ) -> None:
        p1, p2 = counting_line.resolve(frame_w, frame_h)
        ip1 = (int(round(p1[0])), int(round(p1[1])))
        ip2 = (int(round(p2[0])), int(round(p2[1])))
        color = (0, 255, 120) if self._flash_remaining > 0 else (0, 140, 255)
        thickness = 3 if self._flash_remaining > 0 else 2
        cv2.line(canvas, ip1, ip2, color, thickness, cv2.LINE_AA)

        if not counting_line.bidirectional:
            mid_x = 0.5 * (p1[0] + p2[0])
            mid_y = 0.5 * (p1[1] + p2[1])
            ux, uy = belt_config.unit_direction
            tip = (int(round(mid_x + ux * 24)), int(round(mid_y + uy * 24)))
            cv2.arrowedLine(
                canvas,
                (int(round(mid_x)), int(round(mid_y))),
                tip,
                color,
                2,
                tipLength=0.35,
            )

    @staticmethod
    def _draw_objects(
        canvas: np.ndarray,
        tracked_objects: Sequence[TrackedObject],
        analytics_result: AnalyticsResult,
    ) -> None:
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj.bbox
            cx, cy = int(round(obj.centroid[0])), int(round(obj.centroid[1]))
            speed = analytics_result.object_speeds_mps.get(obj.track_id)
            speed_str = f"{speed:.2f} m/s" if speed is not None else "-- m/s"
            label = f"ID {obj.track_id} {obj.class_name} | {speed_str}"

            box_color = (
                (0, 255, 120)
                if obj.track_id in analytics_result.newly_counted_ids
                else (60, 210, 80)
            )
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(canvas, (cx, cy), 4, (0, 0, 255), -1)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            label_y = max(y1 - 6, th + 6)
            cv2.rectangle(
                canvas,
                (x1, label_y - th - 4),
                (x1 + tw + 8, label_y + baseline),
                box_color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_hud(
        canvas: np.ndarray,
        analytics_result: AnalyticsResult,
        belt_result: BeltSpeedResult,
        fps: Optional[float],
    ) -> None:
        belt_text = (
            f"{belt_result.speed_mps:.2f} m/s"
            if belt_result.available and belt_result.speed_mps is not None
            else f"N/A ({belt_result.reason})"
        )
        lines: list[Tuple[str, Tuple[int, int, int]]] = [
            (f"Total Passed: {analytics_result.total_count}", (240, 240, 240)),
        ]
        for cat, cnt in sorted(analytics_result.category_counts.items()):
            lines.append((f"  {cat}: {cnt}", (190, 235, 190)))

        belt_color = (240, 240, 240) if belt_result.available else (0, 200, 255)
        lines.append((f"Belt Speed: {belt_text}", belt_color))
        lines.append((f"Active Tracks: {analytics_result.active_tracks}", (240, 240, 240)))
        if fps is not None:
            lines.append((f"Proc FPS: {fps:.1f}", (240, 240, 240)))

        frame_h, frame_w = canvas.shape[:2]
        origin_x, origin_y = 10, 10
        avail_w = max(80, frame_w - origin_x * 2)
        avail_h = max(30, frame_h - origin_y * 2)

        # 2x scaled base layout metrics
        base_font_scale = 1.12
        base_thickness = 2
        base_pad = 20
        base_line_h = 44
        base_min_w = 590

        req_text_w = max(
            cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, base_font_scale, base_thickness)[0][0]
            for text, _ in lines
        )
        req_w = max(base_min_w, req_text_w + base_pad * 2 + 8)
        req_h = base_pad * 2 + base_line_h * len(lines)

        # Preserve full 2x sizing when space allows; scale cleanly down on tiny frames to prevent clipping
        fit_scale = min(1.0, avail_w / float(req_w), avail_h / float(req_h))
        font_scale = max(0.35, base_font_scale * fit_scale)
        thickness = 2 if font_scale >= 0.8 else 1
        pad = max(6, int(round(base_pad * fit_scale)))
        line_h = max(14, int(round(base_line_h * fit_scale)))

        text_metrics = [
            cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            for text, _ in lines
        ]
        max_text_w = max(m[0][0] for m in text_metrics)
        max_text_h = max(m[0][1] for m in text_metrics)
        max_baseline = max(m[1] for m in text_metrics)
        line_h = max(line_h, max_text_h + max_baseline + max(2, int(round(4 * fit_scale))))

        min_w = int(round(base_min_w * fit_scale))
        box_w = min(max(min_w, max_text_w + pad * 2 + 8), avail_w)
        box_h = min(pad * 2 + line_h * len(lines), avail_h)

        hud_region = canvas[origin_y : origin_y + box_h, origin_x : origin_x + box_w]
        dark_bg = np.full_like(hud_region, (20, 20, 20))
        cv2.addWeighted(dark_bg, 0.75, hud_region, 0.25, 0.0, hud_region)
        cv2.rectangle(
            canvas,
            (origin_x, origin_y),
            (origin_x + box_w, origin_y + box_h),
            (90, 90, 90),
            1,
        )

        text_x = origin_x + pad
        first_y = origin_y + pad + max_text_h
        for idx, (text, color) in enumerate(lines):
            y = first_y + idx * line_h
            if y + max_baseline > origin_y + box_h - 2:
                break
            cv2.putText(
                canvas,
                text,
                (text_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
