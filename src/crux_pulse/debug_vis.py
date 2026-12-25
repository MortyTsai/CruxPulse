"""辨識框、腳底點與雙 ROI 視覺化排查工具。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from crux_pulse.config import PolygonNorm, RoisConfig
from crux_pulse.detector import DetectionItem


def _draw_norm_poly(
    img: np.ndarray,
    poly: PolygonNorm,
    color_bgr: tuple[int, int, int],
    label: str,
) -> None:
    h, w = img.shape[:2]
    pts = np.array([[int(x * w), int(y * h)] for x, y in poly], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=color_bgr, thickness=2)
    if len(pts) > 0:
        px, py = int(pts[0][0][0]), max(20, int(pts[0][0][1]) - 8)
        cv2.putText(img, label, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)


def render_detection_debug(
    frame_bgr: np.ndarray,
    detections: list[DetectionItem],
    rois: RoisConfig,
    out_path: Path,
) -> Path:
    """在畫面上繪製 ROI、辨識框與腳底點，方便排查漏檢與 ROI 落點。"""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    _draw_norm_poly(vis, rois.rail_roi, (255, 255, 0), "rail_roi")
    _draw_norm_poly(vis, rois.platform_roi, (0, 255, 0), "platform_roi")
    _draw_norm_poly(vis, rois.rail_edge_roi, (0, 165, 255), "rail_edge_roi")

    person_total = 0
    for det in detections:
        x1, y1 = int(det.x1 * w), int(det.y1 * h)
        x2, y2 = int(det.x2 * w), int(det.y2 * h)
        fx, fy = int(det.foot_point_norm[0] * w), int(det.foot_point_norm[1] * h)

        is_person = det.class_name == "person" or getattr(det, "class_id", None) == 0
        box_color = (0, 220, 0) if is_person else (0, 80, 255)
        if is_person:
            person_total += 1

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(vis, (fx, fy), 5, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"{det.class_name} {det.conf:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            1,
        )

    cv2.putText(
        vis,
        f"Raw detections: {len(detections)} | Person boxes: {person_total}",
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    return out_path