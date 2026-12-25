"""火車事件快照留證與檔案生命週期管理模組。"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from crux_pulse.config import PROJECT_ROOT, RoisConfig, SnapshotsConfig
from crux_pulse.detector import DetectionItem

logger = logging.getLogger("crux_pulse.snapshots")


def _sanitize_token(text: str) -> str:
    """清理檔名片段，避免非法字元。"""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())
    return cleaned.strip("_") or "unknown"


class TrainSnapshotManager:
    """管理火車事件快照的繪製、按日歸檔與自動容量／天數清理。"""

    def __init__(
        self,
        cfg: SnapshotsConfig,
        rois: RoisConfig,
        base_dir: Path,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.cfg = cfg
        self.rois = rois
        self.base_dir = base_dir
        self.project_root = project_root
        self.base_dir = base_dir
        self.minute_dir = base_dir.parent / "minute_snapshots"
        self.project_root = project_root

    def _annotate_frame(
        self,
        frame_bgr: np.ndarray,
        train_det: DetectionItem,
        event_id: str,
        start_dt: datetime,
        peak_dt: datetime,
        duration_sec: float,
        detected_class: str,
        peak_conf: float,
    ) -> np.ndarray:
        """在畫面上繪製 rail_roi、觸發火車框與核對用時間戳資訊條。"""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]

        # 1. 繪製 rail_roi 多邊形
        rail_pts = np.array(
            [[int(x * w), int(y * h)] for x, y in self.rois.rail_roi],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(vis, [rail_pts], isClosed=True, color=(255, 255, 0), thickness=2)
        if len(rail_pts) > 0:
            rx, ry = int(rail_pts[0][0][0]), max(74, int(rail_pts[0][0][1]) - 8)
            cv2.putText(
                vis,
                "rail_roi",
                (rx, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # 2. 繪製最高信心度火車偵測框與中心點
        x1, y1 = int(train_det.x1 * w), int(train_det.y1 * h)
        x2, y2 = int(train_det.x2 * w), int(train_det.y2 * h)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        box_color = (0, 80, 255)  # 橘紅色 (BGR)

        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 3)
        cv2.circle(vis, (cx, cy), 5, (0, 255, 255), -1)

        det_label = f"{train_det.class_name} {train_det.conf:.2f}"
        label_y = max(78, y1 - 8)
        cv2.putText(
            vis,
            det_label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2,
            cv2.LINE_AA,
        )

        # 3. 頂部深色資訊條（方便與時序圖紅點核對）
        banner_h = 62
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

        line1 = (
            f"EVENT: {event_id}  |  CLASS: {detected_class}  |  "
            f"PEAK CONF: {peak_conf:.2f}  |  DURATION: {duration_sec:.1f}s"
        )
        line2 = (
            f"START: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}  |  "
            f"SNAP: {peak_dt.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        cv2.putText(
            vis,
            line1,
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            line2,
            (14, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (180, 235, 255),
            1,
            cv2.LINE_AA,
        )
        return vis

    def save_event_snapshot(
        self,
        frame_bgr: np.ndarray,
        train_det: DetectionItem,
        event_id: str,
        start_dt: datetime,
        peak_dt: datetime,
        duration_sec: float,
        detected_class: str,
        peak_conf: float,
    ) -> str | None:
        """繪製並儲存單次火車事件快照，回傳可供寫入 DB 的相對路徑。"""
        if not self.cfg.enabled:
            return None

        date_dir = self.base_dir / start_dt.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)

        safe_event_id = _sanitize_token(event_id)
        safe_cls = _sanitize_token(detected_class)
        fname = f"{start_dt.strftime('%Y%m%d_%H%M%S')}_{safe_event_id}_{safe_cls}_{peak_conf:.2f}.jpg"
        out_path = date_dir / fname

        vis = self._annotate_frame(
            frame_bgr=frame_bgr,
            train_det=train_det,
            event_id=event_id,
            start_dt=start_dt,
            peak_dt=peak_dt,
            duration_sec=duration_sec,
            detected_class=detected_class,
            peak_conf=peak_conf,
        )

        ok = cv2.imwrite(
            str(out_path),
            vis,
            [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)],
        )
        if not ok:
            logger.warning("火車事件快照寫入失敗：%s", out_path)
            return None

        self.cleanup(now=peak_dt)

        try:
            rel_path = out_path.resolve().relative_to(self.project_root.resolve())
            return rel_path.as_posix()
        except ValueError:
            return out_path.as_posix()

    def cleanup(self, now: datetime | None = None) -> int:
        """依 retention_days 與 max_total_mb 清理過期或超限快照，並移除空日期資料夾。"""
        if not self.base_dir.exists():
            return 0
        if self.cfg.retention_days <= 0 and self.cfg.max_total_mb <= 0:
            return 0

        removed = 0
        ref_dt = now or datetime.now().astimezone()
        ref_ts = ref_dt.timestamp()

        entries: list[tuple[float, int, Path]] = []
        for jpg_path in self.base_dir.rglob("*.jpg"):
            try:
                st = jpg_path.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, jpg_path))

        # 1. 依保留天數清理
        kept: list[tuple[float, int, Path]] = []
        if self.cfg.retention_days > 0:
            cutoff_ts = (ref_dt - timedelta(days=self.cfg.retention_days)).timestamp()
            for mtime, size, path in entries:
                if mtime < cutoff_ts and mtime <= ref_ts:
                    try:
                        path.unlink()
                        removed += 1
                    except OSError:
                        kept.append((mtime, size, path))
                else:
                    kept.append((mtime, size, path))
        else:
            kept = entries

        # 2. 依總容量上限清理（由最舊檔案開始刪）
        if self.cfg.max_total_mb > 0 and kept:
            max_bytes = int(self.cfg.max_total_mb * 1024 * 1024)
            total_bytes = sum(item[1] for item in kept)
            if total_bytes > max_bytes:
                kept.sort(key=lambda item: (item[0], item[2].name))
                for _mtime, size, path in kept:
                    if total_bytes <= max_bytes:
                        break
                    try:
                        path.unlink()
                        total_bytes -= size
                        removed += 1
                    except OSError:
                        continue

        # 3. 清理空日期子資料夾
        for sub_dir in sorted(self.base_dir.rglob("*"), reverse=True):
            if sub_dir.is_dir():
                try:
                    sub_dir.rmdir()
                except OSError:
                    pass

        if removed > 0:
            logger.info("已自動清理 %d 張舊火車事件快照（目錄：%s）。", removed, self.base_dir)
        return removed

    def save_minute_snapshot(
            self,
            frame_bgr: np.ndarray,
            minute_dt: datetime,
            person_dets: list[DetectionItem],
            person_median: float,
            rail_edge_ratio: float,
            brightness: float,
            is_train_present: int,
            target_width: int = 640,
            jpeg_quality: int = 65,
    ) -> str | None:
        """儲存每分鐘低畫質留證快照（含 ROI、行人偵測框與指標資訊條），供離群時段人工審核。"""
        if not self.cfg.enabled:
            return None

        # 先縮圖再繪製，兼顧效能與線條／文字清晰度
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w > target_width:
            scale = target_width / float(orig_w)
            vis = cv2.resize(
                frame_bgr,
                (target_width, max(1, int(round(orig_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            vis = frame_bgr.copy()

        h, w = vis.shape[:2]

        # 1. 繪製三個 ROI 多邊形（鐵道=青、平台=綠、欄杆前排=黃）
        roi_specs = [
            (self.rois.rail_roi, (255, 255, 0)),
            (self.rois.platform_roi, (0, 220, 0)),
            (self.rois.rail_edge_roi, (0, 220, 255)),
        ]
        for poly, color in roi_specs:
            if poly:
                pts = np.array(
                    [[int(x * w), int(y * h)] for x, y in poly],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=1)

        # 2. 繪製平台內行人偵測框與腳底點
        for det in person_dets:
            x1, y1 = int(det.x1 * w), int(det.y1 * h)
            x2, y2 = int(det.x2 * w), int(det.y2 * h)
            fx, fy = int(det.foot_point_norm[0] * w), int(det.foot_point_norm[1] * h)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.circle(vis, (fx, fy), 2, (0, 0, 255), -1)

        # 3. 頂部深色資訊條
        banner_h = 30
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

        train_flag = "YES" if int(is_train_present) == 1 else "NO"
        info_line = (
            f"{minute_dt.strftime('%Y-%m-%d %H:%M')} | "
            f"P:{person_median:.1f} | EDGE:{rail_edge_ratio:.2f} | "
            f"BRI:{brightness:.0f} | TRAIN:{train_flag}"
        )
        cv2.putText(
            vis,
            info_line,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        date_dir = self.minute_dir / minute_dt.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        out_path = date_dir / f"{minute_dt.strftime('%H%M')}.jpg"

        ok = cv2.imwrite(
            str(out_path),
            vis,
            [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)],
        )
        if not ok:
            logger.warning("每分鐘快照寫入失敗：%s", out_path)
            return None

        # 每整點清理一次過期每分鐘快照，避免每分鐘重複掃描硬碟
        if minute_dt.minute == 0:
            self._cleanup_minute_dir(now=minute_dt)

        try:
            rel_path = out_path.resolve().relative_to(self.project_root.resolve())
            return rel_path.as_posix()
        except ValueError:
            return out_path.as_posix()

    def _cleanup_minute_dir(self, now: datetime | None = None) -> int:
        """依 retention_days 清理過期的每分鐘快照與空資料夾（不與火車快照共用容量上限）。"""
        if not self.minute_dir.exists() or self.cfg.retention_days <= 0:
            return 0

        removed = 0
        ref_dt = now or datetime.now().astimezone()
        cutoff_ts = (ref_dt - timedelta(days=self.cfg.retention_days)).timestamp()

        for jpg_path in self.minute_dir.rglob("*.jpg"):
            try:
                if jpg_path.stat().st_mtime < cutoff_ts:
                    jpg_path.unlink()
                    removed += 1
            except OSError:
                continue

        for sub_dir in sorted(self.minute_dir.rglob("*"), reverse=True):
            if sub_dir.is_dir():
                try:
                    sub_dir.rmdir()
                except OSError:
                    pass
        return removed