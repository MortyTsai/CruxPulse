"""多良車站雙 ROI 分析、火車事件狀態機與時間窗聚合模組。"""

from __future__ import annotations

import logging
import statistics
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np

from crux_pulse.config import AppConfig, PolygonNorm
from crux_pulse.detector import DetectionItem, FrameQuality
from crux_pulse.storage import (
    HeatmapBinRow,
    PlatformMetricRow,
    StorageManager,
    TrainEventRow,
)

if TYPE_CHECKING:
    from crux_pulse.snapshots import TrainSnapshotManager

logger = logging.getLogger("crux_pulse.analyzer")


class _ActiveTrainState(NamedTuple):
    event_id: str
    start_epoch: float
    start_iso: str
    last_seen_epoch: float
    last_seen_iso: str
    detected_class: str
    peak_conf: float


def _point_in_polygon(pt: tuple[float, float], polygon: PolygonNorm) -> bool:
    """使用 OpenCV pointPolygonTest 判斷正規化座標點是否位於多邊形內或邊界上。"""
    contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    dist = cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), measureDist=False)
    return dist >= 0.0


class DuoliangAnalyzer:
    """處理逐幀偵測結果，維護火車事件狀態機並定期落盤至 SQLite。"""

    def __init__(
        self,
        cfg: AppConfig,
        storage: StorageManager,
        snapshot_manager: TrainSnapshotManager | None = None,
    ) -> None:
        self.cfg = cfg
        self.storage = storage
        self.snapshot_manager = snapshot_manager
        self.det_cfg = cfg.detector
        self.ana_cfg = cfg.analyzer
        self.rois = cfg.rois

        self.min_train_conf: float = float(getattr(self.det_cfg, "min_train_conf", 0.48))
        self.train_maintain_conf: float = float(getattr(self.det_cfg, "train_maintain_conf", 0.35))
        self.train_motion_min_diff: float = float(getattr(self.det_cfg, "train_motion_min_diff", 0.0))
        self.train_pending_max_misses: int = int(getattr(self.ana_cfg, "train_pending_max_misses", 1))
        self.train_pending_max_gap_sec: float = float(getattr(self.ana_cfg, "train_pending_max_gap_sec", 1.2))

        # 每分鐘緩衝區
        self._minute_bucket_key: str | None = None
        self._person_counts: list[int] = []
        self._rail_edge_ratios: list[float] = []
        self._confs: list[float] = []
        self._brightness_vals: list[float] = []
        self._sharpness_vals: list[float] = []
        self._train_seen_in_minute: bool = False
        self._minute_bucket_dt: datetime | None = None
        self._minute_last_frame: np.ndarray | None = None
        self._minute_last_persons: list[DetectionItem] = []

        # 前一幀灰階圖（用於靜態欄杆幀差過濾）
        self._prev_gray: np.ndarray | None = None

        # 火車事件狀態機
        self._first_seen_epoch: float | None = None
        self._first_seen_iso: str = ""
        self._pending_miss_count: int = 0
        self._pending_peak_det: DetectionItem | None = None
        self._pending_peak_frame: np.ndarray | None = None
        self._pending_peak_epoch: float = 0.0
        self._pending_last_seen_epoch: float | None = None

        self._active_train: _ActiveTrainState | None = None
        self._active_peak_det: DetectionItem | None = None
        self._active_peak_frame: np.ndarray | None = None
        self._active_peak_epoch: float = 0.0

        # 15 分鐘熱力圖網格緩衝區
        self._heatmap_bucket_key: str | None = None
        self._heatmap_grids: dict[int, np.ndarray] = {
            0: np.zeros((self.ana_cfg.heatmap_grid_rows, self.ana_cfg.heatmap_grid_cols), dtype=np.int32),
            1: np.zeros((self.ana_cfg.heatmap_grid_rows, self.ana_cfg.heatmap_grid_cols), dtype=np.int32),
        }

    @staticmethod
    def _minute_key(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%dT%H:%M:00%z")

    def _heatmap_key(self, dt: datetime) -> str:
        bucket_min = (dt.minute // self.ana_cfg.heatmap_flush_minutes) * self.ana_cfg.heatmap_flush_minutes
        floored = dt.replace(minute=bucket_min, second=0, microsecond=0)
        return floored.isoformat(timespec="seconds")

    def _record_heatmap_point(self, pt: tuple[float, float], train_state: int) -> None:
        cols = self.ana_cfg.heatmap_grid_cols
        rows = self.ana_cfg.heatmap_grid_rows
        gx = min(cols - 1, max(0, int(pt[0] * cols)))
        gy = min(rows - 1, max(0, int(pt[1] * rows)))
        self._heatmap_grids[train_state][gy, gx] += 1

    def _clear_pending_train(self) -> None:
        self._first_seen_epoch = None
        self._first_seen_iso = ""
        self._pending_last_seen_epoch = None
        self._pending_miss_count = 0
        self._pending_peak_det = None
        self._pending_peak_frame = None
        self._pending_peak_epoch = 0.0

    def _has_sufficient_motion(
        self,
        det: DetectionItem,
        cur_gray: np.ndarray | None,
    ) -> bool:
        """檢查候選火車框內是否有足夠的跨幀像素變化，濾除靜止欄杆與陰影。"""
        if self.train_motion_min_diff <= 0.0:
            return True
        if cur_gray is None or self._prev_gray is None:
            return True
        if cur_gray.shape != self._prev_gray.shape:
            return True

        h, w = cur_gray.shape[:2]
        x1 = max(0, min(w - 1, int(det.x1 * w)))
        y1 = max(0, min(h - 1, int(det.y1 * h)))
        x2 = max(x1 + 1, min(w, int(det.x2 * w)))
        y2 = max(y1 + 1, min(h, int(det.y2 * h)))

        cur_crop = cur_gray[y1:y2, x1:x2]
        prev_crop = self._prev_gray[y1:y2, x1:x2]
        if cur_crop.size == 0:
            return False

        # 改看框內變動前 15% 像素強度（P85），避免斜向火車大框內的靜態背景稀釋移動訊號
        diff = cv2.absdiff(cur_crop, prev_crop)
        motion_score = float(np.percentile(diff, 85))
        if motion_score < self.train_motion_min_diff:
            logger.debug(
                "略過靜態火車誤判候選：%s (conf=%.2f, motion_p85=%.2f < %.2f)",
                det.class_name,
                det.conf,
                motion_score,
                self.train_motion_min_diff,
            )
            return False
        return True

    def _flush_minute(self) -> None:
        if self._minute_bucket_key is None or not self._person_counts:
            return

        row = PlatformMetricRow(
            timestamp=self._minute_bucket_key,
            person_median=float(statistics.median(self._person_counts)),
            person_max=int(max(self._person_counts)),
            rail_edge_ratio=float(statistics.mean(self._rail_edge_ratios)) if self._rail_edge_ratios else 0.0,
            avg_conf=float(statistics.mean(self._confs)) if self._confs else 0.0,
            brightness=float(statistics.mean(self._brightness_vals)),
            sharpness=float(statistics.mean(self._sharpness_vals)),
            is_train_present=1 if self._train_seen_in_minute else 0,
            sample_count=len(self._person_counts),
        )
        self.storage.insert_platform_metric(row)

        if (
            self.snapshot_manager is not None
            and self._minute_last_frame is not None
            and self._minute_bucket_dt is not None
        ):
            self.snapshot_manager.save_minute_snapshot(
                frame_bgr=self._minute_last_frame,
                minute_dt=self._minute_bucket_dt,
                person_dets=self._minute_last_persons,
                person_median=row.person_median,
                rail_edge_ratio=row.rail_edge_ratio,
                brightness=row.brightness,
                is_train_present=row.is_train_present,
            )

        self._person_counts.clear()
        self._rail_edge_ratios.clear()
        self._confs.clear()
        self._brightness_vals.clear()
        self._sharpness_vals.clear()
        self._train_seen_in_minute = False
        self._minute_last_frame = None
        self._minute_last_persons.clear()

    def _flush_heatmap(self) -> None:
        if self._heatmap_bucket_key is None:
            return

        rows: list[HeatmapBinRow] = []
        for train_state, grid in self._heatmap_grids.items():
            nz_y, nz_x = np.nonzero(grid)
            for gy, gx in zip(nz_y, nz_x):
                rows.append(
                    HeatmapBinRow(
                        timestamp=self._heatmap_bucket_key,
                        grid_x=int(gx),
                        grid_y=int(gy),
                        hit_count=int(grid[gy, gx]),
                        train_state=int(train_state),
                    )
                )
            grid.fill(0)

        self.storage.insert_heatmap_bins(rows)

    def _finalize_active_train(self) -> None:
        if self._active_train is None:
            return
        st = self._active_train
        duration = round(max(0.0, st.last_seen_epoch - st.start_epoch), 2)

        snapshot_path: str | None = None
        if (
            self.snapshot_manager is not None
            and self._active_peak_frame is not None
            and self._active_peak_det is not None
        ):
            try:
                start_dt = datetime.fromtimestamp(st.start_epoch).astimezone()
                peak_dt = datetime.fromtimestamp(self._active_peak_epoch).astimezone()
                snapshot_path = self.snapshot_manager.save_event_snapshot(
                    frame_bgr=self._active_peak_frame,
                    train_det=self._active_peak_det,
                    event_id=st.event_id,
                    start_dt=start_dt,
                    peak_dt=peak_dt,
                    duration_sec=duration,
                    detected_class=st.detected_class,
                    peak_conf=st.peak_conf,
                )
            except Exception as exc:
                logger.warning("儲存火車事件快照時發生例外 (%s)：%s", st.event_id, exc)

        self.storage.insert_train_event(
            TrainEventRow(
                event_id=st.event_id,
                start_time=st.start_iso,
                end_time=st.last_seen_iso,
                duration_sec=duration,
                detected_class=st.detected_class,
                peak_conf=round(st.peak_conf, 4),
                snapshot_path=snapshot_path,
            )
        )
        self._active_train = None
        self._active_peak_det = None
        self._active_peak_frame = None
        self._active_peak_epoch = 0.0

    def _update_train_state(
        self,
        train_hits: list[DetectionItem],
        captured_at: float,
        iso_ts: str,
        frame: np.ndarray | None = None,
    ) -> bool:
        """更新火車狀態機，回傳此幀是否處於確認中的火車事件狀態。"""
        has_hit = len(train_hits) > 0
        best_hit = max(train_hits, key=lambda d: d.conf) if has_hit else None

        if has_hit and best_hit is not None:
            if self._active_train is None:
                # 若距離上一次 pending 命中已超過容許間隔，視為新事件重新起算
                if (
                    self._first_seen_epoch is not None
                    and self._pending_last_seen_epoch is not None
                    and (captured_at - self._pending_last_seen_epoch) > self.train_pending_max_gap_sec
                ):
                    self._clear_pending_train()

                self._pending_miss_count = 0
                if self._first_seen_epoch is None:
                    self._first_seen_epoch = captured_at
                    self._first_seen_iso = iso_ts
                    self._pending_last_seen_epoch = captured_at
                    self._pending_peak_det = best_hit
                    self._pending_peak_frame = frame.copy() if frame is not None else None
                    self._pending_peak_epoch = captured_at
                else:
                    self._pending_last_seen_epoch = captured_at
                    if self._pending_peak_det is None or best_hit.conf >= self._pending_peak_det.conf:
                        self._pending_peak_det = best_hit
                        self._pending_peak_frame = frame.copy() if frame is not None else None
                        self._pending_peak_epoch = captured_at

                    if (captured_at - self._first_seen_epoch) >= self.ana_cfg.train_confirm_sec:
                        peak_det = self._pending_peak_det or best_hit
                        self._active_train = _ActiveTrainState(
                            event_id=f"train_{int(self._first_seen_epoch)}_{uuid.uuid4().hex[:6]}",
                            start_epoch=self._first_seen_epoch,
                            start_iso=self._first_seen_iso,
                            last_seen_epoch=captured_at,
                            last_seen_iso=iso_ts,
                            detected_class=peak_det.class_name,
                            peak_conf=peak_det.conf,
                        )
                        self._active_peak_det = peak_det
                        self._active_peak_frame = self._pending_peak_frame
                        self._active_peak_epoch = self._pending_peak_epoch
                        self._clear_pending_train()
            else:
                self._pending_miss_count = 0
                new_peak_conf = self._active_train.peak_conf
                new_detected_class = self._active_train.detected_class
                if best_hit.conf > self._active_train.peak_conf:
                    new_peak_conf = best_hit.conf
                    new_detected_class = best_hit.class_name
                    self._active_peak_det = best_hit
                    self._active_peak_frame = frame.copy() if frame is not None else None
                    self._active_peak_epoch = captured_at

                self._active_train = _ActiveTrainState(
                    event_id=self._active_train.event_id,
                    start_epoch=self._active_train.start_epoch,
                    start_iso=self._active_train.start_iso,
                    last_seen_epoch=captured_at,
                    last_seen_iso=iso_ts,
                    detected_class=new_detected_class,
                    peak_conf=new_peak_conf,
                )
        else:
            if self._active_train is not None:
                if (captured_at - self._active_train.last_seen_epoch) >= self.ana_cfg.train_clear_sec:
                    self._finalize_active_train()
            elif self._first_seen_epoch is not None:
                self._pending_miss_count += 1
                gap_exceeded = (
                    self._pending_last_seen_epoch is not None
                    and (captured_at - self._pending_last_seen_epoch) > self.train_pending_max_gap_sec
                )
                if self._pending_miss_count > self.train_pending_max_misses or gap_exceeded:
                    self._clear_pending_train()

        return self._active_train is not None

    def process_frame(
        self,
        detections: list[DetectionItem],
        quality: FrameQuality,
        captured_at: float,
        frame: np.ndarray | None = None,
    ) -> None:
        """處理單一取樣幀的偵測結果與畫面品質。"""
        local_dt = datetime.fromtimestamp(captured_at).astimezone()
        iso_ts = local_dt.isoformat(timespec="seconds")
        min_key = self._minute_key(local_dt)
        hm_key = self._heatmap_key(local_dt)

        if self._minute_bucket_key is None:
            self._minute_bucket_key = min_key
            self._minute_bucket_dt = local_dt.replace(second=0, microsecond=0)
        elif min_key != self._minute_bucket_key:
            self._flush_minute()
            self._minute_bucket_key = min_key
            self._minute_bucket_dt = local_dt.replace(second=0, microsecond=0)

        if self._heatmap_bucket_key is None:
            self._heatmap_bucket_key = hm_key
        elif hm_key != self._heatmap_bucket_key:
            self._flush_heatmap()
            self._heatmap_bucket_key = hm_key

        cur_gray: np.ndarray | None = None
        if frame is not None:
            cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        effective_train_conf = (
            min(self.min_train_conf, self.train_maintain_conf)
            if self._active_train is not None
            else self.min_train_conf
        )

        train_hits: list[DetectionItem] = []
        platform_persons: list[DetectionItem] = []
        edge_person_count = 0

        for det in detections:
            foot_pt = det.foot_point_norm
            center_pt = ((det.x1 + det.x2) * 0.5, (det.y1 + det.y2) * 0.5)

            # 左區鐵道 ROI 無公路，train/bus/truck 需達門檻且框內有實際移動才視為火車候選
            if det.class_id in self.det_cfg.train_class_ids and det.conf >= effective_train_conf:
                if (
                        _point_in_polygon(center_pt, self.rois.rail_roi)
                        and not _point_in_polygon(center_pt, self.rois.platform_roi)
                        and self._has_sufficient_motion(det, cur_gray)
                ):
                    train_hits.append(det)

            elif det.class_id == self.det_cfg.person_class_id:
                if _point_in_polygon(foot_pt, self.rois.platform_roi):
                    platform_persons.append(det)
                    if _point_in_polygon(foot_pt, self.rois.rail_edge_roi):
                        edge_person_count += 1

        if cur_gray is not None:
            self._prev_gray = cur_gray

        train_active = self._update_train_state(train_hits, captured_at, iso_ts, frame=frame)
        train_state_int = 1 if train_active else 0

        p_count = len(platform_persons)
        edge_ratio = (edge_person_count / p_count) if p_count > 0 else 0.0
        frame_confs = [d.conf for d in [*platform_persons, *train_hits]]
        avg_conf = float(statistics.mean(frame_confs)) if frame_confs else 0.0

        self._person_counts.append(p_count)
        self._rail_edge_ratios.append(edge_ratio)
        if frame_confs:
            self._confs.append(avg_conf)
        self._brightness_vals.append(quality.brightness)
        self._sharpness_vals.append(quality.sharpness)
        if train_active:
            self._train_seen_in_minute = True
        if frame is not None:
            self._minute_last_frame = frame
            self._minute_last_persons = list(platform_persons)
        for person_det in platform_persons:
            self._record_heatmap_point(person_det.foot_point_norm, train_state_int)

    def flush_all(self) -> None:
        """管線停止或工作階段結束時，將剩餘緩衝區與進行中的火車事件強制落盤。"""
        self._clear_pending_train()
        self._finalize_active_train()
        self._flush_minute()
        self._flush_heatmap()
        self._prev_gray = None