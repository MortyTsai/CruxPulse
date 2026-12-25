"""測試 DuoliangAnalyzer 的雙 ROI 判斷、火車事件狀態機與每分鐘聚合。"""

from __future__ import annotations

import pytest
import numpy as np

from crux_pulse.analyzer import DuoliangAnalyzer
from crux_pulse.config import (
    AnalyzerConfig,
    AppConfig,
    DetectorConfig,
    LocationConfig,
    ProjectConfig,
    RoisConfig,
    ScheduleConfig,
    StorageConfig,
    StreamConfig,
    SnapshotsConfig,
)
from crux_pulse.detector import DetectionItem, FrameQuality, Yolo26Detector
from crux_pulse.storage import StorageManager
from crux_pulse.snapshots import TrainSnapshotManager


def _make_config(tmp_path) -> AppConfig:
    return AppConfig(
        project=ProjectConfig(),
        stream=StreamConfig(youtube_url="https://example.com/live"),
        schedule=ScheduleConfig(enabled=False),
        location=LocationConfig(),
        detector=DetectorConfig(
            cuda_model_path="models/yolo26s.pt",
            openvino_model_path="models/yolo26n_openvino_model",
            conf_threshold=0.25,
            person_class_id=0,
            train_class_ids=[5, 6, 7],
        ),
        analyzer=AnalyzerConfig(
            train_confirm_sec=1.5,
            train_clear_sec=5.0,
            metrics_flush_sec=60,
            heatmap_flush_minutes=15,
            heatmap_grid_cols=10,
            heatmap_grid_rows=10,
        ),
        rois=RoisConfig(
            rail_roi=[(0.0, 0.2), (0.45, 0.2), (0.45, 0.8), (0.0, 0.8)],
            platform_roi=[(0.5, 0.2), (1.0, 0.2), (1.0, 0.9), (0.5, 0.9)],
            rail_edge_roi=[(0.5, 0.2), (0.65, 0.2), (0.65, 0.9), (0.5, 0.9)],
        ),
        storage=StorageConfig(db_path=str(tmp_path / "test.db")),
    )


def test_train_event_lifecycle_and_noise_filter(tmp_path):
    cfg = _make_config(tmp_path)
    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage)

    q = FrameQuality(brightness=120.0, sharpness=150.0)
    t0 = 1_700_000_000.0

    # 1. 短暫 0.5 秒誤判（小於 train_confirm_sec=1.5s），不應產生正式火車事件
    short_train = [DetectionItem(6, "train", 0.8, 0.1, 0.4, 0.3, 0.6)]
    analyzer.process_frame(short_train, q, t0)
    analyzer.process_frame(short_train, q, t0 + 0.5)
    analyzer.process_frame([], q, t0 + 6.0)
    assert storage.count_rows("train_events") == 0

    # 2. 持續 2.5 秒的火車經過，接著 6 秒無火車 -> 應產生 1 筆正式火車事件
    train_start = t0 + 10.0
    for offset in [0.0, 1.0, 1.6, 2.5]:
        det = DetectionItem(6, "train", 0.91, 0.1, 0.4, 0.35, 0.65)
        analyzer.process_frame([det], q, train_start + offset)

    analyzer.process_frame([], q, train_start + 9.0)
    assert storage.count_rows("train_events") == 1

    cur = storage.conn.execute("SELECT duration_sec, peak_conf FROM train_events")
    row = cur.fetchone()
    assert row["duration_sec"] == pytest.approx(2.5, abs=0.05)
    assert row["peak_conf"] == pytest.approx(0.91, abs=0.01)
    storage.close()


def test_platform_occupancy_and_rail_edge_ratio(tmp_path):
    cfg = _make_config(tmp_path)
    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage)

    q = FrameQuality(brightness=140.0, sharpness=180.0)
    t0 = 1_700_000_100.0

    # 2 位在欄杆前排 (x_center=0.58, y_bottom=0.50)，1 位在平台後方 (x_center=0.85, y_bottom=0.50)
    # 另有 1 位在左區鐵道內（不應算進平台人數）
    persons = [
        DetectionItem(0, "person", 0.8, 0.55, 0.3, 0.61, 0.50),
        DetectionItem(0, "person", 0.7, 0.55, 0.3, 0.61, 0.50),
        DetectionItem(0, "person", 0.9, 0.82, 0.3, 0.88, 0.50),
        DetectionItem(0, "person", 0.6, 0.10, 0.3, 0.20, 0.50),
    ]
    analyzer.process_frame(persons, q, t0)
    analyzer.flush_all()

    assert storage.count_rows("platform_metrics_1m") == 1
    row = storage.conn.execute("SELECT person_median, person_max, rail_edge_ratio FROM platform_metrics_1m").fetchone()
    assert row["person_median"] == 3.0
    assert row["person_max"] == 3
    assert row["rail_edge_ratio"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert storage.count_rows("heatmap_bins_15m") > 0
    storage.close()

def test_train_event_snapshot_peak_capture_and_cleanup(tmp_path):
    cfg = _make_config(tmp_path)
    snap_dir = tmp_path / "train_snapshots"
    snap_cfg = SnapshotsConfig(enabled=True, output_dir=str(snap_dir), jpeg_quality=85)
    snap_mgr = TrainSnapshotManager(snap_cfg, cfg.rois, base_dir=snap_dir, project_root=tmp_path)

    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage, snapshot_manager=snap_mgr)

    q = FrameQuality(brightness=120.0, sharpness=150.0)
    frame_low = np.full((360, 640, 3), 50, dtype=np.uint8)
    frame_peak = np.full((360, 640, 3), 180, dtype=np.uint8)
    t0 = 1_700_000_000.0

    # 1. 短暫誤判（0.5s < 1.5s）不應留下快照
    short_det = [DetectionItem(6, "train", 0.85, 0.1, 0.4, 0.3, 0.6)]
    analyzer.process_frame(short_det, q, t0, frame=frame_low)
    analyzer.process_frame(short_det, q, t0 + 0.5, frame=frame_low)
    analyzer.process_frame([], q, t0 + 6.0, frame=frame_low)
    assert list(snap_dir.rglob("*.jpg")) == []

    # 2. 正式火車事件：先 0.72，中間出現 0.94 最高信心，後降回 0.80 -> 應只存 1 張 0.94 快照
    ts = t0 + 20.0
    analyzer.process_frame([DetectionItem(6, "train", 0.72, 0.1, 0.4, 0.3, 0.6)], q, ts, frame=frame_low)
    analyzer.process_frame([DetectionItem(6, "train", 0.94, 0.1, 0.4, 0.35, 0.65)], q, ts + 1.0, frame=frame_peak)
    analyzer.process_frame([DetectionItem(6, "train", 0.80, 0.1, 0.4, 0.35, 0.65)], q, ts + 2.0, frame=frame_low)
    analyzer.process_frame([], q, ts + 8.0, frame=frame_low)

    saved = list(snap_dir.rglob("*.jpg"))
    assert len(saved) == 1
    assert "_train_0.94.jpg" in saved[0].name

    row = storage.conn.execute("SELECT snapshot_path, peak_conf FROM train_events").fetchone()
    assert row["peak_conf"] == pytest.approx(0.94, abs=0.01)
    assert row["snapshot_path"] is not None
    assert (tmp_path / row["snapshot_path"]).exists()
    storage.close()

def _make_test_config(
    *,
    min_train_conf: float = 0.48,
    train_maintain_conf: float = 0.35,
    train_motion_min_diff: float = 7.0,
    train_confirm_sec: float = 1.5,
    train_pending_max_misses: int = 1,
    train_pending_max_gap_sec: float = 1.2,
    train_clear_sec: float = 5.0,
) -> AppConfig:
    return AppConfig(
        stream=StreamConfig(youtube_url="https://example.com/live"),
        detector=DetectorConfig(
            min_train_conf=min_train_conf,
            train_maintain_conf=train_maintain_conf,
            train_motion_min_diff=train_motion_min_diff,
        ),
        analyzer=AnalyzerConfig(
            train_confirm_sec=train_confirm_sec,
            train_pending_max_misses=train_pending_max_misses,
            train_pending_max_gap_sec=train_pending_max_gap_sec,
            train_clear_sec=train_clear_sec,
        ),
        rois=RoisConfig(
            rail_roi=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
            platform_roi=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
            rail_edge_roi=[(0.5, 0.0), (0.7, 0.0), (0.7, 1.0), (0.5, 1.0)],
        ),
    )


def test_static_railing_false_positive_filtered_by_motion() -> None:
    """靜態欄杆（無幀差）即使高於進場門檻也應被濾除；有移動的火車則正常成立。"""
    cfg = _make_test_config(min_train_conf=0.48, train_motion_min_diff=7.0)
    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage)
    quality = FrameQuality(brightness=150.0, sharpness=200.0)

    railing_det = DetectionItem(
        class_id=6, class_name="train", conf=0.61, x1=0.10, y1=0.20, x2=0.40, y2=0.60
    )
    static_frame = np.full((100, 100, 3), 120, dtype=np.uint8)

    # 1. 連續 6 幀完全靜止的欄杆誤判 -> 不應成立任何火車事件
    base_t = 1_700_000_000.0
    for i in range(6):
        analyzer.process_frame([railing_det], quality, base_t + i * 0.5, frame=static_frame)
    analyzer.flush_all()

    assert storage.count_rows("train_events") == 0

    # 2. 真實移動火車（框內像素明顯變化，信心度 0.52）-> 應正常成立 1 筆事件
    moving_det = DetectionItem(
        class_id=6, class_name="train", conf=0.52, x1=0.10, y1=0.20, x2=0.40, y2=0.60
    )
    move_t = base_t + 20.0
    for i in range(5):
        val = 80 if i % 2 == 0 else 180
        moving_frame = np.full((100, 100, 3), val, dtype=np.uint8)
        analyzer.process_frame([moving_det], quality, move_t + i * 0.5, frame=moving_frame)
    analyzer.flush_all()

    rows = storage.conn.execute("SELECT * FROM train_events").fetchall()
    assert len(rows) == 1
    assert rows[0]["duration_sec"] == pytest.approx(2.0, abs=0.05)
    assert rows[0]["peak_conf"] == pytest.approx(0.52, abs=1e-4)
    storage.close()


def test_train_pending_tolerates_single_miss_and_hysteresis_maintain() -> None:
    """確認期漏檢 1 幀不重置，且進入 active 後可由較低的維持門檻延續事件。"""
    cfg = _make_test_config(
        min_train_conf=0.48,
        train_maintain_conf=0.35,
        train_motion_min_diff=0.0,
        train_confirm_sec=1.5,
        train_pending_max_misses=1,
        train_pending_max_gap_sec=1.2,
        train_clear_sec=5.0,
    )
    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage)
    quality = FrameQuality(brightness=150.0, sharpness=200.0)

    def _det(conf: float) -> list[DetectionItem]:
        return [
            DetectionItem(
                class_id=6, class_name="train", conf=conf, x1=0.10, y1=0.20, x2=0.40, y2=0.60
            )
        ]

    base_t = 1_700_001_000.0
    analyzer.process_frame(_det(0.52), quality, base_t + 0.0)  # 起算 pending
    analyzer.process_frame([], quality, base_t + 0.5)          # 單幀漏檢（容許）
    analyzer.process_frame(_det(0.55), quality, base_t + 1.0)  # 續接 pending（峰值 0.55）
    analyzer.process_frame(_det(0.50), quality, base_t + 1.5)  # 達 1.5s -> 確認成立
    analyzer.process_frame(_det(0.38), quality, base_t + 2.5)  # 低於 0.48 但 >= 0.35 -> 維持事件
    analyzer.process_frame([], quality, base_t + 8.0)          # 超過 clear_sec (5.0s) -> 結案

    rows = storage.conn.execute("SELECT * FROM train_events").fetchall()
    assert len(rows) == 1
    assert rows[0]["duration_sec"] == pytest.approx(2.5, abs=0.05)
    assert rows[0]["peak_conf"] == pytest.approx(0.55, abs=1e-4)
    storage.close()


def test_far_crop_only_runs_person_class() -> None:
    """遠景局部放大推論應僅偵測 person 類別，避免放大誤判欄杆為火車。"""
    det = Yolo26Detector.__new__(Yolo26Detector)
    det.cfg = DetectorConfig(person_class_id=0, train_class_ids=[5, 6, 7])
    det.enable_far_crop = True
    det.far_crop_norm = (0.72, 0.34, 0.99, 0.58)

    recorded_classes: list[list[int] | None] = []

    def fake_run(
        img: np.ndarray,
        orig_w: int,
        orig_h: int,
        offset_x_norm: float = 0.0,
        offset_y_norm: float = 0.0,
        scale_x_norm: float = 1.0,
        scale_y_norm: float = 1.0,
        classes: list[int] | None = None,
    ) -> list[DetectionItem]:
        recorded_classes.append(classes)
        return []

    det._run_model_on_image = fake_run  # type: ignore[method-assign]

    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    det.predict(dummy_frame, width=100, height=100)

    assert len(recorded_classes) == 2
    assert recorded_classes[0] is None        # 全圖使用預設 target_classes
    assert recorded_classes[1] == [0]         # 遠景局部放大只跑 person