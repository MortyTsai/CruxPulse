"""測試 StorageManager 的資料表建立、寫入、查詢與舊版 Schema 遷移。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from crux_pulse.storage import (
    HeatmapBinRow,
    PlatformMetricRow,
    StorageManager,
    TrainEventRow,
    WeatherLogRow,
)


def test_storage_insert_and_query():
    storage = StorageManager(":memory:")

    storage.insert_platform_metric(
        PlatformMetricRow(
            timestamp="2026-12-07T09:00:00+08:00",
            person_median=12.0,
            person_max=18,
            rail_edge_ratio=0.45,
            avg_conf=0.78,
            brightness=165.0,
            sharpness=210.5,
            is_train_present=1,
            sample_count=120,
        )
    )
    storage.insert_train_event(
        TrainEventRow(
            event_id="train_001",
            start_time="2026-12-07T09:00:10+08:00",
            end_time="2026-12-07T09:00:18+08:00",
            duration_sec=8.0,
            detected_class="train",
            peak_conf=0.93,
        )
    )
    storage.insert_weather_log(
        WeatherLogRow(
            timestamp="2026-12-07T09:00:00+08:00",
            temp_c=23.5,
            precipitation_mm=0.0,
            wind_speed_kmh=14.2,
            weather_code=1,
        )
    )
    storage.insert_heatmap_bins(
        [
            HeatmapBinRow(
                timestamp="2026-12-07T09:00:00+08:00",
                grid_x=12,
                grid_y=8,
                hit_count=15,
                train_state=1,
            )
        ]
    )

    assert storage.count_rows("platform_metrics_1m") == 1
    assert storage.count_rows("train_events") == 1
    assert storage.count_rows("weather_logs") == 1
    assert storage.count_rows("heatmap_bins_15m") == 1
    storage.close()


def test_storage_migrates_legacy_train_events_table(tmp_path: Path):
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    with conn:
        conn.execute(
            """
            CREATE TABLE train_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                detected_class TEXT NOT NULL,
                peak_conf REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO train_events (event_id, start_time, end_time, duration_sec, detected_class, peak_conf)
            VALUES ('legacy_001', '2026-12-07T09:00:10+08:00', '2026-12-07T09:00:18+08:00', 8.0, 'train', 0.90)
            """
        )
    conn.close()

    storage = StorageManager(db_file)
    storage.insert_train_event(
        TrainEventRow(
            event_id="new_002",
            start_time="2026-12-10T10:00:10+08:00",
            end_time="2026-12-10T10:00:18+08:00",
            duration_sec=8.0,
            detected_class="train",
            peak_conf=0.95,
            snapshot_path="data/train_snapshots/2026-12-10/20261210_100010_new_002_train_0.95.jpg",
        )
    )
    rows = storage.conn.execute("SELECT event_id, snapshot_path FROM train_events ORDER BY id").fetchall()
    assert len(rows) == 2
    assert rows[0]["snapshot_path"] is None
    assert rows[1]["snapshot_path"].endswith("new_002_train_0.95.jpg")
    storage.close()