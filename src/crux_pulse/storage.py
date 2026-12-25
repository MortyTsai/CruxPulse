"""SQLite 資料庫管理與結構化寫入模組。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class PlatformMetricRow:
    timestamp: str
    person_median: float
    person_max: int
    rail_edge_ratio: float
    avg_conf: float
    brightness: float
    sharpness: float
    is_train_present: int
    sample_count: int


@dataclass(frozen=True)
class TrainEventRow:
    event_id: str
    start_time: str
    end_time: str
    duration_sec: float
    detected_class: str
    peak_conf: float
    snapshot_path: str | None = None


@dataclass(frozen=True)
class WeatherLogRow:
    timestamp: str
    temp_c: float | None
    precipitation_mm: float | None
    wind_speed_kmh: float | None
    weather_code: int | None


@dataclass(frozen=True)
class HeatmapBinRow:
    timestamp: str
    grid_x: int
    grid_y: int
    hit_count: int
    train_state: int


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS platform_metrics_1m (
    timestamp TEXT PRIMARY KEY,
    person_median REAL NOT NULL,
    person_max INTEGER NOT NULL,
    rail_edge_ratio REAL NOT NULL,
    avg_conf REAL NOT NULL,
    brightness REAL NOT NULL,
    sharpness REAL NOT NULL,
    is_train_present INTEGER NOT NULL,
    sample_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS train_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    detected_class TEXT NOT NULL,
    peak_conf REAL NOT NULL,
    snapshot_path TEXT
);

CREATE TABLE IF NOT EXISTS weather_logs (
    timestamp TEXT PRIMARY KEY,
    temp_c REAL,
    precipitation_mm REAL,
    wind_speed_kmh REAL,
    weather_code INTEGER
);

CREATE TABLE IF NOT EXISTS heatmap_bins_15m (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    grid_x INTEGER NOT NULL,
    grid_y INTEGER NOT NULL,
    hit_count INTEGER NOT NULL,
    train_state INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_train_events_start_time ON train_events(start_time);
CREATE INDEX IF NOT EXISTS idx_heatmap_bins_ts_state ON heatmap_bins_15m(timestamp, train_state);
"""

_ALLOWED_TABLES = frozenset(
    {"platform_metrics_1m", "train_events", "weather_logs", "heatmap_bins_15m"}
)


class StorageManager:
    """管理 SQLite 連線（WAL 模式）、Schema 初始化與舊版遷移。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.init_schema()

    def init_schema(self) -> None:
        """建立資料表與索引，並自動遷移舊版資料庫缺少的欄位。"""
        with self.conn:
            self.conn.executescript(SCHEMA_SQL)
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        """針對既有的舊版 SQLite 資料庫執行向後相容欄位遷移。"""
        cols = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(train_events)").fetchall()
        }
        if "snapshot_path" not in cols:
            self.conn.execute("ALTER TABLE train_events ADD COLUMN snapshot_path TEXT")

    def insert_platform_metric(self, row: PlatformMetricRow) -> None:
        """寫入或更新單分鐘月台人流與畫面品質聚合紀錄。"""
        sql = """
        INSERT OR REPLACE INTO platform_metrics_1m (
            timestamp, person_median, person_max, rail_edge_ratio,
            avg_conf, brightness, sharpness, is_train_present, sample_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self.conn:
            self.conn.execute(
                sql,
                (
                    row.timestamp,
                    row.person_median,
                    row.person_max,
                    row.rail_edge_ratio,
                    row.avg_conf,
                    row.brightness,
                    row.sharpness,
                    row.is_train_present,
                    row.sample_count,
                ),
            )

    def insert_train_event(self, row: TrainEventRow) -> None:
        """寫入一筆火車經過事件（若 event_id 重複則忽略）。"""
        sql = """
        INSERT OR IGNORE INTO train_events (
            event_id, start_time, end_time, duration_sec, detected_class, peak_conf, snapshot_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        with self.conn:
            self.conn.execute(
                sql,
                (
                    row.event_id,
                    row.start_time,
                    row.end_time,
                    row.duration_sec,
                    row.detected_class,
                    row.peak_conf,
                    row.snapshot_path,
                ),
            )

    def insert_weather_log(self, row: WeatherLogRow) -> None:
        """寫入或更新一筆氣象紀錄。"""
        sql = """
        INSERT OR REPLACE INTO weather_logs (
            timestamp, temp_c, precipitation_mm, wind_speed_kmh, weather_code
        ) VALUES (?, ?, ?, ?, ?)
        """
        with self.conn:
            self.conn.execute(
                sql,
                (
                    row.timestamp,
                    row.temp_c,
                    row.precipitation_mm,
                    row.wind_speed_kmh,
                    row.weather_code,
                ),
            )

    def insert_heatmap_bins(self, rows: Iterable[HeatmapBinRow]) -> None:
        """批次寫入 15 分鐘空間熱力圖網格紀錄。"""
        payload = [
            (r.timestamp, r.grid_x, r.grid_y, r.hit_count, r.train_state)
            for r in rows
        ]
        if not payload:
            return
        sql = """
        INSERT INTO heatmap_bins_15m (timestamp, grid_x, grid_y, hit_count, train_state)
        VALUES (?, ?, ?, ?, ?)
        """
        with self.conn:
            self.conn.executemany(sql, payload)

    def count_rows(self, table_name: str) -> int:
        """回傳指定資料表的總筆數。"""
        if table_name not in _ALLOWED_TABLES:
            raise ValueError(f"不允許查詢的資料表名稱：{table_name}")
        row = self.conn.execute(f"SELECT COUNT(*) AS cnt FROM {table_name}").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def close(self) -> None:
        """關閉 SQLite 連線。"""
        self.conn.close()