"""設定檔載入與驗證模組（Pydantic v2）。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "duoliang.yaml"

Point2D = tuple[float, float]
PolygonNorm = list[Point2D]


class ProjectConfig(BaseModel):
    name: str = "CruxPulse - Taitung Duoliang Station"
    site_id: str = "duoliang_station"
    timezone: str = "Asia/Taipei"


class StreamConfig(BaseModel):
    youtube_url: str
    yt_dlp_format: str = "best[height<=1080][protocol^=http]/best[height<=1080]/best"
    cookies_file: str | None = "configs/cookies.txt"
    target_fps: float = Field(default=2.0, gt=0.1, le=30.0)
    reconnect_delay_sec: float = Field(default=10.0, ge=1.0)
    max_consecutive_failures: int = Field(default=15, ge=1)
    url_refresh_hours: float = Field(default=4.5, gt=0.5)


class ScheduleConfig(BaseModel):
    enabled: bool = True
    start_time: str = "07:45"
    end_time: str = "17:15"
    poll_interval_sec: int = Field(default=30, ge=5)

    @field_validator("start_time", "end_time")
    @classmethod
    def validate_hhmm(cls, value: str) -> str:
        parts = value.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"時間格式必須為 HH:MM，收到：{value}")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"超出有效時間範圍：{value}")
        return f"{hour:02d}:{minute:02d}"


class LocationConfig(BaseModel):
    latitude: float = Field(default=22.5071, ge=-90.0, le=90.0)
    longitude: float = Field(default=120.9616, ge=-180.0, le=180.0)
    weather_poll_minutes: int = Field(default=15, ge=1)


class DetectorConfig(BaseModel):
    cuda_model_path: str = "models/yolo26l.pt"
    openvino_model_path: str = "models/yolo26n_openvino_model"
    device_preference: Literal["auto", "cuda", "xpu", "cpu"] = "auto"
    imgsz: int = Field(default=640, ge=256, le=1920)
    conf_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    min_train_conf: float = Field(default=0.48, gt=0.0, lt=1.0)
    train_maintain_conf: float = Field(default=0.35, gt=0.0, lt=1.0)
    train_motion_min_diff: float = Field(default=0.0, ge=0.0, le=255.0)
    iou_threshold: float = Field(default=0.45, gt=0.0, lt=1.0)
    person_class_id: int = 0
    train_class_ids: list[int] = Field(default_factory=lambda: [5, 6, 7])


class AnalyzerConfig(BaseModel):
    train_confirm_sec: float = Field(default=1.5, ge=0.0)
    train_pending_max_misses: int = Field(default=1, ge=0, le=10)
    train_pending_max_gap_sec: float = Field(default=1.2, ge=0.0, le=10.0)
    train_clear_sec: float = Field(default=5.0, ge=0.0)
    metrics_flush_sec: int = Field(default=60, ge=10)
    heatmap_flush_minutes: int = Field(default=15, ge=1)
    heatmap_grid_cols: int = Field(default=20, ge=5, le=100)
    heatmap_grid_rows: int = Field(default=20, ge=5, le=100)


class RoisConfig(BaseModel):
    rail_roi: PolygonNorm
    platform_roi: PolygonNorm
    rail_edge_roi: PolygonNorm

    @field_validator("rail_roi", "platform_roi", "rail_edge_roi")
    @classmethod
    def validate_polygon(cls, pts: PolygonNorm) -> PolygonNorm:
        if len(pts) < 3:
            raise ValueError("ROI 多邊形至少需要 3 個頂點")
        for x, y in pts:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ROI 正規化座標必須介於 0.0~1.0，收到：({x}, {y})")
        return pts


class StorageConfig(BaseModel):
    db_path: str = "data/crux_pulse.db"
    roi_preview_path: str = "data/roi_preview.jpg"
    log_file: str = "logs/crux_pulse.log"

class SnapshotsConfig(BaseModel):
    enabled: bool = True
    output_dir: str = "data/train_snapshots"
    jpeg_quality: int = Field(default=85, ge=40, le=100)
    retention_days: int = Field(default=0, ge=0)
    max_total_mb: float = Field(default=0.0, ge=0.0)


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    stream: StreamConfig
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    location: LocationConfig = Field(default_factory=LocationConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)
    rois: RoisConfig
    storage: StorageConfig = Field(default_factory=StorageConfig)
    snapshots: SnapshotsConfig = Field(default_factory=SnapshotsConfig)


    @staticmethod
    def resolve_path(rel_or_abs: str) -> Path:
        """將設定檔中的路徑轉為絕對路徑（相對路徑以專案根目錄為基準）。"""
        path = Path(rel_or_abs)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """讀取並驗證 YAML 設定檔。"""
    resolved = config_path if config_path.is_absolute() else (PROJECT_ROOT / config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"找不到設定檔：{resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig.model_validate(raw)