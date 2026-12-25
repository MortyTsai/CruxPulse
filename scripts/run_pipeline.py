"""CruxPulse 白天排程與即時影像採集主程式。"""

from __future__ import annotations

import argparse
import logging
import signal
import time
from datetime import datetime, time as dt_time
from pathlib import Path

from crux_pulse.analyzer import DuoliangAnalyzer
from crux_pulse.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from crux_pulse.debug_vis import render_detection_debug
from crux_pulse.detector import Yolo26Detector, compute_frame_quality
from crux_pulse.storage import StorageManager
from crux_pulse.stream import StreamReader
from crux_pulse.weather import WeatherClient
from crux_pulse.snapshots import TrainSnapshotManager

_STOP_REQUESTED = False


def _resolve_snapshot_dir(
    cfg: AppConfig,
    db_arg: Path | None,
    resolved_db_path: Path,
    snapshot_dir_arg: Path | None,
) -> Path:
    """決定火車事件快照輸出目錄；若測試時指定 --db，預設隔離至獨立資料夾。"""
    if snapshot_dir_arg is not None:
        return snapshot_dir_arg if snapshot_dir_arg.is_absolute() else cfg.resolve_path(str(snapshot_dir_arg))
    if db_arg is not None:
        return resolved_db_path.parent / f"{resolved_db_path.stem}_snapshots"
    return cfg.resolve_path(cfg.snapshots.output_dir)

def _handle_sigint(_signum: int, _frame: object) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _parse_hhmm(hhmm: str) -> dt_time:
    hour_str, min_str = hhmm.split(":")
    return dt_time(hour=int(hour_str), minute=int(min_str))


def _is_within_daytime_window(now_t: dt_time, start_t: dt_time, end_t: dt_time) -> bool:
    if start_t <= end_t:
        return start_t <= now_t <= end_t
    return now_t >= start_t or now_t <= end_t


def setup_logging(log_path: Path) -> None:
    """設定主控台與檔案雙輸出日誌。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def run_capture_session(
    cfg: AppConfig,
    storage: StorageManager,
    weather_client: WeatherClient,
    max_duration_sec: float | None = None,
    stop_at_time: dt_time | None = None,
    debug_vis: bool = False,
    debug_out_path: Path | None = None,
    snapshot_dir: Path | None = None,
    enable_snapshots: bool = True,
) -> None:
    """執行單次白天採集工作階段。"""
    logger = logging.getLogger("crux_pulse.session")
    detector = Yolo26Detector(cfg)
    reader = StreamReader(cfg.stream)

    snapshot_manager: TrainSnapshotManager | None = None
    if enable_snapshots and cfg.snapshots.enabled:
        target_snap_dir = snapshot_dir or cfg.resolve_path(cfg.snapshots.output_dir)
        snapshot_manager = TrainSnapshotManager(cfg.snapshots, cfg.rois, target_snap_dir)

    analyzer = DuoliangAnalyzer(cfg, storage, snapshot_manager=snapshot_manager)

    session_start = time.monotonic()
    last_weather_fetch = -1e9
    weather_interval_sec = cfg.location.weather_poll_minutes * 60.0
    frame_count = 0
    resolved_debug_path = debug_out_path or (cfg.resolve_path(cfg.storage.db_path).parent / "debug_latest.jpg")

    def should_stop() -> bool:
        if _STOP_REQUESTED:
            return True
        if max_duration_sec is not None and (time.monotonic() - session_start) >= max_duration_sec:
            return True
        if stop_at_time is not None and datetime.now().astimezone().time() > stop_at_time:
            return True
        return False

    logger.info(
        "開始採集工作階段（推論後端：%s，辨識框視覺化=%s，火車快照=%s）。",
        detector.backend_label,
        debug_vis,
        str(snapshot_manager.base_dir) if snapshot_manager is not None else "關閉",
    )
    try:
        for sample in reader.frames(stop_requested=should_stop):
            now_mono = time.monotonic()
            if (now_mono - last_weather_fetch) >= weather_interval_sec:
                w_row = weather_client.fetch_current(datetime.fromtimestamp(sample.captured_at).astimezone())
                storage.insert_weather_log(w_row)
                last_weather_fetch = now_mono
                logger.info(
                    "已更新氣象：氣溫=%s°C, 雨量=%smm, 風速=%skm/h",
                    w_row.temp_c,
                    w_row.precipitation_mm,
                    w_row.wind_speed_kmh,
                )

            quality = compute_frame_quality(sample.frame)
            detections = detector.predict(sample.frame, sample.frame_width, sample.frame_height)
            analyzer.process_frame(detections, quality, sample.captured_at, frame=sample.frame)

            if debug_vis:
                render_detection_debug(sample.frame, detections, cfg.rois, resolved_debug_path)

            frame_count += 1
            if frame_count % 60 == 0:
                logger.info(
                    "已處理 %d 幀 | 目前資料表筆數：metrics=%d, trains=%d, weather=%d, heat=%d",
                    frame_count,
                    storage.count_rows("platform_metrics_1m"),
                    storage.count_rows("train_events"),
                    storage.count_rows("weather_logs"),
                    storage.count_rows("heatmap_bins_15m"),
                )
    finally:
        analyzer.flush_all()
        logger.info("工作階段結束，共處理 %d 幀，已將緩衝資料落盤。", frame_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="CruxPulse 多良車站白天排程主程式")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML 設定檔路徑（預設 configs/duoliang.yaml）",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="立即執行一次採集（忽略排程時間窗），適合測試驗證",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="單次採集最長執行秒數（例如 --once --duration-sec 90）",
    )
    parser.add_argument(
        "--debug-vis",
        action="store_true",
        help="將最新抽樣幀的 ROI、辨識框與腳底點輸出至 data/debug_latest.jpg 以便排查",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="覆寫 SQLite 資料庫路徑（建議測試時指定如 data/test_debug.db，避免影響正式庫）",
    )
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="停用火車事件快照存檔",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="覆寫火車事件快照輸出目錄（預設 configs/duoliang.yaml 之 snapshots.output_dir）",
    )

    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_sigint)
    cfg = load_config(args.config)
    setup_logging(cfg.resolve_path(cfg.storage.log_file))

    logger = logging.getLogger("crux_pulse.main")
    if args.db is not None:
        db_path = args.db if args.db.is_absolute() else (cfg.resolve_path(str(args.db)))
    else:
        db_path = cfg.resolve_path(cfg.storage.db_path)

    snapshot_dir = _resolve_snapshot_dir(cfg, args.db, db_path, args.snapshot_dir)
    enable_snapshots = not args.no_snapshots

    storage = StorageManager(db_path)
    weather_client = WeatherClient(cfg.location.latitude, cfg.location.longitude)

    try:
        if args.once:
            run_capture_session(
                cfg=cfg,
                storage=storage,
                weather_client=weather_client,
                max_duration_sec=args.duration_sec,
                debug_vis=args.debug_vis,
                snapshot_dir=snapshot_dir,
                enable_snapshots=enable_snapshots,
            )
            return

        start_t = _parse_hhmm(cfg.schedule.start_time)
        end_t = _parse_hhmm(cfg.schedule.end_time)
        logger.info(
            "CruxPulse 白天排程已啟動（每日 %s ~ %s）。按 Ctrl+C 可安全結束。",
            cfg.schedule.start_time,
            cfg.schedule.end_time,
        )

        while not _STOP_REQUESTED:
            now_t = datetime.now().astimezone().time()
            if not cfg.schedule.enabled or _is_within_daytime_window(now_t, start_t, end_t):
                stop_limit = end_t if cfg.schedule.enabled else None
                run_capture_session(
                    cfg=cfg,
                    storage=storage,
                    weather_client=weather_client,
                    max_duration_sec=args.duration_sec,
                    stop_at_time=stop_limit,
                    debug_vis=args.debug_vis,
                )
                if args.duration_sec is not None:
                    break
            else:
                logger.info("目前非白天採集時段 (%s)，休眠 %d 秒...", now_t.strftime("%H:%M:%S"), cfg.schedule.poll_interval_sec)

            slept = 0.0
            while not _STOP_REQUESTED and slept < cfg.schedule.poll_interval_sec:
                step = min(1.0, cfg.schedule.poll_interval_sec - slept)
                time.sleep(step)
                slept += step
    finally:
        storage.close()
        logger.info("CruxPulse 已安全關閉。")


if __name__ == "__main__":
    main()