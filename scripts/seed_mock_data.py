"""產生模擬多良車站白天時段的假數據，用於驗證 run_analysis.py 與 Streamlit 儀表板。"""

from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from crux_pulse.storage import (
    HeatmapBinRow,
    PlatformMetricRow,
    StorageManager,
    TrainEventRow,
    WeatherLogRow,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MOCK_DB = PROJECT_ROOT / "data" / "mock_crux_pulse.db"


def generate_mock_db(db_path: Path, days: int = 4, seed: int = 42) -> None:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    tz = ZoneInfo("Asia/Taipei")

    if db_path.exists():
        db_path.unlink()

    storage = StorageManager(db_path)

    # 基準起始日（往前推 days 天，每天 08:00 ~ 17:00）
    today_8am = datetime.now(tz).replace(hour=8, minute=0, second=0, microsecond=0)
    base_day = today_8am - timedelta(days=days - 1)

    train_counter = 0

    for d in range(days):
        day_start = base_day + timedelta(days=d)
        is_weekend = day_start.weekday() >= 5
        # 模擬某一天下午下雨
        rain_day = (d == days - 1)

        # 當天安排 6～9 班模擬火車經過時間（分鐘偏移，從 0 到 540）
        n_trains = rng.randint(6, 9)
        train_offsets = sorted(rng.sample(range(20, 520), k=n_trains))
        # 確保火車事件之間至少間隔 25 分鐘，避免事件視窗重疊干擾觀察
        filtered_train_offsets: list[int] = []
        for off in train_offsets:
            if not filtered_train_offsets or (off - filtered_train_offsets[-1]) >= 25:
                filtered_train_offsets.append(off)

        train_windows: list[tuple[int, int]] = []
        for off in filtered_train_offsets:
            dt_start = day_start + timedelta(minutes=off, seconds=15)
            duration = round(rng.uniform(4.5, 11.0), 2)
            dt_end = dt_start + timedelta(seconds=duration)
            train_counter += 1
            storage.insert_train_event(
                TrainEventRow(
                    event_id=f"mock_train_{train_counter:03d}",
                    start_time=dt_start.isoformat(timespec="seconds"),
                    end_time=dt_end.isoformat(timespec="seconds"),
                    duration_sec=duration,
                    detected_class=rng.choice(["train", "bus"]),
                    peak_conf=round(rng.uniform(0.76, 0.96), 4),
                )
            )
            train_windows.append((off - 2, off + 2))

        # 逐分鐘產生 platform_metrics_1m（08:00 ~ 17:00 共 541 分鐘）
        total_minutes = 9 * 60
        for m in range(total_minutes + 1):
            cur_dt = day_start + timedelta(minutes=m)
            hour_float = cur_dt.hour + cur_dt.minute / 60.0

            # 日間鐘形曲線（中午 11:30~13:30 較熱鬧）
            day_curve = math.exp(-((hour_float - 12.5) ** 2) / (2 * 2.8**2))
            base_people = 5.0 + 18.0 * day_curve
            if is_weekend:
                base_people *= 1.45

            is_raining_now = rain_day and (cur_dt.hour >= 13)
            precip_mm = round(rng.uniform(1.5, 8.5), 1) if is_raining_now else 0.0
            if is_raining_now:
                base_people *= 0.45

            # 火車脈衝效應：火車前後 3 分鐘人數上升、欄杆前排聚集率升高
            min_dist_to_train = min(
                (abs(m - t_off) for t_off in filtered_train_offsets),
                default=999,
            )
            train_boost = 0.0
            is_train_present = 0
            if min_dist_to_train <= 1:
                train_boost = 7.5
                is_train_present = 1
            elif min_dist_to_train <= 4:
                train_boost = 3.5

            # 刻意塞入 2 筆極端異常點供 Isolation Forest 偵測
            is_spike = (d == 1 and m == 180) or (d == 2 and m == 360)
            if is_spike:
                base_people += 28.0

            median_val = max(0.0, round(base_people + train_boost + rng.gauss(0, 2.0), 1))
            max_val = int(max(median_val, median_val + rng.randint(1, 7)))

            edge_base = 0.22 + (0.35 if is_train_present else (0.15 if min_dist_to_train <= 4 else 0.0))
            edge_ratio = float(np.clip(edge_base + rng.gauss(0, 0.08), 0.0, 1.0))

            brightness = float(np.clip(185.0 - (75.0 if is_raining_now else 0.0) + 45.0 * day_curve + rng.gauss(0, 15.0), 30.0, 250.0))
            sharpness = float(np.clip(220.0 - (80.0 if is_raining_now else 0.0) + rng.gauss(0, 25.0), 25.0, 400.0))
            avg_conf = float(np.clip(0.84 - (0.12 if is_raining_now else 0.0) + rng.gauss(0, 0.04), 0.35, 0.98))

            storage.insert_platform_metric(
                PlatformMetricRow(
                    timestamp=cur_dt.isoformat(timespec="seconds"),
                    person_median=median_val,
                    person_max=max_val,
                    rail_edge_ratio=round(edge_ratio, 4),
                    avg_conf=round(avg_conf, 4),
                    brightness=round(brightness, 2),
                    sharpness=round(sharpness, 2),
                    is_train_present=is_train_present,
                    sample_count=120,
                )
            )

            # 每 15 分鐘寫入一筆 weather_logs 與 heatmap_bins_15m
            if m % 15 == 0:
                temp_c = round(25.0 + 4.5 * day_curve - (3.0 if is_raining_now else 0.0) + rng.gauss(0, 0.6), 1)
                wind_kmh = round(max(2.0, 14.0 + (12.0 if is_raining_now else 0.0) + rng.gauss(0, 3.5)), 1)
                w_code = 61 if is_raining_now else rng.choice([0, 1, 2, 3])
                storage.insert_weather_log(
                    WeatherLogRow(
                        timestamp=cur_dt.isoformat(timespec="seconds"),
                        temp_c=temp_c,
                        precipitation_mm=precip_mm,
                        wind_speed_kmh=wind_kmh,
                        weather_code=w_code,
                    )
                )

                # 產生 20x20 平台熱力圖網格（x 在 10..19 偏右平台，y 在 4..18）
                heat_rows: list[HeatmapBinRow] = []
                n_hits = max(10, int(median_val * 12))
                for t_state in (0, 1):
                    mu_x = 12.2 if t_state == 1 else 14.5
                    mu_y = 9.5 if t_state == 1 else 11.5
                    xs = np.clip(np_rng.normal(mu_x, 2.2, size=n_hits).astype(int), 0, 19)
                    ys = np.clip(np_rng.normal(mu_y, 2.8, size=n_hits).astype(int), 0, 19)
                    grid = np.zeros((20, 20), dtype=int)
                    for gx, gy in zip(xs, ys):
                        grid[gy, gx] += 1
                    nz_y, nz_x = np.nonzero(grid)
                    for gy, gx in zip(nz_y, nz_x):
                        heat_rows.append(
                            HeatmapBinRow(
                                timestamp=cur_dt.isoformat(timespec="seconds"),
                                grid_x=int(gx),
                                grid_y=int(gy),
                                hit_count=int(grid[gy, gx]),
                                train_state=t_state,
                            )
                        )
                storage.insert_heatmap_bins(heat_rows)

    print(f"[完成] 假資料庫已建立：{db_path}")
    print(
        f"  metrics={storage.count_rows('platform_metrics_1m')}, "
        f"trains={storage.count_rows('train_events')}, "
        f"weather={storage.count_rows('weather_logs')}, "
        f"heat={storage.count_rows('heatmap_bins_15m')}"
    )
    storage.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="產生 CruxPulse 測試用假資料")
    parser.add_argument("--db", type=Path, default=DEFAULT_MOCK_DB)
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_db = args.db if args.db.is_absolute() else (PROJECT_ROOT / args.db)
    generate_mock_db(out_db, days=args.days, seed=args.seed)


if __name__ == "__main__":
    main()