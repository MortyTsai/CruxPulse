"""CruxPulse 期末報告統計檢定、火車脈衝事件研究與 ML 建模腳本（Plotly + Kaleido 全中文出圖）。"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "crux_pulse.db"
MOCK_DB_PATH = PROJECT_ROOT / "data" / "mock_crux_pulse.db"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "report_outputs"
MOCK_OUT_DIR = PROJECT_ROOT / "data" / "mock_report_outputs"

WEEKDAY_ZH = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]

ALL_PLOT_KEYS = (
    "timeseries",
    "by_day",
    "overlay",
    "trains",
    "hourly",
    "rail_edge",
    "rain",
    "event_study",
    "heatmap",
)
PLOT_CHOICES = ("all", "compare", *ALL_PLOT_KEYS)


def _resolve_selected_plots(raw_plots: list[str] | None) -> set[str]:
    if not raw_plots or "all" in raw_plots:
        return set(ALL_PLOT_KEYS)
    resolved: set[str] = set()
    for item in raw_plots:
        if item == "compare":
            resolved.update({"by_day", "overlay"})
        elif item in ALL_PLOT_KEYS:
            resolved.add(item)
    return resolved


def _to_taipei_series(ts_series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(ts_series, format="ISO8601", utc=True)
    return parsed.dt.tz_convert("Asia/Taipei")


def _format_hour_ranges(hours: list[int]) -> str:
    """將小時清單合併為精確區間字串（如 [8, 9, 14] -> '08:00–09:59、14:00–14:59'）。"""
    if not hours:
        return ""
    uniq = sorted({int(h) for h in hours})
    ranges: list[tuple[int, int]] = []
    start = prev = uniq[0]
    for h in uniq[1:]:
        if h == prev + 1:
            prev = h
        else:
            ranges.append((start, prev))
            start = prev = h
    ranges.append((start, prev))
    return "、".join(f"{s:02d}:00–{e:02d}:59" for s, e in ranges)


def _format_date_with_weekday(dt_series: pd.Series) -> pd.Series:
    date_part = dt_series.dt.strftime("%Y-%m-%d")
    wd_part = dt_series.dt.day_of_week.map(lambda idx: WEEKDAY_ZH[int(idx)])
    return date_part + " (" + wd_part + ")"


def _to_ref_clock(dt_series: pd.Series) -> pd.Series:
    """將時間戳記對齊至同一基準日（2000-01-01），方便跨日比較相同時段。"""
    return pd.to_datetime("2000-01-01 " + dt_series.dt.strftime("%H:%M:%S"))


def _build_gap_broken_series(
    dt_series: pd.Series, val_series: pd.Series, max_gap_min: float = 5.0
) -> tuple[list[object], list[float | None]]:
    """當相鄰兩筆資料間隔超過 max_gap_min 分鐘（如夜間休眠）時插入斷點，避免跨夜斜線。"""
    xs: list[object] = []
    ys: list[float | None] = []
    prev_dt: pd.Timestamp | None = None
    for cur_dt, cur_val in zip(dt_series, val_series):
        if prev_dt is not None and (cur_dt - prev_dt).total_seconds() > max_gap_min * 60.0:
            xs.append(prev_dt + pd.Timedelta(seconds=1))
            ys.append(None)
        xs.append(cur_dt)
        ys.append(float(cur_val) if pd.notna(cur_val) else None)
        prev_dt = cur_dt
    return xs, ys


def _build_train_event_markers(df: pd.DataFrame, trains: pd.DataFrame) -> pd.DataFrame:
    """依 train_events 的 start_time 對應每分鐘平台人數，確保 1 班火車只對應 1 顆紅點。"""
    if df.empty or trains.empty or "start_time" not in trains.columns:
        return pd.DataFrame(columns=["dt", "date_str", "person_median", "duration_sec"])

    t_df = trains.copy()
    t_df["dt"] = _to_taipei_series(t_df["start_time"])
    t_df["date_str"] = t_df["dt"].dt.strftime("%Y-%m-%d")
    if "duration_sec" not in t_df.columns:
        t_df["duration_sec"] = np.nan
    t_df = t_df.sort_values("dt")

    m_ref = df[["dt", "person_median"]].dropna(subset=["dt", "person_median"]).sort_values("dt")
    if m_ref.empty:
        return pd.DataFrame(columns=["dt", "date_str", "person_median", "duration_sec"])

    matched = pd.merge_asof(
        t_df,
        m_ref,
        on="dt",
        direction="backward",
        tolerance=pd.Timedelta(minutes=2),
    )
    missing_mask = matched["person_median"].isna()
    if missing_mask.any():
        fallback = pd.merge_asof(
            t_df.loc[missing_mask].drop(columns=["person_median"], errors="ignore"),
            m_ref,
            on="dt",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=2),
        )
        matched.loc[missing_mask, "person_median"] = fallback["person_median"].to_numpy()

    return matched.dropna(subset=["person_median"]).copy()


def load_datasets(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(str(db_path))
    try:
        metrics = pd.read_sql_query("SELECT * FROM platform_metrics_1m ORDER BY timestamp", conn)
        trains = pd.read_sql_query("SELECT * FROM train_events ORDER BY start_time", conn)
        weather = pd.read_sql_query("SELECT * FROM weather_logs ORDER BY timestamp", conn)
        heat = pd.read_sql_query("SELECT * FROM heatmap_bins_15m ORDER BY timestamp", conn)
    finally:
        conn.close()
    return metrics, trains, weather, heat


def filter_by_dates(
    metrics: pd.DataFrame,
    trains: pd.DataFrame,
    weather: pd.DataFrame,
    heat: pd.DataFrame,
    selected_dates: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """依指定的 YYYY-MM-DD 日期清單過濾四張資料表。"""
    if not selected_dates:
        return metrics, trains, weather, heat

    target_set = {d.strip() for d in selected_dates if d.strip()}
    if not target_set:
        return metrics, trains, weather, heat

    def _filter_df(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
        if df.empty or ts_col not in df.columns:
            return df.copy()
        d_str = _to_taipei_series(df[ts_col]).dt.strftime("%Y-%m-%d")
        return df[d_str.isin(target_set)].copy()

    return (
        _filter_df(metrics, "timestamp"),
        _filter_df(trains, "start_time"),
        _filter_df(weather, "timestamp"),
        _filter_df(heat, "timestamp"),
    )


def merge_metrics_and_weather(
    metrics: pd.DataFrame, weather: pd.DataFrame, rain_threshold: float = 0.1
) -> pd.DataFrame:
    if metrics.empty:
        return metrics.copy()

    df = metrics.copy()
    dt_col = _to_taipei_series(df["timestamp"])
    df["dt"] = dt_col
    df["date_str"] = dt_col.dt.strftime("%Y-%m-%d")
    df["date_label"] = _format_date_with_weekday(dt_col)
    df["hour"] = dt_col.dt.hour
    df["is_weekend"] = dt_col.dt.day_of_week >= 5
    df = df.sort_values("dt")

    if weather.empty:
        df["temp_c"] = np.nan
        df["precipitation_mm"] = 0.0
        df["wind_speed_kmh"] = np.nan
        df["is_rainy"] = False
        df["weather_condition"] = "無降雨"
        return df

    w = weather.copy()
    w["dt"] = _to_taipei_series(w["timestamp"])
    w = w.sort_values("dt")

    merged = pd.merge_asof(
        df,
        w[["dt", "temp_c", "precipitation_mm", "wind_speed_kmh", "weather_code"]],
        on="dt",
        direction="nearest",
        tolerance=pd.Timedelta(minutes=30),
    )
    merged["precipitation_mm"] = merged["precipitation_mm"].fillna(0.0)
    merged["is_rainy"] = (
        merged["precipitation_mm"] > 0.0
        if rain_threshold <= 0.0
        else merged["precipitation_mm"] >= rain_threshold
    )
    merged["weather_condition"] = np.where(merged["is_rainy"], "有降雨", "無降雨")
    return merged


def run_statistical_tests(
    df: pd.DataFrame,
    trains: pd.DataFrame,
    selected_dates: list[str] | None = None,
    ev_df: pd.DataFrame | None = None,
    ml_df: pd.DataFrame | None = None,
    rain_threshold: float = 0.1,
) -> dict[str, object]:
    n_days = int(df["date_str"].nunique()) if (not df.empty and "date_str" in df.columns) else 0
    n_rainy = int(df["is_rainy"].sum()) if (not df.empty and "is_rainy" in df.columns) else 0

    summary: dict[str, object] = {
        "selected_dates": sorted(selected_dates) if selected_dates else "all",
        "n_metric_minutes": int(len(df)),
        "n_train_events": int(len(trains)),
        "n_observed_days": n_days,
        "n_rainy_minutes": n_rainy,
    }
    if len(df) < 10:
        summary["note"] = "資料筆數尚少（<10），累積更多白天時段後檢定結果更具代表性。"
        return summary

    # 1. 整體描述性統計（供簡報資料集總覽頁使用）
    pm = df["person_median"].dropna()
    overview: dict[str, object] = {
        "date_start": str(df["date_str"].min()) if "date_str" in df.columns else None,
        "date_end": str(df["date_str"].max()) if "date_str" in df.columns else None,
        "avg_minutes_per_day": round(float(len(df)) / max(n_days, 1), 1),
        "person_median_stats": {
            "mean": round(float(pm.mean()), 2),
            "std": round(float(pm.std()), 2),
            "median": round(float(pm.median()), 2),
            "q25": round(float(pm.quantile(0.25)), 2),
            "q75": round(float(pm.quantile(0.75)), 2),
            "min": round(float(pm.min()), 2),
            "max": round(float(pm.max()), 2),
        },
        "person_max_peak": int(df["person_max"].max()) if "person_max" in df.columns else None,
        "rain_threshold_mm": float(rain_threshold),
        "rainy_ratio": round(float(n_rainy) / max(len(df), 1), 4),
    }
    if "rail_edge_ratio" in df.columns:
        re_s = df["rail_edge_ratio"].dropna()
        overview["rail_edge_ratio_stats"] = {
            "mean": round(float(re_s.mean()), 4),
            "median": round(float(re_s.median()), 4),
        }
    if not trains.empty:
        t_info: dict[str, object] = {
            "avg_trains_per_day": round(float(len(trains)) / max(n_days, 1), 2),
        }
        if "duration_sec" in trains.columns:
            dur = trains["duration_sec"].dropna()
            if not dur.empty:
                t_info["duration_mean_sec"] = round(float(dur.mean()), 2)
                t_info["duration_median_sec"] = round(float(dur.median()), 2)
        if "detected_class" in trains.columns:
            t_info["detected_class_counts"] = {
                str(k): int(v) for k, v in trains["detected_class"].value_counts().items()
            }
        overview["train_stats"] = t_info
    summary["overview"] = overview

    # 2. 週末 vs 平日（Mann-Whitney U）
    wknd = df[df["is_weekend"]]["person_median"].dropna()
    wkdy = df[~df["is_weekend"]]["person_median"].dropna()
    if len(wknd) >= 3 and len(wkdy) >= 3:
        u_res = stats.mannwhitneyu(
            wknd.to_numpy(dtype=float),
            wkdy.to_numpy(dtype=float),
            alternative="two-sided",
        )
        summary["weekend_vs_weekday"] = {
            "weekend_n": int(len(wknd)),
            "weekday_n": int(len(wkdy)),
            "weekend_mean": round(float(wknd.mean()), 2),
            "weekday_mean": round(float(wkdy.mean()), 2),
            "weekend_median": float(wknd.median()),
            "weekday_median": float(wkdy.median()),
            "u_stat": float(u_res.statistic),
            "p_value": float(u_res.pvalue),
        }

    # 3. 有降雨 vs 無降雨（Mann-Whitney U + 同小時控制組）
    rainy = df[df["is_rainy"]]["person_median"].dropna()
    dry = df[~df["is_rainy"]]["person_median"].dropna()
    if len(rainy) >= 3 and len(dry) >= 3:
        u_res_r = stats.mannwhitneyu(
            rainy.to_numpy(dtype=float),
            dry.to_numpy(dtype=float),
            alternative="two-sided",
        )
        summary["rain_vs_dry"] = {
            "rainy_n": int(len(rainy)),
            "dry_n": int(len(dry)),
            "rainy_mean": round(float(rainy.mean()), 2),
            "dry_mean": round(float(dry.mean()), 2),
            "rainy_median": float(rainy.median()),
            "dry_median": float(dry.median()),
            "u_stat": float(u_res_r.statistic),
            "p_value": float(u_res_r.pvalue),
        }

        if "dt" in df.columns:
            rain_hours = sorted(df.loc[df["is_rainy"], "dt"].dt.hour.unique().tolist())
            same_hr_dry = df.loc[
                (~df["is_rainy"]) & (df["dt"].dt.hour.isin(rain_hours)), "person_median"
            ].dropna()
            if len(rainy) >= 3 and len(same_hr_dry) >= 3:
                u_ctrl = stats.mannwhitneyu(
                    rainy.to_numpy(dtype=float),
                    same_hr_dry.to_numpy(dtype=float),
                    alternative="two-sided",
                )
                summary["rain_vs_dry_hour_controlled"] = {
                    "hours": rain_hours,
                    "rainy_n": int(len(rainy)),
                    "dry_n": int(len(same_hr_dry)),
                    "rainy_mean": round(float(rainy.mean()), 2),
                    "dry_mean": round(float(same_hr_dry.mean()), 2),
                    "rainy_median": float(rainy.median()),
                    "dry_median": float(same_hr_dry.median()),
                    "u_stat": float(u_ctrl.statistic),
                    "p_value": float(u_ctrl.pvalue),
                }

    # 4. 火車經過時 vs 一般時段（Mann-Whitney U：平台人數 & 欄杆前排聚集率）
    if "is_train_present" in df.columns:
        train_vs_normal: dict[str, dict[str, float | int]] = {}
        for col in ["person_median", "rail_edge_ratio"]:
            if col not in df.columns:
                continue
            g_train = df[df["is_train_present"] == 1][col].dropna()
            g_norm = df[df["is_train_present"] == 0][col].dropna()
            if len(g_train) >= 3 and len(g_norm) >= 3:
                u_tr = stats.mannwhitneyu(
                    g_train.to_numpy(dtype=float),
                    g_norm.to_numpy(dtype=float),
                    alternative="two-sided",
                )
                train_vs_normal[col] = {
                    "train_n": int(len(g_train)),
                    "normal_n": int(len(g_norm)),
                    "train_mean": round(float(g_train.mean()), 4),
                    "normal_mean": round(float(g_norm.mean()), 4),
                    "train_median": round(float(g_train.median()), 4),
                    "normal_median": round(float(g_norm.median()), 4),
                    "u_stat": float(u_tr.statistic),
                    "p_value": float(u_tr.pvalue),
                }
        if train_vs_normal:
            summary["train_vs_normal"] = train_vs_normal

    # 5. 時段尖峰摘要（最高人數小時 & 最多火車小時）
    hourly_summary: dict[str, object] = {}
    if "hour" in df.columns:
        hr_occ = df.groupby("hour")["person_median"].mean()
        if not hr_occ.empty:
            peak_hr = int(hr_occ.idxmax())
            hourly_summary["peak_occupancy_hour"] = f"{peak_hr:02d}:00"
            hourly_summary["peak_occupancy_mean"] = round(float(hr_occ.max()), 2)
            hourly_summary["by_hour_mean_person"] = {
                f"{int(h):02d}:00": round(float(v), 2) for h, v in hr_occ.sort_index().items()
            }
    if not trains.empty and "start_time" in trains.columns:
        t_hours = _to_taipei_series(trains["start_time"]).dt.hour.value_counts().sort_index()
        if not t_hours.empty:
            peak_tr_hr = int(t_hours.idxmax())
            hourly_summary["peak_train_hour"] = f"{peak_tr_hr:02d}:00"
            hourly_summary["peak_train_count"] = int(t_hours.max())
            hourly_summary["by_hour_train_count"] = {
                f"{int(h):02d}:00": int(v) for h, v in t_hours.items()
            }
    if hourly_summary:
        summary["hourly_summary"] = hourly_summary

    # 6. Event Study 摘要（t=0 與前後 10 分鐘峰谷對照）
    if ev_df is not None and not ev_df.empty:
        ev_sorted = ev_df.sort_values("rel_min")
        pre_df = ev_sorted[ev_sorted["rel_min"] < 0]
        t0_df = ev_sorted[ev_sorted["rel_min"] == 0]
        peak_p_row = ev_sorted.loc[ev_sorted["mean_person_median"].idxmax()]
        peak_e_row = ev_sorted.loc[ev_sorted["mean_rail_edge_ratio"].idxmax()]
        summary["event_study_summary"] = {
            "baseline_pre_mean_person": round(float(pre_df["mean_person_median"].mean()), 2)
            if not pre_df.empty
            else None,
            "t0_mean_person": round(float(t0_df["mean_person_median"].iloc[0]), 2)
            if not t0_df.empty
            else None,
            "peak_rel_min_person": int(peak_p_row["rel_min"]),
            "peak_mean_person": round(float(peak_p_row["mean_person_median"]), 2),
            "baseline_pre_mean_rail_edge": round(float(pre_df["mean_rail_edge_ratio"].mean()), 4)
            if not pre_df.empty
            else None,
            "t0_mean_rail_edge": round(float(t0_df["mean_rail_edge_ratio"].iloc[0]), 4)
            if not t0_df.empty
            else None,
            "peak_rel_min_rail_edge": int(peak_e_row["rel_min"]),
            "peak_mean_rail_edge": round(float(peak_e_row["mean_rail_edge_ratio"]), 4),
        }

    # 7. 非監督式 ML 摘要（K-Means 分群特徵 + Isolation Forest 離群重點）
    if ml_df is not None and not ml_df.empty:
        ml_summary: dict[str, object] = {}
        if "cluster" in ml_df.columns:
            clusters_out: list[dict[str, object]] = []
            for cid, sub in ml_df.groupby("cluster"):
                entry: dict[str, object] = {
                    "cluster": int(cid),
                    "count": int(len(sub)),
                    "ratio": round(float(len(sub)) / max(len(ml_df), 1), 4),
                    "mean_person_median": round(float(sub["person_median"].mean()), 2),
                    "median_person_median": round(float(sub["person_median"].median()), 2),
                    "mean_rail_edge_ratio": round(float(sub["rail_edge_ratio"].mean()), 4),
                }
                if "person_spread" in sub.columns:
                    entry["mean_person_spread"] = round(float(sub["person_spread"].mean()), 2)
                if "is_train_present" in sub.columns:
                    entry["train_present_ratio"] = round(float(sub["is_train_present"].mean()), 4)
                clusters_out.append(entry)
            clusters_out.sort(key=lambda x: float(x["mean_person_median"]))  # type: ignore[arg-type]
            ml_summary["kmeans_clusters"] = clusters_out

        if "is_anomaly" in ml_df.columns:
            anom = ml_df[ml_df["is_anomaly"]].copy()
            if "anomaly_score" in anom.columns:
                anom = anom.sort_values("anomaly_score", ascending=False)
            top_list: list[dict[str, object]] = []
            for r in anom.head(10).itertuples():
                top_list.append(
                    {
                        "timestamp": str(r.timestamp),
                        "person_median": float(r.person_median),
                        "person_max": int(r.person_max) if hasattr(r, "person_max") else None,
                        "rail_edge_ratio": round(float(r.rail_edge_ratio), 4),
                        "person_spread": round(float(r.person_spread), 2)
                        if hasattr(r, "person_spread")
                        else None,
                        "is_train_present": int(r.is_train_present)
                        if hasattr(r, "is_train_present")
                        else None,
                        "anomaly_score": round(float(r.anomaly_score), 4)
                        if hasattr(r, "anomaly_score")
                        else None,
                    }
                )
            ml_summary["isolation_forest"] = {
                "anomaly_count": int(len(anom)),
                "anomaly_ratio": round(float(len(anom)) / max(len(ml_df), 1), 4),
                "top_10_anomalies": top_list,
            }
        summary["ml_summary"] = ml_summary

    # 8. 環境代理指標相關性（僅供參考，附限制註記）
    corrs: dict[str, dict[str, float | None]] = {}
    for col in ["brightness", "sharpness", "temp_c", "wind_speed_kmh"]:
        if col in df.columns:
            valid = df[[col, "person_median"]].dropna()
            if len(valid) >= 5 and valid[col].nunique() > 1:
                x_arr = valid[col].to_numpy(dtype=float)
                y_arr = valid["person_median"].to_numpy(dtype=float)
                sp_res = stats.spearmanr(x_arr, y_arr)
                corrs[col] = {
                    "spearman_rho": float(sp_res.statistic),
                    "p_value": float(sp_res.pvalue),
                }
            else:
                corrs[col] = {"spearman_rho": None, "p_value": None}
    summary["spearman_correlations_note"] = (
        "僅供參考：temp_c/wind_speed_kmh 為 Open-Meteo 區域估值（非現場測站），"
        "brightness/sharpness 為單一攝影機指標（易受自動曝光與遮擋影響），"
        "且大樣本下極弱相關亦可能呈現極小 p-value。"
    )
    summary["spearman_correlations"] = corrs
    return summary


def run_event_study(df: pd.DataFrame, trains: pd.DataFrame, window_min: int = 10) -> pd.DataFrame:
    """計算火車經過前後 window_min 分鐘的平台平均人數與欄杆聚集率變化。"""
    if df.empty or trains.empty:
        return pd.DataFrame(columns=["rel_min", "mean_person_median", "mean_rail_edge_ratio", "n_obs"])

    m = df.set_index("dt").sort_index()
    train_times = _to_taipei_series(trains["start_time"])

    records: list[dict[str, float]] = []
    for t_ev in train_times:
        floored = t_ev.floor("min")
        for offset in range(-window_min, window_min + 1):
            target_ts = floored + pd.Timedelta(minutes=offset)
            if target_ts in m.index:
                sub = m.loc[[target_ts]]
                records.append(
                    {
                        "rel_min": float(offset),
                        "person_median": float(sub["person_median"].mean()),
                        "rail_edge_ratio": float(sub["rail_edge_ratio"].mean()),
                    }
                )

    if not records:
        return pd.DataFrame(columns=["rel_min", "mean_person_median", "mean_rail_edge_ratio", "n_obs"])

    ev_df = pd.DataFrame(records)
    return (
        ev_df.groupby("rel_min", as_index=False)
        .agg(
            mean_person_median=("person_median", "mean"),
            mean_rail_edge_ratio=("rail_edge_ratio", "mean"),
            n_obs=("person_median", "count"),
        )
        .sort_values("rel_min")
    )


def run_ml_models(df: pd.DataFrame) -> pd.DataFrame:
    """執行 K-Means 狀態分群與 Isolation Forest 異常時段偵測（純人流與空間行為特徵）。"""
    out = df.copy()
    if "person_max" in out.columns and "person_median" in out.columns:
        out["person_spread"] = (
            (out["person_max"] - out["person_median"]).clip(lower=0.0).fillna(0.0)
        )
        feat_cols = ["person_median", "rail_edge_ratio", "person_spread"]
    else:
        feat_cols = ["person_median", "rail_edge_ratio"]

    available = [c for c in feat_cols if c in out.columns]
    if len(out) < 8 or len(available) < 2:
        out["cluster"] = 0
        out["is_anomaly"] = False
        out["anomaly_score"] = 0.0
        return out

    X = out[available].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = min(4, len(out))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    out["cluster"] = kmeans.fit_predict(X_scaled)

    iso = IsolationForest(contamination=0.02, random_state=42)
    preds = iso.fit_predict(X_scaled)
    out["is_anomaly"] = preds == -1
    out["anomaly_score"] = -iso.score_samples(X_scaled)
    return out


def _build_heatmap_grid(heat_sub: pd.DataFrame) -> np.ndarray:
    max_x = int(max(19, heat_sub["grid_x"].max())) if not heat_sub.empty else 19
    max_y = int(max(19, heat_sub["grid_y"].max())) if not heat_sub.empty else 19
    grid = np.zeros((max_y + 1, max_x + 1), dtype=np.int32)
    for r in heat_sub.itertuples():
        grid[int(r.grid_y), int(r.grid_x)] += int(r.hit_count)
    return grid


def _apply_common_layout(fig: go.Figure, title: str, xaxis_title: str, yaxis_title: str) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=18)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        font=dict(
            family="Microsoft JhengHei, PingFang TC, Noto Sans CJK TC, sans-serif",
            size=13,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    return fig


def save_plots(
    df: pd.DataFrame,
    trains: pd.DataFrame,
    ev_df: pd.DataFrame,
    heat: pd.DataFrame,
    out_dir: Path,
    selected_plots: set[str],
) -> list[str]:
    """依 selected_plots 輸出指定之全中文高解析度靜態圖表，並回傳已產生的檔名清單。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    train_markers = _build_train_event_markers(df, trains)

    if not df.empty and "dt" in df.columns and "person_median" in df.columns:
        # 1A. 全時段平台即時人數時序（已斷開跨夜斜線，紅點嚴格對應 train_events.start_time）
        if "timeseries" in selected_plots:
            xs, ys = _build_gap_broken_series(df["dt"], df["person_median"], max_gap_min=5.0)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name="平台人數（每分鐘中位數）",
                    line=dict(color="#1f77b4", width=2),
                    connectgaps=False,
                )
            )
            if not train_markers.empty:
                fig.add_trace(
                    go.Scatter(
                        x=train_markers["dt"],
                        y=train_markers["person_median"],
                        mode="markers",
                        name="火車進站事件（每班 1 點）",
                        marker=dict(size=8, color="#e63946", symbol="circle"),
                    )
                )
            _apply_common_layout(
                fig,
                title="平台即時人數時序（每分鐘中位數，已斷開跨夜空窗）",
                xaxis_title="時間（台北時間）",
                yaxis_title="平台人數（中位數）",
            )
            fname = "platform_occupancy_timeseries.png"
            fig.write_image(str(out_dir / fname), width=1150, height=480, scale=2)
            generated_files.append(fname)

        # 1B. 分日平台即時人數時序（上下獨立子圖，消除夜間空白，對齊 07:45~17:15）
        if "by_day" in selected_plots:
            unique_days = sorted(df["date_str"].unique().tolist())
            n_days = len(unique_days)
            day_titles = [
                df[df["date_str"] == d_str]["date_label"].iloc[0] for d_str in unique_days
            ]
            v_space = min(0.10, 0.45 / max(n_days, 1))
            fig_days = make_subplots(
                rows=n_days,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=v_space,
                subplot_titles=day_titles,
            )
            y_upper = max(5.0, float(df["person_median"].max()) * 1.12)
            for idx, d_str in enumerate(unique_days, start=1):
                sub = df[df["date_str"] == d_str].sort_values("dt")
                ref_x = _to_ref_clock(sub["dt"])
                sub_xs, sub_ys = _build_gap_broken_series(ref_x, sub["person_median"], max_gap_min=5.0)
                fig_days.add_trace(
                    go.Scatter(
                        x=sub_xs,
                        y=sub_ys,
                        mode="lines",
                        name="平台人數（每分鐘中位數）",
                        line=dict(color="#1f77b4", width=2),
                        connectgaps=False,
                        showlegend=(idx == 1),
                    ),
                    row=idx,
                    col=1,
                )
                sub_tr = train_markers[train_markers["date_str"] == d_str]
                if not sub_tr.empty:
                    fig_days.add_trace(
                        go.Scatter(
                            x=_to_ref_clock(sub_tr["dt"]),
                            y=sub_tr["person_median"],
                            mode="markers",
                            name="火車進站事件（每班 1 點）",
                            marker=dict(size=7, color="#e63946", symbol="circle"),
                            showlegend=(idx == 1),
                        ),
                        row=idx,
                        col=1,
                    )
                fig_days.update_yaxes(title_text="人數", range=[0, y_upper], row=idx, col=1)

            fig_days.update_xaxes(
                tickformat="%H:%M",
                range=["2000-01-01 07:40:00", "2000-01-01 17:20:00"],
            )
            fig_days.update_xaxes(title_text="當日時段（台北時間）", row=n_days, col=1)
            fig_days.update_layout(
                template="plotly_white",
                title=dict(text="各觀測日平台即時人數時序對照（消除夜間空白）", x=0.02, xanchor="left", font=dict(size=18)),
                font=dict(family="Microsoft JhengHei, PingFang TC, Noto Sans CJK TC, sans-serif", size=13),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                margin=dict(l=65, r=40, t=90, b=60),
            )
            fname = "platform_occupancy_by_day.png"
            fig_days.write_image(
                str(out_dir / fname),
                width=1150,
                height=max(440, 260 * n_days),
                scale=2,
            )
            generated_files.append(fname)

        # 1C. 同日時間軸跨日疊圖（適合跨週同星期或晴雨日直接疊加對比）
        if "overlay" in selected_plots:
            unique_days = sorted(df["date_str"].unique().tolist())
            fig_overlay = go.Figure()
            palette = px.colors.qualitative.Set2 + px.colors.qualitative.Plotly
            for idx, d_str in enumerate(unique_days):
                sub = df[df["date_str"] == d_str].sort_values("dt")
                lbl = sub["date_label"].iloc[0]
                ref_x = _to_ref_clock(sub["dt"])
                sub_xs, sub_ys = _build_gap_broken_series(ref_x, sub["person_median"], max_gap_min=5.0)
                color = palette[idx % len(palette)]
                fig_overlay.add_trace(
                    go.Scatter(
                        x=sub_xs,
                        y=sub_ys,
                        mode="lines",
                        name=lbl,
                        line=dict(color=color, width=2.2),
                        connectgaps=False,
                    )
                )
                sub_tr = train_markers[train_markers["date_str"] == d_str]
                if not sub_tr.empty:
                    fig_overlay.add_trace(
                        go.Scatter(
                            x=_to_ref_clock(sub_tr["dt"]),
                            y=sub_tr["person_median"],
                            mode="markers",
                            name=f"{lbl} 火車進站",
                            marker=dict(size=7, color=color, line=dict(width=1.2, color="#111111")),
                            showlegend=False,
                        )
                    )
            fig_overlay.update_xaxes(
                tickformat="%H:%M",
                range=["2000-01-01 07:40:00", "2000-01-01 17:20:00"],
            )
            _apply_common_layout(
                fig_overlay,
                title="同日時間軸跨日人數疊圖（圓點為各日火車進站事件）",
                xaxis_title="當日時段（台北時間）",
                yaxis_title="平台人數（中位數）",
            )
            fname = "platform_occupancy_intraday_overlay.png"
            fig_overlay.write_image(str(out_dir / fname), width=1150, height=500, scale=2)
            generated_files.append(fname)

    # 2. 各時段火車經過次數分布
    if "trains" in selected_plots and not trains.empty and "start_time" in trains.columns:
        t_df = trains.copy()
        t_df["dt"] = _to_taipei_series(t_df["start_time"])
        t_df["hour_label"] = t_df["dt"].dt.strftime("%H:00")
        hourly_trains = (
            t_df.groupby("hour_label", as_index=False)
            .size()
            .rename(columns={"size": "train_count"})
            .sort_values("hour_label")
        )
        fig_tr = px.bar(
            hourly_trains,
            x="hour_label",
            y="train_count",
            labels={"hour_label": "時段", "train_count": "經過次數"},
        )
        fig_tr.update_traces(name="火車經過次數", showlegend=True)
        _apply_common_layout(
            fig_tr,
            title="各時段火車經過次數分布",
            xaxis_title="時段",
            yaxis_title="經過次數",
        )
        fname = "hourly_train_counts.png"
        fig_tr.write_image(str(out_dir / fname), width=1000, height=460, scale=2)
        generated_files.append(fname)

    # 3. 各小時平均平台人數
    if "hourly" in selected_plots and not df.empty and "hour" in df.columns:
        hourly = df.groupby("hour", as_index=False)["person_median"].mean().sort_values("hour")
        hourly["hour_label"] = hourly["hour"].map(lambda h: f"{int(h):02d}:00")
        fig_hr = px.line(
            hourly,
            x="hour_label",
            y="person_median",
            markers=True,
            labels={"hour_label": "時段（台北時間）", "person_median": "平均每分鐘中位數人數"},
        )
        fig_hr.update_traces(name="各小時平均人數", showlegend=True)
        _apply_common_layout(
            fig_hr,
            title="多良車站各小時平均平台人數",
            xaxis_title="時段（台北時間）",
            yaxis_title="平均每分鐘中位數人數",
        )
        fname = "hourly_occupancy.png"
        fig_hr.write_image(str(out_dir / fname), width=1000, height=460, scale=2)
        generated_files.append(fname)

    # 4. 火車經過時 vs. 一般時段：欄杆前排聚集率（小提琴圖＋箱型圖）
    if "rail_edge" in selected_plots and not df.empty and "rail_edge_ratio" in df.columns and "is_train_present" in df.columns:
        edge_df = df.copy()
        edge_df["train_phase"] = np.where(edge_df["is_train_present"] == 1, "火車經過時", "一般時段")
        fig_violin = px.violin(
            edge_df,
            x="train_phase",
            y="rail_edge_ratio",
            color="train_phase",
            box=True,
            points="outliers",
            category_orders={"train_phase": ["一般時段", "火車經過時"]},
            labels={"train_phase": "場域狀態", "rail_edge_ratio": "欄杆前排占比 (0~1)"},
        )
        fig_violin.update_traces(spanmode="hard")
        _apply_common_layout(
            fig_violin,
            title="火車經過時 vs. 一般時段：欄杆前排聚集率",
            xaxis_title="場域狀態",
            yaxis_title="欄杆前排占比 (0~1)",
        )
        fig_violin.update_layout(legend_title_text="場域狀態")
        fname = "rail_edge_ratio_by_train.png"
        fig_violin.write_image(str(out_dir / fname), width=950, height=480, scale=2)
        generated_files.append(fname)

    # 5. 無降雨 vs. 有降雨：平均平台人數（同小時對照，避免時段混淆）
    if "rain" in selected_plots and not df.empty and "weather_condition" in df.columns and "person_median" in df.columns:
        has_rain_cols = "is_rainy" in df.columns and "dt" in df.columns
        rain_sub = df[df["is_rainy"]] if has_rain_cols else pd.DataFrame()
        rain_hours = sorted(rain_sub["dt"].dt.hour.unique().tolist()) if not rain_sub.empty else []

        if rain_hours:
            compare_df = df[df["dt"].dt.hour.isin(rain_hours)].copy()
            hr_txt = _format_hour_ranges(rain_hours)
            mm_min = float(rain_sub["precipitation_mm"].min())
            mm_max = float(rain_sub["precipitation_mm"].max())
            rain_title = (
                f"無降雨 vs. 有降雨：平均平台人數"
                f"（同小時對照 {hr_txt}｜雨量 {mm_min:.2f}–{mm_max:.2f} mm）"
            )
        else:
            compare_df = df.copy()
            rain_title = "無降雨 vs. 有降雨：平均平台人數"

        rain_agg = (
            compare_df.groupby("weather_condition", as_index=False)
            .agg(
                mean_people=("person_median", "mean"),
                std_people=("person_median", "std"),
                n_minutes=("person_median", "count"),
            )
        )
        rain_agg["std_people"] = rain_agg["std_people"].fillna(0.0)
        rain_agg["bar_label"] = rain_agg.apply(
            lambda r: f"{r['mean_people']:.2f} 人 (n={int(r['n_minutes'])}分)",
            axis=1,
        )
        if not rain_agg.empty:
            fig_rain = px.bar(
                rain_agg,
                x="weather_condition",
                y="mean_people",
                error_y="std_people",
                color="weather_condition",
                text="bar_label",
                category_orders={"weather_condition": ["無降雨", "有降雨"]},
                labels={
                    "weather_condition": "降雨狀態（Open-Meteo）",
                    "mean_people": "平均每分鐘中位數人數",
                },
            )
            fig_rain.update_traces(textposition="outside")
            _apply_common_layout(
                fig_rain,
                title=rain_title,
                xaxis_title="降雨狀態（Open-Meteo）",
                yaxis_title="平均每分鐘中位數人數",
            )
            fig_rain.update_layout(legend_title_text="降雨狀態")
            fname = "rain_vs_dry_occupancy.png"
            fig_rain.write_image(str(out_dir / fname), width=900, height=460, scale=2)
            generated_files.append(fname)

    # 6. 火車脈衝事件研究（-10m 到 +10m）
    if "event_study" in selected_plots and not ev_df.empty:
        fig_ev = go.Figure()
        fig_ev.add_trace(
            go.Scatter(
                x=ev_df["rel_min"],
                y=ev_df["mean_person_median"],
                mode="lines+markers",
                name="平台平均人數",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=7),
            )
        )
        fig_ev.add_vline(
            x=0.0,
            line_width=2,
            line_dash="dash",
            line_color="#e63946",
            annotation_text="火車經過時間點 (t=0)",
            annotation_position="top right",
        )
        _apply_common_layout(
            fig_ev,
            title="火車脈衝事件研究（前後 10 分鐘）",
            xaxis_title="相對於火車事件的分鐘數",
            yaxis_title="平均每分鐘中位數人數",
        )
        fname = "train_pulse_event_study.png"
        fig_ev.write_image(str(out_dir / fname), width=1000, height=460, scale=2)
        generated_files.append(fname)

    # 7. 觀景平台空間密度熱力圖（單張 + 三合一獨立色階對比圖）
    if "heatmap" in selected_plots and not heat.empty and "train_state" in heat.columns:
        subsets = [
            ("全部時段", heat, "platform_heatmap_all.png"),
            ("無火車 (0)", heat[heat["train_state"] == 0], "platform_heatmap_no_train.png"),
            ("有火車 (1)", heat[heat["train_state"] == 1], "platform_heatmap_with_train.png"),
        ]
        grids: list[tuple[str, np.ndarray]] = []
        for title_label, sub_df, fname in subsets:
            grid = _build_heatmap_grid(sub_df)
            grids.append((title_label, grid))

            fig_hm = px.imshow(
                grid,
                origin="upper",
                aspect="auto",
                color_continuous_scale="YlOrRd",
                zmin=0,
                zmax=max(1, int(grid.max())),
                labels={"x": "水平網格 (X)", "y": "垂直網格 (Y)", "color": "累計命中數"},
            )
            _apply_common_layout(
                fig_hm,
                title=f"觀景平台空間密度熱力圖（{title_label}）",
                xaxis_title="水平網格 (X)",
                yaxis_title="垂直網格 (Y)",
            )
            fig_hm.write_image(str(out_dir / fname), width=850, height=620, scale=2)
            generated_files.append(fname)

        fig_cmp = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=[g[0] for g in grids],
            horizontal_spacing=0.08,
        )
        coloraxes = ["coloraxis", "coloraxis2", "coloraxis3"]
        for col_idx, ((title_label, grid), caxis) in enumerate(zip(grids, coloraxes), start=1):
            fig_cmp.add_trace(
                go.Heatmap(
                    z=grid,
                    coloraxis=caxis,
                    name=title_label,
                ),
                row=1,
                col=col_idx,
            )
            fig_cmp.update_xaxes(title_text="水平網格 (X)", row=1, col=col_idx)
            fig_cmp.update_yaxes(autorange="reversed", row=1, col=col_idx)

        fig_cmp.update_yaxes(title_text="垂直網格 (Y)", row=1, col=1)
        fig_cmp.update_layout(
            template="plotly_white",
            title=dict(text="觀景平台空間密度熱力圖對比（各狀態獨立色階）", x=0.02, xanchor="left", font=dict(size=18)),
            font=dict(family="Microsoft JhengHei, PingFang TC, Noto Sans CJK TC, sans-serif", size=13),
            margin=dict(l=60, r=40, t=90, b=60),
            coloraxis=dict(colorscale="YlOrRd", cmin=0, cmax=max(1, int(grids[0][1].max())), showscale=False),
            coloraxis2=dict(colorscale="YlOrRd", cmin=0, cmax=max(1, int(grids[1][1].max())), showscale=False),
            coloraxis3=dict(colorscale="YlOrRd", cmin=0, cmax=max(1, int(grids[2][1].max())), showscale=False),
        )
        cmp_fname = "platform_heatmap_comparison.png"
        fig_cmp.write_image(str(out_dir / cmp_fname), width=1550, height=520, scale=2)
        generated_files.append(cmp_fname)

        # 7B. 站位比例差值熱力圖（有火車佔比 − 無火車佔比，扣掉平常背景）
        no_tr_df = heat[heat["train_state"] == 0]
        with_tr_df = heat[heat["train_state"] == 1]
        if not no_tr_df.empty and not with_tr_df.empty:
            max_x = int(max(19, heat["grid_x"].max()))
            max_y = int(max(19, heat["grid_y"].max()))

            def _to_pct_grid(sub_df: pd.DataFrame) -> np.ndarray:
                g = np.zeros((max_y + 1, max_x + 1), dtype=float)
                for r in sub_df.itertuples():
                    g[int(r.grid_y), int(r.grid_x)] += float(r.hit_count)
                total = g.sum()
                return (g / total * 100.0) if total > 0 else g

            diff_grid = _to_pct_grid(with_tr_df) - _to_pct_grid(no_tr_df)
            max_abs = max(0.1, float(np.abs(diff_grid).max()))

            fig_diff = px.imshow(
                diff_grid,
                origin="upper",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-max_abs,
                zmax=max_abs,
                labels={"x": "水平網格 (X)", "y": "垂直網格 (Y)", "color": "佔比差 (百分點)"},
            )
            _apply_common_layout(
                fig_diff,
                title="站位變化熱力圖：有火車佔比 − 無火車佔比（紅＝變集中、藍＝變分散）",
                xaxis_title="水平網格 (X)",
                yaxis_title="垂直網格 (Y)",
            )
            diff_fname = "platform_heatmap_diff.png"
            fig_diff.write_image(str(out_dir / diff_fname), width=1050, height=560, scale=2)
            generated_files.append(diff_fname)

    return generated_files


def main() -> None:
    parser = argparse.ArgumentParser(description="CruxPulse 期末報告統計與 ML 分析腳本")
    parser.add_argument("--mock", action="store_true", help="使用 data/mock_crux_pulse.db 進行分析")
    parser.add_argument("--db", type=Path, default=None, help="自訂 SQLite 資料庫路徑")
    parser.add_argument("--out-dir", type=Path, default=None, help="自訂報表與圖表輸出資料夾")
    parser.add_argument(
        "--dates",
        nargs="*",
        default=None,
        help="指定要分析與出圖的日期清單（YYYY-MM-DD），例如：--dates 2026-12-07 2026-12-14",
    )
    parser.add_argument(
        "--plots",
        nargs="*",
        choices=PLOT_CHOICES,
        default=None,
        help=(
            "指定要輸出的圖表代號（預設 all 全部輸出；compare 為 by_day + overlay；"
            "亦可單獨指定 timeseries / by_day / overlay / trains / hourly / rail_edge / rain / event_study / heatmap）"
        ),
    )
    parser.add_argument(
        "--save-tables",
        action="store_true",
        help="當僅輸出部分圖表（--plots 非 all）時，強制一併覆寫 stats_summary.json 與 CSV 報表",
    )
    parser.add_argument(
        "--rain-threshold",
        type=float,
        default=0.1,
        help="視為有效降雨的最低雨量門檻 mm（預設 0.1；設為 0 代表 > 0.0）",
    )
    args = parser.parse_args()

    default_db = MOCK_DB_PATH if args.mock else DEFAULT_DB_PATH
    default_out = MOCK_OUT_DIR if args.mock else DEFAULT_OUT_DIR

    raw_db = args.db if args.db is not None else default_db
    raw_out = args.out_dir if args.out_dir is not None else default_out

    db_path = raw_db if raw_db.is_absolute() else (PROJECT_ROOT / raw_db)
    out_dir = raw_out if raw_out.is_absolute() else (PROJECT_ROOT / raw_out)

    if not db_path.exists():
        raise FileNotFoundError(f"找不到資料庫：{db_path}，請先執行 run_pipeline.py 或 seed_mock_data.py 產生資料。")

    selected_plots = _resolve_selected_plots(args.plots)
    is_full_run = not args.plots or "all" in args.plots

    metrics, trains, weather, heat = load_datasets(db_path)
    metrics, trains, weather, heat = filter_by_dates(metrics, trains, weather, heat, args.dates)

    merged = merge_metrics_and_weather(metrics, weather, rain_threshold=args.rain_threshold)
    ev_df = run_event_study(merged, trains, window_min=10)
    ml_df = run_ml_models(merged)

    out_dir.mkdir(parents=True, exist_ok=True)
    if is_full_run or args.save_tables:
        stats_summary = run_statistical_tests(
            ml_df,
            trains,
            selected_dates=args.dates,
            ev_df=ev_df,
            ml_df=ml_df,
            rain_threshold=args.rain_threshold,
        )
        with (out_dir / "stats_summary.json").open("w", encoding="utf-8") as f:
            json.dump(stats_summary, f, ensure_ascii=False, indent=2)

        if not ev_df.empty:
            ev_df.to_csv(out_dir / "event_study_10m.csv", index=False)
        if not ml_df.empty:
            export_cols = [
                c
                for c in [
                    "timestamp",
                    "person_median",
                    "person_max",
                    "person_spread",
                    "rail_edge_ratio",
                    "is_train_present",
                    "precipitation_mm",
                    "cluster",
                    "is_anomaly",
                    "anomaly_score",
                ]
                if c in ml_df.columns
            ]
            ml_df[export_cols].to_csv(out_dir / "ml_scored_metrics.csv", index=False)

    generated = save_plots(ml_df, trains, ev_df, heat, out_dir, selected_plots)
    print(f"[完成] 已輸出 {len(generated)} 張靜態圖表至：{out_dir}")
    for fname in generated:
        print(f"  - {fname}")


if __name__ == "__main__":
    main()