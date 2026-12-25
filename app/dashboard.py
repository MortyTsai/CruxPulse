"""CruxPulse 台東多良車站互動式分析儀表板（Streamlit）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "crux_pulse.db"
MOCK_DB = PROJECT_ROOT / "data" / "mock_crux_pulse.db"

WEEKDAY_ZH = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]

st.set_page_config(page_title="CruxPulse | 多良車站人流與火車分析", layout="wide")


def _to_taipei_series(ts_series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(ts_series, format="ISO8601", utc=True)
    return parsed.dt.tz_convert("Asia/Taipei")


def _format_date_with_weekday(dt_series: pd.Series) -> pd.Series:
    date_part = dt_series.dt.strftime("%Y-%m-%d")
    wd_part = dt_series.dt.day_of_week.map(lambda idx: WEEKDAY_ZH[int(idx)])
    return date_part + " (" + wd_part + ")"


def _to_ref_clock(dt_series: pd.Series) -> pd.Series:
    return pd.to_datetime("2000-01-01 " + dt_series.dt.strftime("%H:%M:%S"))


def _build_gap_broken_series(
    dt_series: pd.Series, val_series: pd.Series, max_gap_min: float = 5.0
) -> tuple[list[object], list[float | None]]:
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


@st.cache_data(ttl=30)
def query_all(db_path_str: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(db_path_str)
    try:
        metrics = pd.read_sql_query("SELECT * FROM platform_metrics_1m ORDER BY timestamp", conn)
        trains = pd.read_sql_query("SELECT * FROM train_events ORDER BY start_time DESC", conn)
        weather = pd.read_sql_query("SELECT * FROM weather_logs ORDER BY timestamp", conn)
        heat = pd.read_sql_query("SELECT * FROM heatmap_bins_15m ORDER BY timestamp", conn)
    finally:
        conn.close()
    return metrics, trains, weather, heat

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

def merge_weather(metrics: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics.copy()

    df = metrics.copy()
    dt_col = _to_taipei_series(df["timestamp"])
    df["dt"] = dt_col
    df["date_str"] = dt_col.dt.strftime("%Y-%m-%d")
    df["date_label"] = _format_date_with_weekday(dt_col)
    df["weekday_zh"] = dt_col.dt.day_of_week.map(lambda idx: WEEKDAY_ZH[int(idx)])
    df = df.sort_values("dt")

    if weather.empty:
        df["temp_c"] = np.nan
        df["precipitation_mm"] = 0.0
        df["wind_speed_kmh"] = np.nan
        df["weather_condition"] = "無氣象資料"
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
    merged["weather_condition"] = np.where(merged["precipitation_mm"] > 0.0, "有降雨", "無降雨")
    return merged


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """使用 Isolation Forest 標記多維特徵中的統計離群時段，並依異常程度排序。"""
    out = df.copy()

    # 專注於人流與空間行為特徵：移除環境亮度干擾，改以單分鐘人數波動捕捉突發湧入／散場
    if "person_max" in out.columns and "person_median" in out.columns:
        out["person_spread"] = (
            (out["person_max"] - out["person_median"]).clip(lower=0.0).fillna(0.0)
        )
        model_cols = ["person_median", "rail_edge_ratio", "person_spread"]
    else:
        model_cols = ["person_median", "rail_edge_ratio"]

    reason_cols = list(model_cols)
    label_map = {
        "person_median": "平台人數",
        "rail_edge_ratio": "欄杆聚集率",
        "person_spread": "單分鐘人數波動",
    }

    available_model = [c for c in model_cols if c in out.columns]
    if len(out) < 8 or len(available_model) < 2:
        out["is_anomaly"] = False
        out["anomaly_score"] = 0.0
        out["anomaly_reason"] = ""
        return out

    X = out[available_model].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(X_scaled)
    scores = -iso.score_samples(X_scaled)

    out["is_anomaly"] = preds == -1
    out["anomaly_score"] = scores

    available_reason = [c for c in reason_cols if c in available_model]
    reason_indices = [available_model.index(c) for c in available_reason]

    reasons: list[str] = []
    for row_idx, is_anom in enumerate(out["is_anomaly"]):
        if not is_anom or not reason_indices:
            reasons.append("")
            continue
        sub_z = X_scaled[row_idx, reason_indices]
        top_pos = int(np.argmax(np.abs(sub_z)))
        col_name = available_reason[top_pos]
        direction = "偏高" if sub_z[top_pos] >= 0 else "偏低"
        reasons.append(f"{label_map.get(col_name, col_name)}{direction}")

    out["anomaly_reason"] = reasons
    return out


def main() -> None:
    st.title("CruxPulse — 台東多良車站事件驅動人流、火車與天氣分析")
    st.caption(
        "整合 YouTube 直播 YOLO26 偵測與 Open-Meteo 區域氣象，以純人流與空間行為特徵"
        "「平台人數、欄杆聚集率、單分鐘人數波動」進行探索與異常偵測。"
    )

    st.sidebar.header("資料來源設定")
    source_choice = st.sidebar.radio(
        "選擇資料庫來源",
        options=[
            "正式資料 (crux_pulse.db)",
            "假資料測試 (mock_crux_pulse.db)",
            "自訂路徑",
        ],
        index=0,
    )
    if source_choice == "正式資料 (crux_pulse.db)":
        db_path = DEFAULT_DB
    elif source_choice == "假資料測試 (mock_crux_pulse.db)":
        db_path = MOCK_DB
    else:
        custom_input = st.sidebar.text_input("自訂 SQLite 資料庫路徑", value=str(DEFAULT_DB))
        db_path = Path(custom_input) if custom_input.strip() else DEFAULT_DB

    st.sidebar.caption(f"目前使用：`{db_path}`")

    contamination = st.sidebar.slider(
        "Isolation Forest 異常比例 (contamination)",
        min_value=0.005,
        max_value=0.10,
        value=0.02,
        step=0.005,
        help="控制模型挑出多少比例的稀有組合時段；真實資料建議設 0.01~0.03。",
    )

    if not db_path.exists():
        st.warning(f"找不到資料庫檔案：`{db_path}`。請先執行 `scripts/run_pipeline.py` 或 `scripts/seed_mock_data.py` 產生資料。")
        return

    raw_metrics, trains, weather, heat = query_all(str(db_path))
    merged = merge_weather(raw_metrics, weather)

    # 依星期幾與指定日期雙重篩選，並同步過濾 trains 與 heat
    if not merged.empty and "date_str" in merged.columns:
        st.sidebar.header("觀測日期篩選")
        selected_weekdays = st.sidebar.multiselect(
            "快速篩選星期（如跨週比對週一）",
            options=WEEKDAY_ZH,
            default=WEEKDAY_ZH,
        )
        weekday_filtered = (
            merged[merged["weekday_zh"].isin(selected_weekdays)].copy()
            if selected_weekdays
            else merged.copy()
        )
        available_dates = sorted(weekday_filtered["date_str"].unique().tolist())
        selected_dates = st.sidebar.multiselect(
            "指定觀測日期",
            options=available_dates,
            default=available_dates,
        )
        active_dates = set(selected_dates) if selected_dates else set(available_dates)
        merged = merged[merged["date_str"].isin(active_dates)].copy()

        if not trains.empty and "start_time" in trains.columns:
            t_dates = _to_taipei_series(trains["start_time"]).dt.strftime("%Y-%m-%d")
            trains = trains[t_dates.isin(active_dates)].copy()
        if not heat.empty and "timestamp" in heat.columns:
            h_dates = _to_taipei_series(heat["timestamp"]).dt.strftime("%Y-%m-%d")
            heat = heat[h_dates.isin(active_dates)].copy()

    scored_df = detect_anomalies(merged, contamination=contamination)
    train_markers = _build_train_event_markers(scored_df, trains)

    # 第 1 列：頂部 KPI 卡片
    c1, c2, c3, c4 = st.columns(4)
    avg_occ = float(scored_df["person_median"].mean()) if not scored_df.empty else 0.0
    max_occ = int(scored_df["person_max"].max()) if not scored_df.empty else 0
    train_cnt = len(trains)
    anom_cnt = int(scored_df["is_anomaly"].sum()) if (not scored_df.empty and "is_anomaly" in scored_df.columns) else 0

    c1.metric("平均每分鐘平台人數", f"{avg_occ:.1f} 人")
    c2.metric("觀測期間最高人數", f"{max_occ} 人")
    c3.metric("累計火車經過次數", f"{train_cnt} 班")
    c4.metric("Isolation Forest 離群時段", f"{anom_cnt} 分")

    st.divider()

    # 第 2 列：平台即時人數時序（紅點嚴格對應 train_events.start_time，1 班車 1 顆點）
    st.subheader("平台即時人數時序（每分鐘中位數）")
    if not scored_df.empty:
        tab_day, tab_overlay, tab_full = st.tabs(
            ["分日獨立時序（無夜間空白）", "同日時間軸跨日疊圖", "全時段連續總覽（斷開跨夜）"]
        )

        with tab_day:
            unique_days = sorted(scored_df["date_str"].unique().tolist())
            n_days = len(unique_days)
            day_titles = [
                scored_df[scored_df["date_str"] == d_str]["date_label"].iloc[0]
                for d_str in unique_days
            ]
            v_space = min(0.10, 0.45 / max(n_days, 1))
            fig_days = make_subplots(
                rows=n_days,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=v_space,
                subplot_titles=day_titles,
            )
            y_upper = max(5.0, float(scored_df["person_median"].max()) * 1.12)
            for idx, d_str in enumerate(unique_days, start=1):
                sub = scored_df[scored_df["date_str"] == d_str].sort_values("dt")
                lbl = sub["date_label"].iloc[0]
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
                        hovertemplate=f"{lbl} %{{x|%H:%M}}<br>平台人數：%{{y:.1f}} 人<extra></extra>",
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
                            customdata=np.column_stack([sub_tr["duration_sec"].fillna(0.0)]),
                            hovertemplate="火車進站：%{x|%H:%M:%S}<br>持續時間：%{customdata[0]:.1f} 秒<br>當分鐘人數：%{y:.1f} 人<extra></extra>",
                            showlegend=(idx == 1),
                        ),
                        row=idx,
                        col=1,
                    )
                fig_days.update_yaxes(title_text="人數", range=[0, y_upper], row=idx, col=1)

            fig_days.update_xaxes(
                tickformat="%H:%M",
                hoverformat="%H:%M",
                range=["2000-01-01 07:40:00", "2000-01-01 17:20:00"],
            )
            fig_days.update_layout(height=max(380, 240 * n_days), margin=dict(t=50, b=40))
            st.plotly_chart(fig_days, width='stretch')

        with tab_overlay:
            fig_overlay = go.Figure()
            palette = px.colors.qualitative.Set2 + px.colors.qualitative.Plotly
            for idx, d_str in enumerate(sorted(scored_df["date_str"].unique().tolist())):
                sub = scored_df[scored_df["date_str"] == d_str].sort_values("dt")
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
                        hovertemplate=f"{lbl} %{{x|%H:%M}}<br>平台人數：%{{y:.1f}} 人<extra></extra>",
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
                            customdata=np.column_stack([sub_tr["duration_sec"].fillna(0.0)]),
                            hovertemplate=f"{lbl} 火車進站：%{{x|%H:%M:%S}}<br>持續時間：%{{customdata[0]:.1f}} 秒<br>當分鐘人數：%{{y:.1f}} 人<extra></extra>",
                            showlegend=False,
                        )
                    )
            fig_overlay.update_xaxes(
                tickformat="%H:%M",
                hoverformat="%H:%M",
                range=["2000-01-01 07:40:00", "2000-01-01 17:20:00"],
                title_text="當日時段（台北時間）",
            )
            fig_overlay.update_yaxes(title_text="平台人數（中位數）")
            st.plotly_chart(fig_overlay, width='stretch')

        with tab_full:
            xs, ys = _build_gap_broken_series(scored_df["dt"], scored_df["person_median"], max_gap_min=5.0)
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
                        customdata=np.column_stack([train_markers["duration_sec"].fillna(0.0)]),
                        hovertemplate="火車進站：%{x|%m/%d %H:%M:%S}<br>持續時間：%{customdata[0]:.1f} 秒<br>當分鐘人數：%{y:.1f} 人<extra></extra>",
                    )
                )
            fig.update_xaxes(title_text="時間")
            fig.update_yaxes(title_text="平台人數（中位數）")
            st.plotly_chart(fig, width='stretch')
    else:
        st.info("尚無 `platform_metrics_1m` 紀錄。")

    st.divider()

    # 第 3 列：各時段火車經過次數分布
    st.subheader("各時段火車經過次數分布")
    st.caption("鐵道 ROI 無公路，YOLO 辨識出的 train / bus / truck 皆視為鐵道火車候選目標。")
    if not trains.empty:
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
        st.plotly_chart(fig_tr, width='stretch')
        avg_dur = float(t_df["duration_sec"].mean())
        st.caption(f"平均每次經過持續時間：{avg_dur:.1f} 秒（共 {len(t_df)} 次事件）。")
    else:
        st.info("尚無 `train_events` 紀錄。")

    st.divider()

    # 第 4 列：火車經過時 vs. 一般時段：欄杆前排聚集率（小提琴圖）
    st.subheader("火車經過時 vs. 一般時段：欄杆前排聚集率")
    if not scored_df.empty:
        edge_df = scored_df.copy()
        edge_df["train_phase"] = np.where(edge_df["is_train_present"] == 1, "火車經過時", "一般時段")
        fig_violin = px.violin(
            edge_df,
            x="train_phase",
            y="rail_edge_ratio",
            color="train_phase",
            box=True,
            points="outliers",
            labels={"train_phase": "場域狀態", "rail_edge_ratio": "欄杆前排占比 (0~1)"},
        )
        fig_violin.update_traces(spanmode="hard")
        st.plotly_chart(fig_violin, width='stretch')
    else:
        st.info("尚無聚集率資料。")

    st.divider()

    # 第 5 列：無降雨 vs. 有降雨：平均平台人數（長條圖）
    st.subheader("無降雨 vs. 有降雨：平均平台人數")
    st.caption(
        "降雨來自 Open-Meteo 區域氣象模式（非現場雨量計；微量水氣常輸出 0.01~0.09 mm 雜訊，"
        "可調整下方門檻過濾現場無雨時段）。"
    )
    if not scored_df.empty and "precipitation_mm" in scored_df.columns:
        rain_threshold = st.slider(
            "有效降雨門檻 (mm)（設為 0.00 代表 > 0；其餘代表 ≥ 門檻）",
            min_value=0.00,
            max_value=1.00,
            value=0.10,
            step=0.05,
        )
        rain_df = scored_df.copy()
        if rain_threshold <= 0.0:
            rain_df["is_effective_rain"] = rain_df["precipitation_mm"] > 0.0
            thresh_txt = "> 0.00 mm"
        else:
            rain_df["is_effective_rain"] = rain_df["precipitation_mm"] >= rain_threshold
            thresh_txt = f"≥ {rain_threshold:.2f} mm"
        rain_df["weather_condition"] = np.where(rain_df["is_effective_rain"], "有降雨", "無降雨")

        rain_sub = rain_df[rain_df["is_effective_rain"]]
        rain_hours = sorted(rain_sub["dt"].dt.hour.unique().tolist()) if not rain_sub.empty else []

        control_hour = st.checkbox(
            "控制時段干擾：僅比對曾有降雨發生的小時（避免清晨／傍晚空窗拉低無降雨均值）",
            value=True,
            disabled=not bool(rain_hours),
        )
        if control_hour and rain_hours:
            compare_df = rain_df[rain_df["dt"].dt.hour.isin(rain_hours)].copy()
            hr_txt = _format_hour_ranges(rain_hours)
            mm_min = float(rain_sub["precipitation_mm"].min())
            mm_max = float(rain_sub["precipitation_mm"].max())
            st.caption(
                f"已鎖定有效降雨（{thresh_txt}）發生時段（{hr_txt}）進行同小時對照；"
                f"符合條件之雨量區間為 {mm_min:.2f}～{mm_max:.2f} mm（共 {len(rain_sub)} 分鐘）。"
            )
        else:
            compare_df = rain_df.copy()
            if not rain_hours:
                st.info(f"目前篩選範圍內無符合 {thresh_txt} 門檻的降雨紀錄。")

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
        st.plotly_chart(fig_rain, width="stretch")
    else:
        st.info("尚無降雨對比資料。")

    st.divider()

    # 第 6 列：觀景平台空間密度熱力圖
    st.subheader("觀景平台空間密度熱力圖")
    if not heat.empty:
        state_choice = st.radio(
            "篩選火車狀態",
            options=["全部", "無火車 (0)", "有火車 (1)", "佔比差值 (有−無火車)"],
            horizontal=True,
        )
        if state_choice == "佔比差值 (有−無火車)":
            no_tr = heat[heat["train_state"] == 0]
            with_tr = heat[heat["train_state"] == 1]
            if not no_tr.empty and not with_tr.empty:
                max_x = int(max(19, heat["grid_x"].max()))
                max_y = int(max(19, heat["grid_y"].max()))

                def _to_pct_grid(sub_df: pd.DataFrame) -> np.ndarray:
                    g = np.zeros((max_y + 1, max_x + 1), dtype=float)
                    for r in sub_df.itertuples():
                        g[int(r.grid_y), int(r.grid_x)] += float(r.hit_count)
                    total = g.sum()
                    return (g / total * 100.0) if total > 0 else g

                diff_grid = _to_pct_grid(with_tr) - _to_pct_grid(no_tr)
                max_abs = max(0.1, float(np.abs(diff_grid).max()))
                fig_hm = px.imshow(
                    diff_grid,
                    origin="upper",
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    zmin=-max_abs,
                    zmax=max_abs,
                    labels={"x": "水平網格 (X)", "y": "垂直網格 (Y)", "color": "佔比差 (百分點)"},
                )
                st.plotly_chart(fig_hm, width="stretch")
                st.caption("紅色格子＝火車經過時站位比例相對變高；藍色格子＝相對變低。")
            else:
                st.info("需要同時具備有火車與無火車資料才能計算差值熱力圖。")
        else:
            h_sub = heat.copy()
            if state_choice == "無火車 (0)":
                h_sub = h_sub[h_sub["train_state"] == 0]
            elif state_choice == "有火車 (1)":
                h_sub = h_sub[h_sub["train_state"] == 1]

            if not h_sub.empty:
                max_x = int(max(19, h_sub["grid_x"].max()))
                max_y = int(max(19, h_sub["grid_y"].max()))
                grid = np.zeros((max_y + 1, max_x + 1), dtype=np.int32)
                for r in h_sub.itertuples():
                    grid[int(r.grid_y), int(r.grid_x)] += int(r.hit_count)
                fig_hm = px.imshow(
                    grid,
                    origin="upper",
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    labels={"x": "水平網格 (X)", "y": "垂直網格 (Y)", "color": "累計命中數"},
                )
                st.plotly_chart(fig_hm, width="stretch")
            else:
                st.info("目前篩選條件下無熱力圖資料。")

    st.divider()

    # 第 7 列：Isolation Forest 離群時段重點
    st.subheader("Isolation Forest 離群時段重點")
    st.caption(
        "評估「平台人數、欄杆聚集率、單分鐘人數波動 (max − median)」三維行為特徵組合的統計稀有度，"
        "並依異常分數由高到低排列（已移除亮度特徵，避免傍晚自然天黑干擾）。"
    )
    if not scored_df.empty and "is_anomaly" in scored_df.columns:
        anom_rows = scored_df[scored_df["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        if not anom_rows.empty:
            for r in anom_rows.head(6).itertuples():
                ts_fmt = r.dt.strftime("%m/%d %H:%M")
                train_txt = "有火車" if int(r.is_train_present) == 1 else "無火車"
                spread_val = float(r.person_spread) if hasattr(r, "person_spread") else 0.0
                st.write(
                    f"- **{ts_fmt}**（{train_txt}）：人數 **{r.person_median:.1f} 人**"
                    f"（波動 **{spread_val:.1f}**）｜欄杆聚集率 **{r.rail_edge_ratio:.2f}**｜"
                    f"異常分數 **{r.anomaly_score:.3f}**（主要偏離：**{r.anomaly_reason}**）"
                )

            with st.expander("人工審核：檢視離群時段快照", expanded=False):
                minute_snap_root = PROJECT_ROOT / "data" / "minute_snapshots"
                review_rows = list(anom_rows.head(15).itertuples())
                options: dict[str, tuple[object, Path]] = {}
                for r in review_rows:
                    snap_path = (
                            minute_snap_root
                            / r.dt.strftime("%Y-%m-%d")
                            / f"{r.dt.strftime('%H%M')}.jpg"
                    )
                    tag = "有圖" if snap_path.exists() else "無圖"
                    label = (
                        f"[{tag}] {r.dt.strftime('%m/%d %H:%M')} | "
                        f"分數 {r.anomaly_score:.3f} | {r.anomaly_reason}（{r.person_median:.1f} 人）"
                    )
                    options[label] = (r, snap_path)

                selected_label = st.selectbox("選擇要查驗的離群時段", list(options.keys()))
                sel_row, sel_path = options[selected_label]
                if sel_path.exists():
                    st.image(
                        str(sel_path),
                        caption=(
                            f"{sel_row.dt.strftime('%Y-%m-%d %H:%M')}｜"
                            f"人數 {sel_row.person_median:.1f}｜欄杆聚集率 {sel_row.rail_edge_ratio:.2f}｜"
                            f"亮度 {sel_row.brightness:.0f}｜主要偏離：{sel_row.anomaly_reason}"
                        ),
                    )
                else:
                    st.info(
                        f"找不到對應的每分鐘快照（`{sel_path.relative_to(PROJECT_ROOT).as_posix()}`）。"
                        "啟用每分鐘快照前蒐集的歷史資料不會有圖片。"
                    )
        else:
            st.info("目前篩選範圍內無偵測到的離群時段。")


if __name__ == "__main__":
    main()