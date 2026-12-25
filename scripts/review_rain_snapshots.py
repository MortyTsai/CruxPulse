"""CruxPulse 有降雨階段快照目視審查與假雨清理工具（依日期 + HHMM 精準對齊快照）。"""

from __future__ import annotations

import argparse
import re
import shutil
import sqlite3
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tkinter import messagebox, simpledialog

try:
    from PIL import Image, ImageTk
except ImportError as exc:
    raise SystemExit("缺少 Pillow 套件，請先在虛擬環境執行：pip install pillow") from exc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOTS_DIR = PROJECT_ROOT / "data" / "minute_snapshots"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "crux_pulse.db"

TZ_TAIPEI = timezone(timedelta(hours=8))
IMG_EXTS = {".jpg", ".jpeg", ".png"}

DATE_FOLDER_RE = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})$")
DATE_HHMM_IN_NAME_RE = re.compile(r"(?:^|[^0-9])(\d{4})-?(\d{2})-?(\d{2})[T_-]?(\d{2}):?(\d{2})(?:[^0-9]|$)")
PURE_HHMM_RE = re.compile(r"^(\d{2}):?(\d{2})$")


@dataclass
class RainReviewEntry:
    db_id: int
    timestamp_raw: str
    dt_taipei: datetime | None
    date_str: str
    hhmm: str
    temp_c: float | None
    precipitation_mm: float
    wind_speed_kmh: float | None
    weather_code: int | None
    img_path: Path | None
    match_note: str


def _parse_taipei_dt(ts_str: str) -> datetime | None:
    """將資料庫時間字串轉為台北時區 datetime。"""
    s = (ts_str or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=TZ_TAIPEI)
        return dt.astimezone(TZ_TAIPEI)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
            try:
                return datetime.strptime(s[:19], fmt).replace(tzinfo=TZ_TAIPEI)
            except ValueError:
                continue
    return None


def _hhmm_to_minutes(hhmm: str) -> int | None:
    """將 HHMM 字串轉為當天 00:00 起的分鐘數。"""
    if len(hhmm) != 4 or not hhmm.isdigit():
        return None
    hh = int(hhmm[:2])
    mm = int(hhmm[2:])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh * 60 + mm


def _normalize_date_str(yyyy: str, mm: str, dd: str) -> str | None:
    try:
        dt = datetime(int(yyyy), int(mm), int(dd))
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return None


def _index_minute_snapshots_by_date(snapshots_dir: Path) -> dict[str, dict[str, Path]]:
    """
    建立 date_str (YYYY-MM-DD) -> {hhmm: Path} 的索引。
    支援：
      1. data/minute_snapshots/YYYY-MM-DD/HHMM.jpg 或 YYYYMMDD/HHMM.jpg
      2. data/minute_snapshots/YYYY-MM-DD_HHMM.jpg 或 YYYYMMDD_HHMM.jpg
      3. data/minute_snapshots/HHMM.jpg（以檔案修改時間的台北日期作為歸屬日期）
    """
    by_date: dict[str, dict[str, Path]] = {}
    if not snapshots_dir.exists():
        return by_date

    def _add(d_str: str, hhmm: str, path: Path) -> None:
        m_val = _hhmm_to_minutes(hhmm)
        if m_val is None:
            return
        bucket = by_date.setdefault(d_str, {})
        if hhmm not in bucket:
            bucket[hhmm] = path

    for p in sorted(snapshots_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
            continue

        rel_parts = p.relative_to(snapshots_dir).parts
        parent_date: str | None = None
        if len(rel_parts) >= 2:
            m_dir = DATE_FOLDER_RE.match(rel_parts[0])
            if m_dir:
                parent_date = _normalize_date_str(m_dir.group(1), m_dir.group(2), m_dir.group(3))

        stem = p.stem
        m_full = DATE_HHMM_IN_NAME_RE.search(stem)
        if m_full:
            d_str = _normalize_date_str(m_full.group(1), m_full.group(2), m_full.group(3))
            hhmm = f"{m_full.group(4)}{m_full.group(5)}"
            if d_str:
                _add(d_str, hhmm, p)
            continue

        m_hhmm = PURE_HHMM_RE.match(stem)
        if m_hhmm:
            hhmm = f"{m_hhmm.group(1)}{m_hhmm.group(2)}"
            if parent_date:
                _add(parent_date, hhmm, p)
            else:
                mtime_dt = datetime.fromtimestamp(p.stat().st_mtime, tz=TZ_TAIPEI)
                _add(mtime_dt.strftime("%Y-%m-%d"), hhmm, p)

    return by_date


def _find_best_snapshot_for_date(
    date_str: str,
    hhmm: str,
    by_date: dict[str, dict[str, Path]],
    max_diff_min: int = 10,
) -> tuple[Path | None, str]:
    """只在指定日期 date_str 內尋找 HHMM 快照（精確同分優先，其次同日 ±max_diff_min 分鐘）。"""
    day_index = by_date.get(date_str)
    if not day_index:
        return None, f"{date_str} 無可用分鐘快照"

    if hhmm in day_index:
        return day_index[hhmm], f"{date_str} 精確同分 ({hhmm}.jpg)"

    target_min = _hhmm_to_minutes(hhmm)
    if target_min is None:
        return None, f"{date_str} 無法解析時分 ({hhmm})"

    best_path: Path | None = None
    best_diff = max_diff_min + 1
    best_hhmm = ""

    for cand_hhmm, cand_path in day_index.items():
        cand_min = _hhmm_to_minutes(cand_hhmm)
        if cand_min is None:
            continue
        diff = abs(cand_min - target_min)
        if diff < best_diff:
            best_diff = diff
            best_path = cand_path
            best_hhmm = cand_hhmm

    if best_path is not None and best_diff <= max_diff_min:
        return best_path, f"{date_str} 鄰近 {best_hhmm}.jpg（相差 {best_diff} 分鐘）"

    return None, f"{date_str} 找不到 {hhmm}.jpg（同日 ±{max_diff_min} 分鐘內無快照）"


def load_rain_entries(
    db_path: Path,
    snapshots_dir: Path,
    min_rain: float = 0.0,
    dates: list[str] | None = None,
    max_diff_min: int = 10,
) -> list[RainReviewEntry]:
    """從 weather_logs 載入有降雨紀錄並依日期 + HHMM 關聯 minute_snapshots。"""
    if not db_path.exists():
        return []

    by_date = _index_minute_snapshots_by_date(snapshots_dir)
    target_dates = set(dates) if dates else None

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT rowid, timestamp, temp_c, precipitation_mm, wind_speed_kmh, weather_code
            FROM weather_logs
            WHERE precipitation_mm > ?
            ORDER BY timestamp ASC, rowid ASC
            """,
            (min_rain,),
        ).fetchall()
    finally:
        conn.close()

    entries: list[RainReviewEntry] = []
    for r in rows:
        db_id = int(r[0])
        ts_raw = str(r[1] or "")
        dt_tp = _parse_taipei_dt(ts_raw)
        date_str = dt_tp.strftime("%Y-%m-%d") if dt_tp else ts_raw[:10]

        if target_dates is not None and date_str not in target_dates:
            continue

        hhmm = dt_tp.strftime("%H%M") if dt_tp else "0000"
        img_path, note = _find_best_snapshot_for_date(date_str, hhmm, by_date, max_diff_min=max_diff_min)

        entries.append(
            RainReviewEntry(
                db_id=db_id,
                timestamp_raw=ts_raw,
                dt_taipei=dt_tp,
                date_str=date_str,
                hhmm=hhmm,
                temp_c=float(r[2]) if r[2] is not None else None,
                precipitation_mm=float(r[3]) if r[3] is not None else 0.0,
                wind_speed_kmh=float(r[4]) if r[4] is not None else None,
                weather_code=int(r[5]) if r[5] is not None else None,
                img_path=img_path,
                match_note=note,
            )
        )

    return entries


class RainReviewApp:
    def __init__(
        self,
        root: tk.Tk,
        entries: list[RainReviewEntry],
        db_path: Path,
    ) -> None:
        self.root = root
        self.entries = entries
        self.db_path = db_path
        self.idx = 0
        self.marked_false_rain: set[int] = set()
        self._tk_img: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._bind_keys()
        self.render_entry()

    def _build_ui(self) -> None:
        self.root.title("CruxPulse 有降雨階段快照目視審查與假雨修正工具")
        self.root.geometry("1120x780")
        self.root.configure(bg="#1b1b1b")

        top = tk.Frame(self.root, bg="#262626", padx=12, pady=8)
        top.pack(fill=tk.X)

        self.lbl_prog = tk.Label(
            top, text="", fg="#ffffff", bg="#262626", font=("Microsoft JhengHei UI", 11, "bold")
        )
        self.lbl_prog.pack(side=tk.LEFT)

        self.lbl_mark = tk.Label(
            top, text="", fg="#ffffff", bg="#455a64", font=("Microsoft JhengHei UI", 10, "bold"), padx=8, pady=2
        )
        self.lbl_mark.pack(side=tk.LEFT, padx=10)

        self.lbl_pending = tk.Label(
            top, text="", fg="#ff8a80", bg="#262626", font=("Microsoft JhengHei UI", 10, "bold")
        )
        self.lbl_pending.pack(side=tk.RIGHT)

        info = tk.Frame(self.root, bg="#202020", padx=12, pady=6)
        info.pack(fill=tk.X)
        self.lbl_meta = tk.Label(
            info, text="", fg="#81d4fa", bg="#202020", font=("Consolas", 10), justify=tk.LEFT
        )
        self.lbl_meta.pack(anchor=tk.W)

        self.canvas = tk.Canvas(self.root, bg="#101010", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.render_entry())

        ctrl = tk.Frame(self.root, bg="#262626", padx=12, pady=10)
        ctrl.pack(fill=tk.X)

        tk.Button(
            ctrl,
            text="◀ 上一筆 (Left)",
            command=self.prev_item,
            bg="#37474f",
            fg="#ffffff",
            font=("Microsoft JhengHei UI", 10),
            padx=10,
            pady=4,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            ctrl,
            text="下一筆 (Right)",
            command=self.next_item,
            bg="#37474f",
            fg="#ffffff",
            font=("Microsoft JhengHei UI", 10),
            padx=10,
            pady=4,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            ctrl,
            text="[1/2確認] 標記/取消「假雨 → 歸零」 (Space / F)",
            command=self.toggle_mark_false_rain,
            bg="#c62828",
            fg="#ffffff",
            font=("Microsoft JhengHei UI", 10, "bold"),
            padx=12,
            pady=4,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            ctrl,
            text="[2/2確認] 正式寫入資料庫（設為 0.0mm）",
            command=self.confirm_and_apply_fix,
            bg="#e65100",
            fg="#ffffff",
            font=("Microsoft JhengHei UI", 10, "bold"),
            padx=14,
            pady=4,
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT, padx=4)

        hint = tk.Frame(self.root, bg="#151515", padx=12, pady=4)
        hint.pack(fill=tk.X)
        self.lbl_status = tk.Label(
            hint,
            text="操作說明：左右鍵切圖｜Space 或 F 切換「假雨待修正（第1次確認）」｜未標記視為「真雨（不改動）」｜按右鍵進入第2次確認並更新資料庫",
            fg="#b0bec5",
            bg="#151515",
            font=("Microsoft JhengHei UI", 9),
        )
        self.lbl_status.pack(side=tk.LEFT)

    def _bind_keys(self) -> None:
        self.root.bind("<Left>", lambda _e: self.prev_item())
        self.root.bind("<Right>", lambda _e: self.next_item())
        self.root.bind("<space>", lambda _e: self.toggle_mark_false_rain())
        self.root.bind("f", lambda _e: self.toggle_mark_false_rain())
        self.root.bind("F", lambda _e: self.toggle_mark_false_rain())

    def _current(self) -> RainReviewEntry:
        return self.entries[self.idx]

    def toggle_mark_false_rain(self) -> None:
        cur = self._current()
        if cur.db_id in self.marked_false_rain:
            self.marked_false_rain.remove(cur.db_id)
            self.lbl_status.config(
                text=f"已取消假雨標記（維持真雨／不改動）：weather_logs id={cur.db_id} ({cur.timestamp_raw})",
                fg="#a5d6a7",
            )
        else:
            self.marked_false_rain.add(cur.db_id)
            self.lbl_status.config(
                text=f"[第1次確認] 已標記為「假雨（擬將 {cur.precipitation_mm}mm 改為 0.0mm）」：id={cur.db_id}",
                fg="#ff8a80",
            )
        self._update_labels()

    def prev_item(self) -> None:
        if self.idx > 0:
            self.idx -= 1
            self.render_entry()

    def next_item(self) -> None:
        if self.idx < len(self.entries) - 1:
            self.idx += 1
            self.render_entry()

    def _update_labels(self) -> None:
        cur = self._current()
        total = len(self.entries)
        self.lbl_prog.config(text=f"第 {self.idx + 1} / {total} 筆｜weather_logs id={cur.db_id}｜{cur.timestamp_raw}")
        self.lbl_pending.config(text=f"待修正假雨清單（已第1次確認）：{len(self.marked_false_rain)} 筆")

        if cur.db_id in self.marked_false_rain:
            self.lbl_mark.config(text="假雨待歸零（已第1次確認）", bg="#c62828")
        else:
            self.lbl_mark.config(text="真雨／維持原值", bg="#2e7d32")

        temp_str = f"{cur.temp_c:.1f}°C" if cur.temp_c is not None else "未知"
        wind_str = f"{cur.wind_speed_kmh:.1f}km/h" if cur.wind_speed_kmh is not None else "未知"
        code_str = str(cur.weather_code) if cur.weather_code is not None else "未知"
        img_str = str(cur.img_path) if cur.img_path else "無符合快照"

        self.lbl_meta.config(
            text=(
                f"rain: {cur.precipitation_mm} mm  |  temp: {temp_str}  |  "
                f"wind: {wind_str}  |  code: {code_str}  |  match: {cur.match_note}\n"
                f"snapshot: {img_str}"
            )
        )

    def render_entry(self) -> None:
        self._update_labels()
        cur = self._current()
        self.canvas.delete("all")

        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)

        if cur.img_path is None or not cur.img_path.exists():
            self.canvas.create_text(
                cw / 2,
                ch / 2,
                text=f"找不到對應快照：{cur.match_note}\n時間：{cur.timestamp_raw}（雨量 {cur.precipitation_mm} mm）",
                fill="#ff8a80",
                font=("Microsoft JhengHei UI", 12),
                justify=tk.CENTER,
            )
            return

        try:
            img = Image.open(cur.img_path).convert("RGB")
            iw, ih = img.size
            scale = min(cw / iw, ch / ih) * 0.98
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
            resized = img.resize((nw, nh), resample)
            self._tk_img = ImageTk.PhotoImage(resized)
            ox = (cw - nw) / 2.0
            oy = (ch - nh) / 2.0
            self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._tk_img)
        except Exception as exc:
            self.canvas.create_text(
                cw / 2,
                ch / 2,
                text=f"無法載入圖片：{exc}",
                fill="#ff8a80",
                font=("Microsoft JhengHei UI", 12),
            )

    def confirm_and_apply_fix(self) -> None:
        if not self.marked_false_rain:
            messagebox.showinfo("無待修正項目", "目前沒有任何已第 1 次確認標記為「假雨」的紀錄。")
            return

        targets = [e for e in self.entries if e.db_id in self.marked_false_rain]
        summary_lines = [
            f"- id={e.db_id} | {e.timestamp_raw} | {e.precipitation_mm}mm -> 0.0mm ({e.match_note})"
            for e in targets[:15]
        ]
        if len(targets) > 15:
            summary_lines.append(f"... 另有 {len(targets) - 15} 筆")

        step2_msg = (
            f"即將進入【第 2 次確認】並將 {len(targets)} 筆假雨紀錄的 precipitation_mm 設為 0.0：\n\n"
            + "\n".join(summary_lines)
            + "\n\n系統會先建立時間戳備份檔，再直接更新 weather_logs。是否繼續？"
        )
        if not messagebox.askyesno("第 2 次確認（1/2）：核對假雨修正清單", step2_msg, icon="warning"):
            self.lbl_status.config(text="已取消修正，資料庫未做任何變更。", fg="#ffd54f")
            return

        typed = simpledialog.askstring(
            "第 2 次確認（2/2）：輸入 FIX 執行",
            f"請輸入大寫 FIX 以確認將這 {len(targets)} 筆假雨紀錄的 precipitation_mm 改為 0.0：",
            parent=self.root,
        )
        if (typed or "").strip() != "FIX":
            self.lbl_status.config(text="未輸入正確確認字樣 FIX，已取消修正。", fg="#ffd54f")
            return

        if self.db_path.exists():
            bak_dir = self.db_path.parent / "backups"
            bak_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(TZ_TAIPEI).strftime("%Y%m%d_%H%M%S")
            bak_path = bak_dir / f"{self.db_path.name}.bak_{stamp}"
            shutil.copy2(self.db_path, bak_path)

        updated_rows = 0
        target_ids = [e.db_id for e in targets]
        placeholders = ",".join("?" for _ in target_ids)

        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.cursor()
            updated_rows = cur.execute(
                f"UPDATE weather_logs SET precipitation_mm = 0.0 WHERE rowid IN ({placeholders})",
                target_ids,
            ).rowcount
            conn.commit()
        finally:
            conn.close()

        fixed_id_set = set(target_ids)
        self.entries = [e for e in self.entries if e.db_id not in fixed_id_set]
        self.marked_false_rain.clear()

        if not self.entries:
            messagebox.showinfo(
                "修正完成",
                f"已更新 {updated_rows} 筆 weather_logs（precipitation_mm = 0.0）。目前無剩餘符合條件的降雨紀錄。",
            )
            self.root.destroy()
            return

        self.idx = min(self.idx, len(self.entries) - 1)
        self.render_entry()
        msg = f"已完成假雨清理：更新 {updated_rows} 筆 weather_logs 紀錄為 0.0mm。"
        self.lbl_status.config(text=msg, fg="#80cbc4")
        messagebox.showinfo("修正完成", msg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CruxPulse 有降雨階段快照目視審查與假雨清理工具")
    parser.add_argument(
        "--min-rain",
        type=float,
        default=0.0,
        help="只審查 precipitation_mm 大於此值的紀錄（預設：0.0，例如可設 0.2 只看 >0.2mm）",
    )
    parser.add_argument(
        "--max-diff-min",
        type=int,
        default=10,
        help="找不到精確 HHMM.jpg 時，同日允許往前/往後比對的最大分鐘數（預設：10）",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=None,
        help="只審查指定日期（例如 --dates 2026-12-17）",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help=f"分鐘快照目錄（預設：{DEFAULT_SNAPSHOTS_DIR}）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite 資料庫路徑（預設：{DEFAULT_DB_PATH}）",
    )
    return parser.parse_args()


def backup_database_on_start(db_path: Path) -> Path | None:
    """在腳本啟動時先為資料庫建立一份啟動備份。"""
    if not db_path.exists():
        print(f"[備份略過] 找不到資料庫檔案：{db_path}")
        return None

    bak_dir = db_path.parent / "backups"
    bak_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(TZ_TAIPEI).strftime("%Y%m%d_%H%M%S")
    bak_path = bak_dir / f"{db_path.stem}_startup_{stamp}{db_path.suffix}"
    shutil.copy2(db_path, bak_path)
    print(f"[啟動備份完成] {bak_path}")
    return bak_path


def main() -> None:
    args = parse_args()
    backup_database_on_start(args.db)

    entries = load_rain_entries(
        db_path=args.db,
        snapshots_dir=args.snapshots_dir,
        min_rain=args.min_rain,
        dates=args.dates,
        max_diff_min=args.max_diff_min,
    )
    if not entries:
        raise SystemExit("找不到符合條件的有降雨紀錄。")

    root = tk.Tk()
    RainReviewApp(root, entries, args.db)
    root.mainloop()


if __name__ == "__main__":
    main()