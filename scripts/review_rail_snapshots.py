"""CruxPulse train_snapshots 目視審查與雙重確認清理工具。"""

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
DEFAULT_SNAPSHOTS_DIR = PROJECT_ROOT / "data" / "train_snapshots"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "crux_pulse.db"
DEFAULT_FP_DIR = DEFAULT_SNAPSHOTS_DIR / "false_positives"

TZ_TAIPEI = timezone(timedelta(hours=8))
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EVENT_ID_IN_NAME_RE = re.compile(r"(train_[A-Za-z0-9_]+)")


@dataclass
class TrainSnapshotEntry:
    img_path: Path
    rel_path: str
    event_id: str | None
    db_id: int | None
    start_time: str | None
    end_time: str | None
    duration_sec: float | None
    peak_conf: float | None


def _extract_event_id(filename: str) -> str | None:
    m = EVENT_ID_IN_NAME_RE.search(filename)
    return m.group(1) if m else None


def load_train_events_lookup(db_path: Path) -> dict[str, dict[str, object]]:
    """建立以 event_id 與 snapshot_path 對照 train_events 的索引。"""
    lookup: dict[str, dict[str, object]] = {}
    if not db_path.exists():
        return lookup

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT id, event_id, start_time, end_time, duration_sec, peak_conf, snapshot_path
            FROM train_events
            """
        ).fetchall()
        for r in rows:
            rec = {
                "id": r[0],
                "event_id": r[1],
                "start_time": r[2],
                "end_time": r[3],
                "duration_sec": r[4],
                "peak_conf": r[5],
                "snapshot_path": r[6],
            }
            if r[1]:
                lookup[f"eid:{r[1]}"] = rec
            if r[6]:
                norm_p = str(r[6]).replace("\\", "/").lstrip("./")
                lookup[f"path:{norm_p}"] = rec
    finally:
        conn.close()
    return lookup


def scan_train_snapshots(
    snapshots_dir: Path,
    db_lookup: dict[str, dict[str, object]],
    dates: list[str] | None,
    only_unmatched: bool = False,
) -> list[TrainSnapshotEntry]:
    """掃描 train_snapshots 並關聯資料庫事件資訊。"""
    if not snapshots_dir.exists():
        return []

    target_dates = set(dates) if dates else None
    entries: list[TrainSnapshotEntry] = []

    for sub in sorted(snapshots_dir.iterdir()):
        if sub.name == "false_positives":
            continue
        if sub.is_dir():
            if not DATE_DIR_RE.match(sub.name):
                continue
            if target_dates is not None and sub.name not in target_dates:
                continue
            img_files = sorted(
                p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
        elif sub.is_file() and sub.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if target_dates is not None:
                continue
            img_files = [sub]
        else:
            continue

        for img_p in img_files:
            try:
                rel_posix = img_p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError:
                rel_posix = img_p.as_posix()

            eid = _extract_event_id(img_p.name)
            rec = db_lookup.get(f"path:{rel_posix}") or (db_lookup.get(f"eid:{eid}") if eid else None)

            if only_unmatched and rec is not None:
                continue

            entries.append(
                TrainSnapshotEntry(
                    img_path=img_p,
                    rel_path=rel_posix,
                    event_id=str(rec["event_id"]) if rec and rec.get("event_id") else eid,
                    db_id=int(rec["id"]) if rec and rec.get("id") is not None else None,
                    start_time=str(rec["start_time"]) if rec and rec.get("start_time") else None,
                    end_time=str(rec["end_time"]) if rec and rec.get("end_time") else None,
                    duration_sec=float(rec["duration_sec"]) if rec and rec.get("duration_sec") is not None else None,
                    peak_conf=float(rec["peak_conf"]) if rec and rec.get("peak_conf") is not None else None,
                )
            )

    entries.sort(key=lambda e: (e.start_time or "", e.img_path.name))
    return entries


def _parse_ts_to_min_prefix(ts_str: str) -> str | None:
    """將 ISO 時間字串轉為 YYYY-MM-DDTHH:MM（搭配 +0800 / +08:00 模糊比對）。"""
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(TZ_TAIPEI)
        return dt.strftime("%Y-%m-%dT%H:%M")
    except ValueError:
        if len(ts_str) >= 16:
            return ts_str[:16].replace(" ", "T")
        return None


def _recompute_minute_train_flags(cur: sqlite3.Cursor, min_prefixes: set[str]) -> int:
    """依剩餘 train_events 重新計算指定分鐘的 is_train_present。"""
    if not min_prefixes:
        return 0

    all_events = cur.execute("SELECT start_time, end_time FROM train_events").fetchall()
    active_mins: set[str] = set()
    for st, et in all_events:
        try:
            dt_s = datetime.fromisoformat(str(st).replace("Z", "+00:00"))
            dt_e = datetime.fromisoformat(str(et).replace("Z", "+00:00")) if et else dt_s
            if dt_s.tzinfo is not None:
                dt_s = dt_s.astimezone(TZ_TAIPEI)
            if dt_e.tzinfo is not None:
                dt_e = dt_e.astimezone(TZ_TAIPEI)
            cur_dt = dt_s.replace(second=0, microsecond=0)
            end_dt = dt_e.replace(second=0, microsecond=0)
            while cur_dt <= end_dt:
                active_mins.add(cur_dt.strftime("%Y-%m-%dT%H:%M"))
                cur_dt += timedelta(minutes=1)
        except ValueError:
            p = _parse_ts_to_min_prefix(str(st))
            if p:
                active_mins.add(p)

    updated_total = 0
    for mp in sorted(min_prefixes):
        flag = 1 if mp in active_mins else 0
        # 同時相容 +08:00 與 +0800 格式
        updated_total += cur.execute(
            "UPDATE platform_metrics_1m SET is_train_present = ? WHERE timestamp LIKE ?",
            (flag, f"{mp}%"),
        ).rowcount
    return updated_total


class RailReviewApp:
    def __init__(
        self,
        root: tk.Tk,
        entries: list[TrainSnapshotEntry],
        db_path: Path,
        fp_dir: Path,
    ) -> None:
        self.root = root
        self.entries = entries
        self.db_path = db_path
        self.fp_dir = fp_dir
        self.idx = 0
        self.marked_for_delete: set[str] = set()  # 儲存 rel_path（第 1 次確認標記）
        self._tk_img: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._bind_keys()
        self.render_entry()

    def _build_ui(self) -> None:
        self.root.title("CruxPulse 列車快照目視審查與雙重確認清理")
        self.root.geometry("1100x760")
        self.root.configure(bg="#1b1b1b")

        top = tk.Frame(self.root, bg="#262626", padx=12, pady=8)
        top.pack(fill=tk.X)

        self.lbl_prog = tk.Label(top, text="", fg="#ffffff", bg="#262626", font=("Microsoft JhengHei UI", 11, "bold"))
        self.lbl_prog.pack(side=tk.LEFT)

        self.lbl_mark = tk.Label(top, text="", fg="#ffffff", bg="#455a64", font=("Microsoft JhengHei UI", 10, "bold"), padx=8, pady=2)
        self.lbl_mark.pack(side=tk.LEFT, padx=10)

        self.lbl_pending = tk.Label(top, text="", fg="#ff8a80", bg="#262626", font=("Microsoft JhengHei UI", 10, "bold"))
        self.lbl_pending.pack(side=tk.RIGHT)

        info = tk.Frame(self.root, bg="#202020", padx=12, pady=6)
        info.pack(fill=tk.X)
        self.lbl_meta = tk.Label(info, text="", fg="#81d4fa", bg="#202020", font=("Consolas", 10), justify=tk.LEFT)
        self.lbl_meta.pack(anchor=tk.W)

        self.canvas = tk.Canvas(self.root, bg="#101010", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.render_entry())

        ctrl = tk.Frame(self.root, bg="#262626", padx=12, pady=10)
        ctrl.pack(fill=tk.X)

        tk.Button(
            ctrl,
            text="◀ 上一張 (Left)",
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
            text="下一張 (Right)",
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
            text="[1/2確認] 標記/取消欄杆待刪 (Space / D)",
            command=self.toggle_mark_delete,
            bg="#c62828",
            fg="#ffffff",
            font=("Microsoft JhengHei UI", 10, "bold"),
            padx=12,
            pady=4,
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            ctrl,
            text="[2/2確認] 正式執行刪除與清理",
            command=self.confirm_and_execute_delete,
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
            text="操作說明：左右鍵切圖｜Space 或 D 切換「待刪標記（第1次確認）」｜按「正式執行刪除與清理」進入第2次確認並寫入資料庫",
            fg="#b0bec5",
            bg="#151515",
            font=("Microsoft JhengHei UI", 9),
        )
        self.lbl_status.pack(side=tk.LEFT)

    def _bind_keys(self) -> None:
        self.root.bind("<Left>", lambda _e: self.prev_item())
        self.root.bind("<Right>", lambda _e: self.next_item())
        self.root.bind("<space>", lambda _e: self.toggle_mark_delete())
        self.root.bind("d", lambda _e: self.toggle_mark_delete())
        self.root.bind("D", lambda _e: self.toggle_mark_delete())

    def _current(self) -> TrainSnapshotEntry:
        return self.entries[self.idx]

    def toggle_mark_delete(self) -> None:
        cur = self._current()
        if cur.rel_path in self.marked_for_delete:
            self.marked_for_delete.remove(cur.rel_path)
            self.lbl_status.config(text=f"已取消待刪標記：{cur.img_path.name}", fg="#a5d6a7")
        else:
            self.marked_for_delete.add(cur.rel_path)
            self.lbl_status.config(text=f"[第1次確認] 已列入待刪清單：{cur.img_path.name}", fg="#ff8a80")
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
        self.lbl_prog.config(text=f"第 {self.idx + 1} / {total} 張｜{cur.img_path.name}")
        self.lbl_pending.config(text=f"待刪除清單（已第1次確認）：{len(self.marked_for_delete)} 筆")

        if cur.rel_path in self.marked_for_delete:
            self.lbl_mark.config(text="待刪除（已第1次確認）", bg="#c62828")
        else:
            self.lbl_mark.config(text="保留／未標記", bg="#2e7d32")

        dur_str = f"{cur.duration_sec:.2f}s" if cur.duration_sec is not None else "未知"
        conf_str = f"{cur.peak_conf:.4f}" if cur.peak_conf is not None else "未知"
        db_str = f"DB id={cur.db_id}" if cur.db_id is not None else "DB 無對應事件"
        self.lbl_meta.config(
            text=(
                f"event_id: {cur.event_id or '未解析'}  |  {db_str}  |  "
                f"start: {cur.start_time or '-'}  |  duration: {dur_str}  |  peak_conf: {conf_str}\n"
                f"path: {cur.rel_path}"
            )
        )

    def render_entry(self) -> None:
        self._update_labels()
        cur = self._current()
        self.canvas.delete("all")

        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)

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
                cw / 2, ch / 2, text=f"無法載入圖片：{exc}", fill="#ff8a80", font=("Microsoft JhengHei UI", 12)
            )

    def confirm_and_execute_delete(self) -> None:
        if not self.marked_for_delete:
            messagebox.showinfo("無待刪項目", "目前沒有任何已第 1 次確認標記為待刪除的快照。")
            return

        targets = [e for e in self.entries if e.rel_path in self.marked_for_delete]
        summary_lines = [
            f"- {e.event_id or e.img_path.name} | {e.start_time or '-'} | {e.img_path.name}"
            for e in targets[:15]
        ]
        if len(targets) > 15:
            summary_lines.append(f"... 另有 {len(targets) - 15} 筆")

        # 第 2 次確認步驟 A：核對清單並確認要進入最終刪除
        step2_msg = (
            f"即將進入【第 2 次確認】並清理 {len(targets)} 筆已標記項目：\n\n"
            + "\n".join(summary_lines)
            + "\n\n系統會先備份資料庫，並從 train_events 刪除對應紀錄、移動快照至 false_positives/。\n是否繼續？"
        )
        if not messagebox.askyesno("第 2 次確認（1/2）：核對刪除清單", step2_msg, icon="warning"):
            self.lbl_status.config(text="已取消清理操作，資料庫與快照未做任何變更。", fg="#ffd54f")
            return

        # 第 2 次確認步驟 B：要求輸入大寫 DELETE 做最後防手殘關卡
        typed = simpledialog.askstring(
            "第 2 次確認（2/2）：輸入 DELETE 執行",
            f"請輸入大寫 DELETE 以確認永久移除這 {len(targets)} 筆誤判紀錄：",
            parent=self.root,
        )
        if (typed or "").strip() != "DELETE":
            self.lbl_status.config(text="未輸入正確確認字樣 DELETE，已取消刪除。", fg="#ffd54f")
            return

        # 先建立時間戳備份檔
        if self.db_path.exists():
            bak_dir = self.db_path.parent / "backups"
            bak_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(TZ_TAIPEI).strftime("%Y%m%d_%H%M%S")
            bak_path = bak_dir / f"{self.db_path.name}.bak_{stamp}"
            shutil.copy2(self.db_path, bak_path)

        deleted_events = 0
        moved_files = 0
        affected_mins: set[str] = set()

        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.cursor()
            for e in targets:
                if e.event_id:
                    ev_rows = cur.execute(
                        "SELECT start_time, end_time FROM train_events WHERE event_id = ?",
                        (e.event_id,),
                    ).fetchall()
                    for st, et in ev_rows:
                        p_s = _parse_ts_to_min_prefix(str(st)) if st else None
                        p_e = _parse_ts_to_min_prefix(str(et)) if et else p_s
                        if p_s:
                            affected_mins.add(p_s)
                        if p_e:
                            affected_mins.add(p_e)
                    deleted_events += cur.execute(
                        "DELETE FROM train_events WHERE event_id = ?",
                        (e.event_id,),
                    ).rowcount

                if e.img_path.exists():
                    self.fp_dir.mkdir(parents=True, exist_ok=True)
                    dest = self.fp_dir / e.img_path.name
                    if dest.exists():
                        dest = self.fp_dir / f"{e.img_path.stem}_{int(datetime.now().timestamp())}{e.img_path.suffix}"
                    shutil.move(str(e.img_path), str(dest))
                    moved_files += 1

            recomputed_rows = _recompute_minute_train_flags(cur, affected_mins)
            conn.commit()
        finally:
            conn.close()

        # 更新記憶體清單，移除已刪除項目
        removed_paths = {e.rel_path for e in targets}
        self.entries = [e for e in self.entries if e.rel_path not in removed_paths]
        self.marked_for_delete.clear()

        if not self.entries:
            messagebox.showinfo("清理完成", f"已刪除 {deleted_events} 筆事件、移動 {moved_files} 張快照。目前無剩餘快照可檢視。")
            self.root.destroy()
            return

        self.idx = min(self.idx, len(self.entries) - 1)
        self.render_entry()
        msg = (
            f"已完成清理：刪除 {deleted_events} 筆 train_events、移動 {moved_files} 張快照、"
            f"重算 {recomputed_rows} 筆分鐘旗標。"
        )
        self.lbl_status.config(text=msg, fg="#80cbc4")
        messagebox.showinfo("清理完成", msg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CruxPulse train_snapshots 目視審查與雙重確認清理工具")
    parser.add_argument(
        "--dates",
        nargs="+",
        default=None,
        help="只審查指定日期子資料夾（例如 --dates 2026-12-14）",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help=f"列車快照根目錄（預設：{DEFAULT_SNAPSHOTS_DIR}）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite 資料庫路徑（預設：{DEFAULT_DB_PATH}）",
    )
    parser.add_argument(
        "--fp-dir",
        type=Path,
        default=DEFAULT_FP_DIR,
        help=f"誤判快照移入資料夾（預設：{DEFAULT_FP_DIR}）",
    )
    parser.add_argument(
        "--only-unmatched",
        action="store_true",
        help="只顯示資料庫裡找不到對應事件的孤立快照",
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

    db_lookup = load_train_events_lookup(args.db)
    entries = scan_train_snapshots(
        args.snapshots_dir,
        db_lookup,
        args.dates,
        only_unmatched=args.only_unmatched,
    )
    if not entries:
        raise SystemExit(f"在 {args.snapshots_dir} 找不到符合條件的列車快照。")

    root = tk.Tk()
    RailReviewApp(root, entries, args.db, args.fp_dir)
    root.mainloop()


if __name__ == "__main__":
    main()