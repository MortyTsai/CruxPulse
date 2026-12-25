"""台東多良車站互動式 ROI 標定工具。

操作方式：
  - 滑鼠左鍵：新增多邊形頂點
  - 滑鼠右鍵 或 z 鍵：復原上一個頂點
  - Enter 或 n 鍵：確認目前區域並進入下一個區域（至少需 3 個點）
  - r 鍵：清空目前區域重新點選
  - q 或 Esc 鍵：放棄並離開
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
import yt_dlp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "duoliang.yaml"

ROI_SPECS = [
    ("rail_roi", "1/3 Rail ROI (Left Railway Track)", (255, 220, 0)),        # 青黃色 (BGR)
    ("platform_roi", "2/3 Platform ROI (Viewing Deck)", (60, 220, 80)),     # 綠色
    ("rail_edge_roi", "3/3 Rail-Edge ROI (Front Railing)", (40, 100, 255)),  # 橘紅色
]


def _extract_stream_url_from_info(info: dict[str, Any]) -> str | None:
    """從 yt-dlp extract_info 結果中萃取可用串流網址。"""
    if info.get("url"):
        return str(info["url"])

    for req_fmt in info.get("requested_formats") or []:
        if req_fmt.get("url") and req_fmt.get("vcodec") != "none":
            return str(req_fmt["url"])

    for fmt in reversed(info.get("formats") or []):
        if fmt.get("url") and fmt.get("vcodec") != "none":
            return str(fmt["url"])

    return None


def grab_frame_from_youtube(youtube_url: str, yt_format: str) -> np.ndarray:
    """使用 yt-dlp 解析串流並擷取單一畫面幀。"""
    print(f"[串流] 正在解析 YouTube 直播網址：{youtube_url}")

    fallback_formats = [yt_format, "bv*[height<=1080]/b[height<=1080]/best", "best", "worst"]
    seen: set[str] = set()
    stream_url: str | None = None

    for fmt in fallback_formats:
        if not fmt or fmt in seen:
            continue
        seen.add(fmt)
        ydl_opts: dict[str, Any] = {
            "format": fmt,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                stream_url = _extract_stream_url_from_info(info)
                if stream_url:
                    break
        except Exception:
            continue

    if not stream_url:
        raise RuntimeError(
            "無法從 yt-dlp 取得有效串流網址。請確認直播目前在線、未設定地區限制，或嘗試更新 yt-dlp（pip install -U yt-dlp）。"
        )

    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise RuntimeError("OpenCV 無法開啟串流，請檢查網路或網址設定。")

    frame = None
    for _ in range(15):
        ok, img = cap.read()
        if ok and img is not None:
            frame = img
    cap.release()

    if frame is None:
        raise RuntimeError("無法從直播串流讀取畫面。")
    return frame


def draw_overlay(
    base_img: np.ndarray,
    completed: dict[str, list[tuple[int, int]]],
    current_points: list[tuple[int, int]],
    current_spec: tuple[str, str, tuple[int, int, int]] | None,
) -> np.ndarray:
    """繪製已完成與標定中的 ROI 多邊形與操作提示。"""
    canvas = base_img.copy()
    overlay = base_img.copy()

    spec_map = {key: (label, color) for key, label, color in ROI_SPECS}

    for key, pts in completed.items():
        if len(pts) < 3:
            continue
        _, color = spec_map[key]
        arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(overlay, [arr], color)
        cv2.polylines(canvas, [arr], isClosed=True, color=color, thickness=2)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(
            canvas,
            key,
            (max(10, cx - 60), max(30, cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

    if current_spec is not None:
        _, label, color = current_spec
        for idx, pt in enumerate(current_points):
            cv2.circle(canvas, pt, 5, color, -1)
            cv2.putText(
                canvas,
                str(idx + 1),
                (pt[0] + 6, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        if len(current_points) >= 2:
            arr = np.array(current_points, dtype=np.int32)
            cv2.polylines(canvas, [arr], isClosed=False, color=color, thickness=2)

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 62), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"Drawing: {label} (Points: {len(current_points)})",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "L-Click: Add | R-Click/z: Undo | Enter/n: Next | r: Reset | q: Quit",
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    return canvas


def interactive_calibrate(frame: np.ndarray) -> dict[str, list[list[float]]] | None:
    """啟動 OpenCV 互動視窗讓使用者點選三個 ROI，回傳正規化座標。"""
    _, orig_w = frame.shape[:2]

    max_display_w = 1280
    scale = min(1.0, max_display_w / orig_w)
    disp_w, disp_h = int(orig_w * scale), int(frame.shape[0] * scale)
    disp_base = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    completed_disp: dict[str, list[tuple[int, int]]] = {}
    current_points: list[tuple[int, int]] = []
    stage_idx = 0

    window_name = "CruxPulse ROI Calibration"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            current_points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and current_points:
            current_points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    while stage_idx < len(ROI_SPECS):
        spec = ROI_SPECS[stage_idx]
        vis = draw_overlay(disp_base, completed_disp, current_points, spec)
        cv2.imshow(window_name, vis)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            cv2.destroyAllWindows()
            return None
        elif key == ord("z") and current_points:
            current_points.pop()
        elif key == ord("r"):
            current_points.clear()
        elif key in (13, 10, ord("n")):
            if len(current_points) < 3:
                print("[提示] 每個多邊形至少需要點選 3 個頂點。")
                continue
            roi_key = spec[0]
            completed_disp[roi_key] = list(current_points)
            current_points.clear()
            stage_idx += 1

    cv2.destroyAllWindows()

    normalized: dict[str, list[list[float]]] = {}
    for roi_key, pts in completed_disp.items():
        normalized[roi_key] = [
            [round(px / disp_w, 4), round(py / disp_h, 4)] for px, py in pts
        ]
    return normalized


def save_preview_image(
    frame: np.ndarray,
    normalized_rois: dict[str, list[list[float]]],
    output_path: Path,
) -> None:
    """輸出疊加三個 ROI 的高畫質預覽圖（可直接放進期末簡報）。"""
    h, w = frame.shape[:2]
    pixel_rois = {
        key: [(int(nx * w), int(ny * h)) for nx, ny in pts]
        for key, pts in normalized_rois.items()
    }
    preview = draw_overlay(frame, pixel_rois, [], None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), preview)
    print(f"[預覽] ROI 示意圖已儲存至：{output_path}")


def _resolve_project_path(p: Path) -> Path:
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def main() -> None:
    parser = argparse.ArgumentParser(description="CruxPulse 多良車站 ROI 互動標定工具")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML 設定檔路徑（預設 configs/duoliang.yaml）",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="可選：直接讀取本機截圖檔案進行標定，不連線 YouTube",
    )
    args = parser.parse_args()

    config_path = _resolve_project_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"找不到設定檔：{config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.image is not None:
        image_path = _resolve_project_path(args.image)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"無法讀取圖片：{image_path}")
    else:
        youtube_url = cfg["stream"]["youtube_url"]
        if "REPLACE_WITH" in youtube_url:
            raise ValueError(
                "請先在 configs/duoliang.yaml 中填入正確的台東多良車站 YouTube 直播網址！"
            )
        frame = grab_frame_from_youtube(youtube_url, cfg["stream"]["yt_dlp_format"])

    print("\n請在彈出的視窗中依序標定：")
    print("  1. rail_roi      （左半部鐵道區域）")
    print("  2. platform_roi  （右半部觀景平台區域）")
    print("  3. rail_edge_roi （觀景平台靠海欄杆前排區域）")

    normalized_rois = interactive_calibrate(frame)
    if normalized_rois is None:
        print("[取消] 未儲存任何變更。")
        return

    cfg["rois"] = normalized_rois
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print(f"[成功] 已將正規化 ROI 座標寫入：{config_path}")
    preview_path = _resolve_project_path(Path(cfg["storage"]["roi_preview_path"]))
    save_preview_image(frame, normalized_rois, preview_path)


if __name__ == "__main__":
    main()