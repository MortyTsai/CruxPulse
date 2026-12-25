"""YouTube 直播串流解析、抽幀與斷線重連模組。"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yt_dlp

from crux_pulse.config import PROJECT_ROOT, StreamConfig

logger = logging.getLogger("crux_pulse.stream")


@dataclass
class FrameSample:
    frame: np.ndarray
    captured_at: float
    frame_width: int
    frame_height: int


def resolve_cookiefile_path(cookies_file: str | None) -> Path | None:
    """解析 cookies.txt 路徑；若找不到或為空檔則回傳 None。"""
    if not cookies_file or not cookies_file.strip():
        return None
    raw_path = Path(cookies_file.strip())
    resolved = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
    if not resolved.exists() or not resolved.is_file():
        return None
    if resolved.stat().st_size == 0:
        logger.warning("Cookie 檔案為空，將略過使用：%s", resolved)
        return None
    return resolved


def _extract_stream_url(info: dict[str, Any]) -> str | None:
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


def resolve_youtube_stream_url(
    youtube_url: str,
    format_spec: str,
    cookies_file: str | None = None,
) -> str:
    """使用 yt-dlp 取得可直接供 OpenCV / FFmpeg 讀取的串流網址。"""
    candidates = [
        format_spec,
        "best[height<=1080][protocol^=http]/best[height<=1080]/best",
        "best",
        "worst",
    ]
    seen: set[str] = set()
    cookie_path = resolve_cookiefile_path(cookies_file)

    if cookie_path is not None:
        logger.info("使用 YouTube cookies 檔案：%s", cookie_path)

    last_error: Exception | None = None
    for fmt in candidates:
        if not fmt or fmt in seen:
            continue
        seen.add(fmt)
        ydl_opts: dict[str, Any] = {
            "format": fmt,
            "quiet": True,
            "no_warnings": True,
            "js_runtimes": {"node": {}},
            "remote_components": ["ejs:github"],
        }
        if cookie_path is not None:
            ydl_opts["cookiefile"] = str(cookie_path)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                stream_url = _extract_stream_url(info)
                if stream_url:
                    return stream_url
        except Exception as exc:
            last_error = exc
            logger.debug("格式 %s 解析失敗：%s", fmt, exc)
            continue

    detail = f"（最後錯誤：{last_error}）" if last_error is not None else ""
    raise RuntimeError(f"yt-dlp 無法解析串流網址：{youtube_url}{detail}")


class StreamReader:
    """依指定 target_fps 抽樣讀取串流影像，並支援自動重連與 token 刷新。"""

    def __init__(self, cfg: StreamConfig) -> None:
        self.cfg = cfg
        self.min_interval = 1.0 / cfg.target_fps
        self._stream_url: str | None = None
        self._url_fetched_at: float = 0.0
        self._cap: cv2.VideoCapture | None = None

    def _release_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def _ensure_connection(self, force_refresh: bool = False) -> bool:
        """確保已取得有效串流網址且 VideoCapture 已開啟。"""
        now = time.monotonic()
        max_age_sec = self.cfg.url_refresh_hours * 3600.0
        need_url = (
            force_refresh
            or self._stream_url is None
            or (now - self._url_fetched_at) >= max_age_sec
        )

        if need_url:
            try:
                logger.info("正在透過 yt-dlp 解析直播串流網址...")
                self._stream_url = resolve_youtube_stream_url(
                    self.cfg.youtube_url,
                    self.cfg.yt_dlp_format,
                    cookies_file=self.cfg.cookies_file,
                )
                self._url_fetched_at = now
                self._release_cap()
            except Exception as exc:
                logger.warning("解析串流網址失敗：%s", exc)
                return False

        if self._cap is None or not self._cap.isOpened():
            self._release_cap()
            cap = cv2.VideoCapture(self._stream_url)
            if not cap.isOpened():
                logger.warning("無法開啟影像串流，準備重試...")
                cap.release()
                self._stream_url = None
                return False
            # 盡量降低緩衝延遲，避免讀到積壓舊幀
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            logger.info("影像串流連線已建立。")

        return True

    def frames(self, stop_requested: Any = None) -> Iterator[FrameSample]:
        """持續產出抽樣後的影像幀；若連續讀幀失敗則自動重連。"""
        consecutive_failures = 0
        last_emitted_at = 0.0

        try:
            while True:
                if callable(stop_requested) and stop_requested():
                    break

                # 連續失敗 2 次就強制重新解析串流網址，避免卡在過期或失效的串流連結
                if not self._ensure_connection(force_refresh=consecutive_failures >= 2):
                    consecutive_failures += 1
                    if consecutive_failures >= self.cfg.max_consecutive_failures:
                        logger.error(
                            "連續串流失敗達上限 (%d 次)，結束目前工作階段。",
                            self.cfg.max_consecutive_failures,
                        )
                        break
                    time.sleep(min(self.cfg.reconnect_delay_sec, 5.0))
                    continue

                assert self._cap is not None
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    logger.warning(
                        "讀取影像幀失敗（連續 %d 次）。", consecutive_failures
                    )
                    self._release_cap()
                    if consecutive_failures >= 2:
                        self._stream_url = None
                    time.sleep(min(self.cfg.reconnect_delay_sec, 2.0))
                    continue

                consecutive_failures = 0
                now = time.monotonic()
                if (now - last_emitted_at) < self.min_interval:
                    continue

                last_emitted_at = now
                h, w = frame.shape[:2]
                yield FrameSample(
                    frame=frame,
                    captured_at=time.time(),
                    frame_width=w,
                    frame_height=h,
                )
        finally:
            self._release_cap()