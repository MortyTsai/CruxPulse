"""端到端冒煙測試：使用合成影片與本地 OpenVINO 模型跑通完整管線。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from crux_pulse.analyzer import DuoliangAnalyzer
from crux_pulse.config import (
    AnalyzerConfig,
    AppConfig,
    DetectorConfig,
    LocationConfig,
    ProjectConfig,
    RoisConfig,
    ScheduleConfig,
    StorageConfig,
    StreamConfig,
)
from crux_pulse.detector import Yolo26Detector, compute_frame_quality
from crux_pulse.storage import StorageManager


def _fourcc(c1: str, c2: str, c3: str, c4: str) -> int:
    fn: Callable[[str, str, str, str], int] = getattr(cv2, "VideoWriter_fourcc")
    return int(fn(c1, c2, c3, c4))


def _create_dummy_video(video_path: Path, frames: int = 12, fps: int = 6) -> None:
    writer = cv2.VideoWriter(
        str(video_path),
        _fourcc("m", "p", "4", "v"),
        fps,
        (640, 360),
    )
    for i in range(frames):
        img = np.full((360, 640, 3), 80 + (i * 5) % 100, dtype=np.uint8)
        cv2.rectangle(img, (380, 150), (430, 260), (200, 200, 200), -1)
        writer.write(img)
    writer.release()


def test_openvino_smoke_pipeline(tmp_path: Path) -> None:
    ov_dir = Path("models/yolo26n_openvino_model")
    if not ov_dir.exists():
        import pytest

        pytest.skip("尚未找到 models/yolo26n_openvino_model，先跳過 OpenVINO 冒煙測試")

    video_file = tmp_path / "sample.mp4"
    _create_dummy_video(video_file)

    cfg = AppConfig(
        project=ProjectConfig(),
        stream=StreamConfig(youtube_url="https://example.com/live"),
        schedule=ScheduleConfig(enabled=False),
        location=LocationConfig(),
        detector=DetectorConfig(
            cuda_model_path="models/yolo26s.pt",
            openvino_model_path="models/yolo26n_openvino_model",
            device_preference="cpu",
            imgsz=320,
            conf_threshold=0.25,
        ),
        analyzer=AnalyzerConfig(),
        rois=RoisConfig(
            rail_roi=[(0.0, 0.2), (0.45, 0.2), (0.45, 0.8), (0.0, 0.8)],
            platform_roi=[(0.5, 0.2), (1.0, 0.2), (1.0, 0.9), (0.5, 0.9)],
            rail_edge_roi=[(0.5, 0.2), (0.65, 0.2), (0.65, 0.9), (0.5, 0.9)],
        ),
        storage=StorageConfig(db_path=str(tmp_path / "smoke.db")),
    )

    detector = Yolo26Detector(cfg)
    storage = StorageManager(":memory:")
    analyzer = DuoliangAnalyzer(cfg, storage)

    cap = cv2.VideoCapture(str(video_file))
    assert cap.isOpened()

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        q = compute_frame_quality(frame)
        dets = detector.predict(frame, frame.shape[1], frame.shape[0])
        analyzer.process_frame(dets, q, 1_700_000_000.0 + idx * 0.5)
        idx += 1

    cap.release()
    analyzer.flush_all()

    assert idx == 12
    assert storage.count_rows("platform_metrics_1m") == 1
    storage.close()