"""YOLO26 偵測封裝（自動支援 CUDA / OpenVINO 核顯與 CPU）及畫面品質計算。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from crux_pulse.config import AppConfig

logger = logging.getLogger("crux_pulse.detector")

# 右上角遠景觀景台局部放大偵測區域（正規化 x1, y1, x2, y2）
FAR_PLATFORM_CROP_NORM: tuple[float, float, float, float] = (0.72, 0.34, 0.99, 0.58)


@dataclass(frozen=True)
class DetectionItem:
    class_id: int
    class_name: str
    conf: float
    # 正規化座標 (0.0 ~ 1.0)
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def foot_point_norm(self) -> tuple[float, float]:
        """行人底部中心點正規化座標，用於平台空間熱力圖。"""
        return ((self.x1 + self.x2) * 0.5, self.y2)


@dataclass(frozen=True)
class FrameQuality:
    brightness: float
    sharpness: float


def compute_frame_quality(frame: np.ndarray) -> FrameQuality:
    """計算畫面平均亮度與拉普拉斯清晰度（方差）。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return FrameQuality(brightness=brightness, sharpness=sharpness)


def _has_openvino_gpu() -> bool:
    """檢查 OpenVINO 是否偵測到 Intel GPU（核顯 / 獨顯）。"""
    try:
        import openvino as ov

        devices = ov.Core().available_devices
        return "GPU" in devices
    except Exception:
        return False


def _box_iou_norm(a: DetectionItem, b: DetectionItem) -> float:
    """計算兩個正規化辨識框的 IoU。"""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(0.0, (b.x2 - b.x1) * (b.y2 - b.y1))
    union_area = area_a + area_b - inter_area
    return float(inter_area / union_area) if union_area > 0.0 else 0.0


def _merge_detections(items: list[DetectionItem], iou_thresh: float = 0.50) -> list[DetectionItem]:
    """依信心度排序後合併同類別且高度重疊的框，避免全圖與局部裁切重複計數。"""
    if len(items) <= 1:
        return items

    sorted_items = sorted(items, key=lambda d: d.conf, reverse=True)
    kept: list[DetectionItem] = []
    for cand in sorted_items:
        duplicate = False
        for existing in kept:
            if cand.class_id == existing.class_id and _box_iou_norm(cand, existing) >= iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class Yolo26Detector:
    """封裝 YOLO26 推論引擎，依硬體環境自動選擇最佳後端。"""

    def __init__(
        self,
        cfg: AppConfig,
        enable_far_crop: bool = True,
        far_crop_norm: tuple[float, float, float, float] = FAR_PLATFORM_CROP_NORM,
    ) -> None:
        self.cfg = cfg.detector
        self.enable_far_crop = enable_far_crop
        self.far_crop_norm = far_crop_norm
        model_ref, self.device_arg, self.backend_label = self._select_backend(cfg)
        logger.info(
            "載入 YOLO26 模型：%s (裝置=%s, 後端=%s, 遠景局部放大=%s)",
            model_ref,
            self.device_arg,
            self.backend_label,
            self.enable_far_crop,
        )
        self.model = YOLO(str(model_ref))
        self.target_classes = [self.cfg.person_class_id, *self.cfg.train_class_ids]

    @staticmethod
    def _select_backend(cfg: AppConfig) -> tuple[str, str, str]:
        det = cfg.detector
        pref = det.device_preference
        cuda_path = cfg.resolve_path(det.cuda_model_path)
        ov_path = cfg.resolve_path(det.openvino_model_path)

        if pref == "cuda" or (pref == "auto" and torch.cuda.is_available() and cuda_path.exists()):
            return str(cuda_path), "0", "PyTorch-CUDA"

        if ov_path.exists():
            if pref == "xpu" or (pref == "auto" and _has_openvino_gpu()):
                return str(ov_path), "gpu", "OpenVINO-GPU"
            return str(ov_path), "cpu", "OpenVINO-CPU"

        if cuda_path.exists():
            device = "0" if torch.cuda.is_available() else "cpu"
            return str(cuda_path), device, f"PyTorch-{device.upper()}"

        raise FileNotFoundError(
            f"找不到可用的 YOLO26 模型檔案。已檢查：{cuda_path} 與 {ov_path}"
        )

    def _run_model_on_image(
        self,
        img: np.ndarray,
        orig_w: int,
        orig_h: int,
        offset_x_norm: float = 0.0,
        offset_y_norm: float = 0.0,
        scale_x_norm: float = 1.0,
        scale_y_norm: float = 1.0,
        classes: list[int] | None = None,
    ) -> list[DetectionItem]:
        results = self.model.predict(
            source=img,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            classes=self.target_classes if classes is None else classes,
            device=self.device_arg,
            verbose=False,
        )

        items: list[DetectionItem] = []
        if not results:
            return items

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return items

        xyxy_arr = res.boxes.xyxy.cpu().numpy()
        conf_arr = res.boxes.conf.cpu().numpy()
        cls_arr = res.boxes.cls.cpu().numpy().astype(int)
        names = res.names or {}

        for (px1, py1, px2, py2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            sub_x1 = float(np.clip(px1 / max(orig_w, 1), 0.0, 1.0))
            sub_y1 = float(np.clip(py1 / max(orig_h, 1), 0.0, 1.0))
            sub_x2 = float(np.clip(px2 / max(orig_w, 1), 0.0, 1.0))
            sub_y2 = float(np.clip(py2 / max(orig_h, 1), 0.0, 1.0))

            nx1 = float(np.clip(offset_x_norm + sub_x1 * scale_x_norm, 0.0, 1.0))
            ny1 = float(np.clip(offset_y_norm + sub_y1 * scale_y_norm, 0.0, 1.0))
            nx2 = float(np.clip(offset_x_norm + sub_x2 * scale_x_norm, 0.0, 1.0))
            ny2 = float(np.clip(offset_y_norm + sub_y2 * scale_y_norm, 0.0, 1.0))

            cls_name = str(names.get(int(cls_id), int(cls_id)))
            items.append(
                DetectionItem(
                    class_id=int(cls_id),
                    class_name=cls_name,
                    conf=float(conf),
                    x1=nx1,
                    y1=ny1,
                    x2=nx2,
                    y2=ny2,
                )
            )
        return items

    def predict(self, frame: np.ndarray, width: int, height: int) -> list[DetectionItem]:
        """執行單幀推論（含右上角遠景平台局部放大偵測），回傳正規化 DetectionItem 清單。"""
        items = self._run_model_on_image(frame, width, height)

        if self.enable_far_crop and width > 0 and height > 0:
            fx1, fy1, fx2, fy2 = self.far_crop_norm
            px1 = max(0, min(width - 1, int(fx1 * width)))
            py1 = max(0, min(height - 1, int(fy1 * height)))
            px2 = max(px1 + 1, min(width, int(fx2 * width)))
            py2 = max(py1 + 1, min(height, int(fy2 * height)))

            crop = frame[py1:py2, px1:px2]
            if crop.size > 0:
                ch, cw = crop.shape[:2]
                crop_items = self._run_model_on_image(
                    crop,
                    orig_w=cw,
                    orig_h=ch,
                    offset_x_norm=px1 / width,
                    offset_y_norm=py1 / height,
                    scale_x_norm=cw / width,
                    scale_y_norm=ch / height,
                    classes=[self.cfg.person_class_id],
                )
                items.extend(crop_items)
                items = _merge_detections(items, iou_thresh=0.50)

        return items