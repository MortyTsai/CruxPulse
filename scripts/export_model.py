"""下載 YOLO26 權重並匯出 Intel OpenVINO 模型（供學校無獨顯電腦展示使用）。"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def check_hardware() -> None:
    """列印目前環境可用的硬體加速裝置。"""
    print("=" * 60)
    print("硬體環境檢測")
    print("=" * 60)
    print(f"專案根目錄       : {PROJECT_ROOT}")
    print(f"PyTorch 版本     : {torch.__version__}")
    print(f"NVIDIA CUDA 可用 : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 裝置名稱    : {torch.cuda.get_device_name(0)}")

    try:
        import openvino as ov

        core = ov.Core()
        print(f"OpenVINO 版本    : {ov.__version__}")
        print(f"OpenVINO 裝置    : {core.available_devices}")
    except Exception as exc:
        print(f"OpenVINO 檢測失敗: {exc}")
    print("=" * 60)


def download_and_place(model_name: str, target_dir: Path) -> Path:
    """下載 Ultralytics 官方權重並放置於專案根目錄的 models/ 下。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / model_name

    if target_path.exists():
        print(f"[略過] 權重已存在：{target_path}")
        return target_path

    print(f"[下載] 正在載入 {model_name} ...")
    # 傳入完整目標路徑，讓 Ultralytics 直接下載至 models/
    YOLO(str(target_path))

    # 若因版本行為仍落在目前工作目錄，則搬移至 models/
    cwd_candidate = Path.cwd() / model_name
    if not target_path.exists() and cwd_candidate.exists():
        shutil.move(str(cwd_candidate), str(target_path))

    if not target_path.exists():
        raise FileNotFoundError(f"找不到下載後的權重檔案：{target_path}")

    print(f"[完成] 權重已儲存至：{target_path}")
    return target_path


def export_openvino(pt_path: Path, imgsz: int = 640, half: bool = False) -> Path:
    """將 PyTorch 模型匯出為 OpenVINO IR 格式至專案根目錄 models/。"""
    print(f"[匯出] 正在將 {pt_path} 匯出為 OpenVINO 格式 (imgsz={imgsz}, half={half}) ...")
    model = YOLO(str(pt_path))

    export_kwargs: dict[str, object] = {
        "format": "openvino",
        "imgsz": imgsz,
    }
    if half:
        export_kwargs["quantize"] = "fp16"

    exported_path = Path(model.export(**export_kwargs))

    expected_dir = pt_path.parent / f"{pt_path.stem}_openvino_model"
    if exported_path.resolve() != expected_dir.resolve():
        if expected_dir.exists():
            shutil.rmtree(expected_dir)
        shutil.move(str(exported_path), str(expected_dir))

    print(f"[完成] OpenVINO 模型已儲存至：{expected_dir}")
    return expected_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="CruxPulse YOLO26 模型準備與 OpenVINO 匯出工具")
    parser.add_argument(
        "--skip-s",
        action="store_true",
        help="若僅在學校無獨顯筆電執行，可加上此參數略過下載 yolo26s.pt",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="OpenVINO 匯出輸入解析度（預設 640）",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="以 FP16 匯出（檔案減半；Intel 核顯推論建議開啟，純 CPU 預設 FP32 即可）",
    )
    args = parser.parse_args()

    check_hardware()

    if not args.skip_s:
        download_and_place("yolo26l.pt", MODELS_DIR)

    nano_pt = download_and_place("yolo26n.pt", MODELS_DIR)
    export_openvino(nano_pt, imgsz=args.imgsz, half=args.half)

    print("\n所有模型前置準備完成！")


if __name__ == "__main__":
    main()