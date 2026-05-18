"""
Model Export Utility
=====================
Export YOLO26 and face recognition models to ONNX/TensorRT for optimized inference.

Per Paper #2 (Pelee): FP16 gives ~1.8x speedup on NVIDIA GPUs.
Per Paper #18: RTX 5050 Tensor Cores natively support FP16/INT8.
"""

import argparse
from ultralytics import YOLO


def export_yolo(
    model_path: str = "runs/detect/yolo26_finetune/weights/best.pt",
    format: str = "onnx",
    half: bool = True,
    device: str = "0",
    imgsz: int = 640
):
    """
    Export YOLO26 model for deployment.
    
    Formats:
        onnx       - ONNX (cross-platform)
        engine     - TensorRT (NVIDIA GPUs, fastest)
        torchscript - PyTorch JIT
        openvino   - Intel hardware
    """
    model = YOLO(model_path)
    
    print(f"Exporting {model_path} to {format} (half={half})...")
    export_path = model.export(
        format=format,
        half=half,
        device=device,
        imgsz=imgsz
    )
    print(f"Exported to: {export_path}")
    return export_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Export")
    parser.add_argument("--model", required=True, help="Path to .pt model")
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine", "torchscript", "openvino"])
    parser.add_argument("--half", action="store_true", default=True, help="FP16 export")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    export_yolo(args.model, args.format, args.half, args.device, args.imgsz)
