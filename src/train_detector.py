"""
YOLO26 Transfer Learning Script
=================================
Fine-tune YOLO26-N on a custom dataset using transfer learning.

Training strategy insights from research papers:
- Paper #13 (GhostNetV3): NO Mixup/CutMix for compact models
- Paper #6 (EfficientNet): Compound scaling principles
- Paper #4 (ShuffleNetV2): FLOPs ≠ speed, optimize for actual latency
- Paper #11 (SCRFD): Sample redistribution for small object detection
- YOLO26: MuSGD optimizer (SGD + Muon), ProgLoss + STAL
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train(
    model_path: str = "yolo26n.pt",
    data_yaml: str = "data/detection/data.yaml",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    project: str = "runs/detect",
    name: str = "yolo26_finetune",
    freeze: int = 0,
    resume: bool = False
):
    """
    Fine-tune YOLO26 on a custom dataset.
    
    Args:
        model_path: Pre-trained YOLO26 weights to start from.
        data_yaml: Path to dataset YAML file (YOLO format).
        epochs: Number of training epochs.
        imgsz: Input image size.
        batch: Batch size (16 fits comfortably in 8GB VRAM with AMP).
        device: GPU device ID.
        project: Output project directory.
        name: Run name.
        freeze: Number of backbone layers to freeze (0 = train all).
        resume: Resume from last checkpoint.
    """
    # Load pre-trained model
    model = YOLO(model_path)
    print(f"Loaded model: {model_path}")

    # Training configuration
    # Key insight from Paper #13 (GhostNetV3):
    #   Mixup and CutMix HURT compact models. Use standard augmentations only.
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        
        # Mixed precision for RTX 5050 Tensor Cores (Paper #2, #18)
        amp=True,
        
        # Freeze backbone layers for transfer learning
        freeze=freeze,
        
        # Resume training
        resume=resume,
        
        # Augmentation strategy (Paper #13: NO Mixup/CutMix for compact models)
        mixup=0.0,          # ❌ Hurts compact models
        copy_paste=0.0,     # ❌ Not needed for fine-tuning
        
        # Standard augmentations (these are fine for compact models)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        
        # Logging
        plots=True,
        save=True,
        patience=20,        # Early stopping patience
        
        # Workers
        workers=4,
    )

    print(f"\nTraining complete! Best model saved to: {project}/{name}/weights/best.pt")
    return results


def validate(model_path: str, data_yaml: str, device: str = "0"):
    """Validate a trained model."""
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, device=device)
    print(f"\nmAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    return metrics


def export_model(model_path: str, format: str = "onnx", half: bool = True, device: str = "0"):
    """
    Export trained model for deployment.
    
    Formats: onnx, engine (TensorRT), torchscript, openvino
    """
    model = YOLO(model_path)
    export_path = model.export(format=format, half=half, device=device)
    print(f"\nExported to: {export_path}")
    return export_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO26 Transfer Learning")
    parser.add_argument("--mode", choices=["train", "val", "export"], default="train")
    parser.add_argument("--model", default="yolo26n.pt", help="Model path or name")
    parser.add_argument("--data", default="data/detection/data.yaml", help="Dataset YAML")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--freeze", type=int, default=0, help="Layers to freeze")
    parser.add_argument("--format", default="onnx", help="Export format")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.mode == "train":
        train(
            model_path=args.model,
            data_yaml=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            freeze=args.freeze,
            resume=args.resume
        )
    elif args.mode == "val":
        validate(args.model, args.data, args.device)
    elif args.mode == "export":
        export_model(args.model, args.format, device=args.device)
