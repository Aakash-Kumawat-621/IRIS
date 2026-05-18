"""
YOLO26 Object Detection Wrapper
================================
Uses the latest Ultralytics YOLO26 model (Jan 2026) for real-time object detection.

Key features (from research papers):
- NMS-free end-to-end inference (dual-head architecture)
- MuSGD optimizer (SGD + Muon hybrid)
- ProgLoss + STAL for small-target detection
- 43% faster CPU inference vs YOLO11
"""

from ultralytics import YOLO
import numpy as np

from .model_manager import (
    get_yolo_model_path, cache_yolo_after_load, disable_ultralytics_online
)


class ObjectDetector:
    """YOLO26-based object detector with transfer learning support."""

    def __init__(self, model_path: str = "yolo26n.pt", conf: float = 0.5, device: str = "0"):
        """
        Initialize YOLO26 detector.
        
        Args:
            model_path: Path to YOLO26 weights. Resolved locally for offline use.
                        Use 'yolo26n.pt' for nano, 'yolo26s.pt' for small, etc.
            conf: Default confidence threshold for detections.
            device: Device to run on ('0' for GPU, 'cpu' for CPU).
        """
        # Disable online checks for offline operation
        disable_ultralytics_online()
        
        # Resolve to local cached path
        resolved_path = get_yolo_model_path(model_path)
        self.model = YOLO(resolved_path)
        
        # Cache weights locally after first download
        cache_yolo_after_load(self.model, model_path)
        
        self.conf = conf
        self.device = device
        self.class_names = self.model.names  # COCO 80 classes by default

    def detect(self, frame: np.ndarray, conf: float = None) -> list:
        """
        Run object detection on a single frame.
        
        Args:
            frame: Input image as numpy array (BGR format from OpenCV).
            conf: Confidence threshold (uses default if None).
            
        Returns:
            List of detection results from YOLO26.
        """
        confidence = conf if conf is not None else self.conf
        results = self.model(
            frame,
            conf=confidence,
            device=self.device,
            verbose=False
        )
        return results

    def detect_and_parse(self, frame: np.ndarray, conf: float = None) -> list:
        """
        Detect objects and return parsed results.
        
        Returns:
            List of dicts with keys: bbox, class_name, class_id, confidence
        """
        results = self.detect(frame, conf)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(int)  # [x1, y1, x2, y2]
                cls_id = int(boxes.cls[i].cpu().numpy())
                score = float(boxes.conf[i].cpu().numpy())
                detections.append({
                    "bbox": bbox.tolist(),
                    "class_name": self.class_names[cls_id],
                    "class_id": cls_id,
                    "confidence": round(score, 3)
                })

        return detections

    def annotate(self, frame: np.ndarray, conf: float = None) -> np.ndarray:
        """
        Detect and draw bounding boxes on frame.
        
        Returns:
            Annotated frame as numpy array.
        """
        results = self.detect(frame, conf)
        if results:
            return results[0].plot()
        return frame

    def get_model_info(self) -> dict:
        """Return model metadata."""
        return {
            "model": str(self.model.model_name) if hasattr(self.model, 'model_name') else "YOLO26",
            "classes": len(self.class_names),
            "class_names": dict(self.class_names),
            "device": self.device,
            "confidence": self.conf
        }
