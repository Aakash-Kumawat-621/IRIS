"""
Unified Vision Pipeline
========================
Combines YOLO26 object detection + InsightFace face recognition
into a single processing pipeline for images, videos, and webcam streams.

Architecture (from research papers):
- YOLO26-N for general object detection (80 COCO classes)
- SCRFD-34GF for face detection (Paper #11)
- ResNet50+ArcFace for face recognition (Papers #1, #3)
- FP16 inference on RTX 5050 (Paper #2, #18)
"""

import cv2
import time
import numpy as np
from typing import Optional

from .detector import ObjectDetector
from .face_recognizer import FaceRecognizer
from .continuous_learner import ContinuousLearner


class VisionPipeline:
    """
    Combined object detection + face recognition pipeline.
    
    Processes frames through:
    1. YOLO26 → detect all objects
    2. InsightFace → detect + recognize faces
    3. Merge results and annotate frame
    """

    def __init__(
        self,
        detection_model: str = "yolo26n.pt",
        face_model_pack: str = "buffalo_l",
        detection_conf: float = 0.5,
        face_threshold: float = 0.45,
        device: str = "0",
        enable_detection: bool = True,
        enable_face: bool = True
    ):
        """
        Initialize the combined pipeline.
        
        Args:
            detection_model: YOLO26 model variant (n/s/m/l/x).
            face_model_pack: InsightFace model pack.
            detection_conf: YOLO confidence threshold.
            face_threshold: Face recognition similarity threshold.
            device: GPU device ('0') or 'cpu'.
            enable_detection: Enable object detection.
            enable_face: Enable face recognition.
        """
        self.enable_detection = enable_detection
        self.enable_face = enable_face
        self.fps = 0.0
        self._frame_times = []
        self._current_source = "photo"  # track input source type

        # Initialize continuous learner
        self.learner = ContinuousLearner(
            min_confidence=0.65,
            save_every_n_frames=10,  # Save 1 in 10 webcam frames
            max_accumulated=5000,
            auto_face_update=True
        )

        # Initialize object detector
        if enable_detection:
            print("Loading YOLO26 object detector...")
            self.detector = ObjectDetector(
                model_path=detection_model,
                conf=detection_conf,
                device=device
            )
            print(f"  ✓ YOLO26 loaded ({len(self.detector.class_names)} classes)")

        # Initialize face recognizer
        if enable_face:
            print("Loading InsightFace (SCRFD-34GF + ArcFace)...")
            ctx_id = int(device) if device != "cpu" else -1
            self.face_recognizer = FaceRecognizer(
                model_pack=face_model_pack,
                ctx_id=ctx_id,
                recognition_threshold=face_threshold
            )
            enrolled = self.face_recognizer.get_enrolled_names()
            print(f"  ✓ InsightFace loaded ({len(enrolled)} enrolled faces)")

    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame through the full pipeline.
        
        Args:
            frame: Input BGR image.
            
        Returns:
            (annotated_frame, results_dict)
        """
        start_time = time.time()
        annotated = frame.copy()
        results = {"detections": [], "faces": [], "fps": 0.0}

        # Stage 1: Object Detection
        if self.enable_detection:
            det_results = self.detector.detect_and_parse(frame)
            results["detections"] = det_results

            # Draw YOLO detections (skip 'person' class if face recognition is on
            # to avoid duplicate boxes)
            for det in det_results:
                x1, y1, x2, y2 = det["bbox"]
                label = f"{det['class_name']} {det['confidence']:.2f}"
                color = self._get_class_color(det["class_id"])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                # Label background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
                cv2.putText(annotated, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Stage 2: Face Recognition
        face_results = []  # raw results with embeddings for continuous learner
        if self.enable_face:
            face_results = self.face_recognizer.recognize(frame)
            # Remove embedding from results to keep it JSON-serializable
            results["faces"] = [
                {k: v for k, v in f.items() if k != "embedding"}
                for f in face_results
            ]

            # Draw face detections
            for face in face_results:
                x1, y1, x2, y2 = face["bbox"]
                name = face["name"]
                sim = face["similarity"]

                # Green for known, red for unknown
                color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                # Name label
                label = f"{name}"
                if name != "Unknown":
                    label += f" ({sim:.0%})"
                if face.get("age"):
                    label += f" {face['age']}y"
                if face.get("gender"):
                    label += f" {face['gender'][0]}"

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Calculate FPS
        elapsed = time.time() - start_time
        self._frame_times.append(elapsed)
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        self.fps = 1.0 / (sum(self._frame_times) / len(self._frame_times))
        results["fps"] = round(self.fps, 1)

        # Draw FPS
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(annotated, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Continuous learning: accumulate training data
        face_recognizer = self.face_recognizer if self.enable_face else None
        raw_faces = face_results if self.enable_face else None
        self.learner.accumulate_frame(
            frame=frame,
            detections=results["detections"],
            faces=raw_faces,
            face_recognizer=face_recognizer,
            source=self._current_source
        )

        return annotated, results

    def process_image(self, image_path: str) -> tuple:
        """Process a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not load image: {image_path}")
        return self.process_frame(frame)

    def process_video(self, video_path: str, output_path: str = None,
                      progress_callback=None) -> str:
        """
        Process a video file frame by frame.
        
        Args:
            video_path: Input video file path.
            output_path: Output annotated video path. Auto-generated if None.
            progress_callback: Optional callback(current_frame, total_frames).
            
        Returns:
            Path to the output video.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if output_path is None:
            output_path = video_path.rsplit(".", 1)[0] + "_annotated.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, _ = self.process_frame(frame)
                writer.write(annotated)

                frame_idx += 1
                if progress_callback:
                    progress_callback(frame_idx, total_frames)
        finally:
            cap.release()
            writer.release()

        return output_path

    def enroll_face(self, name: str, image: np.ndarray) -> bool:
        """Enroll a face into the recognition database."""
        if not self.enable_face:
            return False
        return self.face_recognizer.enroll_face(name, image)

    def get_enrolled_names(self) -> list:
        """Get list of enrolled person names."""
        if not self.enable_face:
            return []
        return self.face_recognizer.get_enrolled_names()

    def remove_face(self, name: str) -> bool:
        """Remove a person from the face database."""
        if not self.enable_face:
            return False
        return self.face_recognizer.remove_face(name)

    def retrain_on_accumulated(self, epochs: int = 10) -> str:
        """Retrain YOLO model on accumulated training data."""
        if not self.enable_detection:
            return "❌ Detection not enabled"
        return self.learner.retrain(self.detector, epochs=epochs)

    def get_learning_stats(self) -> str:
        """Get continuous learning statistics."""
        return self.learner.get_stats_text()

    def _get_class_color(self, class_id: int) -> tuple:
        """Generate a consistent color for each class ID."""
        np.random.seed(class_id + 42)
        return tuple(int(c) for c in np.random.randint(80, 220, 3))

    def benchmark(self, num_frames: int = 100, resolution: tuple = (640, 480)) -> dict:
        """
        Run a benchmark with synthetic frames.
        
        Returns:
            Dict with avg_fps, avg_latency_ms, min_fps, max_fps
        """
        print(f"Benchmarking {num_frames} frames at {resolution}...")
        times = []

        for i in range(num_frames):
            # Create random frame
            frame = np.random.randint(0, 255, (*resolution[::-1], 3), dtype=np.uint8)
            start = time.time()
            self.process_frame(frame)
            times.append(time.time() - start)

        times = times[5:]  # Skip warmup
        avg_time = sum(times) / len(times)

        result = {
            "avg_fps": round(1.0 / avg_time, 1),
            "avg_latency_ms": round(avg_time * 1000, 1),
            "min_fps": round(1.0 / max(times), 1),
            "max_fps": round(1.0 / min(times), 1)
        }
        print(f"  Average FPS: {result['avg_fps']}")
        print(f"  Average Latency: {result['avg_latency_ms']}ms")
        return result
