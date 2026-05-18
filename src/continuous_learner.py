"""
Continuous Learning Module
============================
Auto-accumulates training data from every processed photo/video frame,
improving the model over time through periodic fine-tuning.

Two learning mechanisms:
1. OBJECT DETECTION (YOLO26): Saves high-confidence detections as YOLO-format
   training labels. When enough data accumulates, user can retrain.
2. FACE RECOGNITION (InsightFace): Auto-averages embeddings for recognized faces
   across multiple sightings for better matching accuracy.

Research basis:
- Paper #13 (GhostNetV3): No Mixup/CutMix for compact models
- Paper #11 (SCRFD): Sample redistribution for balanced training
"""

import os
import cv2
import json
import time
import uuid
import threading
import numpy as np
from pathlib import Path
from datetime import datetime

from .model_manager import (
    TRAINING_DATA_DIR, TRAINING_IMAGES_DIR, TRAINING_LABELS_DIR,
    TRAINED_DIR, PROJECT_ROOT
)


class ContinuousLearner:
    """
    Accumulates training data from processed frames and manages
    incremental model improvement.
    """

    def __init__(
        self,
        min_confidence: float = 0.7,
        save_every_n_frames: int = 10,
        max_accumulated: int = 5000,
        auto_face_update: bool = True
    ):
        """
        Args:
            min_confidence: Only save detections above this threshold as training data.
            save_every_n_frames: Save 1 out of every N frames (avoids redundant similar frames).
            max_accumulated: Maximum images to accumulate before oldest are pruned.
            auto_face_update: Auto-update face embeddings with running average.
        """
        self.min_confidence = min_confidence
        self.save_every_n = save_every_n_frames
        self.max_accumulated = max_accumulated
        self.auto_face_update = auto_face_update
        
        self._frame_counter = 0
        self._total_saved = 0
        self._lock = threading.Lock()
        
        # Stats
        self.stats = {
            "frames_processed": 0,
            "frames_saved": 0,
            "detections_saved": 0,
            "face_updates": 0,
            "last_save": None,
            "last_retrain": None
        }
        
        # Create directories
        TRAINING_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        TRAINING_LABELS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Load stats if exists
        self._stats_file = TRAINING_DATA_DIR / "learning_stats.json"
        self._load_stats()

    def accumulate_frame(
        self,
        frame: np.ndarray,
        detections: list,
        faces: list = None,
        face_recognizer=None,
        source: str = "photo"
    ) -> dict:
        """
        Process a frame's results and save as training data.
        
        Args:
            frame: Original BGR frame.
            detections: List of detection dicts from YOLO26 (bbox, class_id, confidence).
            faces: List of face recognition results.
            face_recognizer: FaceRecognizer instance for embedding updates.
            source: Source type ('webcam', 'photo', 'video').
            
        Returns:
            Dict with save status and stats.
        """
        with self._lock:
            self._frame_counter += 1
            self.stats["frames_processed"] += 1
        
        result = {"saved": False, "reason": None}
        
        # Only save every Nth frame to avoid redundancy
        if source == "webcam" and self._frame_counter % self.save_every_n != 0:
            result["reason"] = "skipped (sampling)"
            return result
        
        # For photos, always save; for video, sample
        if source == "video" and self._frame_counter % max(self.save_every_n // 2, 3) != 0:
            result["reason"] = "skipped (video sampling)"
            return result
        
        # Filter high-confidence detections
        good_detections = [
            d for d in detections
            if d.get("confidence", 0) >= self.min_confidence
        ]
        
        if not good_detections and source != "photo":
            result["reason"] = "no high-confidence detections"
            return result
        
        # Save frame + labels
        self._save_training_sample(frame, good_detections)
        result["saved"] = True
        result["detections_saved"] = len(good_detections)
        
        # Update face embeddings (running average)
        if self.auto_face_update and faces and face_recognizer:
            updates = self._update_face_embeddings(faces, face_recognizer)
            result["face_updates"] = updates
        
        return result

    def _save_training_sample(self, frame: np.ndarray, detections: list):
        """Save frame + YOLO-format labels."""
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = str(uuid.uuid4())[:8]
        filename = f"{timestamp}_{uid}"
        
        h, w = frame.shape[:2]
        
        # Save image
        img_path = TRAINING_IMAGES_DIR / f"{filename}.jpg"
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        # Save YOLO format labels: class_id cx cy w h (normalized)
        label_path = TRAINING_LABELS_DIR / f"{filename}.txt"
        with open(label_path, "w") as f:
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                cls_id = det["class_id"]
                
                # Convert to YOLO normalized center format
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                
                # Clamp to [0, 1]
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                bw = max(0, min(1, bw))
                bh = max(0, min(1, bh))
                
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        
        with self._lock:
            self._total_saved += 1
            self.stats["frames_saved"] += 1
            self.stats["detections_saved"] += len(detections)
            self.stats["last_save"] = datetime.now().isoformat()
        
        # Prune old data if over limit
        self._prune_if_needed()
        self._save_stats()

    def _update_face_embeddings(self, faces: list, face_recognizer) -> int:
        """
        Update face database with running average embeddings.
        
        When the same person is seen multiple times, their embedding
        becomes the running average of all sightings — this significantly
        improves recognition accuracy over time.
        """
        updates = 0
        
        for face in faces:
            name = face.get("name", "Unknown")
            embedding = face.get("embedding")
            similarity = face.get("similarity", 0)
            
            # Only update known faces with high-confidence matches
            if name == "Unknown" or embedding is None or similarity < 0.55:
                continue
            
            if name in face_recognizer.face_db and len(face_recognizer.face_db[name]) > 0:
                # Running average: new_emb = (old_emb * n + current_emb) / (n + 1)
                # This gradually improves the stored embedding
                existing = face_recognizer.face_db[name]
                n = len(existing)
                
                # Update the first (primary) embedding with running average
                avg_emb = existing[0] * (n / (n + 1)) + embedding * (1 / (n + 1))
                # Normalize
                avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
                face_recognizer.face_db[name][0] = avg_emb
                
                updates += 1
                self.stats["face_updates"] += 1
        
        if updates > 0:
            face_recognizer._save_face_db()
        
        return updates

    def _prune_if_needed(self):
        """Remove oldest training samples if over max limit."""
        images = sorted(TRAINING_IMAGES_DIR.glob("*.jpg"))
        if len(images) > self.max_accumulated:
            to_remove = len(images) - self.max_accumulated
            for img in images[:to_remove]:
                img.unlink(missing_ok=True)
                label = TRAINING_LABELS_DIR / img.with_suffix(".txt").name
                label.unlink(missing_ok=True)

    def get_accumulated_count(self) -> int:
        """Get number of accumulated training images."""
        if TRAINING_IMAGES_DIR.exists():
            return len(list(TRAINING_IMAGES_DIR.glob("*.jpg")))
        return 0

    def create_dataset_yaml(self, class_names: dict) -> str:
        """
        Generate a YOLO dataset YAML for the accumulated training data.
        
        Args:
            class_names: Dict of {id: name} from YOLO model.
            
        Returns:
            Path to generated YAML file.
        """
        yaml_path = TRAINING_DATA_DIR / "accumulated.yaml"
        
        yaml_content = f"""# Auto-generated training dataset from accumulated data
# Generated: {datetime.now().isoformat()}
# Total images: {self.get_accumulated_count()}

path: {TRAINING_DATA_DIR}
train: images
val: images  # Using same data for validation (fine-tuning only)

# Classes
names:
"""
        for idx in sorted(class_names.keys()):
            yaml_content += f"  {idx}: {class_names[idx]}\n"
        
        with open(yaml_path, "w") as f:
            f.write(yaml_content)
        
        return str(yaml_path)

    def retrain(
        self,
        detector,
        epochs: int = 10,
        batch: int = 8,
        freeze: int = 15
    ) -> str:
        """
        Fine-tune the YOLO model on accumulated data.
        
        Uses conservative settings for incremental improvement:
        - Few epochs (10) to avoid overfitting
        - Frozen backbone (first 15 layers)
        - Small batch for memory efficiency
        - No Mixup/CutMix (Paper #13)
        
        Args:
            detector: ObjectDetector instance.
            epochs: Training epochs (keep low for incremental learning).
            batch: Batch size.
            freeze: Number of layers to freeze.
            
        Returns:
            Status message.
        """
        count = self.get_accumulated_count()
        if count < 10:
            return f"❌ Not enough data: {count} images (need at least 10)"
        
        # Generate dataset YAML
        yaml_path = self.create_dataset_yaml(detector.class_names)
        
        try:
            # Train with conservative settings
            results = detector.model.train(
                data=yaml_path,
                epochs=epochs,
                imgsz=640,
                batch=batch,
                device=detector.device,
                project=str(PROJECT_ROOT / "runs" / "retrain"),
                name=f"incremental_{datetime.now().strftime('%Y%m%d_%H%M')}",
                
                # Conservative for incremental learning
                amp=True,
                freeze=freeze,
                
                # Paper #13: No Mixup/CutMix for compact models
                mixup=0.0,
                copy_paste=0.0,
                
                # Minimal augmentation for incremental
                mosaic=0.5,
                fliplr=0.5,
                
                # Save best
                save=True,
                patience=5,
                workers=2,
            )
            
            # Copy best model to trained directory
            best_pt = PROJECT_ROOT / "runs" / "retrain" / results.save_dir.name / "weights" / "best.pt"
            if best_pt.exists():
                import shutil
                dest = TRAINED_DIR / "best.pt"
                shutil.copy2(best_pt, dest)
                
                self.stats["last_retrain"] = datetime.now().isoformat()
                self._save_stats()
                
                return f"✅ Retrained on {count} images! Model saved. Restart app to use new model."
            
            return f"⚠ Training completed but no model saved."
            
        except Exception as e:
            return f"❌ Training error: {str(e)}"

    def get_stats_text(self) -> str:
        """Get formatted learning statistics."""
        count = self.get_accumulated_count()
        lines = [
            f"📊 Continuous Learning Stats",
            f"",
            f"  📁 Accumulated training images: {count}",
            f"  🖼️ Frames processed: {self.stats['frames_processed']}",
            f"  💾 Frames saved: {self.stats['frames_saved']}",
            f"  🔍 Detections saved: {self.stats['detections_saved']}",
            f"  👤 Face embedding updates: {self.stats['face_updates']}",
        ]
        if self.stats.get("last_save"):
            lines.append(f"  ⏰ Last save: {self.stats['last_save']}")
        if self.stats.get("last_retrain"):
            lines.append(f"  🔄 Last retrain: {self.stats['last_retrain']}")
        
        if count >= 10:
            lines.append(f"\n  ✅ Enough data to retrain ({count} images)")
        else:
            lines.append(f"\n  ⏳ Need {10 - count} more images before retraining")
        
        return "\n".join(lines)

    def _save_stats(self):
        """Save learning stats to disk."""
        try:
            with open(self._stats_file, "w") as f:
                json.dump(self.stats, f, indent=2)
        except Exception:
            pass

    def _load_stats(self):
        """Load learning stats from disk."""
        try:
            if self._stats_file.exists():
                with open(self._stats_file) as f:
                    saved = json.load(f)
                    self.stats.update(saved)
        except Exception:
            pass
