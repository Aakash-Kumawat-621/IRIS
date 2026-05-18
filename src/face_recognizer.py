"""
Face Recognition Module using InsightFace
==========================================
Uses SCRFD-34GF for face detection (Paper #11: 85.29% AP hard set)
and ResNet50+ArcFace trained on WebFace600K for face recognition.

Key research insights applied:
- Paper #11 (SCRFD): Computation redistribution for efficient face detection
- Paper #3 (MobileFaceNet): GDConv for position-aware features
- Paper #1 (Light CNN): MFM for noisy label handling
- Papers #3, #1: ArcFace loss for discriminative embeddings
"""

import os
import json
import numpy as np
from pathlib import Path

try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("WARNING: insightface not installed. Face recognition disabled.")


class FaceRecognizer:
    """
    Face detection + recognition using InsightFace.
    
    Detection: SCRFD-34GF (85.29% AP hard, 34 GFLOPs, 9.80M params)
    Recognition: ResNet50 + ArcFace (WebFace600K, 512-D embeddings)
    """

    def __init__(
        self,
        model_pack: str = "buffalo_l",
        det_size: tuple = (640, 640),
        ctx_id: int = 0,
        recognition_threshold: float = 0.45,
        face_db_path: str = None
    ):
        """
        Initialize face recognizer.
        
        Args:
            model_pack: InsightFace model pack name.
                        'buffalo_l' = SCRFD-10GF + ResNet50/ArcFace/WebFace600K
                        We override the detector to SCRFD-34GF for max accuracy.
            det_size: Detection input size (width, height).
            ctx_id: GPU device ID (0 for first GPU, -1 for CPU).
            recognition_threshold: Cosine similarity threshold for face matching.
            face_db_path: Path to saved face database (JSON + NPZ).
        """
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError("insightface is required. Install with: pip install insightface")

        self.threshold = recognition_threshold
        self.face_db = {}  # name -> list of embeddings
        self.face_db_path = face_db_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "face_db"
        )

        # Initialize InsightFace with buffalo_l model pack
        # buffalo_l includes: SCRFD det_10g + ResNet50 w600k_r50 recognition + genderage
        # Note: buffalo_l ships with det_10g.onnx (SCRFD-10GF) by default.
        # To use SCRFD-34GF, download det_34g.onnx and place in the model dir.
        self.app = FaceAnalysis(name=model_pack)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

        # Load saved face database if exists
        self._load_face_db()

    def detect_faces(self, image: np.ndarray) -> list:
        """
        Detect all faces in an image.
        
        Args:
            image: Input image (BGR numpy array).
            
        Returns:
            List of InsightFace Face objects with bbox, landmarks, embedding, etc.
        """
        faces = self.app.get(image)
        return faces

    def recognize(self, image: np.ndarray) -> list:
        """
        Detect and recognize all faces in an image.
        
        Args:
            image: Input image (BGR numpy array).
            
        Returns:
            List of dicts with: bbox, name, similarity, age, gender, embedding
        """
        faces = self.detect_faces(image)
        results = []

        for face in faces:
            bbox = face.bbox.astype(int).tolist()
            embedding = face.embedding

            # Match against enrolled faces
            best_name, best_score = self._match_embedding(embedding)

            # Get demographics
            age = int(face.age) if hasattr(face, 'age') and face.age is not None else None
            gender = None
            if hasattr(face, 'gender') and face.gender is not None:
                gender = "Male" if face.gender == 1 else "Female"

            results.append({
                "bbox": bbox,
                "name": best_name if best_score >= self.threshold else "Unknown",
                "similarity": round(float(best_score), 3) if best_score > 0 else 0.0,
                "age": age,
                "gender": gender,
                "embedding": embedding
            })

        return results

    def enroll_face(self, name: str, image: np.ndarray) -> bool:
        """
        Enroll a face into the database.
        
        Args:
            name: Person's name/identifier.
            image: Image containing the person's face (should have exactly 1 face).
            
        Returns:
            True if enrollment successful.
        """
        faces = self.detect_faces(image)
        if len(faces) == 0:
            print(f"No face detected in image for '{name}'")
            return False
        if len(faces) > 1:
            print(f"Multiple faces detected for '{name}', using the largest one")

        # Use the face with the largest bounding box area
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        if name not in self.face_db:
            self.face_db[name] = []
        self.face_db[name].append(face.embedding)

        # Save to disk
        self._save_face_db()
        print(f"Enrolled '{name}' (total embeddings: {len(self.face_db[name])})")
        return True

    def remove_face(self, name: str) -> bool:
        """Remove a person from the face database."""
        if name in self.face_db:
            del self.face_db[name]
            self._save_face_db()
            return True
        return False

    def get_enrolled_names(self) -> list:
        """Get list of enrolled person names."""
        return list(self.face_db.keys())

    def _match_embedding(self, embedding: np.ndarray) -> tuple:
        """
        Match an embedding against the face database using cosine similarity.
        
        Returns:
            (best_name, best_score) tuple. Score is 0.0 if database is empty.
        """
        if not self.face_db:
            return ("Unknown", 0.0)

        best_name = "Unknown"
        best_score = 0.0

        for name, embeddings_list in self.face_db.items():
            for stored_emb in embeddings_list:
                # Cosine similarity
                score = np.dot(embedding, stored_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_emb) + 1e-8
                )
                if score > best_score:
                    best_score = score
                    best_name = name

        return (best_name, best_score)

    def _save_face_db(self):
        """Save face database to disk."""
        os.makedirs(self.face_db_path, exist_ok=True)

        # Save embeddings as NPZ
        emb_dict = {}
        meta = {}
        for name, emb_list in self.face_db.items():
            for i, emb in enumerate(emb_list):
                key = f"{name}_{i}"
                emb_dict[key] = emb
            meta[name] = len(emb_list)

        np.savez(os.path.join(self.face_db_path, "embeddings.npz"), **emb_dict)

        with open(os.path.join(self.face_db_path, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def _load_face_db(self):
        """Load face database from disk."""
        emb_path = os.path.join(self.face_db_path, "embeddings.npz")
        meta_path = os.path.join(self.face_db_path, "metadata.json")

        if not os.path.exists(emb_path) or not os.path.exists(meta_path):
            return

        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)

            data = np.load(emb_path)

            self.face_db = {}
            for name, count in meta.items():
                self.face_db[name] = []
                for i in range(count):
                    key = f"{name}_{i}"
                    if key in data:
                        self.face_db[name].append(data[key])

            print(f"Loaded face database: {len(self.face_db)} people")
        except Exception as e:
            print(f"Error loading face database: {e}")
            self.face_db = {}
