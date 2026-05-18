"""
IRIS — FastAPI REST API Server
================================
Exposes the Vision Pipeline as REST endpoints for the React frontend.
Runs alongside the React dev server.

Endpoints:
  POST   /api/detect/image     — Detect objects + faces in an uploaded image
  POST   /api/detect/video     — Process a video file
  POST   /api/enroll           — Enroll a face
  DELETE /api/enroll/{name}    — Remove an enrolled face
  GET    /api/enrolled         — List enrolled faces
  GET    /api/learning/stats   — Get continuous learning stats
  POST   /api/learning/retrain — Retrain model on accumulated data
  GET    /api/status           — System status (GPU, models, offline)
"""

import os
import sys
import cv2
import time
import base64
import tempfile
import numpy as np
from io import BytesIO
from pathlib import Path
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import VisionPipeline
from src.model_manager import get_model_status, disable_ultralytics_online

# ---------------------------------------------------------------------------
# Global pipeline (lazy-loaded)
# ---------------------------------------------------------------------------
pipeline: VisionPipeline | None = None


def get_pipeline() -> VisionPipeline:
    global pipeline
    if pipeline is None:
        disable_ultralytics_online()
        print("\n" + "=" * 60)
        print("  IRIS — Initializing Vision Pipeline")
        print("  YOLO26-N + SCRFD + ArcFace")
        print("=" * 60)
        pipeline = VisionPipeline(
            detection_model="yolo26n.pt",
            face_model_pack="buffalo_l",
            detection_conf=0.5,
            face_threshold=0.45,
            device="0",
            enable_detection=True,
            enable_face=True,
        )
        print("=" * 60)
        print("  ✓ Pipeline ready!")
        print("=" * 60 + "\n")
    return pipeline


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm-up on startup
    get_pipeline()
    yield

app = FastAPI(title="IRIS API", version="1.0.0", lifespan=lifespan)

# CORS — allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_image_from_upload(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to BGR numpy array."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return img


def encode_image_to_base64(img: np.ndarray, ext: str = ".jpg") -> str:
    """Encode BGR numpy array to base64 data URI."""
    _, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# POST /api/detect/image
# ---------------------------------------------------------------------------
@app.post("/api/detect/image")
async def detect_image(
    image: UploadFile = File(...),
    conf: float = Form(0.5),
    face_threshold: float = Form(0.45),
):
    """Run object detection + face recognition on an uploaded image."""
    pipe = get_pipeline()
    pipe._current_source = "photo"
    pipe.detector.conf = conf
    pipe.face_recognizer.threshold = face_threshold

    file_bytes = await image.read()
    img_bgr = read_image_from_upload(file_bytes)

    annotated_bgr, results = pipe.process_frame(img_bgr)
    annotated_b64 = encode_image_to_base64(annotated_bgr)

    return {
        "annotated_image": annotated_b64,
        "detections": results["detections"],
        "faces": results["faces"],
        "fps": results["fps"],
        "processing_ms": round(1000 / results["fps"], 1) if results["fps"] > 0 else 0,
    }


# ---------------------------------------------------------------------------
# POST /api/detect/video
# ---------------------------------------------------------------------------
@app.post("/api/detect/video")
async def detect_video(
    video: UploadFile = File(...),
    conf: float = Form(0.5),
    face_threshold: float = Form(0.45),
):
    """Process a video file frame-by-frame and return the annotated video."""
    pipe = get_pipeline()
    pipe._current_source = "video"
    pipe.detector.conf = conf
    pipe.face_recognizer.threshold = face_threshold

    # Save upload to temp file
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await video.read())
        input_path = tmp.name

    output_path = input_path.rsplit(".", 1)[0] + "_iris_output.mp4"

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video file")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    frame_idx = 0
    total_det = 0
    total_faces = 0
    start = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            annotated, results = pipe.process_frame(frame)
            writer.write(annotated)
            total_det += len(results["detections"])
            total_faces += len(results["faces"])
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - start

    return {
        "video_url": f"/api/video/download?path={output_path}",
        "frames": frame_idx,
        "total_frames": total,
        "processing_time_s": round(elapsed, 1),
        "avg_fps": round(frame_idx / elapsed, 1) if elapsed > 0 else 0,
        "total_detections": total_det,
        "total_faces": total_faces,
    }


@app.get("/api/video/download")
async def download_video(path: str):
    """Serve a processed video file."""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path, media_type="video/mp4", filename="iris_output.mp4")


# ---------------------------------------------------------------------------
# POST /api/detect/frame  — for live webcam (single frame)
# ---------------------------------------------------------------------------
@app.post("/api/detect/frame")
async def detect_frame(
    image: UploadFile = File(...),
    conf: float = Form(0.5),
    face_threshold: float = Form(0.45),
):
    """Process a single webcam frame — lightweight, fast response."""
    pipe = get_pipeline()
    pipe._current_source = "webcam"
    pipe.detector.conf = conf
    pipe.face_recognizer.threshold = face_threshold

    file_bytes = await image.read()
    img_bgr = read_image_from_upload(file_bytes)

    annotated_bgr, results = pipe.process_frame(img_bgr)
    annotated_b64 = encode_image_to_base64(annotated_bgr)

    return {
        "annotated_image": annotated_b64,
        "detections": results["detections"],
        "faces": results["faces"],
        "fps": results["fps"],
    }


# ---------------------------------------------------------------------------
# Face Enrollment
# ---------------------------------------------------------------------------
@app.post("/api/enroll")
async def enroll_face(
    name: str = Form(...),
    image: UploadFile = File(...),
):
    """Enroll a new face into the database."""
    pipe = get_pipeline()
    file_bytes = await image.read()
    img_bgr = read_image_from_upload(file_bytes)

    success = pipe.enroll_face(name.strip(), img_bgr)
    if success:
        return {"status": "ok", "message": f"Enrolled '{name.strip()}'"}
    else:
        raise HTTPException(status_code=400, detail=f"No face found in image for '{name.strip()}'")


@app.delete("/api/enroll/{name}")
async def remove_enrolled_face(name: str):
    """Remove a face from the database."""
    pipe = get_pipeline()
    success = pipe.remove_face(name.strip())
    if success:
        return {"status": "ok", "message": f"Removed '{name.strip()}'"}
    else:
        raise HTTPException(status_code=404, detail=f"'{name.strip()}' not found")


@app.get("/api/enrolled")
async def list_enrolled():
    """Get list of all enrolled faces."""
    pipe = get_pipeline()
    names = pipe.get_enrolled_names()
    return {"faces": sorted(names), "count": len(names)}


# ---------------------------------------------------------------------------
# Continuous Learning
# ---------------------------------------------------------------------------
@app.get("/api/learning/stats")
async def learning_stats():
    """Get continuous learning statistics."""
    pipe = get_pipeline()
    learner = pipe.learner
    count = learner.get_accumulated_count()
    return {
        "accumulated_images": count,
        "frames_processed": learner.stats["frames_processed"],
        "frames_saved": learner.stats["frames_saved"],
        "detections_saved": learner.stats["detections_saved"],
        "face_updates": learner.stats["face_updates"],
        "last_save": learner.stats.get("last_save"),
        "last_retrain": learner.stats.get("last_retrain"),
        "retrain_ready": count >= 10,
    }


@app.post("/api/learning/retrain")
async def retrain(epochs: int = Form(10)):
    """Retrain the model on accumulated data."""
    pipe = get_pipeline()
    result = pipe.retrain_on_accumulated(epochs=epochs)
    return {"status": "ok", "message": result}


# ---------------------------------------------------------------------------
# System Status
# ---------------------------------------------------------------------------
@app.get("/api/status")
async def system_status():
    """System status: GPU, models, offline readiness."""
    import torch

    model_status = get_model_status()

    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_mem / 1e6),
            "vram_used_mb": round(torch.cuda.memory_allocated(0) / 1e6),
        }

    return {
        "gpu": gpu_info,
        "models": model_status,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
