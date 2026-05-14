#IRIS
# Real-Time Object Detection & Face Recognition Pipeline

A dual-stage computer vision pipeline for real-time object detection and face recognition, deployable on a consumer laptop GPU via a web-based interface.

---

## Features

- Real-time object detection (80 COCO classes) via YOLO26-N
- Face detection and recognition via InsightFace (SCRFD + ArcFace)
- Supports webcam streams, image uploads, and video files
- Continuous learning — auto-improves from processed frames
- Fully offline after initial model download

---

## Requirements

- Python 3.12+
- CUDA-capable GPU (8GB VRAM recommended)
- WSL Ubuntu (Windows) or Linux

---

## Setup

```bash
# Install dependencies
pip install torch ultralytics insightface onnxruntime-gpu gradio opencv-python numpy

# Run the app
bash run.sh        # Linux / WSL
# or
launch.bat         # Windows
```

Models are downloaded automatically on first run and cached locally for offline use.

---

## Usage

Open the Gradio web interface and choose a tab:

- **Webcam** — live detection and recognition
- **Photo** — upload a single image
- **Video** — upload a video file

Use the **Enroll** tab to add faces to the recognition database.

---

## Project Structure

```
vision_pipeline/
├── app.py                  # Web interface
├── src/
│   ├── detector.py         # Object detection
│   ├── face_recognizer.py  # Face recognition
│   ├── pipeline.py         # Combined pipeline
│   └── continuous_learner.py
├── models/                 # Cached weights
├── data/accumulated/       # Auto-collected training data
└── face_db/                # Enrolled face embeddings
```

---

## Performance (RTX 5050 Laptop GPU)

| Component | FPS |
|---|---|
| Object detection only | ~31 |
| Face recognition only | ~39 |
| Full pipeline | ~15 |

---

## Author

Aakash — May 2026
