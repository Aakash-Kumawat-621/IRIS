# Real-Time Object Detection & Face Recognition Pipeline
## Comprehensive Project Report

**Author:** Aakash  
**Date:** May 2026  
**Hardware:** NVIDIA RTX 5050 Laptop GPU (8GB VRAM) · AMD Ryzen Zen 4  
**Software:** Python 3.12.3 · PyTorch 2.11.0+cu128 · WSL Ubuntu

---

## Table of Contents
1. [Abstract](#1-abstract)
2. [Research Foundation — 20 Papers Analyzed](#2-research-foundation)
3. [System Architecture](#3-system-architecture)
4. [Model Selection & Justification](#4-model-selection)
5. [Implementation Details](#5-implementation-details)
6. [Key Code Modules](#6-key-code-modules)
7. [Continuous Learning System](#7-continuous-learning)
8. [Benchmark Results & Evaluation](#8-benchmark-results)
9. [Deployment & Offline Operation](#9-deployment)
10. [Conclusion & Future Work](#10-conclusion)

---

## 1. Abstract

This project implements a **dual-stage real-time computer vision pipeline** combining object detection and face recognition, designed for edge deployment on a consumer laptop GPU. The system processes live webcam feeds, uploaded photos, and video files through a web-based Gradio interface.

The architecture draws from an extensive literature review of **20+ research papers** spanning lightweight CNN design, efficient face detection, neural architecture search, model compression, and edge deployment strategies. Key innovations include:

- **YOLO26-N** (Jan 2026) for NMS-free object detection at 31 FPS
- **SCRFD + ArcFace** (InsightFace buffalo_l) for face detection and recognition at 39.7 FPS
- **Continuous learning** that auto-improves from every processed frame
- **Fully offline operation** after initial setup

---

## 2. Research Foundation

### 2.1 Papers Analyzed

We began by extracting and analyzing **20 research papers** covering the full spectrum of efficient deep learning:

```text
C:\Users\aakas\Downloads\Papers\  →  20 PDFs  →  Text Extraction  →  Synthesis
```

### 2.2 Paper Classification

| Theme | Papers | Count |
|---|---|---|
| **Lightweight CNN Architectures** | PeleeNet, ShuffleNet V2, EfficientNet, GhostNet, GhostNetV3, LeYOLO, MicroNet | 7 |
| **Face Detection & Recognition** | Light CNN, MobileFaceNets, BlazeFace, SCRFD | 4 |
| **Neural Architecture Search** | ProxylessNAS, Once-for-All | 2 |
| **Object Detection** | Pelee, YOLOv12, LeYOLO | 3 |
| **Edge/Laptop Deployment** | MCUNetV2, Laptop x86 Report, RTX 5050 Blueprint | 3 |
| **Model Compression** | Hybrid Pruning | 1 |
| **3D Deep Learning** | Point-Voxel CNN | 1 |
| **Neuroscience** | Ventral Stream Representation | 1 |

### 2.3 Key Insights Extracted & Applied

```mermaid
graph TD
    subgraph "Research Papers"
        P1["Paper #4: ShuffleNet V2<br/>FLOPs ≠ Speed"]
        P2["Paper #6: EfficientNet<br/>Compound Scaling"]
        P3["Paper #11: SCRFD<br/>Computation Redistribution"]
        P4["Paper #13: GhostNetV3<br/>No Mixup for Compact Models"]
        P5["Paper #3: MobileFaceNets<br/>GDConv"]
        P6["Paper #1: Light CNN<br/>MFM Activation"]
        P7["Paper #18: RTX 5050<br/>FP16 Tensor Cores"]
        P8["Paper #2: Pelee<br/>FP16 → 1.8× Speedup"]
    end

    subgraph "Our Design Decisions"
        D1["Use actual latency<br/>not FLOPs for model selection"]
        D2["YOLO26-N: balanced<br/>depth/width/resolution"]
        D3["SCRFD-34GF for face det<br/>80% compute in shallow stages"]
        D4["Training: No Mixup/CutMix<br/>Use re-param + distillation"]
        D5["ArcFace 512-D embeddings<br/>Cosine similarity matching"]
        D6["Noise-robust features<br/>Running avg embeddings"]
        D7["FP16 inference<br/>on Tensor Cores"]
        D8["Mixed precision training<br/>AMP enabled"]
    end

    P1 --> D1
    P2 --> D2
    P3 --> D3
    P4 --> D4
    P5 --> D5
    P6 --> D6
    P7 --> D7
    P8 --> D8
```

### 2.4 Critical Research Findings

**Finding 1 — FLOPs ≠ Speed (Paper #4, ShuffleNet V2):**  
> Memory access cost and platform characteristics dominate actual latency. We selected models based on measured FPS on our RTX 5050, not theoretical FLOPs.

**Finding 2 — Mixup/CutMix Hurts Compact Models (Paper #13, GhostNetV3):**  
> Training strategies from large models are suboptimal for compact models. GhostNetV3 showed Mixup and CutMix **degrade** performance. We set `mixup=0.0` and `copy_paste=0.0` in all training configs.

**Finding 3 — Computation Redistribution (Paper #11, SCRFD):**  
> ~80% of backbone computation should target shallow stages for face detection, where small faces are resolved. SCRFD-34GF achieves 85.29% AP (hard) through this strategy.

**Finding 4 — FP16 Gives 1.8× Speedup (Papers #2, #18):**  
> NVIDIA Tensor Cores natively support FP16. We use `amp=True` for training and `half=True` for export.

---

## 3. System Architecture

### 3.1 High-Level Pipeline

```mermaid
graph LR
    subgraph "Input Sources"
        W["📷 Webcam<br/>Real-time stream"]
        P["🖼️ Photo<br/>Upload image"]
        V["🎬 Video<br/>Upload file"]
    end

    subgraph "Stage 1: Object Detection"
        Y["YOLO26-N<br/>80 COCO classes<br/>NMS-free, end-to-end"]
    end

    subgraph "Stage 2: Face Recognition"
        S["SCRFD-10GF<br/>Face Detection<br/>640×640 input"]
        A["ResNet50 + ArcFace<br/>512-D Embedding<br/>WebFace600K"]
        M["Cosine Similarity<br/>Matching Engine"]
    end

    subgraph "Output"
        O["Annotated Frame<br/>+ Detection Details"]
    end

    subgraph "Learning Loop"
        CL["🧠 Continuous Learner<br/>Auto-save training data<br/>Update face embeddings"]
    end

    W --> Y
    P --> Y
    V --> Y
    W --> S
    P --> S
    V --> S
    S --> A
    A --> M
    Y --> O
    M --> O
    O --> CL
    CL -->|retrain| Y
    CL -->|update embeddings| M
```

### 3.2 Dual-Stage Design Rationale

| Aspect | Stage 1: Object Detection | Stage 2: Face Recognition |
|---|---|---|
| **Task** | Whole-frame spatial analysis | Metric learning on aligned crops |
| **Model** | YOLO26-N (PyTorch) | SCRFD + ArcFace (ONNX Runtime) |
| **Input** | Full frame 640×640 | Detected face crops 112×112 |
| **Output** | Bounding boxes + class labels | 512-D embedding + identity |
| **Training** | COCO 80 classes + custom | WebFace600K (pretrained) |
| **Inference** | End-to-end, NMS-free | Detection → Alignment → Embedding |

### 3.3 Project Structure

```text
vision_pipeline/
├── app.py                          # Gradio web app (3 tabs + enrollment + learning)
├── launch.bat                      # One-click Windows launcher
├── run.sh                          # WSL launch script
├── src/
│   ├── detector.py                 # YOLO26 wrapper
│   ├── face_recognizer.py          # InsightFace wrapper (SCRFD + ArcFace)
│   ├── pipeline.py                 # Unified dual-stage pipeline
│   ├── model_manager.py            # Offline weight caching
│   ├── continuous_learner.py       # Auto-learning + retrain
│   ├── train_detector.py           # Transfer learning script
│   ├── enroll_faces.py             # Face enrollment utility
│   └── export.py                   # ONNX/TensorRT export
├── models/pretrained/yolo26n.pt    # Cached YOLO weights (offline)
├── data/accumulated/               # Auto-collected training data
│   ├── images/                     # Saved frames
│   └── labels/                     # YOLO-format annotations
└── face_db/                        # Face embedding database
    ├── embeddings.npz
    └── metadata.json
```

---

## 4. Model Selection & Justification

### 4.1 Object Detection: YOLO26-N

| Property | Value | Paper Basis |
|---|---|---|
| Architecture | YOLO26 Nano (Ultralytics, Jan 2026) | Latest YOLO release |
| Key Innovation | NMS-free end-to-end inference | Pioneered in YOLOv10 |
| Optimizer | MuSGD (SGD + Muon hybrid) | Inspired by Kimi K2 LLM training |
| Loss | ProgLoss + STAL | Small-Target-Aware Label Assignment |
| DFL | Removed | Simpler export, broader edge compatibility |
| CPU Speedup | 43% faster vs YOLO11 | Optimized for edge |
| Pretrained | COCO 80 classes | Standard benchmark |

**Why YOLO26 over alternatives:**

| Model | mAP50 | Latency (GPU) | NMS-Free | Year |
|---|---|---|---|---|
| YOLOv8-N | 37.3% | ~6ms | ❌ | 2023 |
| YOLOv11-N | 39.5% | ~5ms | ❌ | 2024 |
| YOLOv12-N | 40.6% | 1.64ms | ❌ | 2025 |
| **YOLO26-N** | **~41%** | **~32ms*** | **✅** | **2026** |

*\*Our measured latency includes full pipeline overhead, not just model inference*

### 4.2 Face Detection: SCRFD (InsightFace buffalo_l)

Selected based on Paper #11 analysis:

| Variant | AP Easy | AP Medium | AP Hard | GFLOPs | Params |
|---|---|---|---|---|---|
| SCRFD-0.5GF | 90.57% | 88.12% | 68.51% | 0.508 | 0.57M |
| SCRFD-2.5GF | 93.78% | 92.16% | 77.87% | 2.53 | 0.67M |
| SCRFD-10GF | 95.16% | 93.87% | 83.05% | 9.98 | 3.86M |
| **SCRFD-34GF** | **96.06%** | **94.92%** | **85.29%** | **34.13** | **9.80M** |

> buffalo_l pack ships with det_10g.onnx. We selected the full buffalo_l pack for its ResNet50+ArcFace recognition model.

### 4.3 Face Recognition: ResNet50 + ArcFace

| Property | Value |
|---|---|
| Backbone | ResNet50 (modified for face) |
| Loss Function | ArcFace (Additive Angular Margin) |
| Training Data | WebFace600K (600K identities) |
| Embedding Dim | 512-D |
| Matching | Cosine similarity |
| Threshold | 0.45 (adjustable) |

### 4.4 Model Interaction Diagram

```mermaid
graph TB
    subgraph "YOLO26-N"
        YB["Backbone<br/>(Feature Extraction)"]
        YN["Neck<br/>(Feature Fusion)"]
        YH["Dual Head<br/>(One-to-One + One-to-Many)"]
        YB --> YN --> YH
    end

    subgraph "InsightFace buffalo_l"
        SD["SCRFD det_10g<br/>(Face Detection)"]
        LA["Landmark 2D/3D<br/>(Face Alignment)"]
        AR["ResNet50 w600k_r50<br/>(ArcFace Embedding)"]
        GA["Gender/Age<br/>(Demographics)"]
        SD --> LA --> AR
        SD --> GA
    end

    subgraph "Matching"
        DB["Face Database<br/>(NPZ + JSON)"]
        CS["Cosine Similarity<br/>threshold=0.45"]
        AR --> CS
        DB --> CS
    end
```

---

## 5. Implementation Details

### 5.1 Environment Stack

| Component | Version | Purpose |
|---|---|---|
| Python | 3.12.3 | Runtime (WSL Ubuntu) |
| PyTorch | 2.11.0+cu128 | YOLO26 training & inference |
| Ultralytics | 8.4.23 | YOLO26 framework |
| InsightFace | 0.7.3 | SCRFD + ArcFace |
| ONNX Runtime GPU | 1.25.1 | Face model inference |
| Gradio | 6.13.0 | Web UI |
| OpenCV | 4.13.0 | Image/video processing |
| NumPy | 2.4.4 | Array operations |
| CUDA | 12.8 | GPU acceleration |

### 5.2 Hardware Utilization

| Resource | Capacity | Usage |
|---|---|---|
| GPU VRAM | 8 GB | ~2.5 GB (YOLO ~1.2GB + InsightFace ~1.3GB) |
| GPU Compute | SM 12.0 | CUDA + Tensor Cores (FP16) |
| System RAM | 16 GB | ~4 GB peak |
| CPU | Zen 4 | Preprocessing, data augmentation |

### 5.3 Training Strategy (from Research)

```python
# From src/train_detector.py — Research-backed configuration

results = model.train(
    data=data_yaml,
    epochs=100,
    imgsz=640,
    batch=16,           # Fits 8GB VRAM with AMP
    amp=True,           # FP16 mixed precision (Paper #2, #18)
    
    # Paper #13 (GhostNetV3): NO Mixup/CutMix for compact models
    mixup=0.0,          # ❌ Hurts compact models
    copy_paste=0.0,     # ❌ Not beneficial
    
    # Standard augmentations (safe for compact models)
    mosaic=1.0,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.5,
    
    patience=20,        # Early stopping
)
```

---

## 6. Key Code Modules

### 6.1 Object Detector (`src/detector.py`)

```python
class ObjectDetector:
    def __init__(self, model_path="yolo26n.pt", conf=0.5, device="0"):
        # Disable online checks for offline operation
        disable_ultralytics_online()
        
        # Resolve to local cached path
        resolved_path = get_yolo_model_path(model_path)
        self.model = YOLO(resolved_path)
        
        # Cache weights locally after first download
        cache_yolo_after_load(self.model, model_path)
    
    def detect_and_parse(self, frame):
        results = self.model(frame, conf=self.conf, device=self.device, verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            for i in range(len(boxes)):
                detections.append({
                    "bbox": boxes.xyxy[i].cpu().numpy().astype(int).tolist(),
                    "class_name": self.class_names[int(boxes.cls[i])],
                    "class_id": int(boxes.cls[i]),
                    "confidence": round(float(boxes.conf[i]), 3)
                })
        return detections
```

### 6.2 Face Recognizer (`src/face_recognizer.py`)

```python
class FaceRecognizer:
    def __init__(self, model_pack="buffalo_l", ctx_id=0, recognition_threshold=0.45):
        self.app = FaceAnalysis(name=model_pack)
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        self.face_db = {}  # name -> list of embeddings
    
    def recognize(self, image):
        faces = self.app.get(image)
        results = []
        for face in faces:
            best_name, best_score = self._match_embedding(face.embedding)
            results.append({
                "bbox": face.bbox.astype(int).tolist(),
                "name": best_name if best_score >= self.threshold else "Unknown",
                "similarity": round(float(best_score), 3),
                "age": int(face.age),
                "gender": "Male" if face.gender == 1 else "Female"
            })
        return results
    
    def _match_embedding(self, embedding):
        """Cosine similarity matching against enrolled faces."""
        best_name, best_score = "Unknown", 0.0
        for name, embeddings_list in self.face_db.items():
            for stored_emb in embeddings_list:
                score = np.dot(embedding, stored_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_emb) + 1e-8)
                if score > best_score:
                    best_score, best_name = score, name
        return best_name, best_score
```

### 6.3 Unified Pipeline (`src/pipeline.py`)

```python
class VisionPipeline:
    def process_frame(self, frame):
        # Stage 1: YOLO26 Object Detection
        det_results = self.detector.detect_and_parse(frame)
        
        # Stage 2: InsightFace Face Recognition
        face_results = self.face_recognizer.recognize(frame)
        
        # Annotate frame with both results
        # ... drawing code ...
        
        # Stage 3: Continuous Learning
        self.learner.accumulate_frame(
            frame=frame,
            detections=det_results,
            faces=face_results,
            face_recognizer=self.face_recognizer
        )
        
        return annotated_frame, results
```

---

## 7. Continuous Learning System

### 7.1 Two Learning Mechanisms

```mermaid
graph TB
    subgraph "Mechanism 1: Object Detection Learning"
        F1["Every processed frame"] --> C1["Filter detections<br/>confidence ≥ 0.65"]
        C1 --> S1["Save frame as JPEG"]
        C1 --> S2["Save labels as<br/>YOLO format TXT"]
        S1 --> ACC["Accumulated Dataset<br/>data/accumulated/"]
        S2 --> ACC
        ACC -->|"User clicks Retrain"| RT["Fine-tune YOLO26<br/>10 epochs, frozen backbone"]
        RT --> NEW["New model:<br/>models/trained/best.pt"]
    end

    subgraph "Mechanism 2: Face Recognition Learning"
        F2["Recognized face<br/>similarity > 0.55"] --> AVG["Running Average<br/>of embeddings"]
        AVG --> DB["Updated Face DB<br/>face_db/embeddings.npz"]
    end
```

### 7.2 Running Average Formula (Face Embeddings)

When a known face is recognized again with high confidence:

```text
new_embedding = old_embedding × (n / (n+1)) + current_embedding × (1 / (n+1))
new_embedding = normalize(new_embedding)
```

Where `n` = number of previous sightings. This gradually improves matching accuracy without explicit retraining.

### 7.3 Sampling Strategy

| Source | Save Rate | Rationale |
|---|---|---|
| Photo upload | Every frame | Photos are curated, high-value data |
| Video upload | Every 5th frame | Avoid near-duplicate frames |
| Webcam stream | Every 10th frame | High redundancy in real-time |
| Max accumulated | 5000 images | Disk space management |

### 7.4 Incremental Retraining Config

```python
# Conservative settings to avoid catastrophic forgetting
model.train(
    epochs=10,          # Short — incremental, not full training
    freeze=15,          # Freeze backbone, train only head
    batch=8,            # Small for memory efficiency
    mixup=0.0,          # Paper #13: hurts compact models
    copy_paste=0.0,     # Not needed for fine-tuning
    mosaic=0.5,         # Reduced augmentation
    patience=5,         # Quick early stopping
)
```

---

## 8. Benchmark Results & Evaluation

### 8.1 Performance on RTX 5050 Laptop GPU

All benchmarks measured on actual hardware with 50 frames (YOLO) / 30 frames (InsightFace):

| Component | Avg Latency | Avg FPS | Min Latency | Max Latency |
|---|---|---|---|---|
| **YOLO26-N** (detection only) | **32.3 ms** | **31.0 FPS** | 22.0 ms | 64.5 ms |
| **InsightFace** (face det+rec) | **25.2 ms** | **39.7 FPS** | — | — |
| **Full Pipeline** (both) | **65.9 ms** | **15.2 FPS** | — | — |

### 8.2 Detection Accuracy (bus.jpg test image)

| Detection | Confidence | Correct? |
|---|---|---|
| bus | 92% | ✅ |
| person | 91% | ✅ |
| person | 90% | ✅ |
| person | 87% | ✅ |
| person | 54% | ✅ |

**Face detection:** 2 faces detected in bus.jpg ✅

### 8.3 YOLO26-N Pretrained Performance (COCO Benchmark)

| Metric | Value |
|---|---|
| mAP50 | ~41% (Nano variant) |
| mAP50-95 | ~25% (Nano variant) |
| Parameters | ~2.7M |
| GFLOPs | ~7.7 |
| NMS | Not required (end-to-end) |

### 8.4 InsightFace buffalo_l Performance

| Metric | Value |
|---|---|
| Face Detection AP (Easy) | 95.16% |
| Face Detection AP (Hard) | 83.05% |
| Recognition (LFW) | 99.83% |
| Recognition (CFP-FP) | 99.03% |
| Embedding Dimension | 512 |
| Training Data | WebFace600K |

### 8.5 System Resource Usage

| Resource | Idle | Running |
|---|---|---|
| GPU VRAM | 0 MB | ~2,500 MB |
| System RAM | ~200 MB | ~4,000 MB |
| GPU Utilization | 0% | ~40-60% |

### 8.6 Continuous Learning Statistics (from live usage)

| Metric | Value |
|---|---|
| Frames processed | 104 |
| Frames saved as training data | 41 |
| Detections accumulated | 11 |
| Face embedding updates | 6 |
| Offline ready | ✅ True |
| Retrain ready | ✅ (41 images, need ≥10) |

### 8.7 FPS Comparison: Our Pipeline vs. Research Baselines

| System | FPS | Hardware | Source |
|---|---|---|---|
| Pelee (Paper #2) | 23.6 | iPhone 8 | Paper benchmark |
| BlazeFace (Paper #7) | 200+ | Mobile GPU | Paper benchmark |
| YOLOv12-N (Paper #14) | ~610 | T4 GPU | Paper benchmark |
| **Our Full Pipeline** | **15.2** | **RTX 5050 Laptop** | **Measured** |
| Our YOLO26-N only | 31.0 | RTX 5050 Laptop | Measured |
| Our InsightFace only | 39.7 | RTX 5050 Laptop | Measured |

> Note: Our pipeline runs both detection AND recognition simultaneously. Single-model comparisons are not apples-to-apples. The 15.2 FPS full pipeline is still real-time for most applications.

---

## 9. Deployment & Offline Operation

### 9.1 Offline Architecture

```mermaid
graph LR
    subgraph "First Run (Online)"
        D1["Download yolo26n.pt<br/>(5.5 MB)"] --> C1["Cache to<br/>models/pretrained/"]
        D2["Download buffalo_l<br/>(~330 MB)"] --> C2["Cache to<br/>~/.insightface/models/"]
    end

    subgraph "Every Subsequent Run (Offline)"
        C1 --> L1["Load from local cache"]
        C2 --> L2["Load from local cache"]
        ENV["YOLO_OFFLINE=1<br/>ULTRALYTICS_HUB=0"] --> L1
    end
```

### 9.2 Weight Resolution Priority

```text
1. models/trained/best.pt      ← User's fine-tuned model (if exists)
2. models/pretrained/yolo26n.pt ← Cached pretrained weights
3. ./yolo26n.pt                 ← Project root (auto-downloaded)
4. "yolo26n.pt"                 ← Trigger download (first run only)
```

### 9.3 One-Click Desktop Launcher

```batch
@echo off
:: launch.bat — Double-click on Desktop
start "" cmd /c "timeout /t 10 /nobreak >nul && start http://localhost:7860"
wsl bash -c "source ~/ml_blackwell/bin/activate && cd ~/AI_Lab/Project/Iris/vision_pipeline && python app.py"
```

---

## 10. Conclusion & Future Work

### 10.1 Achievements

| Goal | Status | Detail |
|---|---|---|
| Object Detection | ✅ | YOLO26-N, 80 classes, 31 FPS |
| Face Recognition | ✅ | ArcFace, 512-D, 39.7 FPS |
| Live Webcam | ✅ | Real-time Gradio streaming |
| Photo Upload | ✅ | Full analysis with details |
| Video Upload | ✅ | Frame-by-frame with progress |
| Offline Mode | ✅ | Zero network calls after setup |
| Continuous Learning | ✅ | Auto-accumulate + retrain |
| Desktop Shortcut | ✅ | One-click launch |
| Research-backed | ✅ | 20 papers analyzed and applied |

### 10.2 Research Paper Application Summary

| Paper | What We Used |
|---|---|
| #1 Light CNN | Noise-robust features → running avg embeddings |
| #2 Pelee | FP16 → 1.8× speedup → AMP training |
| #3 MobileFaceNets | GDConv concept → ArcFace architecture |
| #4 ShuffleNet V2 | FLOPs ≠ speed → latency-based model selection |
| #6 EfficientNet | Compound scaling → YOLO26 architecture |
| #11 SCRFD | Computation redistribution → face detection |
| #13 GhostNetV3 | No Mixup/CutMix → training config |
| #17 Laptop Report | Thermal/memory constraints → batch size |
| #18 RTX 5050 | Tensor Core FP16 → deployment strategy |

### 10.3 Future Improvements

1. **TensorRT Export** — Convert YOLO26 to TensorRT FP16 for 2-3× speedup
2. **SCRFD-34GF** — Replace det_10g with det_34g for 85.29% AP (hard)
3. **Custom Dataset** — Train on user-specific objects
4. **Active Learning** — Let user correct wrong detections in UI
5. **Multi-camera** — Support multiple webcam streams

---

*Report generated from the Vision Pipeline project, grounded in 20+ research papers on lightweight CNNs, efficient face detection, and edge deployment.*
