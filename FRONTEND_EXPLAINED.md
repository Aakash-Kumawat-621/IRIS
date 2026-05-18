# Frontend (Gradio UI) — Detailed Explanation

**Entry Point:** `app.py` → `create_app()` (line 265) → `app.launch()` (line 483)  
**URL:** `http://localhost:7860`  
**Framework:** Gradio 6.13.0 (`gr.Blocks` API)

---

## How The App Starts

```
User double-clicks "Vision Pipeline" on Desktop
        │
        ▼
launch.bat
        │
        ├── Opens browser to http://localhost:7860 (after 10s delay)
        │
        └── Runs WSL command:
            source ~/ml_blackwell/bin/activate
            cd ~/AI_Lab/Project/Iris/vision_pipeline
            python app.py
                    │
                    ▼
            app.py → create_app() builds the Gradio UI
                   → app.launch(server_name="0.0.0.0", server_port=7860)
                   → Gradio HTTP server starts listening
```

**Important:** Models are NOT loaded at startup. They load **lazily** on the first user action via `get_pipeline()` (line 36).

```python
# app.py, line 33-56
pipeline = None                          # Global — starts as None

def get_pipeline():
    global pipeline
    if pipeline is None:                 # First call only
        pipeline = VisionPipeline(...)   # ← This loads YOLO26 + InsightFace
    return pipeline
```

**First call triggers this chain:**
```
get_pipeline()
    └── VisionPipeline.__init__()                    # src/pipeline.py:33
            ├── ObjectDetector("yolo26n.pt")          # src/detector.py:20
            │       ├── disable_ultralytics_online()  # src/model_manager.py (sets YOLO_OFFLINE=1)
            │       ├── get_yolo_model_path()         # resolves to models/pretrained/yolo26n.pt
            │       └── YOLO(resolved_path)           # loads PyTorch model onto GPU
            │
            ├── FaceRecognizer("buffalo_l")           # src/face_recognizer.py:35
            │       ├── FaceAnalysis(name="buffalo_l") # loads from ~/.insightface/models/buffalo_l/
            │       │       ├── det_10g.onnx          # SCRFD face detector
            │       │       ├── w600k_r50.onnx        # ArcFace recognition
            │       │       └── genderage.onnx        # age/gender estimator
            │       ├── app.prepare(ctx_id=0)         # loads ONNX models onto GPU
            │       └── _load_face_db()               # loads face_db/embeddings.npz + metadata.json
            │
            └── ContinuousLearner()                   # src/continuous_learner.py
                    └── loads learning_stats.json from data/accumulated/
```

---

## UI Layout (Top to Bottom)

```
┌──────────────────────────────────────────────────────────────┐
│  🔮 Vision Pipeline                                         │  ← Header (static Markdown)
│  YOLO26 Object Detection + SCRFD-34GF Face Recognition      │
├──────────────────────────────────────────────────────────────┤
│  [📷 Live Webcam]  [🖼️ Upload Photo]  [🎬 Upload Video]     │  ← 3 Tabs
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  (Tab content changes based on selection)                    │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│  ▶ 👤 Face Enrollment          (collapsed accordion)        │
├──────────────────────────────────────────────────────────────┤
│  ▶ 🧠 Continuous Learning      (collapsed accordion)        │
├──────────────────────────────────────────────────────────────┤
│  Powered by YOLO26 · SCRFD-34GF · ArcFace                  │  ← Footer
└──────────────────────────────────────────────────────────────┘
```

---

## Tab 1: 📷 Live Webcam (Lines 294–310)

### What the user sees

```
┌─────────────────────────────┬─────────────────────────────┐
│      Webcam Feed            │      Detection Output       │
│   (gr.Image, streaming)     │      (gr.Image)             │
│                             │                             │
│   Live camera preview       │   Annotated frame with      │
│   captured by browser       │   bounding boxes + labels   │
└─────────────────────────────┴─────────────────────────────┘
```

### Input → Output

| Component | Type | Value |
|---|---|---|
| **Input:** `webcam_input` | `gr.Image(sources=["webcam"], streaming=True)` | Raw RGB numpy array from browser webcam, sent every 50ms |
| **Output:** `webcam_output` | `gr.Image` | Annotated RGB numpy array with boxes drawn |

### Trigger

```python
# app.py, line 305-310
webcam_input.stream(
    fn=process_webcam_frame,     # ← Called automatically every 50ms
    inputs=[webcam_input],       #    with the latest webcam frame
    outputs=[webcam_output],
    stream_every=0.05            #    ~20 FPS streaming target
)
```

### Full Function Call Chain

```
Browser captures webcam frame (RGB numpy array, e.g. shape 480×640×3)
        │
        ▼
process_webcam_frame(frame)                          # app.py:63
        │
        ├── get_pipeline()                            # app.py:36 (lazy init)
        ├── pipe._current_source = "webcam"           # tells learner to sample 1-in-10
        ├── cv2.cvtColor(frame, COLOR_RGB2BGR)        # Gradio sends RGB, OpenCV needs BGR
        │
        ├── pipe.process_frame(frame_bgr)             # src/pipeline.py:92
        │       │
        │       ├── Stage 1: self.detector.detect_and_parse(frame)
        │       │       └── self.model(frame, conf=0.5, device="0")    # YOLO26 inference
        │       │           └── Returns: [{"bbox": [x1,y1,x2,y2],
        │       │                          "class_name": "person",
        │       │                          "class_id": 0,
        │       │                          "confidence": 0.92}, ...]
        │       │
        │       ├── Stage 2: self.face_recognizer.recognize(frame)
        │       │       ├── self.app.get(image)                        # SCRFD detection
        │       │       ├── face.embedding                             # ArcFace 512-D
        │       │       └── self._match_embedding(embedding)           # cosine similarity
        │       │           └── Returns: [{"bbox": [x1,y1,x2,y2],
        │       │                          "name": "Aakash",
        │       │                          "similarity": 0.78,
        │       │                          "age": 22,
        │       │                          "gender": "Male"}, ...]
        │       │
        │       ├── Draw bounding boxes + labels on annotated frame
        │       ├── Draw FPS counter (top-left corner)
        │       │
        │       └── self.learner.accumulate_frame(...)                 # continuous learning
        │               └── (webcam: only saves every 10th frame)
        │               └── Saves to: data/accumulated/images/*.jpg
        │                             data/accumulated/labels/*.txt
        │
        ├── cv2.cvtColor(annotated_bgr, COLOR_BGR2RGB)  # convert back to RGB for Gradio
        │
        └── return annotated_rgb                         # displayed in webcam_output
```

### Data Flow Diagram

```
webcam_input ──RGB numpy──→ process_webcam_frame() ──RGB numpy──→ webcam_output
                                     │
                                     ├── detector.detect_and_parse()
                                     │       File: src/detector.py:55
                                     │       Model: models/pretrained/yolo26n.pt
                                     │
                                     ├── face_recognizer.recognize()
                                     │       File: src/face_recognizer.py:87
                                     │       Models: ~/.insightface/models/buffalo_l/
                                     │       DB: face_db/embeddings.npz
                                     │
                                     └── learner.accumulate_frame()
                                             File: src/continuous_learner.py:83
                                             Saves: data/accumulated/images/ & labels/
```

---

## Tab 2: 🖼️ Upload Photo (Lines 312–346)

### What the user sees

```
┌──────────────────────────────────┬──────────────────────────────────┐
│  Upload Image                    │  Results                         │
│  (gr.Image, upload/clipboard)    │  (gr.Image, annotated)           │
│                                  │                                  │
│  [Detection Confidence: ===●==]  │  Detection Details               │
│  [Face Threshold:       ===●==]  │  (gr.Textbox, read-only)         │
│                                  │                                  │
│  [🔍 Analyze]                    │  📊 Processing Time: 32ms        │
│                                  │  🔍 Objects Detected: 5          │
│                                  │    • bus: 92%                    │
│                                  │    • person: 91%                 │
│                                  │  👤 Faces Found: 2               │
│                                  │    • Aakash (78%, age: 22, M)    │
└──────────────────────────────────┴──────────────────────────────────┘
```

### Input → Output

| Component | Type | Value |
|---|---|---|
| **Input:** `photo_input` | `gr.Image(type="numpy", sources=["upload","clipboard"])` | RGB numpy array from uploaded file |
| **Input:** `photo_det_conf` | `gr.Slider(0.1–1.0, default=0.5)` | Float — YOLO confidence threshold |
| **Input:** `photo_face_thresh` | `gr.Slider(0.1–1.0, default=0.45)` | Float — face cosine similarity threshold |
| **Output:** `photo_output` | `gr.Image` | Annotated RGB numpy array |
| **Output:** `photo_results` | `gr.Textbox(lines=10)` | Formatted text with detection details |

### Trigger

```python
# app.py, line 342-346
photo_btn.click(                         # User clicks "🔍 Analyze" button
    fn=process_photo,
    inputs=[photo_input, photo_det_conf, photo_face_thresh],
    outputs=[photo_output, photo_results]
)
```

### Full Function Call Chain

```
User uploads image + adjusts sliders + clicks "🔍 Analyze"
        │
        ▼
process_photo(image, det_conf=0.5, face_threshold=0.45)      # app.py:84
        │
        ├── get_pipeline()
        ├── pipe._current_source = "photo"             # learner saves EVERY photo
        ├── pipe.detector.conf = det_conf              # apply user's slider value
        ├── pipe.face_recognizer.threshold = face_threshold
        ├── cv2.cvtColor(image, COLOR_RGB2BGR)
        │
        ├── pipe.process_frame(frame_bgr)              # src/pipeline.py:92
        │       │
        │       ├── YOLO26 detection (same as webcam)
        │       ├── InsightFace recognition (same as webcam)
        │       ├── Draw annotations
        │       └── learner.accumulate_frame(source="photo")
        │               └── ALWAYS saves (no sampling for photos)
        │               └── Saves: data/accumulated/images/20260518_091455_a3b2c1d4.jpg
        │                          data/accumulated/labels/20260518_091455_a3b2c1d4.txt
        │
        ├── cv2.cvtColor(annotated_bgr, COLOR_BGR2RGB)
        │
        ├── Format results text:
        │       results["fps"]        → "📊 Processing Time: 32ms"
        │       results["detections"] → "🔍 Objects Detected: 5\n  • bus: 92%\n  ..."
        │       results["faces"]      → "👤 Faces Found: 2\n  • Aakash (78%, age: 22, M)"
        │
        └── return (annotated_rgb, results_text)
                    ↓                    ↓
              photo_output         photo_results
```

---

## Tab 3: 🎬 Upload Video (Lines 348–378)

### What the user sees

```
┌──────────────────────────────────┬──────────────────────────────────┐
│  Upload Video                    │  Processed Video                 │
│  (gr.Video, drag & drop)         │  (gr.Video, playable)            │
│                                  │                                  │
│  [Detection Confidence: ===●==]  │  Processing Summary              │
│  [Face Threshold:       ===●==]  │  (gr.Textbox)                    │
│                                  │                                  │
│  [🎬 Process Video]              │  ✅ Video processed!             │
│                                  │  📊 Stats:                       │
│  ████████████████░░ 75%          │    • Frames: 300                 │
│  Processing frame 225/300        │    • Processing time: 19.7s      │
│                                  │    • Average FPS: 15.2           │
└──────────────────────────────────┴──────────────────────────────────┘
```

### Input → Output

| Component | Type | Value |
|---|---|---|
| **Input:** `video_input` | `gr.Video` | File path string (Gradio saves upload to temp dir) |
| **Input:** `video_det_conf` | `gr.Slider(0.1–1.0)` | Float |
| **Input:** `video_face_thresh` | `gr.Slider(0.1–1.0)` | Float |
| **Output:** `video_output` | `gr.Video` | File path to processed video |
| **Output:** `video_results` | `gr.Textbox` | Processing summary text |

### Trigger

```python
# app.py, line 374-378
video_btn.click(                          # User clicks "🎬 Process Video"
    fn=process_video,
    inputs=[video_input, video_det_conf, video_face_thresh],
    outputs=[video_output, video_results]
)
```

### Full Function Call Chain

```
User uploads video.mp4 + clicks "🎬 Process Video"
        │
        ▼
process_video(video_path, det_conf, face_threshold, progress)    # app.py:133
        │
        ├── get_pipeline()
        ├── pipe._current_source = "video"
        ├── output_path = /tmp/vision_output.mp4               # temp file for result
        │
        ├── cv2.VideoCapture(video_path)                       # open input video
        │       ├── width, height = frame dimensions
        │       ├── fps = original video FPS
        │       └── total_frames = frame count
        │
        ├── cv2.VideoWriter(output_path, "mp4v", fps, (w, h))  # create output writer
        │
        ├── LOOP: for each frame in video
        │       │
        │       ├── cap.read() → frame (BGR numpy)
        │       │
        │       ├── pipe.process_frame(frame)                  # src/pipeline.py:92
        │       │       ├── YOLO26 detection
        │       │       ├── InsightFace recognition
        │       │       ├── Draw annotations
        │       │       └── learner.accumulate_frame(source="video")
        │       │               └── saves every 5th frame
        │       │
        │       ├── writer.write(annotated)                    # write to output video
        │       ├── total_detections += count
        │       ├── total_faces += count
        │       │
        │       └── progress(frame_idx / total_frames)         # update Gradio progress bar
        │
        ├── cap.release()
        ├── writer.release()
        │
        ├── Format summary:
        │       "✅ Video processed successfully!"
        │       "Frames: 300 | Time: 19.7s | FPS: 15.2"
        │       "Total detections: 1500 | Total faces: 200"
        │
        └── return (output_path, summary_text)
                    ↓                ↓
              video_output     video_results
              (plays /tmp/     (shows stats)
               vision_output.mp4)
```

---

## Face Enrollment Accordion (Lines 380–420)

### What the user sees

```
▼ 👤 Face Enrollment
┌──────────────────────────────────┬──────────────────────────────────┐
│  Person Name                     │  Status                          │
│  [_______________]               │  ✅ Enrolled 'Aakash'!           │
│                                  │                                  │
│  Face Photo                      │  Enrolled Faces                  │
│  (gr.Image, upload/webcam)       │  👤 Aakash                       │
│                                  │  👤 Mom                          │
│  [✅ Enroll Face] [❌ Remove]     │  👤 Dad                          │
└──────────────────────────────────┴──────────────────────────────────┘
```

### Input → Output

| Component | Type | Value |
|---|---|---|
| **Input:** `enroll_name` | `gr.Textbox` | String — person's name |
| **Input:** `enroll_image` | `gr.Image(type="numpy", sources=["upload","webcam"])` | RGB numpy array |
| **Output:** `enroll_status` | `gr.Textbox` | Success/error message |
| **Output:** `enrolled_list` | `gr.Textbox` | Formatted list of all enrolled names |

### Two Buttons, Two Triggers

**Enroll Face button:**
```python
# app.py, line 411-414
enroll_btn.click(
    fn=enroll_face,                      # app.py:206
    inputs=[enroll_name, enroll_image],
    outputs=[enroll_status, enrolled_list]
)
```

**Remove Face button:**
```python
# app.py, line 416-420
remove_btn.click(
    fn=remove_face,                      # app.py:224
    inputs=[enroll_name],
    outputs=[enroll_status, enrolled_list]
)
```

### Enroll Function Call Chain

```
User types "Aakash" + uploads photo + clicks "✅ Enroll Face"
        │
        ▼
enroll_face(name="Aakash", image=RGB_array)                   # app.py:206
        │
        ├── Validation: name not empty, image not None
        ├── cv2.cvtColor(image, COLOR_RGB2BGR)
        │
        ├── pipe.enroll_face("Aakash", image_bgr)             # src/pipeline.py:218
        │       │
        │       └── face_recognizer.enroll_face("Aakash", image_bgr)  # src/face_recognizer.py:124
        │               │
        │               ├── self.detect_faces(image)
        │               │       └── self.app.get(image)        # SCRFD detects face bbox
        │               │
        │               ├── Pick largest face (if multiple)
        │               ├── face.embedding → 512-D float array  # ArcFace extracts embedding
        │               │
        │               ├── self.face_db["Aakash"].append(embedding)
        │               │
        │               └── self._save_face_db()               # src/face_recognizer.py:191
        │                       ├── np.savez("face_db/embeddings.npz", ...)
        │                       └── json.dump("face_db/metadata.json", ...)
        │
        ├── get_enrolled_list()                                # app.py:238
        │       └── pipe.get_enrolled_names() → ["Aakash", "Mom", "Dad"]
        │       └── format as "👤 Aakash\n👤 Dad\n👤 Mom"
        │
        └── return ("✅ Enrolled 'Aakash'!", "👤 Aakash\n👤 Dad\n👤 Mom")
                        ↓                           ↓
                  enroll_status              enrolled_list
```

### Files Written During Enrollment

| File | Content |
|---|---|
| `face_db/embeddings.npz` | NumPy archive: `{"Aakash_0": [512-D array], "Mom_0": [512-D array], ...}` |
| `face_db/metadata.json` | `{"Aakash": 1, "Mom": 1, "Dad": 1}` (count of embeddings per person) |

---

## Continuous Learning Accordion (Lines 422–461)

### What the user sees

```
▼ 🧠 Continuous Learning
┌──────────────────────────────────┬──────────────────────────────────┐
│  Training Epochs: ===●========   │  Retrain Status                  │
│  (slider, 5–50, default 10)      │  ✅ Retrained on 41 images!      │
│                                  │                                  │
│  [🔄 Retrain Model]             │  Learning Statistics             │
│  [📊 Refresh Stats]             │  📁 Accumulated images: 41       │
│                                  │  🖼️ Frames processed: 104        │
│                                  │  💾 Frames saved: 41             │
│                                  │  🔍 Detections saved: 11         │
│                                  │  👤 Face embedding updates: 6    │
│                                  │  ✅ Enough data to retrain        │
└──────────────────────────────────┴──────────────────────────────────┘
```

### Input → Output

| Component | Type | Value |
|---|---|---|
| **Input:** `retrain_epochs` | `gr.Slider(5–50, default=10)` | Integer |
| **Output:** `retrain_status` | `gr.Textbox` | Success/error message |
| **Output:** `learning_stats` | `gr.Textbox` | Formatted stats |

### Two Buttons

**Retrain button:**
```python
# app.py, line 453-456
retrain_btn.click(
    fn=retrain_model,                    # app.py:253
    inputs=[retrain_epochs],
    outputs=[retrain_status, learning_stats]
)
```

```
User clicks "🔄 Retrain Model" (epochs=10)
        │
        ▼
retrain_model(epochs=10)                                       # app.py:253
        │
        └── pipe.retrain_on_accumulated(epochs=10)             # src/pipeline.py:245
                │
                └── learner.retrain(detector, epochs=10)       # src/continuous_learner.py:230
                        │
                        ├── Count images in data/accumulated/images/
                        ├── create_dataset_yaml() → data/accumulated/accumulated.yaml
                        │
                        ├── detector.model.train(
                        │       data="accumulated.yaml",
                        │       epochs=10, freeze=15,
                        │       mixup=0.0, amp=True
                        │   )
                        │
                        └── Copy best.pt → models/trained/best.pt
```

**Refresh Stats button:**
```python
# app.py, line 458-460
refresh_stats_btn.click(
    fn=get_learning_stats,               # app.py:247
    outputs=[learning_stats]
)
```

```
User clicks "📊 Refresh Stats"
        │
        └── get_learning_stats()                               # app.py:247
                └── pipe.get_learning_stats()                   # src/pipeline.py:249
                        └── learner.get_stats_text()            # src/continuous_learner.py:278
                                └── Reads: data/accumulated/learning_stats.json
                                └── Counts: data/accumulated/images/*.jpg
```

---

## Complete File Reference

### Every function the frontend calls, and where it lives:

| UI Action | Frontend Function | Backend Call Chain | Files Touched |
|---|---|---|---|
| Webcam streams | `process_webcam_frame()` L63 | `pipeline.process_frame()` → `detector.detect_and_parse()` + `face_recognizer.recognize()` + `learner.accumulate_frame()` | `src/pipeline.py` `src/detector.py` `src/face_recognizer.py` `src/continuous_learner.py` |
| Click "Analyze" on photo | `process_photo()` L84 | Same as above + formats text results | Same + `data/accumulated/` |
| Click "Process Video" | `process_video()` L133 | Loop: `pipeline.process_frame()` per frame + `cv2.VideoWriter` | Same + `/tmp/vision_output.mp4` |
| Click "Enroll Face" | `enroll_face()` L206 | `pipeline.enroll_face()` → `face_recognizer.enroll_face()` → `_save_face_db()` | `face_db/embeddings.npz` `face_db/metadata.json` |
| Click "Remove Face" | `remove_face()` L224 | `pipeline.remove_face()` → `face_recognizer.remove_face()` → `_save_face_db()` | `face_db/embeddings.npz` `face_db/metadata.json` |
| Click "Retrain" | `retrain_model()` L253 | `pipeline.retrain_on_accumulated()` → `learner.retrain()` → `detector.model.train()` | `data/accumulated/` `models/trained/best.pt` |
| Click "Refresh Stats" | `get_learning_stats()` L247 | `pipeline.get_learning_stats()` → `learner.get_stats_text()` | `data/accumulated/learning_stats.json` |

### All files read/written at runtime:

| File Path | Read/Write | By Which Module | Content |
|---|---|---|---|
| `models/pretrained/yolo26n.pt` | Read | `detector.py` via `model_manager.py` | YOLO26 PyTorch weights (5.5MB) |
| `~/.insightface/models/buffalo_l/*.onnx` | Read | `face_recognizer.py` | SCRFD + ArcFace + GenderAge ONNX models (~330MB) |
| `face_db/embeddings.npz` | Read+Write | `face_recognizer.py` | Enrolled face embeddings (512-D arrays) |
| `face_db/metadata.json` | Read+Write | `face_recognizer.py` | `{"name": count}` mapping |
| `data/accumulated/images/*.jpg` | Write | `continuous_learner.py` | Saved frames for training |
| `data/accumulated/labels/*.txt` | Write | `continuous_learner.py` | YOLO-format labels (`cls cx cy w h`) |
| `data/accumulated/learning_stats.json` | Read+Write | `continuous_learner.py` | Frame/detection/face counters |
| `data/accumulated/accumulated.yaml` | Write | `continuous_learner.py` | Generated dataset config for retraining |
| `models/trained/best.pt` | Write | `continuous_learner.py` | Fine-tuned model after retrain |
| `/tmp/vision_output.mp4` | Write | `app.py` (process_video) | Processed video output |
