#!/bin/bash
source ~/ml_blackwell/bin/activate
cd /home/aakash/AI_Lab/Project/Iris/vision_pipeline
export YOLO_OFFLINE=1

python -c "
import time, cv2, numpy as np, json

# ======== YOLO26 Benchmark ========
print('='*60)
print('YOLO26-N Object Detection Benchmark')
print('='*60)

from src.detector import ObjectDetector
det = ObjectDetector('yolo26n.pt', device='0')
print(f'Model: YOLO26-N | Classes: {len(det.class_names)}')

# Warmup
dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
for _ in range(5):
    det.detect(dummy)

# Benchmark
times = []
for i in range(50):
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    t0 = time.time()
    det.detect(frame)
    times.append(time.time() - t0)

avg = sum(times)/len(times)
print(f'  Avg latency: {avg*1000:.1f} ms')
print(f'  Avg FPS: {1/avg:.1f}')
print(f'  Min latency: {min(times)*1000:.1f} ms')
print(f'  Max latency: {max(times)*1000:.1f} ms')

# Test on real image
bus = cv2.imread('/home/aakash/AI_Lab/Project/Iris/bus.jpg')
if bus is not None:
    results = det.detect_and_parse(bus)
    print(f'  Bus.jpg detections: {len(results)}')
    for r in results[:5]:
        print(f'    {r[\"class_name\"]}: {r[\"confidence\"]:.0%}')

# ======== InsightFace Benchmark ========
print()
print('='*60)
print('InsightFace (SCRFD + ArcFace) Benchmark')
print('='*60)

from src.face_recognizer import FaceRecognizer
fr = FaceRecognizer(model_pack='buffalo_l', ctx_id=0)
print(f'Enrolled faces: {len(fr.get_enrolled_names())}')

# Warmup
for _ in range(3):
    fr.detect_faces(dummy)

# Benchmark
times2 = []
for i in range(30):
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    t0 = time.time()
    fr.detect_faces(frame)
    times2.append(time.time() - t0)

avg2 = sum(times2)/len(times2)
print(f'  Avg latency: {avg2*1000:.1f} ms')
print(f'  Avg FPS: {1/avg2:.1f}')

# Face detection on real image
if bus is not None:
    faces = fr.detect_faces(bus)
    print(f'  Bus.jpg faces: {len(faces)}')

# ======== Full Pipeline Benchmark ========
print()
print('='*60)
print('Full Pipeline (YOLO26 + InsightFace) Benchmark')
print('='*60)

from src.pipeline import VisionPipeline
pipe = VisionPipeline(detection_model='yolo26n.pt', device='0')

# Warmup
for _ in range(3):
    pipe.process_frame(dummy)

times3 = []
for i in range(30):
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    t0 = time.time()
    pipe.process_frame(frame)
    times3.append(time.time() - t0)

avg3 = sum(times3)/len(times3)
print(f'  Avg latency: {avg3*1000:.1f} ms')
print(f'  Avg FPS: {1/avg3:.1f}')

if bus is not None:
    _, results = pipe.process_frame(bus)
    print(f'  Bus.jpg - Objects: {len(results[\"detections\"])}, Faces: {len(results[\"faces\"])}')

# ======== Model Status ========
print()
print('='*60)
print('Model & Learning Status')
print('='*60)
from src.model_manager import get_model_status
status = get_model_status()
for k, v in status.items():
    print(f'  {k}: {v}')
print(pipe.get_learning_stats())
"
