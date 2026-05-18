#!/bin/bash
source ~/ml_blackwell/bin/activate
cd /mnt/c/Users/aakas/Documents/Agent/vision_pipeline

echo "=== Testing YOLO26 ==="
python -c "
from ultralytics import YOLO
print('Loading YOLO26-N...')
model = YOLO('yolo26n.pt')
print('YOLO26 class count:', len(model.names))
print('First 5 classes:', {k: v for k, v in list(model.names.items())[:5]})
print('YOLO26 loaded OK!')
"

echo ""
echo "=== Testing InsightFace ==="
python -c "
from insightface.app import FaceAnalysis
print('Loading InsightFace buffalo_l...')
app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(640, 640))
print('InsightFace loaded OK!')
print('Models:', [m.__class__.__name__ for m in app.models])
"

echo ""
echo "=== Testing Gradio ==="
python -c "
import gradio as gr
print('Gradio version:', gr.__version__)
print('Gradio import OK!')
"

echo ""
echo "=== All tests passed! ==="
