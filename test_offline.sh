#!/bin/bash
source ~/ml_blackwell/bin/activate
cd /home/aakash/AI_Lab/Project/Iris/vision_pipeline

echo "=== Testing Offline Startup ==="
# Set offline mode
export YOLO_OFFLINE=1

python -c "
import os
os.environ['YOLO_OFFLINE'] = '1'
from src.model_manager import get_model_status, disable_ultralytics_online
disable_ultralytics_online()
status = get_model_status()
print('Model status:', status)
assert status['offline_ready'], 'NOT OFFLINE READY!'
print('OK: Offline ready!')

from src.detector import ObjectDetector
print('Loading YOLO26 (offline)...')
det = ObjectDetector('yolo26n.pt')
print('OK: YOLO26 loaded offline!')

from src.continuous_learner import ContinuousLearner
cl = ContinuousLearner()
print('OK: Continuous learner initialized!')
print('Accumulated images:', cl.get_accumulated_count())
print()
print('=== ALL TESTS PASSED ===')
"
