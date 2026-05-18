#!/bin/bash
source ~/ml_blackwell/bin/activate
cd /home/aakash/AI_Lab/Project/Iris/vision_pipeline

python -c "
from src.pipeline import VisionPipeline
from src.continuous_learner import ContinuousLearner
from src.model_manager import get_model_status
print('All imports OK!')
print('Model status:', get_model_status())
"
