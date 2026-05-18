#!/bin/bash
source ~/ml_blackwell/bin/activate
python -c "
import torch, ultralytics, insightface, gradio, cv2, numpy, onnxruntime
print('=== All Libraries OK ===')
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
print('Ultralytics:', ultralytics.__version__)
print('InsightFace:', insightface.__version__)
print('Gradio:', gradio.__version__)
print('OpenCV:', cv2.__version__)
print('NumPy:', numpy.__version__)
print('ONNX Runtime:', onnxruntime.__version__)
"
