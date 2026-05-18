#!/bin/bash
# ============================================
#  Launch Vision Pipeline (WSL Ubuntu)
#  Activate env → run Gradio app (OFFLINE)
# ============================================

source ~/ml_blackwell/bin/activate
cd /home/aakash/AI_Lab/Project/Iris/vision_pipeline

echo ""
echo "╔════════════════════════════════════════════╗"
echo "║   Vision Pipeline - YOLO26 + InsightFace   ║"
echo "║   RTX 5050 · Offline Mode · Auto-Learning  ║"
echo "╚════════════════════════════════════════════╝"
echo ""

python app.py
