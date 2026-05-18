"""
Offline Model Manager
======================
Ensures all model weights are cached locally for offline operation.
Pre-downloads YOLO26 and InsightFace models, disables update checks.
"""

import os
import shutil
from pathlib import Path


# Project root directory (where app.py lives)
PROJECT_ROOT = Path(__file__).parent.parent

# Local model cache directory
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
TRAINED_DIR = MODELS_DIR / "trained"

# InsightFace cache
INSIGHTFACE_DIR = Path.home() / ".insightface" / "models" / "buffalo_l"

# Training data accumulation directory
TRAINING_DATA_DIR = PROJECT_ROOT / "data" / "accumulated"
TRAINING_IMAGES_DIR = TRAINING_DATA_DIR / "images"
TRAINING_LABELS_DIR = TRAINING_DATA_DIR / "labels"


def setup_directories():
    """Create all required directories."""
    for d in [PRETRAINED_DIR, TRAINED_DIR, TRAINING_IMAGES_DIR, TRAINING_LABELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def disable_ultralytics_online():
    """Disable Ultralytics update checks and telemetry for offline mode."""
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["ULTRALYTICS_HUB"] = "0"
    
    # Also patch settings file if it exists
    settings_dir = Path.home() / ".config" / "Ultralytics"
    settings_file = settings_dir / "settings.json"
    if settings_file.exists():
        import json
        try:
            with open(settings_file) as f:
                settings = json.load(f)
            settings["sync"] = False
            settings["hub"] = False  
            with open(settings_file, "w") as f:
                json.dump(settings, f, indent=2)
        except Exception:
            pass


def get_yolo_model_path(model_name: str = "yolo26n.pt") -> str:
    """
    Get the local path to YOLO model weights.
    
    Priority:
    1. Trained model in models/trained/ (user's fine-tuned model)
    2. Pre-downloaded model in models/pretrained/
    3. Model in project root (downloaded by Ultralytics)
    4. Fall back to model_name (will trigger download on first run only)
    """
    setup_directories()
    
    # Check for user-trained model first
    trained = TRAINED_DIR / "best.pt"
    if trained.exists():
        print(f"  Using trained model: {trained}")
        return str(trained)
    
    # Check pretrained cache
    cached = PRETRAINED_DIR / model_name
    if cached.exists():
        print(f"  Using cached model: {cached}")
        return str(cached)
    
    # Check project root (where Ultralytics auto-downloads)
    root_model = PROJECT_ROOT / model_name
    if root_model.exists():
        # Copy to pretrained cache for future use
        shutil.copy2(root_model, cached)
        print(f"  Cached model to: {cached}")
        return str(cached)
    
    # First run — will download, then cache for future offline use
    print(f"  ⚠ Model not cached locally. Will download {model_name} (first run only)...")
    return model_name


def cache_yolo_after_load(model, model_name: str = "yolo26n.pt"):
    """After YOLO loads (possibly downloading), cache the weights locally."""
    setup_directories()
    cached = PRETRAINED_DIR / model_name
    if not cached.exists():
        # Find where Ultralytics put it
        root_model = PROJECT_ROOT / model_name
        if root_model.exists():
            shutil.copy2(root_model, cached)
            print(f"  ✓ Cached {model_name} for offline use")


def check_insightface_cached() -> bool:
    """Check if InsightFace buffalo_l models are cached locally."""
    required_files = ["det_10g.onnx", "w600k_r50.onnx"]
    for f in required_files:
        if not (INSIGHTFACE_DIR / f).exists():
            return False
    return True


def get_model_status() -> dict:
    """Report status of all cached models."""
    setup_directories()
    
    yolo_cached = any(PRETRAINED_DIR.glob("yolo26*.pt")) or any(PROJECT_ROOT.glob("yolo26*.pt"))
    face_cached = check_insightface_cached()
    trained_exists = (TRAINED_DIR / "best.pt").exists()
    
    return {
        "yolo_cached": yolo_cached,
        "face_cached": face_cached,
        "trained_model": trained_exists,
        "offline_ready": yolo_cached and face_cached,
        "accumulated_images": len(list(TRAINING_IMAGES_DIR.glob("*.jpg"))) if TRAINING_IMAGES_DIR.exists() else 0
    }
