"""
Face Enrollment Utility
========================
Enroll faces into the recognition database from images or a directory.
"""

import os
import cv2
import argparse
from pathlib import Path
from .face_recognizer import FaceRecognizer


def enroll_from_directory(
    face_dir: str,
    model_pack: str = "buffalo_l",
    ctx_id: int = 0
):
    """
    Enroll faces from a directory structure:
    
    face_dir/
      person_name_1/
        img1.jpg
        img2.jpg
      person_name_2/
        img1.jpg
    """
    recognizer = FaceRecognizer(model_pack=model_pack, ctx_id=ctx_id)

    face_dir = Path(face_dir)
    if not face_dir.exists():
        print(f"Directory not found: {face_dir}")
        return

    for person_dir in sorted(face_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        
        name = person_dir.name
        print(f"\nEnrolling: {name}")
        
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                continue
            
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"  ✗ Could not load: {img_path.name}")
                continue
            
            success = recognizer.enroll_face(name, image)
            if success:
                print(f"  ✓ Enrolled from: {img_path.name}")
            else:
                print(f"  ✗ No face found: {img_path.name}")

    print(f"\n{'='*40}")
    print(f"Enrolled {len(recognizer.get_enrolled_names())} people:")
    for name in recognizer.get_enrolled_names():
        count = len(recognizer.face_db[name])
        print(f"  • {name}: {count} embedding(s)")


def enroll_single(
    name: str,
    image_path: str,
    model_pack: str = "buffalo_l",
    ctx_id: int = 0
):
    """Enroll a single face from an image."""
    recognizer = FaceRecognizer(model_pack=model_pack, ctx_id=ctx_id)
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load image: {image_path}")
        return False
    
    success = recognizer.enroll_face(name, image)
    if success:
        print(f"✓ Successfully enrolled '{name}'")
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Enrollment Utility")
    parser.add_argument("--mode", choices=["dir", "single"], default="dir")
    parser.add_argument("--path", required=True, help="Directory or image path")
    parser.add_argument("--name", default=None, help="Person name (for single mode)")
    parser.add_argument("--device", type=int, default=0, help="GPU device ID (-1 for CPU)")
    args = parser.parse_args()

    if args.mode == "dir":
        enroll_from_directory(args.path, ctx_id=args.device)
    elif args.mode == "single":
        if not args.name:
            print("--name is required for single enrollment")
        else:
            enroll_single(args.name, args.path, ctx_id=args.device)
