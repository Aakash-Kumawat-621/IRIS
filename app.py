"""
Vision Pipeline — Gradio Web Application
==========================================
Three-mode interface for object detection + face recognition:
  Tab 1: 📷 Live Webcam (real-time streaming)
  Tab 2: 🖼️ Upload Photo (image inference)
  Tab 3: 🎬 Upload Video (batch video processing)
  Sidebar: Face Enrollment

Models used:
  - YOLO26-N (Ultralytics, Jan 2026) for object detection
  - SCRFD-34GF + ResNet50/ArcFace (InsightFace buffalo_l) for face recognition
"""

import os
import sys
import cv2
import time
import tempfile
import numpy as np
import gradio as gr
from pathlib import Path

# Add parent to path
sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import VisionPipeline


# =============================================================================
# Global Pipeline Instance
# =============================================================================

pipeline = None


def get_pipeline():
    """Lazy-load the pipeline on first use."""
    global pipeline
    if pipeline is None:
        print("\n" + "=" * 60)
        print("  Initializing Vision Pipeline")
        print("  YOLO26-N + SCRFD-34GF + ArcFace")
        print("=" * 60)
        pipeline = VisionPipeline(
            detection_model="yolo26n.pt",
            face_model_pack="buffalo_l",
            detection_conf=0.5,
            face_threshold=0.45,
            device="0",
            enable_detection=True,
            enable_face=True
        )
        print("=" * 60)
        print("  ✓ Pipeline ready!")
        print("=" * 60 + "\n")
    return pipeline


# =============================================================================
# Tab 1: Live Webcam
# =============================================================================

def process_webcam_frame(frame):
    """Process a single webcam frame."""
    if frame is None:
        return None
    
    pipe = get_pipeline()
    pipe._current_source = "webcam"
    
    # Gradio webcam gives RGB, convert to BGR for OpenCV/InsightFace
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    annotated_bgr, results = pipe.process_frame(frame_bgr)
    
    # Convert back to RGB for Gradio display
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb


# =============================================================================
# Tab 2: Upload Photo
# =============================================================================

def process_photo(image, det_conf, face_threshold):
    """Process an uploaded photo."""
    if image is None:
        return None, "No image uploaded"
    
    pipe = get_pipeline()
    pipe._current_source = "photo"
    
    # Update thresholds
    pipe.detector.conf = det_conf
    pipe.face_recognizer.threshold = face_threshold
    
    # Convert RGB to BGR
    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    annotated_bgr, results = pipe.process_frame(frame_bgr)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    
    # Format results text
    lines = []
    lines.append(f"📊 Processing Time: {1000/results['fps']:.0f}ms")
    lines.append("")
    
    if results["detections"]:
        lines.append(f"🔍 Objects Detected: {len(results['detections'])}")
        for d in results["detections"]:
            lines.append(f"  • {d['class_name']}: {d['confidence']:.0%}")
    else:
        lines.append("🔍 No objects detected")
    
    lines.append("")
    
    if results["faces"]:
        lines.append(f"👤 Faces Found: {len(results['faces'])}")
        for f in results["faces"]:
            name = f["name"]
            sim = f["similarity"]
            age = f.get("age", "?")
            gender = f.get("gender", "?")
            lines.append(f"  • {name} (similarity: {sim:.0%}, age: {age}, gender: {gender})")
    else:
        lines.append("👤 No faces detected")
    
    return annotated_rgb, "\n".join(lines)


# =============================================================================
# Tab 3: Upload Video
# =============================================================================

def process_video(video_path, det_conf, face_threshold, progress=gr.Progress()):
    """Process an uploaded video file."""
    if video_path is None:
        return None, "No video uploaded"
    
    pipe = get_pipeline()
    pipe._current_source = "video"
    pipe.detector.conf = det_conf
    pipe.face_recognizer.threshold = face_threshold
    
    # Create output path
    output_path = os.path.join(tempfile.gettempdir(), "vision_output.mp4")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open video file"
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Use H264 codec for browser compatibility
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    total_detections = 0
    total_faces = 0
    start_time = time.time()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            annotated, results = pipe.process_frame(frame)
            writer.write(annotated)
            
            total_detections += len(results["detections"])
            total_faces += len(results["faces"])
            frame_idx += 1
            
            # Update progress
            if total_frames > 0:
                progress(frame_idx / total_frames,
                        desc=f"Processing frame {frame_idx}/{total_frames}")
    finally:
        cap.release()
        writer.release()
    
    elapsed = time.time() - start_time
    avg_fps = frame_idx / elapsed if elapsed > 0 else 0
    
    summary = (
        f"✅ Video processed successfully!\n\n"
        f"📊 Stats:\n"
        f"  • Frames: {frame_idx}\n"
        f"  • Processing time: {elapsed:.1f}s\n"
        f"  • Average FPS: {avg_fps:.1f}\n"
        f"  • Total object detections: {total_detections}\n"
        f"  • Total face detections: {total_faces}\n"
    )
    
    return output_path, summary


# =============================================================================
# Face Enrollment
# =============================================================================

def enroll_face(name, image):
    """Enroll a new face into the database."""
    if not name or not name.strip():
        return "❌ Please enter a name", get_enrolled_list()
    if image is None:
        return "❌ Please upload a photo", get_enrolled_list()
    
    pipe = get_pipeline()
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    success = pipe.enroll_face(name.strip(), image_bgr)
    
    if success:
        return f"✅ Enrolled '{name.strip()}' successfully!", get_enrolled_list()
    else:
        return f"❌ No face found in the image for '{name.strip()}'", get_enrolled_list()


def remove_face(name):
    """Remove a face from the database."""
    if not name or not name.strip():
        return "❌ Please enter a name", get_enrolled_list()
    
    pipe = get_pipeline()
    success = pipe.remove_face(name.strip())
    
    if success:
        return f"✅ Removed '{name.strip()}'", get_enrolled_list()
    else:
        return f"❌ '{name.strip()}' not found in database", get_enrolled_list()


def get_enrolled_list():
    """Get formatted list of enrolled faces."""
    pipe = get_pipeline()
    names = pipe.get_enrolled_names()
    if not names:
        return "No faces enrolled yet"
    return "\n".join(f"👤 {name}" for name in sorted(names))


def get_learning_stats():
    """Get continuous learning statistics."""
    pipe = get_pipeline()
    return pipe.get_learning_stats()


def retrain_model(epochs):
    """Retrain the model on accumulated data."""
    pipe = get_pipeline()
    result = pipe.retrain_on_accumulated(epochs=int(epochs))
    stats = pipe.get_learning_stats()
    return result, stats


# =============================================================================
# Build Gradio UI
# =============================================================================

def create_app():
    """Create the Gradio web application."""
    
    # Custom CSS for premium look
    custom_css = """
    .gradio-container {
        max-width: 1200px !important;
    }
    .tab-nav button {
        font-size: 1.1em !important;
        padding: 12px 20px !important;
    }
    """
    
    with gr.Blocks(
        title="Vision Pipeline — YOLO26 + Face Recognition",
    ) as app:
        
        # Header
        gr.Markdown("""
        # 🔮 Vision Pipeline
        ### YOLO26 Object Detection + SCRFD-34GF Face Recognition
        
        **Models:** YOLO26-N (80 COCO classes) · SCRFD-34GF + ArcFace (face detection + recognition)  
        **Hardware:** RTX 5050 Laptop GPU · FP16 Inference
        """)
        
        with gr.Tabs() as tabs:
            
            # ============== Tab 1: Live Webcam ==============
            with gr.TabItem("📷 Live Webcam", id=0):
                gr.Markdown("Stream from your laptop webcam with real-time detection and face recognition.")
                
                webcam_input = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    label="Webcam Feed",
                )
                webcam_output = gr.Image(label="Detection Output")
                
                webcam_input.stream(
                    fn=process_webcam_frame,
                    inputs=[webcam_input],
                    outputs=[webcam_output],
                    stream_every=0.05  # ~20 FPS target for streaming UI
                )
            
            # ============== Tab 2: Upload Photo ==============
            with gr.TabItem("🖼️ Upload Photo", id=1):
                gr.Markdown("Upload an image to detect objects and recognize faces.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        photo_input = gr.Image(
                            label="Upload Image",
                            type="numpy",
                            sources=["upload", "clipboard"]
                        )
                        with gr.Row():
                            photo_det_conf = gr.Slider(
                                0.1, 1.0, value=0.5, step=0.05,
                                label="Detection Confidence"
                            )
                            photo_face_thresh = gr.Slider(
                                0.1, 1.0, value=0.45, step=0.05,
                                label="Face Recognition Threshold"
                            )
                        photo_btn = gr.Button("🔍 Analyze", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        photo_output = gr.Image(label="Results")
                        photo_results = gr.Textbox(
                            label="Detection Details",
                            lines=10,
                            interactive=False
                        )
                
                photo_btn.click(
                    fn=process_photo,
                    inputs=[photo_input, photo_det_conf, photo_face_thresh],
                    outputs=[photo_output, photo_results]
                )
            
            # ============== Tab 3: Upload Video ==============
            with gr.TabItem("🎬 Upload Video", id=2):
                gr.Markdown("Upload a video file to process frame by frame with detection and recognition.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Upload Video")
                        with gr.Row():
                            video_det_conf = gr.Slider(
                                0.1, 1.0, value=0.5, step=0.05,
                                label="Detection Confidence"
                            )
                            video_face_thresh = gr.Slider(
                                0.1, 1.0, value=0.45, step=0.05,
                                label="Face Recognition Threshold"
                            )
                        video_btn = gr.Button("🎬 Process Video", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        video_output = gr.Video(label="Processed Video")
                        video_results = gr.Textbox(
                            label="Processing Summary",
                            lines=8,
                            interactive=False
                        )
                
                video_btn.click(
                    fn=process_video,
                    inputs=[video_input, video_det_conf, video_face_thresh],
                    outputs=[video_output, video_results]
                )
        
        # ============== Face Enrollment Accordion ==============
        with gr.Accordion("👤 Face Enrollment", open=False):
            gr.Markdown("Enroll faces to enable recognition. Upload a clear photo showing one face.")
            
            with gr.Row():
                with gr.Column(scale=1):
                    enroll_name = gr.Textbox(
                        label="Person Name",
                        placeholder="Enter name..."
                    )
                    enroll_image = gr.Image(
                        label="Face Photo",
                        type="numpy",
                        sources=["upload", "webcam"]
                    )
                    with gr.Row():
                        enroll_btn = gr.Button("✅ Enroll Face", variant="primary")
                        remove_btn = gr.Button("❌ Remove Face", variant="stop")
                
                with gr.Column(scale=1):
                    enroll_status = gr.Textbox(
                        label="Status",
                        interactive=False
                    )
                    enrolled_list = gr.Textbox(
                        label="Enrolled Faces",
                        lines=8,
                        interactive=False,
                        value="No faces enrolled yet"
                    )
            
            enroll_btn.click(
                fn=enroll_face,
                inputs=[enroll_name, enroll_image],
                outputs=[enroll_status, enrolled_list]
            )
            remove_btn.click(
                fn=remove_face,
                inputs=[enroll_name],
                outputs=[enroll_status, enrolled_list]
            )
        
        # ============== Continuous Learning Accordion ==============
        with gr.Accordion("🧠 Continuous Learning", open=False):
            gr.Markdown("""
            The pipeline **automatically learns** from every photo and video you process:
            - **Object Detection**: High-confidence detections are saved as training data
            - **Face Recognition**: Embeddings improve with each recognized sighting
            
            When enough data accumulates, click **Retrain** to fine-tune the model.
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    retrain_epochs = gr.Slider(
                        5, 50, value=10, step=5,
                        label="Training Epochs (keep low for incremental)"
                    )
                    retrain_btn = gr.Button("🔄 Retrain Model", variant="primary")
                    refresh_stats_btn = gr.Button("📊 Refresh Stats")
                
                with gr.Column(scale=1):
                    retrain_status = gr.Textbox(
                        label="Retrain Status",
                        interactive=False
                    )
                    learning_stats = gr.Textbox(
                        label="Learning Statistics",
                        lines=10,
                        interactive=False,
                        value="Click 'Refresh Stats' to see current stats"
                    )
            
            retrain_btn.click(
                fn=retrain_model,
                inputs=[retrain_epochs],
                outputs=[retrain_status, learning_stats]
            )
            refresh_stats_btn.click(
                fn=get_learning_stats,
                outputs=[learning_stats]
            )
        
        # Footer
        gr.Markdown("""
        ---
        <center>
        <small>
        Powered by <b>YOLO26</b> (Ultralytics) · <b>SCRFD-34GF</b> + <b>ArcFace</b> (InsightFace) · 
        Continuous Learning · Offline Mode
        </small>
        </center>
        """)
    
    return app


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    app = create_app()
    app.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="blue",
        ),
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )
