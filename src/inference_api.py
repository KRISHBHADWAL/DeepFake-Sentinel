"""
inference_api.py
----------------
Unified inference module for the DeepFake Sentinel web application.
Handles both image and video input with multi-face detection.
Called by app.py — NOT meant to be run directly.
"""

import os
import uuid
import cv2
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import albumentations as A
from albumentations.pytorch import ToTensorV2
import base64
import sys

# Add src/ to path so model.py can be imported when called from project root
sys.path.insert(0, os.path.dirname(__file__))
from model import DeepfakeClassifier

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTENSIONS  = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def get_transforms(image_size: int = 300) -> A.Compose:
    """Standard inference-time augmentation pipeline (no flipping/noise)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def load_model_for_api(weights_path: str, device: torch.device) -> DeepfakeClassifier:
    """Load and return tf_efficientnetv2_s model with saved weights."""
    model = DeepfakeClassifier(model_name='tf_efficientnetv2_s', pretrained=False, num_classes=1)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"[API] Model weights loaded from: {weights_path}")
    else:
        print(f"[API] WARNING: Weights not found at {weights_path}. Using random weights.")
    model.to(device)
    model.eval()
    return model


# ─────────────────────────────────────────────
# CORE FACE PREDICTION
# ─────────────────────────────────────────────

def predict_faces_in_frame(
    frame_rgb: np.ndarray,
    mtcnn: MTCNN,
    model: DeepfakeClassifier,
    transform: A.Compose,
    device: torch.device,
    min_face_confidence: float = 0.85,
    min_face_size: int = 30
) -> list:
    """
    Detect ALL faces in a single RGB frame and predict fake probability for each.

    Returns a list of dicts:
        { face_id, bbox, fake_probability, label, detection_confidence }
    """
    pil_frame = Image.fromarray(frame_rgb)
    boxes, probs = mtcnn.detect(pil_frame)

    results = []
    if boxes is None:
        return results

    h, w = frame_rgb.shape[:2]

    for i, (box, conf) in enumerate(zip(boxes, probs)):
        if conf is None or float(conf) < min_face_confidence:
            continue

        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        # Clamp to frame boundaries
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if (x2 - x1) < min_face_size or (y2 - y1) < min_face_size:
            continue

        face_crop = frame_rgb[y1:y2, x1:x2]
        augmented  = transform(image=face_crop)
        face_tensor = augmented['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            logit     = model(face_tensor)
            fake_prob = torch.sigmoid(logit).item()

        results.append({
            'face_id':              i,
            'bbox':                 [x1, y1, x2, y2],
            'fake_probability':     round(fake_prob, 4),
            'label':                'FAKE' if fake_prob >= 0.5 else 'REAL',
            'detection_confidence': round(float(conf), 4),
        })

    return results


# ─────────────────────────────────────────────
# ANNOTATE FRAME
# ─────────────────────────────────────────────

def _draw_faces(bgr_frame: np.ndarray, faces: list) -> np.ndarray:
    """Draw labeled bounding boxes onto a BGR frame copy."""
    annotated = bgr_frame.copy()
    for face in faces:
        x1, y1, x2, y2 = face['bbox']
        label     = face['label']
        prob      = face['fake_probability']
        is_fake   = label == 'FAKE'
        color     = (0, 0, 255) if is_fake else (0, 220, 0)      # BGR: red / green
        accent    = (0, 200, 255) if not is_fake else (80, 0, 200)

        # Thicker rectangle
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        # Corner tick marks for HUD feel
        tick = 10
        cv2.line(annotated, (x1, y1), (x1 + tick, y1), accent, 2)
        cv2.line(annotated, (x1, y1), (x1, y1 + tick), accent, 2)
        cv2.line(annotated, (x2, y1), (x2 - tick, y1), accent, 2)
        cv2.line(annotated, (x2, y1), (x2, y1 + tick), accent, 2)
        cv2.line(annotated, (x1, y2), (x1 + tick, y2), accent, 2)
        cv2.line(annotated, (x1, y2), (x1, y2 - tick), accent, 2)
        cv2.line(annotated, (x2, y2), (x2 - tick, y2), accent, 2)
        cv2.line(annotated, (x2, y2), (x2, y2 - tick), accent, 2)

        text_y = max(y1 - 10, 18)
        text   = f"F{face['face_id']+1}: {label}  {prob*100:.1f}%"
        # Shadow pass
        cv2.putText(annotated, text, (x1 + 1, text_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(annotated, text, (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    return annotated


def _encode_frame_b64(bgr_frame: np.ndarray, quality: int = 80) -> str:
    """JPEG-encode a BGR frame and return a base64 string."""
    _, buf = cv2.imencode('.jpg', bgr_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode('utf-8')


# ─────────────────────────────────────────────
# IMAGE ANALYSIS
# ─────────────────────────────────────────────

def analyze_image(
    image_path: str,
    model: DeepfakeClassifier,
    device: torch.device,
    mtcnn: MTCNN,
    transform: A.Compose
) -> dict:
    """
    Analyze a single image for deepfake faces.

    Returns JSON-serialisable dict with:
        media_type, faces, overall_fake_probability, overall_label,
        annotated_frame (base64), total_faces
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        return {'error': f'Cannot read image: {image_path}'}

    rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = predict_faces_in_frame(rgb, mtcnn, model, transform, device)

    annotated_bgr = _draw_faces(bgr, faces)
    frame_b64     = _encode_frame_b64(annotated_bgr)

    if faces:
        overall_prob = float(np.mean([f['fake_probability'] for f in faces]))
    else:
        # No face detected — run whole-image inference as fallback
        aug = transform(image=rgb)
        t   = aug['image'].unsqueeze(0).to(device)
        with torch.no_grad():
            overall_prob = torch.sigmoid(model(t)).item()

    return {
        'media_type':              'image',
        'faces':                   faces,
        'overall_fake_probability': round(overall_prob, 4),
        'overall_label':           'FAKE' if overall_prob >= 0.5 else 'REAL',
        'annotated_frame':         frame_b64,
        'total_faces':             len(faces),
    }


# ─────────────────────────────────────────────
# VIDEO ANALYSIS
# ─────────────────────────────────────────────

def analyze_video(
    video_path: str,
    model: DeepfakeClassifier,
    device: torch.device,
    mtcnn: MTCNN,
    transform: A.Compose,
    max_frames: int = 64,
    max_keyframe_thumbnails: int = 8,
    preview_dir: str = None
) -> dict:
    """
    Temporally sample a video, detect faces per frame, return aggregated statistics.

    max_frames controls accuracy vs speed:
        16  → fast (~2s),    lower accuracy, suitable for previews
        32  → balanced (~5s), good accuracy for short clips
        64  → recommended (~10s), strong accuracy (our default)
        128 → thorough (~20s), diminishing returns beyond this
        256 → exhaustive, mostly useful for forensic-grade analysis

    Returns JSON-serialisable dict with:
        media_type, duration_seconds, total_frames, frames_analyzed,
        overall_fake_probability, overall_label, face_summaries,
        key_frames (list of base64 thumbnails), total_faces_detected,
        preview_frames (list of base64 annotated frames for JS player)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {'error': f'Cannot open video: {video_path}'}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration     = total_frames / fps

    frame_interval = max(1, total_frames // max_frames)

    # face_id → list of per-frame probabilities
    face_track: dict[int, list] = {}

    key_frames     : list = []
    preview_frames : list = []   # all annotated frames as base64 (for JS player)
    all_probs      : list = []
    frame_idx          = 0
    frames_analyzed    = 0
    thumb_interval     = max(1, max_frames // max_keyframe_thumbnails)

    while cap.isOpened() and frames_analyzed < max_frames:
        ret, bgr_frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            faces     = predict_faces_in_frame(rgb_frame, mtcnn, model, transform, device)

            for face in faces:
                fid = face['face_id']
                face_track.setdefault(fid, []).append(face['fake_probability'])
                all_probs.append(face['fake_probability'])

            # Annotate frame with HUD bounding boxes
            annotated = _draw_faces(bgr_frame, faces)

            # Collect annotated frame for preview player (compressed)
            preview_frames.append(_encode_frame_b64(annotated, quality=55))

            # Save higher-quality thumbnail at intervals
            if frames_analyzed % thumb_interval == 0:
                key_frames.append({
                    'frame_idx':  frame_idx,
                    'timestamp':  round(frame_idx / fps, 1),
                    'image':      _encode_frame_b64(annotated, quality=65),
                    'face_count': len(faces),
                })

            frames_analyzed += 1

        frame_idx += 1

    cap.release()

    # Per-face aggregate summaries
    face_summaries = []
    for fid, probs in face_track.items():
        avg = float(np.mean(probs))
        face_summaries.append({
            'face_id':              fid,
            'avg_fake_probability': round(avg, 4),
            'label':                'FAKE' if avg >= 0.5 else 'REAL',
            'frames_seen':          len(probs),
        })

    overall_mean   = float(np.mean(all_probs)) if all_probs else 0.5
    overall_median = float(np.median(all_probs)) if all_probs else 0.5
    overall_prob   = overall_mean

    return {
        'media_type':               'video',
        'duration_seconds':         round(duration, 1),
        'total_frames':             total_frames,
        'frames_analyzed':          frames_analyzed,
        'overall_fake_probability': round(overall_prob, 4),
        'overall_median_probability': round(overall_median, 4),
        'overall_label':            'FAKE' if overall_prob >= 0.5 else 'REAL',
        'face_summaries':           face_summaries,
        'key_frames':               key_frames[:max_keyframe_thumbnails],
        'preview_frames':           preview_frames,
        'total_faces_detected':     len(face_summaries),
    }


# ─────────────────────────────────────────────
# UNIFIED DISPATCHER
# ─────────────────────────────────────────────

def analyze_file(
    file_path: str,
    model: DeepfakeClassifier,
    device: torch.device,
    mtcnn: MTCNN,
    transform: A.Compose,
    preview_dir: str = None
) -> dict:
    """Route file to image or video analyser based on extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return analyze_image(file_path, model, device, mtcnn, transform)
    elif ext in VIDEO_EXTENSIONS:
        return analyze_video(file_path, model, device, mtcnn, transform, preview_dir=preview_dir)
    else:
        return {'error': f'Unsupported file extension: {ext}'}
