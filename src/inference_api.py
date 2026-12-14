"""
inference_api.py
----------------
Unified inference module for the DeepFake Sentinel web application.
Handles both image and video input with multi-face detection.
Called by app.py — NOT meant to be run directly.
"""

import os
from contextlib import contextmanager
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
from config import IMAGE_SIZE, MAX_FRAMES, THRESHOLD

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTENSIONS  = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def get_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Standard inference-time augmentation pipeline (no flipping/noise)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def load_model_for_api(weights_path: str, device: torch.device) -> DeepfakeClassifier:
    """Load and return tf_efficientnetv2_s model with saved weights."""
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = DeepfakeClassifier(pretrained=False)
    model.load_state_dict(weights)
    return model.to(device).eval()


def verdict(scores):
    if not scores:
        return dict(overall_label="INCONCLUSIVE", overall_fake_probability=None,
                    reason="No clear faces detected. Try a brighter or closer view.")
    score = float(np.mean(scores))
    return dict(overall_label="FAKE" if score >= THRESHOLD else "REAL",
                overall_fake_probability=score)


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
    if min(frame_rgb.shape[:2]) < min_face_size:
        return []
    pil_frame = Image.fromarray(frame_rgb)
    boxes, probs = mtcnn.detect(pil_frame)

    results = []
    if boxes is None:
        return results

    h, w = frame_rgb.shape[:2]

    for box, conf in zip(boxes, probs):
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
            'face_id':              len(results),
            'bbox':                 [x1, y1, x2, y2],
            'fake_probability':     fake_prob,
            'label':                'FAKE' if fake_prob >= THRESHOLD else 'REAL',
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
        text   = f"F{face['face_id']+1}: {label}  score {prob*100:.1f}%"
        # Shadow pass
        cv2.putText(annotated, text, (x1 + 1, text_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(annotated, text, (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    return annotated


def _encode_frame_b64(bgr_frame: np.ndarray, quality: int = 85, limit: int = 1800) -> str:
    """JPEG-encode a BGR frame and return a base64 string."""
    scale = limit / max(bgr_frame.shape[:2])
    if scale < 1:
        size = tuple(max(1, round(d * scale)) for d in bgr_frame.shape[1::-1])
        bgr_frame = cv2.resize(bgr_frame, size, interpolation=cv2.INTER_AREA)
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
        return {'error': 'Cannot decode this image.'}

    rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = predict_faces_in_frame(rgb, mtcnn, model, transform, device)

    annotated_bgr = _draw_faces(bgr, faces)
    frame_b64     = _encode_frame_b64(annotated_bgr)

    return dict(media_type="image", faces=faces, annotated_frame=frame_b64,
                total_faces=len(faces), **verdict([f["fake_probability"] for f in faces]))


@contextmanager
def video_capture(path):
    cap = cv2.VideoCapture(path)
    try:
        yield cap
    finally:
        cap.release()


def analyze_video(video_path, model, device, mtcnn, transform,
                  max_frames=MAX_FRAMES, max_keyframe_thumbnails=8):
    """Sample across the full duration. Detection indices are local to each frame."""
    scores, frames, previews = [], [], []
    with video_capture(video_path) as cap:
        if not cap.isOpened():
            return {"error": "Cannot decode this video."}
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else None
        count = min(total, max_frames) if total > 0 else max_frames
        indices = np.linspace(0, total - 1, count, dtype=int) if total > 0 else range(count)
        previous = -1
        for index in indices:
            index = int(index)
            if index != previous + 1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                return {"error": "Cannot seek through this video. Try converting it to MP4."}
            ok, frame = cap.read()
            if not ok:
                break
            previous = index
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = predict_faces_in_frame(rgb, mtcnn, model, transform, device)
            frame_scores = [face["fake_probability"] for face in faces]
            scores.extend(frame_scores)
            frames.append(dict(frame_idx=index, timestamp=round(index / fps, 3) if fps else None,
                               face_count=len(faces), faces=faces,
                               mean_score=float(np.mean(frame_scores)) if frame_scores else None))
            previews.append(_encode_frame_b64(_draw_faces(frame, faces), quality=72, limit=960))
    if not frames:
        return {"error": "Video contains no readable frames."}
    keys = np.linspace(0, len(frames) - 1, min(len(frames), max_keyframe_thumbnails), dtype=int)
    key_frames = [dict(sample=int(i), image=previews[i], **frames[i]) for i in keys]
    scored = [i for i, sample in enumerate(frames) if sample["mean_score"] is not None]
    peak = max(scored, key=lambda i: frames[i]["mean_score"], default=None)
    coverage_warning = None
    if scored and len(scored) * 4 < len(frames):
        coverage_warning = ("Faces appeared in fewer than 1 in 4 sampled frames. "
                            "This score reflects only those frames. Review a clearer clip.")
    return dict(media_type="video", duration_seconds=round(total / fps, 2) if fps and total > 0 else None,
                total_frames=max(total, 0), frames_analyzed=len(frames), frames=frames,
                frames_with_faces=len(scored), peak_sample=peak, coverage_warning=coverage_warning,
                total_faces_detected=len(scores), key_frames=key_frames, preview_frames=previews,
                overall_median_probability=float(np.median(scores)) if scores else None, **verdict(scores))


def analyze_file(file_path, model, device, mtcnn, transform):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return analyze_image(file_path, model, device, mtcnn, transform)
    if ext in VIDEO_EXTENSIONS:
        return analyze_video(file_path, model, device, mtcnn, transform)
    return {"error": "Unsupported media format."}
