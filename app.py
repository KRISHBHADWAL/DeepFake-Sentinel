"""
app.py
------
DeepFake Sentinel — FastAPI Web Application Backend

Run from the project root directory with the 'deepfake' conda environment:
    conda activate deepfake
    python app.py

Then open http://127.0.0.1:8000 in your browser.
"""

import os
import sys
import glob
import shutil
import tempfile
import torch
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ─── Resolve paths ───────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
SRC_DIR       = os.path.join(BASE_DIR, 'src')
STATIC_DIR    = os.path.join(BASE_DIR, 'static')
PREVIEW_DIR   = os.path.join(STATIC_DIR, 'previews')
WEIGHTS_PATH  = os.path.join(BASE_DIR, 'models', 'best_deepfake_model.pth')

sys.path.insert(0, SRC_DIR)

from inference_api import (
    load_model_for_api, analyze_file, get_transforms,
    IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
)
from facenet_pytorch import MTCNN

# ─── Global state ────────────────────────────────────────────────────────────
device    : torch.device           = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
_model                             = None
_mtcnn    : MTCNN | None           = None
_transform                         = None


# ─── Lifespan (replaces deprecated on_event) ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _mtcnn, _transform
    print(f"[BOOT] Device: {device}")

    _transform = get_transforms(image_size=224)

    # MTCNN — keep_all=True so we detect every face in the frame
    _mtcnn = MTCNN(
        image_size   = 224,
        margin       = 20,
        keep_all     = True,
        post_process = False,
        device       = device,
    )

    _model = load_model_for_api(WEIGHTS_PATH, device)

    # Clean old preview videos on startup
    _cleanup_previews()

    print("[BOOT] DeepFake Sentinel ready.")
    yield  # App is running
    # Shutdown: clean previews
    _cleanup_previews()


def _cleanup_previews():
    """Remove old preview videos from static/previews/."""
    if os.path.exists(PREVIEW_DIR):
        for f in glob.glob(os.path.join(PREVIEW_DIR, 'preview_*.mp4')):
            try:
                os.unlink(f)
            except OSError:
                pass


# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       ="DeepFake Sentinel API",
    description ="Cybersecurity-grade deepfake detection using EfficientNet-B4 + MTCNN",
    version     ="1.0.0",
    lifespan    = lifespan,
)

# Serve static files (CSS/JS assets + preview videos)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the main cybersecurity-themed frontend."""
    index_path = os.path.join(STATIC_DIR, 'index.html')
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="UI not found. Ensure static/index.html exists.")
    with open(index_path, 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read())


@app.get("/api/status")
async def api_status():
    """Health-check endpoint polled by the frontend on page load."""
    return JSONResponse({
        "status":        "online",
        "device":        str(device),
        "model_loaded":  _model is not None,
        "weights_found": os.path.exists(WEIGHTS_PATH),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name":      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    })


@app.post("/api/analyze")
async def api_analyze(file: UploadFile = File(...)):
    """
    Accept an image or video upload, run deepfake detection, return JSON.

    Response keys:
        media_type, overall_label, overall_fake_probability,
        total_faces / total_faces_detected, faces / face_summaries,
        annotated_frame (base64, image only), key_frames (video only),
        frames_analyzed (video only), duration_seconds (video only),
        preview_video (filename, video only)
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Try again in a moment.")

    ext = os.path.splitext(file.filename or '')[1].lower()
    allowed = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}"
        )

    # Write upload to a temporary file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    try:
        result = analyze_file(
            tmp_path, _model, device, _mtcnn, _transform,
            preview_dir=PREVIEW_DIR
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if 'error' in result:
        raise HTTPException(status_code=422, detail=result['error'])

    return JSONResponse(content=result)


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  DEEPFAKE SENTINEL — Starting on http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
