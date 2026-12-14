"""Local DeepFake Sentinel web server. Run with python app.py."""
import logging
import os
import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import torch
import uvicorn
from facenet_pytorch import MTCNN
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from config import IMAGE_SIZE, MAX_UPLOAD, MODEL_NAME, ROOT, WEIGHTS
from inference_api import (IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, analyze_file,
                           get_transforms, load_model_for_api)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
scan_lock = Lock()
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.model = state.detector = None
    state.error = None
    try:
        if not WEIGHTS.is_file():
            raise FileNotFoundError(WEIGHTS)
        model = load_model_for_api(WEIGHTS, device)
        state.transform = get_transforms()
        state.detector = MTCNN(image_size=IMAGE_SIZE, margin=20, keep_all=True,
                               post_process=False, device=device)
        state.model = model
    except FileNotFoundError:
        state.error = "Install models/best_deepfake_model.pth and restart the server."
    except Exception:
        logger.exception("Could not initialize the detector")
        state.error = "Model setup failed. Check the checkpoint and server log, then restart."
    yield
    state.model = state.detector = None


app = FastAPI(title="DeepFake Sentinel", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def api_status():
    ready = app.state.model is not None
    return dict(status="online" if ready else "unavailable", model_loaded=ready,
                weights_found=WEIGHTS.is_file(), device=str(device), model=MODEL_NAME,
                image_size=IMAGE_SIZE, error=app.state.error, max_upload_bytes=MAX_UPLOAD,
                cuda_available=device.type == "cuda",
                gpu_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "N/A")


@app.post("/api/analyze")
def api_analyze(file: UploadFile = File(...)):
    # FastAPI dispatches this synchronous handler to a worker, keeping status responsive.
    state = app.state
    if state.model is None:
        raise HTTPException(503, state.error)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise HTTPException(400, "Choose a supported image or video file.")
    if not file.size:
        raise HTTPException(422, "This file is empty.")
    if file.size > MAX_UPLOAD:
        raise HTTPException(413, "Choose a file up to 200 MiB.")
    if not scan_lock.acquire(blocking=False):
        raise HTTPException(409, "Another scan is running. Please retry when it finishes.")
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ("upload" + ext)
            with path.open("wb") as target:
                shutil.copyfileobj(file.file, target)
            result = analyze_file(str(path), state.model, device, state.detector, state.transform)
    except Exception:
        logger.exception("Scan failed")
        raise HTTPException(500, "Scan failed. Try another file or check the server log.")
    finally:
        scan_lock.release()
    if "error" in result:
        raise HTTPException(422, result["error"])
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
