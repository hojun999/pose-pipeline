"""
FastAPI server: real-time video upload -> pose + depth extraction.

Endpoints:
    POST /sessions              — create a new inference session
    DELETE /sessions/{id}       — destroy session and release KV cache
    GET  /sessions/{id}         — session status
    POST /sessions/{id}/infer   — upload video/images, get poses + depth
"""

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from lingbot_map.utils.load_fn import load_and_preprocess_images
from server.inference_worker import InferenceWorker

app = FastAPI(title="Pose Pipeline", version="0.1.0")
worker = InferenceWorker.get_instance()


# ------------------------------------------------------------------
# Startup
# ------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    worker.load_model()


# ------------------------------------------------------------------
# Session endpoints
# ------------------------------------------------------------------

@app.post("/sessions", status_code=201)
async def create_session():
    sid = worker.create_session()
    return {"session_id": sid}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    if not worker.session_exists(session_id):
        raise HTTPException(404, "Session not found")
    state = worker._sessions[session_id]
    return {"session_id": session_id, "frame_count": state.frame_count}


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str):
    if not worker.session_exists(session_id):
        raise HTTPException(404, "Session not found")
    await worker.reset_session(session_id)


# ------------------------------------------------------------------
# Inference endpoint
# ------------------------------------------------------------------

@app.post("/sessions/{session_id}/infer")
async def infer(
    session_id: str,
    file: UploadFile = File(...),
    fps: float = 10.0,
    image_size: int = 518,
):
    """
    Upload a video file or a zip of images.
    Returns camera poses, intrinsics, depth maps, and point clouds.

    Args:
        file:       video (mp4/mov/avi) or image (jpg/png)
        fps:        target sampling rate for video input
        image_size: longest edge for canonical crop (default 518)
    """
    if not worker.session_exists(session_id):
        raise HTTPException(404, "Session not found")

    suffix = Path(file.filename).suffix.lower()
    raw = await file.read()

    if suffix in {".jpg", ".jpeg", ".png"}:
        images = _load_single_image(raw, image_size)
    elif suffix in {".mp4", ".mov", ".avi", ".mkv"}:
        images = _load_video(raw, fps, image_size)
    else:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    if images is None or images.shape[0] == 0:
        raise HTTPException(422, "No frames could be extracted from the file")

    result = await worker.infer(session_id, images)
    return JSONResponse(result)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _load_single_image(raw: bytes, image_size: int) -> torch.Tensor:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _preprocess_frames([rgb], image_size)


def _load_video(raw: bytes, fps: float, image_size: int) -> torch.Tensor:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))

    frames, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    Path(tmp_path).unlink(missing_ok=True)

    return _preprocess_frames(frames, image_size)


def _preprocess_frames(frames: list, image_size: int) -> torch.Tensor:
    """Resize and normalize frames to float32 tensor (N, 3, H, W)."""
    resized = []
    for f in frames:
        h, w = f.shape[:2]
        scale = image_size / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        # Align to multiple of 14 (ViT patch size)
        nh = (nh // 14) * 14
        nw = (nw // 14) * 14
        r = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        resized.append(r)

    tensors = [
        torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
        for f in resized
    ]
    # Pad to same spatial size for batching
    H = max(t.shape[1] for t in tensors)
    W = max(t.shape[2] for t in tensors)
    padded = [
        torch.nn.functional.pad(t, (0, W - t.shape[2], 0, H - t.shape[1]))
        for t in tensors
    ]
    return torch.stack(padded)
