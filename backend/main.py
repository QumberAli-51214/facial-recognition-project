import io
import os
import tempfile
import time
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.recognizer import Recognizer, Tracker
from src.config import ROOT

FRONTEND = ROOT / "frontend"
IMAGE_LIMIT = 10 * 1024 * 1024
VIDEO_LIMIT = 200 * 1024 * 1024
MAX_PROCESSED_FRAMES = 3000
settings = {"frame_stride": max(2, min(4, int(os.getenv("FACE_FRAME_STRIDE", "3"))))}
recognizer: Recognizer | None = None


@asynccontextmanager
async def lifespan(app):
    global recognizer
    recognizer = Recognizer() 
    yield


app = FastAPI(title="Face Recognition API", version="2.0", lifespan=lifespan)


def same_origin(headers):
    origin = headers.get("origin")
    return not origin or urlsplit(origin).netloc == headers.get("host")


@app.middleware("http")
async def protect(request, call_next):
    if not same_origin(request.headers):
        return JSONResponse({"detail": "Cross-origin requests are not allowed"}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def decode_image(content):
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("too large")
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except Exception:
        raise HTTPException(400, "This file is not a readable image (use JPG or PNG)") from None


async def read_upload(file, limit):
    content = await file.read(limit + 1)
    if not content:
        raise HTTPException(400, "The file is empty")
    if len(content) > limit:
        raise HTTPException(413, f"The file is larger than {limit // (1024 * 1024)} MB")
    return content


@app.get("/")
def home():
    return FileResponse(FRONTEND / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": recognizer is not None, "people": len(recognizer.gallery.people)}


class Settings(BaseModel):
    frame_stride: int = Field(ge=2, le=4)
    threshold: float = Field(gt=0, lt=2)


@app.get("/settings")
def get_settings():
    return {**settings, "threshold": recognizer.threshold, "method": recognizer.method}


@app.post("/settings")
def set_settings(new: Settings):
    settings["frame_stride"] = new.frame_stride
    recognizer.threshold = new.threshold
    return get_settings()


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    content = await read_upload(file, IMAGE_LIMIT)

    def work():
        start = time.perf_counter()
        image = decode_image(content)
        results = recognizer.recognize(image)
        return {"width": image.shape[1], "height": image.shape[0], "faces_detected": len(results),
                "results": results, "latency_ms": round((time.perf_counter() - start) * 1000, 1)}

    return await run_in_threadpool(work)


def process_video(path, stride):
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise HTTPException(400, "This video format could not be opened (use MP4, AVI or WebM)")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and 1 <= fps <= 240 else 25.0
        tracker, frames, index, width, height = Tracker(recognizer), [], 0, 0, 0
        start = time.perf_counter()
        while True:
            if not capture.grab():
                break
            if index % stride == 0:           # run the model on every Nth frame only
                ok, frame = capture.retrieve()
                if ok:
                    height, width = frame.shape[:2]
                    frames.append({"time": round(index / fps, 3),
                                   "results": tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))})
                if len(frames) >= MAX_PROCESSED_FRAMES:
                    break
            index += 1
        if not frames:
            raise HTTPException(400, "The video has no readable frames")
        seconds = time.perf_counter() - start
        return {"width": width, "height": height, "source_fps": round(fps, 2), "frame_stride": stride,
                "frames_read": index, "processed_frames": len(frames), "seconds": round(seconds, 2),
                "processing_fps": round(index / seconds, 1),
                "latency_ms": round(seconds / len(frames) * 1000, 1), "frames": frames}
    finally:
        capture.release()


@app.post("/recognize-video")
async def recognize_video(file: UploadFile = File(...)):
    content = await read_upload(file, VIDEO_LIMIT)
    suffix = os.path.splitext(file.filename or "")[1][:8] or ".mp4"

    def work():
        handle, path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(content)
            return process_video(path, settings["frame_stride"])
        finally:
            os.unlink(path)

    return await run_in_threadpool(work)


@app.websocket("/ws/live")
async def live(socket: WebSocket):
    """The browser sends JPEG frames; the model runs on every Nth one."""
    if not same_origin(socket.headers):
        await socket.close(code=1008)
        return
    await socket.accept()
    tracker, count, latency = Tracker(recognizer), 0, 0.0
    try:
        while True:
            content = await socket.receive_bytes()
            stride = settings["frame_stride"]
            processed = count % stride == 0
            count += 1
            try:
                if processed:
                    if len(content) > IMAGE_LIMIT:
                        raise HTTPException(413, "Frame too large")
                    start = time.perf_counter()
                    results = await run_in_threadpool(lambda: tracker.update(decode_image(content)))
                    latency = (time.perf_counter() - start) * 1000
                else:
                    results = tracker.results()       # reuse the previous answer
                await socket.send_json({"results": results, "processed": processed, "stride": stride,
                                        "latency_ms": round(latency, 1)})
            except HTTPException as error:
                await socket.send_json({"error": error.detail})
    except WebSocketDisconnect:
        pass


@app.post("/enroll")
async def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = " ".join(name.split())
    if not name or len(name) > 60 or name.casefold() == "unknown" or "/" in name or "\\" in name:
        raise HTTPException(400, "Enter a name of 1-60 characters (not 'Unknown', no slashes)")
    if len(files) > 20:
        raise HTTPException(400, "Add at most 20 photos at a time")
    photos = [(f.filename, await read_upload(f, IMAGE_LIMIT)) for f in files]

    def work():
        added, total, skipped = 0, 0, []
        for filename, content in photos:
            try:
                total = recognizer.enroll(name, decode_image(content))
                added += 1
            except (ValueError, HTTPException) as error:
                skipped.append(f"{filename}: {getattr(error, 'detail', error)}")
        if not added:
            raise HTTPException(400, "Nobody was enrolled. " + "; ".join(skipped))
        return {"name": name, "added": added, "samples": total, "skipped": skipped}

    return await run_in_threadpool(work)


@app.get("/gallery")
def gallery():
    return {"people": recognizer.gallery.summary()}


@app.delete("/gallery/{name}")
def delete_person(name: str):
    if not recognizer.gallery.remove(name):
        raise HTTPException(404, "That person is not in the gallery")
    return {"removed": name}


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
