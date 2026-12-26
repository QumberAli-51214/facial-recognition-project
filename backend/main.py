
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.model import FaceEmbeddingNet
from src.config import MODEL_DIR, IMAGE_SIZE, EMBEDDING_SIZE


ROOT = Path(__file__).resolve().parent.parent
GALLERY_PATH = ROOT / "backend" / "gallery.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="Custom Face Recognition API",
    description="Face verification and identification using a custom CNN",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
face_detector = None
gallery = {}

# Separate identification threshold calibrated during evaluation.
IDENTIFICATION_THRESHOLD = 0.2541


def load_gallery():
    global gallery

    if GALLERY_PATH.exists():
        with open(GALLERY_PATH, "r") as f:
            gallery = json.load(f)
    else:
        gallery = {}


def save_gallery():
    with open(GALLERY_PATH, "w") as f:
        json.dump(gallery, f)


@app.on_event("startup")
def startup():
    global model, face_detector

    checkpoint_path = MODEL_DIR / "best_model.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = FaceEmbeddingNet(
        embedding_size=EMBEDDING_SIZE
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    if face_detector.empty():
        raise RuntimeError("Could not load OpenCV face detector")

    load_gallery()

    print("Model loaded successfully on:", DEVICE)
    print("Enrolled identities:", len(gallery))


def detect_faces(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    boxes = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    return boxes


def get_embedding(face):
    face = cv2.resize(
        face,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    face = face.astype(np.float32) / 255.0

    face = (face - 0.5) / 0.5

    tensor = torch.from_numpy(face)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        embedding = model(tensor)

    return embedding.cpu().numpy()[0]


def identify_face(embedding):
    if not gallery:
        return "Unknown", None

    best_name = "Unknown"
    best_distance = float("inf")

    for name, stored_embeddings in gallery.items():

        vectors = np.asarray(stored_embeddings, dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        distances = np.linalg.norm(
            vectors - embedding[None, :],
            axis=1
        )

        distance = float(np.min(distances))

        if distance < best_distance:
            best_distance = distance
            best_name = name

    if best_distance > IDENTIFICATION_THRESHOLD:
        return "Unknown", best_distance

    return best_name, best_distance


@app.get("/")
def home():
    return {
        "message": "Custom Face Recognition API is running",
        "device": str(DEVICE)
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "enrolled_people": len(gallery)
    }


@app.post("/enroll")
async def enroll(
    name: str,
    file: UploadFile = File(...)
):
    if not name.strip():
        raise HTTPException(400, "Name cannot be empty")

    try:
        content = await file.read()
        pil_image = Image.open(io.BytesIO(content)).convert("RGB")
        image = np.array(pil_image)

    except Exception:
        raise HTTPException(400, "Invalid image file")

    boxes = detect_faces(image)

    if len(boxes) != 1:
        raise HTTPException(
            400,
            f"Expected exactly one face, detected {len(boxes)}"
        )

    x, y, w, h = boxes[0]

    face = image[y:y+h, x:x+w]

    embedding = get_embedding(face)

    key = name.strip()

    gallery.setdefault(key, []).append(
        embedding.tolist()
    )

    save_gallery()

    return {
        "message": "Person enrolled successfully",
        "name": key,
        "embeddings_saved": len(gallery[key])
    }


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):

    start_time = time.time()

    try:
        content = await file.read()
        pil_image = Image.open(
            io.BytesIO(content)
        ).convert("RGB")

        image = np.array(pil_image)

    except Exception:
        raise HTTPException(400, "Invalid image file")

    boxes = detect_faces(image)

    results = []

    for x, y, w, h in boxes:

        face = image[y:y+h, x:x+w]

        embedding = get_embedding(face)

        name, distance = identify_face(embedding)

        results.append({
            "name": name,
            "distance": distance,
            "box": {
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h)
            }
        })

    latency = (time.time() - start_time) * 1000

    return {
        "faces_detected": len(results),
        "results": results,
        "latency_ms": round(latency, 2)
    }


@app.get("/gallery")
def get_gallery():
    return {
        "people": [
            {
                "name": name,
                "samples": len(embeddings)
            }
            for name, embeddings in gallery.items()
        ]
    }
