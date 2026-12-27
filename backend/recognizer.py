"""Model + detector + gallery, plus a small tracker that keeps names steady."""
import json
import threading

import cv2
import numpy as np

from src.config import CONFIG_PATH, MODEL_PATH, ROOT
from src.gallery import GalleryStore, identify
from src.model import embed, load_model
from src.preprocess import crop_face, detect_faces, to_tensor


class Recognizer:
    def __init__(self, gallery_path=ROOT / "backend" / "gallery.json"):
        config = json.loads(CONFIG_PATH.read_text())
        self.threshold = float(config["identification_threshold"])
        self.method = config["identification_method"]
        self.model = load_model(MODEL_PATH)                  # loaded ONCE
        self.gallery = GalleryStore(gallery_path, config["embedding_size"])
        self.detector_lock = threading.Lock()
        self.model_lock = threading.Lock()
        embed(self.model, to_tensor(np.zeros((1, config["crop_size"], config["crop_size"], 3), np.uint8)))

    def detect(self, rgb):
        with self.detector_lock:
            return detect_faces(rgb)

    def embeddings(self, rgb, boxes):
        if not len(boxes):
            return np.empty((0, self.gallery.dimension), np.float32)
        crops = np.stack([crop_face(rgb, box) for box in boxes])
        with self.model_lock:
            return embed(self.model, to_tensor(crops))

    def describe(self, box, vector):
        name, distance = identify(vector, self.gallery.vectors(), self.threshold, self.method)
        confidence = 0.0
        if distance is not None:   # 100% at distance 0, 50% exactly at the threshold
            confidence = float(np.clip(1.0 - 0.5 * distance / self.threshold, 0.0, 1.0))
        x, y, w, h = (int(v) for v in box)
        return {"box": {"x": x, "y": y, "width": w, "height": h}, "name": name,
                "distance": None if distance is None else round(distance, 4),
                "confidence": round(confidence * 100, 1)}

    def recognize(self, rgb):
        boxes = self.detect(rgb)
        return [self.describe(box, vector) for box, vector in zip(boxes, self.embeddings(rgb, boxes))]

    def enroll(self, name, rgb):
        """Add one photo (original crop) of a person. Exactly one face is required."""
        boxes = self.detect(rgb)
        if len(boxes) != 1:
            raise ValueError("no face found" if not len(boxes) else f"{len(boxes)} faces found, need exactly one")
        vector = self.embeddings(rgb, boxes)
        thumbnail = cv2.imencode(".jpg", cv2.cvtColor(crop_face(rgb, boxes[0]), cv2.COLOR_RGB2BGR))[1].tobytes()
        return self.gallery.add(name, vector, thumbnail)


def overlap(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    width = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    height = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = width * height
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter or 1)


class Tracker:
    """Follows faces between processed frames and averages their embeddings."""

    def __init__(self, recognizer, smoothing=0.6, max_missed=2):
        self.recognizer, self.smoothing, self.max_missed = recognizer, smoothing, max_missed
        self.tracks, self.next_id = [], 1

    def update(self, rgb):
        boxes = self.recognizer.detect(rgb)
        vectors = self.recognizer.embeddings(rgb, boxes)
        free, current = list(self.tracks), []
        for box, vector in zip(boxes, vectors):
            match = max(free, key=lambda t: overlap(t["box"], box), default=None)
            if match is not None and overlap(match["box"], box) > 0.3:
                free.remove(match)
                # a very different embedding means another person took this place
                if np.linalg.norm(match["vector"] - vector) < 1.2:
                    vector = self.smoothing * match["vector"] + (1 - self.smoothing) * vector
                    vector /= np.linalg.norm(vector) + 1e-12
                track = {"id": match["id"], "box": box, "vector": vector, "missed": 0}
            else:
                track = {"id": self.next_id, "box": box, "vector": vector, "missed": 0}
                self.next_id += 1
            current.append(track)
        for track in free:          # briefly keep faces the detector missed (no flicker)
            track["missed"] += 1
            if track["missed"] <= self.max_missed:
                current.append(track)
        self.tracks = current
        return self.results()

    def results(self):
        return [{"id": t["id"], **self.recognizer.describe(t["box"], t["vector"])} for t in self.tracks]
