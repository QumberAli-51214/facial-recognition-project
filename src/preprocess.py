"""Face detection (OpenCV Haar, detection only) and cropping.

The SAME functions are used for training data, testing and the live app, so the
network always sees faces framed in the same way.
"""
import cv2
import numpy as np

from src.config import CROP_SCALE, CROP_SIZE, IMAGE_SIZE

_DETECTOR = None


def get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if _DETECTOR.empty():
            raise RuntimeError("Could not load the OpenCV face detector")
    return _DETECTOR


def detect_faces(rgb, min_size=48, max_side=640):
    """Return a list of (x, y, w, h). Large images are downscaled for speed."""
    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    minimum = max(24, int(min_size * scale))
    boxes = get_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(minimum, minimum))
    return [tuple(int(round(v / scale)) for v in box) for box in boxes]


def crop_face(rgb, box, size=CROP_SIZE, scale=CROP_SCALE):
    """Square crop around the detected box (edge-padded) resized to size x size."""
    x, y, w, h = box
    side = max(2, int(round(max(w, h) * scale)))
    cx, cy = x + w / 2.0, y + h / 2.0
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    height, width = rgb.shape[:2]
    patch = rgb[max(0, top):min(height, top + side), max(0, left):min(width, left + side)]
    patch = cv2.copyMakeBorder(patch, max(0, -top), max(0, top + side - height),
                               max(0, -left), max(0, left + side - width), cv2.BORDER_REPLICATE)
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(patch, (size, size), interpolation=interpolation)


def to_tensor(crops):
    """uint8 crops [N, CROP, CROP, 3] -> centre crop, float [-1, 1], NCHW."""
    import torch
    crops = np.asarray(crops)
    if crops.ndim == 3:
        crops = crops[None]
    start = (crops.shape[1] - IMAGE_SIZE) // 2
    crops = crops[:, start:start + IMAGE_SIZE, start:start + IMAGE_SIZE]
    tensor = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float()
    return tensor.div_(127.5).sub_(1.0)
