"""Download LFW (funneled), detect and crop every face, save data/lfw_faces.npz.

    python -m src.prepare_data
    python -m src.prepare_data --lfw-dir path/to/lfw_funneled
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import CACHE_FILE, DATA_DIR
from src.preprocess import crop_face, detect_faces

FALLBACK_BOX = (68, 68, 114, 114)   # centre of a 250x250 LFW image


def find_lfw(folder=None):
    if folder:
        path = Path(folder)
    else:
        from sklearn.datasets import fetch_lfw_people, get_data_home
        path = Path(get_data_home()) / "lfw_home" / "lfw_funneled"
        if not path.is_dir():
            print("Downloading LFW (about 230 MB, first run only)...")
            fetch_lfw_people(funneled=True, min_faces_per_person=70, download_if_missing=True)
    if not path.is_dir():
        raise FileNotFoundError(f"LFW folder not found: {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lfw-dir")
    folder = find_lfw(parser.parse_args().lfw_dir)
    people = sorted(p for p in folder.iterdir() if p.is_dir())
    images, names, files, missed = [], [], [], 0
    for number, person in enumerate(people, 1):
        photos = sorted(person.glob("*.jpg"))
        if len(photos) < 2:          # a triplet needs an anchor AND a positive
            continue
        for photo in photos:
            rgb = np.asarray(Image.open(photo).convert("RGB"))
            boxes = [b for b in detect_faces(rgb, min_size=60)
                     if abs(b[0] + b[2] / 2 - 125) < 45 and abs(b[1] + b[3] / 2 - 125) < 45]
            if boxes:
                box = max(boxes, key=lambda b: b[2] * b[3])
            else:
                box, missed = FALLBACK_BOX, missed + 1
            images.append(crop_face(rgb, box))
            names.append(person.name)
            files.append(photo.name)
        if number % 500 == 0:
            print(f"{number}/{len(people)} folders processed")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_FILE, images=np.stack(images), names=np.array(names), files=np.array(files))
    print(f"Saved {len(images)} faces of {len(set(names))} people to {CACHE_FILE}")
    print(f"Centre crop used for {missed} images where the detector found no central face")


if __name__ == "__main__":
    main()
