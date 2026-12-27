"""Identification: compare a face with the enrolled people, or answer "Unknown"."""
import base64
import json
import os
import tempfile
import threading

import numpy as np

METHODS = ("nearest", "centroid", "knn")


def person_distances(query, gallery, method="nearest"):
    """gallery: {name: [N, D] array}. Returns {name: distance to the query}."""
    result = {}
    for name, vectors in gallery.items():
        if method == "centroid":
            centre = vectors.mean(axis=0)
            centre /= np.linalg.norm(centre) + 1e-12
            result[name] = float(np.linalg.norm(centre - query))
        else:
            distances = np.sort(np.linalg.norm(vectors - query, axis=1))
            # knn = mean of the 3 closest samples of that person
            result[name] = float(distances[:3].mean() if method == "knn" else distances[0])
    return result


def identify(query, gallery, threshold, method="nearest"):
    """Return (name, distance). name is "Unknown" when nobody is close enough."""
    if not gallery:
        return "Unknown", None
    distances = person_distances(query, gallery, method)
    name = min(distances, key=distances.get)
    return (name if distances[name] <= threshold else "Unknown"), distances[name]


class GalleryStore:
    """Thread-safe gallery saved as JSON (embeddings + one small thumbnail per person)."""

    def __init__(self, path, dimension):
        self.path, self.dimension = path, dimension
        self.lock = threading.RLock()
        self.people = {}
        if path.exists():
            for name, person in json.loads(path.read_text(encoding="utf-8")).items():
                vectors = np.asarray(person["embeddings"], dtype=np.float32)
                if vectors.ndim == 2 and vectors.shape[1] == dimension:
                    self.people[name] = {"embeddings": vectors, "thumbnail": person.get("thumbnail", "")}

    def _save(self):
        data = {name: {"embeddings": p["embeddings"].tolist(), "thumbnail": p["thumbnail"]}
                for name, p in self.people.items()}
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        os.replace(temporary, self.path)          # atomic: never half-written

    def add(self, name, vectors, thumbnail_jpeg):
        with self.lock:
            old = self.people.get(name)
            vectors = np.asarray(vectors, dtype=np.float32)
            if old:
                vectors = np.concatenate([old["embeddings"], vectors])
            thumbnail = "data:image/jpeg;base64," + base64.b64encode(thumbnail_jpeg).decode()
            self.people[name] = {"embeddings": vectors, "thumbnail": thumbnail}
            self._save()
            return len(vectors)

    def remove(self, name):
        with self.lock:
            if self.people.pop(name, None) is None:
                return False
            self._save()
            return True

    def vectors(self):
        with self.lock:
            return {name: p["embeddings"] for name, p in self.people.items()}

    def summary(self):
        with self.lock:
            return [{"name": n, "samples": len(p["embeddings"]), "thumbnail": p["thumbnail"]}
                    for n, p in sorted(self.people.items())]
