import json
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "lfw_funneled"
OUTPUT_DIR = ROOT / "results" / "part_a"

PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

identity_counts = {}
image_dimensions = Counter()
total_images = 0
failed_images = 0

for identity_dir in sorted(DATASET_DIR.iterdir()):
    if not identity_dir.is_dir():
        continue

    images = [
        path for path in identity_dir.iterdir()
        if path.is_file() and path.suffix.lower() in
        [".jpg", ".jpeg", ".png"]
    ]

    identity_counts[identity_dir.name] = len(images)
    total_images += len(images)

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                image_dimensions[str(img.size)] += 1
        except Exception:
            failed_images += 1

counts = np.array(list(identity_counts.values()))

valid_counts = counts[counts > 0]

statistics = {
    "total_identities": len(identity_counts),
    "total_images": total_images,
    "failed_images": failed_images,
    "average_images_per_identity": float(np.mean(valid_counts)),
    "median_images_per_identity": float(np.median(valid_counts)),
    "minimum_images_per_identity": int(np.min(valid_counts)),
    "maximum_images_per_identity": int(np.max(valid_counts)),
    "single_image_identities": int(np.sum(counts == 1)),
    "multiple_image_identities": int(np.sum(counts >= 2)),
    "image_dimensions": dict(image_dimensions),
    "identities_with_zero_images": int(np.sum(counts == 0))
}

with open(REPORT_DIR / "dataset_statistics.json", "w") as file:
    json.dump(statistics, file, indent=4)

plt.figure(figsize=(10, 6))
plt.hist(counts, bins=50)
plt.title("Distribution of Images per Identity")
plt.xlabel("Number of Images")
plt.ylabel("Number of Identities")
plt.tight_layout()
plt.savefig(PLOT_DIR / "images_per_identity.png", dpi=300)
plt.close()

top_identities = sorted(
    identity_counts.items(),
    key=lambda item: item[1],
    reverse=True
)[:15]

names = [item[0] for item in top_identities]
values = [item[1] for item in top_identities]

plt.figure(figsize=(12, 7))
plt.barh(names[::-1], values[::-1])
plt.title("Top 15 Identities by Number of Images")
plt.xlabel("Number of Images")
plt.ylabel("Identity")
plt.tight_layout()
plt.savefig(PLOT_DIR / "top_identities.png", dpi=300)
plt.close()

categories = [
    int(np.sum(counts == 1)),
    int(np.sum((counts >= 2) & (counts <= 5))),
    int(np.sum((counts >= 6) & (counts <= 10))),
    int(np.sum(counts > 10))
]

labels = [
    "1 image",
    "2-5 images",
    "6-10 images",
    "More than 10 images"
]

plt.figure(figsize=(9, 7))
plt.pie(
    categories,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Identity Class Distribution")
plt.tight_layout()
plt.savefig(PLOT_DIR / "class_distribution.png", dpi=300)
plt.close()

dimensions = list(image_dimensions.items())

plt.figure(figsize=(10, 6))
plt.bar(
    [item[0] for item in dimensions],
    [item[1] for item in dimensions]
)
plt.title("Image Dimensions Distribution")
plt.xlabel("Image Dimensions")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(PLOT_DIR / "image_dimensions.png", dpi=300)
plt.close()

print("\nLFW DATASET EXPLORATION")
print("=" * 40)

for key, value in statistics.items():
    print(f"{key}: {value}")

print("\nGenerated files:")
print("Dataset statistics:", REPORT_DIR / "dataset_statistics.json")
print("Plots:", PLOT_DIR)