
from pathlib import Path
from collections import Counter
import csv
import random

import matplotlib.pyplot as plt
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "lfw_funneled"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Find identities and images
identity_folders = sorted(
    folder for folder in DATA_DIR.iterdir()
    if folder.is_dir()
)

identity_counts = {}

for folder in identity_folders:
    images = list(folder.glob("*.jpg"))
    identity_counts[folder.name] = len(images)

total_identities = len(identity_counts)
total_images = sum(identity_counts.values())

# Basic statistics
counts = list(identity_counts.values())

print("LFW DATASET SUMMARY")
print("-------------------")
print("Total identities:", total_identities)
print("Total images:", total_images)
print("Average images per identity:", round(total_images / total_identities, 2))
print("Maximum images per identity:", max(counts))
print("Minimum images per identity:", min(counts))

print("Identities with 1 image:", sum(c == 1 for c in counts))
print("Identities with 2+ images:", sum(c >= 2 for c in counts))

# Identity with most images
largest_identity = max(identity_counts, key=identity_counts.get)
print("Identity with most images:", largest_identity)
print("Number of images:", identity_counts[largest_identity])

# Save identity counts to CSV
csv_path = RESULTS_DIR / "lfw_identity_counts.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Identity", "Image_Count"])

    for name, count in sorted(identity_counts.items()):
        writer.writerow([name, count])

# Image dimensions
dimension_counts = Counter()

for folder in identity_folders:
    for image_path in folder.glob("*.jpg"):
        with Image.open(image_path) as img:
            dimension_counts[img.size] += 1

print("\nIMAGE DIMENSIONS")
for dimension, count in dimension_counts.most_common():
    print(dimension, ":", count)

# Distribution histogram
plt.figure(figsize=(10, 6))
plt.hist(counts, bins=30, edgecolor="black")
plt.title("LFW Images per Identity")
plt.xlabel("Number of Images")
plt.ylabel("Number of Identities")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "lfw_distribution.png")
plt.close()

# Random sample of 16 images
all_images = [
    image
    for folder in identity_folders
    for image in folder.glob("*.jpg")
]

random.seed(42)
sample_images = random.sample(all_images, min(16, len(all_images)))

fig, axes = plt.subplots(4, 4, figsize=(10, 10))

for ax, image_path in zip(axes.flat, sample_images):
    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))
    ax.set_title(image_path.parent.name, fontsize=7)
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "lfw_sample_faces.png")
plt.close()

print("\nExploration completed!")
print("Results saved in:", RESULTS_DIR)
