
from pathlib import Path
from collections import Counter
import csv
import json
import random

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "results" / "preprocessed"
RESULTS_DIR = BASE_DIR / "results"

SEED = 42

# Collect identities and their image counts
identity_counts = {}

for folder in sorted(DATA_DIR.iterdir()):
    if folder.is_dir():
        images = sorted(folder.glob("*.jpg"))

        if images:
            identity_counts[folder.name] = len(images)

# Separate identities with one image
single_image_ids = [
    name for name, count in identity_counts.items()
    if count == 1
]

# Only identities with 2+ images for initial experiments
eligible_ids = [
    name for name, count in identity_counts.items()
    if count >= 2
]

# Shuffle reproducibly
random.seed(SEED)
random.shuffle(eligible_ids)

# Split identities: 70% train, 15% validation, 15% test
total = len(eligible_ids)

train_end = int(total * 0.70)
val_end = train_end + int(total * 0.15)

train_ids = eligible_ids[:train_end]
val_ids = eligible_ids[train_end:val_end]
test_ids = eligible_ids[val_end:]

split_map = {}

for name in train_ids:
    split_map[name] = "train"

for name in val_ids:
    split_map[name] = "validation"

for name in test_ids:
    split_map[name] = "test"

# Save identity-level split
split_path = RESULTS_DIR / "identity_split.csv"

with open(split_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["identity", "image_count", "split"])

    for name in sorted(split_map):
        writer.writerow([
            name,
            identity_counts[name],
            split_map[name]
        ])

# Save image-level manifest
manifest_path = RESULTS_DIR / "image_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["identity", "image_path", "split"])

    for name in sorted(split_map):
        image_folder = DATA_DIR / name

        for image_path in sorted(image_folder.glob("*.jpg")):
            relative_path = image_path.relative_to(BASE_DIR)

            writer.writerow([
                name,
                str(relative_path),
                split_map[name]
            ])

# Save singleton identities separately
singleton_path = RESULTS_DIR / "single_image_identities.csv"

with open(singleton_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["identity"])

    for name in sorted(single_image_ids):
        writer.writerow([name])

# Summary
summary = {
    "random_seed": SEED,
    "total_identities": len(identity_counts),
    "eligible_identities": total,
    "single_image_identities": len(single_image_ids),
    "train_identities": len(train_ids),
    "validation_identities": len(val_ids),
    "test_identities": len(test_ids),
    "train_images": sum(identity_counts[x] for x in train_ids),
    "validation_images": sum(identity_counts[x] for x in val_ids),
    "test_images": sum(identity_counts[x] for x in test_ids),
    "identity_overlap": False
}

with open(RESULTS_DIR / "split_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("IDENTITY SPLITTING COMPLETED")
print("----------------------------")
print(json.dumps(summary, indent=4))

print("\nSaved files:")
print(split_path)
print(manifest_path)
print(singleton_path)
