
from pathlib import Path
import json
import csv

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "lfw_funneled"
RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = RESULTS_DIR / "preprocessed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (160, 160)

valid_images = 0
failed_images = []
identity_summary = []

for identity_folder in sorted(DATA_DIR.iterdir()):

    if not identity_folder.is_dir():
        continue

    identity = identity_folder.name
    output_identity = OUTPUT_DIR / identity
    output_identity.mkdir(exist_ok=True)

    identity_count = 0

    for image_path in sorted(identity_folder.glob("*.jpg")):

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img = img.resize(
                    IMAGE_SIZE,
                    Image.Resampling.LANCZOS
                )

                output_path = output_identity / image_path.name
                img.save(output_path, format="JPEG", quality=95)

                identity_count += 1
                valid_images += 1

        except Exception as error:
            failed_images.append({
                "file": str(image_path),
                "error": str(error)
            })

    if identity_count > 0:
        identity_summary.append({
            "identity": identity,
            "image_count": identity_count
        })

# Save preprocessing summary
summary = {
    "original_images": 13233,
    "processed_images": valid_images,
    "failed_images": len(failed_images),
    "image_size": list(IMAGE_SIZE),
    "identities_processed": len(identity_summary)
}

with open(RESULTS_DIR / "preprocessing_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

with open(RESULTS_DIR / "preprocessing_identity_counts.csv",
          "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["identity", "image_count"]
    )
    writer.writeheader()
    writer.writerows(identity_summary)

print("PREPROCESSING COMPLETED")
print("-----------------------")
print("Processed images:", valid_images)
print("Failed images:", len(failed_images))
print("Identities processed:", len(identity_summary))
print("Output image size:", IMAGE_SIZE)
print("Output directory:", OUTPUT_DIR)
