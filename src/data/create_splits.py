import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "lfw_funneled"
OUTPUT_DIR = ROOT / "results" / "part_a" / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

identity_images = {}
for identity_dir in sorted(DATASET_DIR.iterdir()):
    if not identity_dir.is_dir():
        continue

    images = sorted([
        path for path in identity_dir.iterdir()
        if path.is_file() and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if images:
        identity_images[identity_dir.name] = images

eligible = {
    identity: images
    for identity, images in identity_images.items()
    if len(images) >= 2
}

single_image = {
    identity: images
    for identity, images in identity_images.items()
    if len(images) == 1
}

identities = sorted(eligible.keys())

train_ids, remaining_ids = train_test_split(
    identities,
    test_size=0.30,
    random_state=42
)

val_ids, test_ids = train_test_split(
    remaining_ids,
    test_size=0.50,
    random_state=42
)

split_ids = {
    "train": train_ids,
    "validation": val_ids,
    "test": test_ids
}

identity_rows = []
image_rows = []

for split, split_identity_ids in split_ids.items():
    for identity in split_identity_ids:
        identity_rows.append({
            "identity": identity,
            "split": split
        })

        for image_path in eligible[identity]:
            image_rows.append({
                "image_path": str(image_path.relative_to(ROOT)),
                "identity": identity,
                "split": split
            })

identity_df = pd.DataFrame(identity_rows)
image_df = pd.DataFrame(image_rows)

identity_df.to_csv(OUTPUT_DIR / "identity_split.csv", index=False)
image_df.to_csv(OUTPUT_DIR / "image_manifest.csv", index=False)

single_image_df = pd.DataFrame([
    {
        "identity": identity,
        "image_path": str(images[0].relative_to(ROOT))
    }
    for identity, images in single_image.items()
])

single_image_df.to_csv(
    OUTPUT_DIR / "single_image_identities.csv",
    index=False
)

summary = {
    "total_identities": len(identity_images),
    "eligible_identities": len(eligible),
    "single_image_identities": len(single_image),
    "train_identities": len(train_ids),
    "validation_identities": len(val_ids),
    "test_identities": len(test_ids),
    "train_images": int((image_df["split"] == "train").sum()),
    "validation_images": int((image_df["split"] == "validation").sum()),
    "test_images": int((image_df["split"] == "test").sum()),
    "identity_overlap": (
        bool(set(train_ids) & set(val_ids))
        or bool(set(train_ids) & set(test_ids))
        or bool(set(val_ids) & set(test_ids))
    )
}

with open(OUTPUT_DIR / "split_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("DATASET SPLIT SUMMARY")
print("=" * 40)

for key, value in summary.items():
    print(f"{key}: {value}")
