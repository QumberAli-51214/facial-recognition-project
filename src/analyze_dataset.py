
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_lfw_people

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

print("Downloading/loading LFW dataset...")

# Download complete dataset
lfw = fetch_lfw_people(
    min_faces_per_person=1,
    color=True,
    resize=1.0
)

images = lfw.images
targets = lfw.target
names = lfw.target_names

print("\nDataset loaded successfully!")
print("Total images:", len(images))
print("Total identities:", len(names))
print("Image shape:", images.shape)

# Count images per identity
counts = Counter(targets)

df = pd.DataFrame([
    {
        "identity": names[i],
        "image_count": counts[i]
    }
    for i in range(len(names))
])

df = df.sort_values("image_count", ascending=False)
df.to_csv(RESULTS / "identity_counts.csv", index=False)

# Dataset summary
summary = pd.DataFrame({
    "Metric": [
        "Total Images",
        "Total Identities",
        "Image Height",
        "Image Width",
        "Image Channels"
    ],
    "Value": [
        len(images),
        len(names),
        images.shape[1],
        images.shape[2],
        images.shape[3]
    ]
})

summary.to_csv(RESULTS / "dataset_summary.csv", index=False)

# Plot top 20 identities
plt.figure(figsize=(12, 6))
top20 = df.head(20)

plt.bar(top20["identity"], top20["image_count"])
plt.xticks(rotation=75)
plt.title("Top 20 Identities in LFW")
plt.xlabel("Identity")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(RESULTS / "identity_distribution.png")
plt.close()

# Plot class imbalance
plt.figure(figsize=(10, 6))
plt.hist(df["image_count"], bins=30)
plt.title("LFW Class Imbalance")
plt.xlabel("Images per Identity")
plt.ylabel("Number of Identities")
plt.tight_layout()
plt.savefig(RESULTS / "class_imbalance.png")
plt.close()

print("\nAnalysis completed!")
print(df.head(10))
print("\nFiles saved in:", RESULTS)
