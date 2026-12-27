"""Explore LFW: people, images per person, imbalance and image sizes.

    python -m src.explore
    python -m src.explore --lfw-dir path/to/lfw_funneled
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import RESULTS_DIR
from src.prepare_data import find_lfw


def save(name):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / name, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lfw-dir")
    folder = find_lfw(parser.parse_args().lfw_dir)
    people = {p.name: sorted(p.glob("*.jpg")) for p in sorted(folder.iterdir()) if p.is_dir()}
    names = np.array(list(people))
    counts = np.array([len(v) for v in people.values()])
    sizes = {Image.open(v[0]).size for v in people.values()}
    RESULTS_DIR.mkdir(exist_ok=True)

    summary = [("People", len(names)), ("Images", int(counts.sum())), ("Image sizes", sorted(sizes)),
               ("People with 1 image", int((counts == 1).sum())), ("People with >= 2 images", int((counts >= 2).sum())),
               ("People with >= 10 images", int((counts >= 10).sum())), ("Median images per person", float(np.median(counts))),
               ("Largest class", f"{names[counts.argmax()].replace('_', ' ')} ({counts.max()})")]
    text = "\n".join(f"{key}: {value}" for key, value in summary)
    (RESULTS_DIR / "dataset_summary.txt").write_text(text, encoding="utf-8")
    print(text)

    order = np.argsort(-counts)[:20]
    plt.figure(figsize=(11, 5.5))
    plt.bar([names[i].replace("_", " ") for i in order], counts[order])
    plt.xticks(rotation=70, ha="right"); plt.ylabel("Images"); plt.title("20 people with most images"); save("eda_top_people.png")

    edges = [1, 2, 3, 5, 10, 20, 50, 100, 1000]
    labels = ["1", "2", "3-4", "5-9", "10-19", "20-49", "50-99", "100+"]
    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(labels, np.histogram(counts, edges)[0])
    plt.bar_label(bars); plt.yscale("log"); plt.xlabel("Images per person"); plt.ylabel("People (log scale)")
    plt.title("Images per person"); save("eda_images_per_person.png")

    cumulative = np.cumsum(np.sort(counts)[::-1]) / counts.sum()
    plt.figure(figsize=(7, 4.8))
    plt.plot(np.arange(1, len(counts) + 1) / len(counts) * 100, cumulative * 100)
    plt.plot([0, 100], [0, 100], "--", color="grey", label="Perfectly balanced")
    plt.xlabel("% of people (largest first)"); plt.ylabel("% of all images"); plt.title("Class imbalance"); plt.legend()
    save("eda_class_imbalance.png")

    figure, axes = plt.subplots(3, 8, figsize=(12, 5))
    rng = np.random.default_rng(1)
    for axis, i in zip(axes.flat, rng.choice(np.flatnonzero(counts >= 2), 24, replace=False)):
        axis.imshow(Image.open(people[names[i]][0])); axis.set_title(names[i].replace("_", " "), fontsize=7); axis.axis("off")
    save("eda_samples.png")


if __name__ == "__main__":
    main()
