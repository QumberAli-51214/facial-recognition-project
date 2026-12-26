
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MIN_IMAGES = 10
RANDOM_STATE = 42

def load_dataset():
    print("Loading LFW dataset...", flush=True)

    lfw = fetch_lfw_people(
        min_faces_per_person=1,
        color=True,
        resize=1.0
    )

    return lfw

def create_identity_split(lfw):

    print("Counting identity images...")

    # Create image records using dataset indices.
    df = pd.DataFrame({
        "image_index": range(len(lfw.target)),
        "target": lfw.target
    })

    df["identity"] = [
        lfw.target_names[i] for i in df["target"]
    ]

    counts = df.groupby("target").size()

    eligible_ids = counts[counts >= MIN_IMAGES].index.tolist()

    print("Total identities:", len(lfw.target_names))
    print("Eligible identities:", len(eligible_ids))

    if len(eligible_ids) < 10:
        raise ValueError("Not enough eligible identities.")

    train_ids, remaining_ids = train_test_split(
        eligible_ids,
        test_size=0.30,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    val_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=0.50,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    split_mapping = {}

    for identity_id in train_ids:
        split_mapping[identity_id] = "train"

    for identity_id in val_ids:
        split_mapping[identity_id] = "val"

    for identity_id in test_ids:
        split_mapping[identity_id] = "test"

    df = df[df["target"].isin(eligible_ids)].copy()

    df["split"] = df["target"].map(split_mapping)

    output_file = RESULTS_DIR / "identity_split.csv"

    df.to_csv(output_file, index=False)

    return df


def verify_split(df):

    print("\nVerifying identity separation...")

    train = set(df[df["split"] == "train"]["target"])
    val = set(df[df["split"] == "val"]["target"])
    test = set(df[df["split"] == "test"]["target"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

    print("No identity overlap found.")

    for split in ["train", "val", "test"]:

        subset = df[df["split"] == split]

        print(
            f"{split.upper():5} | "
            f"Images: {len(subset):5} | "
            f"Identities: {subset['target'].nunique():4}"
        )

    print("\nTotal selected images:", len(df))
    print("Total selected identities:", df["target"].nunique())


def main():

    lfw = load_dataset()

    df = create_identity_split(lfw)

    verify_split(df)

    print("\nIdentity splitting completed!")
    print("Saved to:", RESULTS_DIR / "identity_split.csv")


if __name__ == "__main__":
    main()
