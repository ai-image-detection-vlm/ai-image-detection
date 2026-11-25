"""Pick a balanced ArtiFact subset on Kaggle and pack it into one zip for local training.

Run in a Kaggle notebook that has the dataset awsaf49/artifact-dataset attached
(standalone: it imports nothing from this repo, because the repo is not on Kaggle):

    python prepare_artifact_subset.py            # or paste the file into one cell

It writes /kaggle/working/artifact_subset.zip with
    manifest.csv            path,label,generator,source  (same columns as the shared test set)
    <source>/<...>.jpg      the selected images, copied byte for byte (no re-encoding)
Unzip it to ~/data/artifact; src/models/vqa/datasets.py reads it with ManifestDataset.

Why a subset, and why this size
    ArtiFact has about 965k real and 1.53M fake images in 33 source folders. A random
    sample would follow the folder sizes, so StyleGAN2 (1M images) would be about 65%
    of the fakes and the model would mostly learn one generator. Instead every source
    gets an equal share of its class:
        real: 10 sources -> about 2,000 each (metfaces has only 1,336, so it gives all of them)
        fake: 25 generators -> 800 each
    PER_CLASS = 20,000 is chosen for the group split rule (splits.py): ArtiFact has no
    official test split, so it is cut 80/10/10. 10% of 20,000 is the 2,000-per-class
    test cap, and the 18,000 train + val images are then capped to 10,000 per class.
    The cap samples at random from an already equal pool, so the shares stay about equal.

Labels: metadata "target" is 0 for real and 1..6 for different kinds of fake, so
label = 0 if target == 0 else 1. "generator" is the source folder for fakes and
"real" for every real image (metrics.evaluate_by_group expects that name).
"""

import os
import shutil
from glob import glob

import numpy as np
import pandas as pd

SEED = 42
PER_CLASS = 20_000
OUT_DIR = "/kaggle/working/artifact_subset"


def find_root() -> str:
    """Folder that holds the 33 source folders. Searched one depth at a time, because a
    recursive search would walk all 2.5M image files."""
    for depth in range(1, 6):
        metas = glob("/kaggle/input/" + "*/" * depth + "metadata.csv")
        if metas:
            return os.path.commonpath([os.path.dirname(m) for m in metas])
    raise FileNotFoundError("no metadata.csv under /kaggle/input; is the dataset attached?")


def equal_shares(capacity: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` over the sources as evenly as their sizes allow.

    A source smaller than its fair share gives everything it has, and the rest is
    shared again among the others (water filling). Leftover units from rounding go
    to the largest sources, so the result is deterministic.
    """
    shares, open_ = {}, dict(capacity)
    remaining = total
    while open_:
        fair = remaining // len(open_)
        small = {s: c for s, c in open_.items() if c <= fair}
        if not small:
            break
        for s, c in small.items():
            shares[s] = c
            remaining -= c
            del open_[s]
    if not open_:
        raise ValueError(f"only {total - remaining} images available, need {total}")
    order = sorted(open_, key=lambda s: (-open_[s], s))
    for i, s in enumerate(order):
        shares[s] = remaining // len(order) + (1 if i < remaining % len(order) else 0)
    return shares


def base_dir(root: str, source: str, first_path: str) -> str:
    """Folder that metadata paths are relative to. It is not the same in every copy of
    the dataset (dataset root or the source folder), so it is checked on the first row."""
    for base in (root, os.path.join(root, source)):
        if os.path.exists(os.path.join(base, first_path)):
            return base
    raise FileNotFoundError(f"{source}: {first_path} is under neither {root} nor {root}/{source}")


def sample_existing(rows: pd.DataFrame, base: str, n: int, rng) -> tuple[pd.DataFrame, int]:
    """n random rows whose file exists. Walks one random permutation in order and skips
    missing files, so the result is still deterministic for a fixed seed."""
    keep, missing = [], 0
    for i in rng.permutation(len(rows)):
        if os.path.exists(os.path.join(base, rows.iloc[i]["image_path"])):
            keep.append(i)
            if len(keep) == n:
                return rows.iloc[np.sort(keep)], missing
        else:
            missing += 1
    raise ValueError(f"only {len(keep)} existing files, need {n}")


def main() -> None:
    root = find_root()
    frames = []
    for meta in sorted(glob(os.path.join(root, "*", "metadata.csv"))):
        df = pd.read_csv(meta, usecols=["image_path", "target"])
        df["source"] = os.path.basename(os.path.dirname(meta))
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["label"] = (data["target"] != 0).astype(int)
    bases = {s: base_dir(root, s, g["image_path"].iloc[0]) for s, g in data.groupby("source")}

    rng = np.random.default_rng(SEED)
    picked = []
    for label in (0, 1):
        part = data[data["label"] == label]
        sizes = part.groupby("source").size().to_dict()
        shares = equal_shares(sizes, PER_CLASS)
        for source in sorted(shares):
            rows = part[part["source"] == source].sort_values("image_path")  # fixed order before sampling
            chosen, missing = sample_existing(rows, bases[source], shares[source], rng)
            if missing:
                print(f"  {source}: skipped {missing} listed files that do not exist")
            picked.append(chosen)
        print(("real" if label == 0 else "fake"), "shares:", dict(sorted(shares.items())))
    subset = pd.concat(picked, ignore_index=True)

    # Copy as <source>/<path relative to that source>, so every image sits under its source folder.
    subset["path"] = [
        os.path.relpath(os.path.join(bases[s], p), root)
        for s, p in zip(subset["source"], subset["image_path"])
    ]
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for s, p, rel in zip(subset["source"], subset["image_path"], subset["path"]):
        dst = os.path.join(OUT_DIR, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(bases[s], p), dst)

    manifest = pd.DataFrame({
        "path": subset["path"],
        "label": subset["label"],
        "generator": np.where(subset["label"] == 0, "real", subset["source"]),
        "source": subset["source"],
    })
    manifest.to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)
    print(manifest.groupby(["label", "source"]).size().to_string())
    print("per class:", manifest["label"].value_counts().sort_index().to_dict())

    zip_path = shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
    shutil.rmtree(OUT_DIR)  # keep only the zip, /kaggle/working is limited to 20 GB
    print(f"wrote {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
