"""Create reproducible AI-vs-Human dataset ZIP parts on Kaggle.

Matches the STU2 24k selection used for the existing Kaggle packages:
- reconstruct and exclude 250 REAL + 250 FAKE dev images (seed=42);
- choose the first 5,000/class with seed=42;
- choose 7,000 more/class from the remaining images with seed=42;
- export one of six fixed, disjoint parts, keeping source_id in manifest.

Run on Kaggle, with the original dataset attached as an Input:
  python prepare_ai_vs_human.py --part 3

To run as a package from the repository root:
  python -m src.models.clip.prepare_ai_vs_human --part 3

This script does NOT make any training/test split itself: parts 1-5 form the
train/validation pool; part 6 is held out as a separate labeled test set.
"""

from __future__ import annotations

import argparse
import io
import shutil
import zipfile
from pathlib import Path

import pandas as pd

SEED = 42
PER_CLASS = 12_000
FIRST_BLOCK = 5_000
DEV_EXCLUSION_PER_CLASS = 250
PART_RANGES = {
    1: (0, 1250),
    2: (1250, 3750),
    3: (3750, 6250),
    4: (6250, 8750),
    5: (8750, 10_000),
    6: (10_000, 12_000),
}


def locate_source(input_root: Path) -> Path:
    candidates = sorted(
        p for p in input_root.rglob("train.csv") if (p.parent / "train_data").is_dir()
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one train.csv beside train_data/ under {input_root}; "
            f"found {len(candidates)}. Supply a narrower --input-root."
        )
    return candidates[0]


def selected_per_class(df: pd.DataFrame, label: int) -> pd.DataFrame:
    """Rebuild exactly the prior 500-dev exclusion and six-part selection."""
    required = {"file_name", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV is missing columns: {sorted(required - set(df.columns))}")

    # This selection and its order intentionally match the Kaggle cells used
    # to produce Part 1. Changing this changes the dataset's provenance.
    pilot = pd.concat([
        df[df["label"] == 0].sample(n=DEV_EXCLUSION_PER_CLASS, random_state=SEED),
        df[df["label"] == 1].sample(n=DEV_EXCLUSION_PER_CLASS, random_state=SEED),
    ])
    remaining = df[~df["file_name"].isin(pilot["file_name"])].drop_duplicates(
        subset="file_name"
    )
    pool = remaining[remaining["label"] == label]
    first = pool.sample(n=FIRST_BLOCK, random_state=SEED)
    unused = pool[~pool["file_name"].isin(first["file_name"])]
    extra = unused.sample(n=PER_CLASS - FIRST_BLOCK, random_state=SEED)
    return pd.concat([first, extra]).reset_index(drop=True)


def prepare_part(part: int, input_root: Path, output_dir: Path) -> Path:
    if part not in PART_RANGES:
        raise ValueError(f"Part must be one of {sorted(PART_RANGES)}")
    csv_path = locate_source(input_root)
    root = csv_path.parent
    df = pd.read_csv(csv_path)
    if not df["label"].isin([0, 1]).all():
        raise ValueError("Expected binary label values 0 (REAL) and 1 (FAKE)")

    real = selected_per_class(df, 0)
    fake = selected_per_class(df, 1)
    start, end = PART_RANGES[part]
    selected = pd.concat([real.iloc[start:end], fake.iloc[start:end]]).reset_index(drop=True)
    expected = 2 * (end - start)

    if len(selected) != expected or not selected["file_name"].is_unique:
        raise RuntimeError("Unexpected selection size or duplicate source filename")

    split = "train_pool" if part <= 5 else "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    name = "ai_vs_human_part1.zip" if part == 1 else f"ai_vs_human_final_part{part}.zip"
    zip_path = output_dir / name
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {zip_path}")

    records = []
    print(f"Source: {csv_path}", flush=True)
    print(f"Part {part}/6 | split={split} | expected images={expected}", flush=True)
    print(f"Free space: {shutil.disk_usage(output_dir).free / 1e9:.2f} GB", flush=True)

    # Write directly to .zip to avoid the earlier .tmp rename issue. If the
    # kernel is interrupted, delete that incomplete zip before retrying.
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for i, row in selected.iterrows():
                relative_source = Path(str(row["file_name"]))
                if relative_source.is_absolute() or ".." in relative_source.parts:
                    raise ValueError(f"Unsafe CSV file_name: {relative_source}")
                source = root / relative_source
                if not source.is_file():
                    raise FileNotFoundError(f"Missing source image: {source}")
                filename = f"part{part}_{i:05d}{source.suffix.lower()}"
                image_path = f"images/{filename}"
                z.write(source, arcname=image_path)
                records.append({
                    "path": image_path,
                    "label": int(row["label"]),
                    "generator": "real" if int(row["label"]) == 0 else "unknown",
                    "source_id": str(row["file_name"]),
                    "split": split,
                })
                if (i + 1) % 100 == 0:
                    print(f"Saved: {i + 1}/{expected}", flush=True)
            manifest = pd.DataFrame(records)
            z.writestr(f"manifest_part{part}.csv", manifest.to_csv(index=False))
    except Exception:
        if zip_path.exists():
            zip_path.unlink()  # Do not leave a corrupt archive looking finished.
        raise

    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise RuntimeError(f"ZIP integrity check failed: {zip_path}")
        names = [n for n in z.namelist() if n.startswith("images/")]
        if len(names) != expected:
            raise RuntimeError(f"Expected {expected} images inside ZIP, found {len(names)}")

    counts = manifest["label"].value_counts().to_dict()
    if counts != {0: end - start, 1: end - start}:
        raise RuntimeError(f"Incorrect class balance: {counts}")
    print(f"SUCCESS: {zip_path} | {expected} images | {zip_path.stat().st_size / 1e9:.2f} GB")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    prepare_part(args.part, args.input_root, args.output_dir)


if __name__ == "__main__":
    main()
