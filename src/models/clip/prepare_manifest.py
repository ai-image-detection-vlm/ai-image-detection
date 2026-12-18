"""Convert a labeled image CSV + image folder to the project's ManifestDataset CSV.

Example (from the repository root):
python -m src.models.clip.prepare_manifest \
    --csv ~/data/ai_vs_human/train.csv \
    --images ~/data/ai_vs_human \
    --out ~/data/ai_vs_human/group_manifest.csv

Labels accepted: 0/1 (0=REAL, 1=FAKE) or real/fake/human/ai.
The script DOES NOT download data or modify shared src/common/ code.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_COLUMNS = ("file_name", "filename", "image_path", "path", "image", "id")
LABEL_COLUMNS = ("label", "target", "class")


def label_to_int(value: str) -> int:
    key = str(value).strip().lower()
    if key in {"0", "real", "human", "authentic"}:
        return 0
    if key in {"1", "fake", "ai", "synthetic", "generated", "ai-generated"}:
        return 1
    raise ValueError(f"Unknown label {value!r}; check REAL=0, FAKE=1 against source documentation")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, required=True, help="Labeled training CSV")
    ap.add_argument("--images", type=Path, required=True, help="Folder holding uncompressed images")
    ap.add_argument("--out", type=Path, required=True, help="Result CSV path")
    ap.add_argument("--file-column", help="Override image column, e.g. file_name")
    ap.add_argument("--label-column", help="Override label column, e.g. label")
    args = ap.parse_args()
    csv_path = args.csv.expanduser().resolve()
    image_root = args.images.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not csv_path.is_file() or not image_root.is_dir():
        raise FileNotFoundError(f"Check CSV and image folder: {csv_path}, {image_root}")

    # Build a file index once, accepting nested Kaggle directories.
    images = [p for p in image_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    by_name: dict[str, list[Path]] = {}
    by_stem: dict[str, list[Path]] = {}
    for path in images:
        by_name.setdefault(path.name, []).append(path)
        by_stem.setdefault(path.stem, []).append(path)
    print(f"Discovered {len(images)} image files", flush=True)

    converted = []
    missing = []
    ambiguous = []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        columns = rows.fieldnames or []
        image_col = args.file_column or next((c for c in IMAGE_COLUMNS if c in columns), None)
        label_col = args.label_column or next((c for c in LABEL_COLUMNS if c in columns), None)
        print("CSV columns:", columns)
        if image_col not in columns or label_col not in columns:
            raise ValueError("CSV columns do not match; use --file-column and --label-column")
        for row in rows:
            name = str(row[image_col]).strip()
            label = label_to_int(row[label_col])
            direct = image_root / name
            if direct.is_file():
                candidate = [direct]
            else:
                candidate = by_name.get(Path(name).name, [])
                if not candidate:
                    candidate = by_stem.get(Path(name).stem, [])
            if len(candidate) == 0:
                missing.append(name)
                continue
            if len(candidate) != 1:
                ambiguous.append(name)
                continue
            # Absolute paths are accepted by pathlib's base / path behavior.
            converted.append({"path": str(candidate[0].resolve()), "label": label, "generator": "unknown"})
    counts = Counter(row["label"] for row in converted)
    print(f"Matched: {len(converted)} | REAL={counts[0]} FAKE={counts[1]}")
    print(f"Missing: {len(missing)}, ambiguous filenames: {len(ambiguous)}")
    if missing:
        print("First missing filenames:", missing[:5])
    if ambiguous:
        print("First ambiguous filenames:", ambiguous[:5])
    if missing or ambiguous:
        raise RuntimeError("Not writing incomplete manifest. Fix paths / ambiguous names first")
    if min(counts[0], counts[1]) == 0:
        raise ValueError("Both REAL and FAKE must be present")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "generator"])
        writer.writeheader()
        writer.writerows(converted)
    print("Manifest saved:", out)


if __name__ == "__main__":
    main()
