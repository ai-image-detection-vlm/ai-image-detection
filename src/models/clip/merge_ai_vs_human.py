"""Merge/validate the six AI-vs-Human Kaggle parts without changing labels.

Supports extracted folders AND ZIP archives, selecting each part once. No
model or dataset is placed into the Git repository: default output is ~/data.

Examples:
  python -m src.models.clip.merge_ai_vs_human --verify-existing
  python -m src.models.clip.merge_ai_vs_human --verify-existing --hash-content
  python -m src.models.clip.merge_ai_vs_human --input-root ~/Downloads

The existing final dataset is never overwritten automatically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import zipfile
from collections import Counter
from pathlib import Path

EXPECTED = {1: 2500, 2: 5000, 3: 5000, 4: 5000, 5: 2500, 6: 4000}
FIELDS = ["path", "label", "generator", "source_id"]


def _safe_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or ".." in p.parts or len(p.parts) != 2 or p.parts[0] != "images":
        raise ValueError(f"Unsafe image path: {path_str}")
    return p


def _read_csv_stream(handle) -> list[dict[str, str]]:
    rows = list(csv.DictReader(handle))
    if not rows or any(not set(FIELDS).issubset(r.keys()) for r in rows):
        raise ValueError("Empty manifest or missing required columns")
    return rows


def load_manifest(directory: Path, part: int) -> tuple[Path, str, list[dict[str, str]]]:
    basename = "ai_vs_human_part1" if part == 1 else f"ai_vs_human_final_part{part}"
    folder = directory / basename
    archive = directory / f"{basename}.zip"
    manifest_name = f"manifest_part{part}.csv"

    # Prefer extracted folders: this avoids a known corrupted Part 3 ZIP.
    if folder.is_dir() and (folder / manifest_name).is_file():
        with (folder / manifest_name).open(newline="", encoding="utf-8") as f:
            return folder, "folder", _read_csv_stream(f)
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            with z.open(manifest_name) as f:
                return archive, "zip", _read_csv_stream(io.TextIOWrapper(f, encoding="utf-8"))
    raise FileNotFoundError(f"Missing extracted folder/ZIP for Part {part} under {directory}")


def read_parts(directory: Path):
    all_records = []
    source_ids = set()
    output_paths = set()
    for part, expected in EXPECTED.items():
        base, kind, rows = load_manifest(directory, part)
        if len(rows) != expected:
            raise ValueError(f"Part {part}: expected {expected} records, got {len(rows)}")
        counts = Counter(int(r["label"]) for r in rows)
        if counts != {0: expected // 2, 1: expected // 2}:
            raise ValueError(f"Part {part}: invalid class balance {counts}")
        for r in rows:
            image_path = _safe_path(r["path"])
            source_id = r["source_id"]
            if not source_id:
                raise ValueError("Missing source_id")
            if source_id in source_ids:
                raise ValueError(f"Duplicate source ID across parts: {source_id}")
            if str(image_path) in output_paths:
                raise ValueError(f"Duplicate image path: {image_path}")
            if kind == "folder" and not (base / image_path).is_file():
                raise FileNotFoundError(base / image_path)
            source_ids.add(source_id)
            output_paths.add(str(image_path))
            all_records.append({
                "part": part, "base": base, "kind": kind,
                "path": str(image_path), "label": int(r["label"]),
                "generator": r["generator"], "source_id": source_id,
            })
        print(f"Part {part}: OK ({len(rows)} images; {kind})", flush=True)

    if len(all_records) != 24_000 or len(source_ids) != 24_000:
        raise ValueError("Incorrect total or repeated source ID")
    pool = [r for r in all_records if r["part"] < 6]
    test = [r for r in all_records if r["part"] == 6]
    if Counter(r["label"] for r in pool) != {0: 10_000, 1: 10_000}:
        raise ValueError("Train pool balance is incorrect")
    if Counter(r["label"] for r in test) != {0: 2_000, 1: 2_000}:
        raise ValueError("Test balance is incorrect")
    return all_records, pool, test


def _read_existing_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as f:
        return _read_csv_stream(f)


def verify_existing(output: Path, hash_content: bool = False) -> None:
    pool = _read_existing_manifest(output / "manifest_train_pool.csv")
    test = _read_existing_manifest(output / "manifest_test.csv")
    if len(pool) != 20_000 or len(test) != 4_000:
        raise ValueError(f"Wrong manifest sizes: {len(pool)} train-pool, {len(test)} test")
    if Counter(int(r["label"]) for r in pool) != {0: 10_000, 1: 10_000}:
        raise ValueError("Wrong train-pool class counts")
    if Counter(int(r["label"]) for r in test) != {0: 2_000, 1: 2_000}:
        raise ValueError("Wrong test class counts")

    seen_ids = set()
    seen_paths = set()
    seen_hashes = {}
    for i, r in enumerate(pool + test, 1):
        sid = r["source_id"]
        p = _safe_path(r["path"])
        if not sid or sid in seen_ids:
            raise ValueError(f"Repeated or empty source_id: {sid}")
        if str(p) in seen_paths:
            raise ValueError(f"Repeated output filename: {p}")
        source = output / p
        if not source.is_file():
            raise FileNotFoundError(source)
        seen_ids.add(sid)
        seen_paths.add(str(p))
        if hash_content:
            with source.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest in seen_hashes:
                raise ValueError(
                    f"Exact-byte duplicate images: {seen_hashes[digest]} and {source}"
                )
            seen_hashes[digest] = source
        if i % 3000 == 0:
            print(f"Validated {i}/24000 images", flush=True)
    print("SUCCESS: 20,000 train/val + 4,000 test, 24,000 unique source IDs")
    if hash_content:
        print("SUCCESS: 24,000 unique SHA-256 file contents")
    print("Note: SHA-256 cannot detect visually identical but re-encoded images.")


def save_manifest(path: Path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({key: r[key] for key in FIELDS})


def merge(input_root: Path, output: Path) -> None:
    all_records, pool, test = read_parts(input_root)  # validate before copying
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Output already populated: {output}; use --verify-existing instead"
        )
    output.mkdir(parents=True, exist_ok=True)
    for part in EXPECTED:
        records = [r for r in all_records if r["part"] == part]
        base, kind = records[0]["base"], records[0]["kind"]
        if kind == "zip":
            with zipfile.ZipFile(base) as z:
                for r in records:
                    target = output / r["path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(r["path"]) as fsrc, target.open("wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst)
        else:
            for r in records:
                target = output / r["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base / r["path"], target)
        print(f"Copied Part {part}/6", flush=True)

    save_manifest(output / "manifest_train_pool.csv", pool)
    save_manifest(output / "manifest_test.csv", test)
    verify_existing(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("~/Downloads").expanduser())
    parser.add_argument("--output-root", type=Path, default=Path("~/data/ai_vs_human_final24k").expanduser())
    parser.add_argument("--verify-existing", action="store_true", help="Validate existing output without copying")
    parser.add_argument("--hash-content", action="store_true", help="Also reject exact-byte duplicate images")
    args = parser.parse_args()
    output = args.output_root.expanduser()
    if args.verify_existing:
        verify_existing(output, hash_content=args.hash_content)
    else:
        merge(args.input_root.expanduser(), output)
        if args.hash_content:
            verify_existing(output, hash_content=True)


if __name__ == "__main__":
    main()
