#!/usr/bin/env python3
"""Build a separate, exact-deduplicated ELSA D3 dataset from existing files.

Read-only toward the ORIGINAL dataset and Git repository. No images downloaded,
copied, overwritten or deleted. Only writes new CSV manifests and an audit
report to --output-root when --apply is provided.

Policy:
  1. Hash EVERY image in the original 24k pool+held-out test.
  2. Remove ALL occurrences of any SHA-256 duplicate group (including within
     one split). This conservatively removes likely placeholders/reused images.
  3. Preserve original pool vs held-out test assignment for retained examples.
  4. Downsample the larger class to match the smaller class SEPARATELY within
     each partition. Sample FAKE stratified by generator, with seed=42.
  5. Produce two new manifests with absolute paths to ORIGINAL images.
  6. Train NEW probes with --dataset elsa_d3_dedup_v1 to avoid old caches,
     split JSON and result files. Do NOT use old ELSA trained heads for this.

Run:
    python ~/Downloads/build_elsa_clean.py
    python ~/Downloads/build_elsa_clean.py --apply
    python ~/Downloads/build_elsa_clean.py --verify

The old 24k data, training results, and manifests remain untouched.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import os
import tempfile
from pathlib import Path
from collections import Counter, defaultdict

COLUMNS = ("path", "label", "generator", "caption", "source_id")
PARTITIONS = ("train_pool", "test")

def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rd = csv.DictReader(handle)
        fields = rd.fieldnames or []
        for required in COLUMNS:
            if required not in fields:
                raise ValueError(f"{path}: missing column {required}")
        rows = list(rd)
    if not rows:
        raise ValueError(f"{path}: empty CSV")
    return rows

def file_sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def make_entry(raw, root):
    r = dict(raw)
    path = Path(r["path"])
    if not path.is_absolute():
        if ".." in path.parts:
            raise ValueError(f"Unsafe relative path: {path}")
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size <= 0:
        raise ValueError(f"Empty image: {path}")
    r["path"] = str(path)
    r["label"] = str(int(r["label"]))
    if r["label"] not in ("0", "1"):
        raise ValueError(f"Invalid label: {r['label']}")
    return r

def load_source(root):
    result = {}
    for name in PARTITIONS:
        fname = "manifest_train_pool.csv" if name == "train_pool" else "manifest_test.csv"
        result[name] = [make_entry(x, root) for x in csv_rows(root / fname)]
    return result

def drop_and_balance(source, duplicate_hashes, by_row_hash, seed=42):
    selected = {}
    for part_index, part in enumerate(PARTITIONS):
        filtered = [(row, sha) for row, sha in zip(source[part], by_row_hash[part])
                    if sha not in duplicate_hashes]
        by_class = {label: [(idx, row) for idx, (row, _) in enumerate(filtered)
                            if int(row["label"]) == label] for label in (0, 1)}
        keep_each = min(map(len, by_class.values()))
        if keep_each < 10:
            raise ValueError(f"{part}: too few examples left per class ({keep_each})")

        chosen = []
        for label in (0, 1):
            candidates = by_class[label]
            if len(candidates) == keep_each:
                chosen += candidates
                continue
            groups = defaultdict(list)
            for item in candidates:
                groups[item[1]["generator"]].append(item)
            generator_counts = {g: len(items) for g, items in groups.items()}
            total = len(candidates)
            quotas = {g: (keep_each * n) // total for g, n in generator_counts.items()}
            rest = keep_each - sum(quotas.values())
            # Correct Hamilton remainder ordering (descending fractional remainder).
            remainders = sorted(groups, key=lambda g: (-(keep_each * generator_counts[g] % total), g))
            for g in remainders[:rest]:
                quotas[g] += 1
            rng = random.Random(seed + part_index * 100 + label)
            for g in sorted(groups):
                items = groups[g]
                chosen.extend(rng.sample(items, quotas[g]))
        selected[part] = [row for _, row in sorted(chosen, key=lambda x: x[0])]
    return selected

def validate_new(selected, expect_unique=True):
    hashes, ids, paths = {}, set(), set()
    counts = {}
    for part in PARTITIONS:
        counts[part] = dict(Counter(row["label"] for row in selected[part]))
        if counts[part].get("0", 0) != counts[part].get("1", 0):
            raise AssertionError(f"Unbalanced classes in {part}: {counts[part]}")
        for row in selected[part]:
            if row["path"] in paths:
                raise AssertionError(f"Repeated path {row['path']}")
            paths.add(row["path"])
            sid = row["source_id"]
            if not sid or sid in ids:
                raise AssertionError(f"Missing/repeated source_id: {sid!r}")
            ids.add(sid)
            sha = file_sha(Path(row["path"]))
            if sha in hashes:
                raise AssertionError(f"Exact duplicate found: {row['path']} vs {hashes[sha]}")
            hashes[sha] = row["path"]
    return counts

def write_csv_atomic(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite existing outputs; protects previous clean experiments.
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as tf:
        writer = csv.DictWriter(tf, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in COLUMNS})
        temp = Path(tf.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def verify(out):
    selected = {}
    for part in PARTITIONS:
        name = "manifest_train_pool.csv" if part == "train_pool" else "manifest_test.csv"
        selected[part] = [make_entry(r, out) for r in csv_rows(out / name)]
    counts = validate_new(selected)
    print("VERIFIED: no SHA-256 duplicates or repeated source IDs, balanced pool/test")
    for part in PARTITIONS:
        print(f"  {part}: {len(selected[part])}, labels={counts[part]}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=Path.home() / "data/elsa_d3_final24k")
    p.add_argument("--output-root", type=Path, default=Path.home() / "data/elsa_d3_dedup_v1")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="Write clean manifests and report")
    action.add_argument("--verify", action="store_true", help="Verify existing clean manifests")
    args = p.parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Output must be separate from source dataset folder")
    if args.verify:
        verify(output_root)
        return
    source = load_source(source_root)
    all_hashes = defaultdict(list)
    by_row_hash = {}
    for part in PARTITIONS:
        by_row_hash[part] = []
        print(f"Hashing {part}: {len(source[part])} images...", flush=True)
        for i, row in enumerate(source[part], 1):
            h = file_sha(Path(row["path"]))
            by_row_hash[part].append(h)
            all_hashes[h].append((part, row))
            if i % 5000 == 0:
                print(f"  {i}/{len(source[part])}", flush=True)

    duplicate_groups = {sha: rows for sha, rows in all_hashes.items() if len(rows) > 1}
    cross_split_groups = {sha: rows for sha, rows in duplicate_groups.items()
                          if len({part for part, row in rows}) > 1}
    removed = Counter()
    for part in PARTITIONS:
        removed[part] = sum(sha in duplicate_groups for sha in by_row_hash[part])
    selected = drop_and_balance(source, set(duplicate_groups), by_row_hash)
    print(f"\nExact duplicate groups: {len(duplicate_groups)}; original pool/test cross-groups: "
          f"{len(cross_split_groups)}")
    for part in PARTITIONS:
        print(f"  {part}: original {len(source[part])}, removed duplicated rows {removed[part]}, "
              f"clean balanced {len(selected[part])} "
              f"{dict(Counter(row['label'] for row in selected[part]))}")
    print("No original image or manifest will be changed.")

    if not args.apply:
        print("\nDRY RUN ONLY. If these counts are acceptable, rerun with --apply.")
        return

    if any(output_root.iterdir()) if output_root.exists() else False:
        raise FileExistsError(f"Output folder is nonempty: {output_root}; choose a fresh --output-root")
    print("\nVerifying selected images (second full SHA pass)...", flush=True)
    validate_new(selected)
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(output_root / "manifest_train_pool.csv", selected["train_pool"])
    write_csv_atomic(output_root / "manifest_test.csv", selected["test"])
    report = {
        "source": str(source_root),
        "output": str(output_root),
        "policy": "Remove all records in any duplicate SHA-256 group; balance within pool/test by stratified downsampling",
        "seed": 42,
        "source_counts": {part: len(source[part]) for part in PARTITIONS},
        "clean_counts": {part: len(selected[part]) for part in PARTITIONS},
        "duplicate_groups": len(duplicate_groups),
        "cross_pool_test_groups": len(cross_split_groups),
        "duplicate_row_counts_by_partition": dict(removed),
        "duplicate_group_examples": [
            {"sha256": sha, "examples": [{"part": part, "path": row["path"], "label": row["label"]}
                                        for part, row in records[:5]],
             "total": len(records)}
            for sha, records in sorted(duplicate_groups.items())
        ],
    }
    (output_root / "dedup_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"CREATED: {output_root}")
    print("IMPORTANT: use NEW --dataset elsa_d3_dedup_v1 for all six ELSA runs; "
          "old results must not be represented as leakage-free.")
    print("Run --verify before training.")

if __name__ == "__main__":
    main()
