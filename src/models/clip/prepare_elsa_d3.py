"""Prepare a balanced ELSA D3 manifest with streaming, resume, and URL skips.

Designed for STU2's frozen CLIP/SigLIP linear-probe experiments.
ELSA D3 is streamed, not fully downloaded. Exactly one real OR generated
image is selected from any one source row, to avoid near-paired leakage.

Default 24k target: 12k REAL and 12k FAKE, split into 10k/class train/val
pool and 2k/class held-out test; do not retrain on the test manifest.

  python -m src.models.clip.prepare_elsa_d3 \\
    --output-root ~/data/elsa_d3_final24k \\
    --exclude-manifest ~/data/elsa_d3_dev500/manifest.csv

Resume using the same command after interruption. Never change target/seed
for a partly built output; two manifests are appended after every image.
Unlike source IDs, duplicate image pixels cannot be excluded without a
separate image-content audit. The 4 generators are chosen round-robin.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
from collections import Counter
from html import unescape
from pathlib import Path

import requests
from PIL import Image

FIELDS = ["path", "label", "generator", "caption", "source_id"]
GENERATOR_SLOTS = 4
MAX_IMAGE_BYTES = 50 * 1024 * 1024


def read_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_caption(value) -> str:
    return " ".join(str(value or "").lower().split())


def source_id_for_row(row) -> str:
    value = row.get("id")
    return str(value) if value is not None and str(value) else str(row["url"])


def chosen_class(source_id: str, seed: int) -> int:
    # Stable choice, unaffected by restarts / skipped old rows.
    digest = hashlib.sha256(f"{seed}:{source_id}".encode()).digest()
    return digest[0] % 2


def split_for_class_index(success_index: int) -> str:
    # Every 6th accepted image of a class goes to test.
    # 12k successes/class -> exactly 10k train-pool and 2k test.
    return "test" if success_index % 6 == 5 else "train_pool"


def get_real_bytes(session: requests.Session, url: str) -> bytes:
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError("Non-HTTP(S) real image URL")
    with session.get(url, timeout=(5, 12), stream=True) as response:
        response.raise_for_status()
        result = bytearray()
        for chunk in response.iter_content(chunk_size=256 * 1024):
            result.extend(chunk)
            if len(result) > MAX_IMAGE_BYTES:
                raise ValueError("Real image exceeds 50 MB safety limit")
        return bytes(result)


def save_valid_image(output: Path, data: bytes, basename: str) -> str:
    if not isinstance(data, bytes) or not data:
        raise ValueError("Missing image bytes")
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        fmt = (img.format or "").lower()
    extension = {"jpeg": "jpg", "jpg": "jpg", "png": "png", "webp": "webp", "gif": "gif", "bmp": "bmp", "tiff": "tiff"}.get(fmt)
    if extension is None:
        raise ValueError(f"Unsupported/unknown image format: {fmt}")
    rel = Path("images") / f"{basename}.{extension}"
    dest = output / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    try:
        partial.write_bytes(data)
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return rel.as_posix()


def prepare(args) -> None:
    # Import here so --help and tests do not require Hugging Face packages.
    from datasets import Image as HFImage, load_dataset

    output = args.output_root.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "manifest_train_pool.csv"
    test_path = output / "manifest_test.csv"

    existing_train = read_rows(train_path)
    existing_test = read_rows(test_path)
    records = existing_train + existing_test
    counts = Counter(int(r["label"]) for r in records)
    if any(counts[k] > args.target_per_class for k in [0, 1]):
        raise ValueError("Existing dataset exceeds target; do not change target on resume")

    # Explicitly hold out the 500 development images, including their source
    # rows and captions to reduce prompt-level train/test leakage.
    excluded_ids, excluded_captions = set(), set()
    for manifest in args.exclude_manifest:
        for r in read_rows(manifest.expanduser()):
            excluded_ids.add(r.get("source_id", ""))
            cap = clean_caption(r.get("caption"))
            if cap:
                excluded_captions.add(cap)

    seen_ids = set(excluded_ids)
    seen_captions = set(excluded_captions)
    for r in records:
        if r["source_id"] in seen_ids:
            raise ValueError(f"Duplicate or dev-set source_id in existing final manifests: {r['source_id']}")
        seen_ids.add(r["source_id"])
        cap = clean_caption(r.get("caption"))
        if cap:
            if cap in seen_captions:
                raise ValueError("Duplicate caption between existing final rows / dev set")
            seen_captions.add(cap)
        if not (output / r["path"]).is_file():
            raise FileNotFoundError(f"Manifest references a missing image: {output / r['path']}")

    # Resuming requires the same args; settings are recorded on first run.
    import json
    settings_path = output / "_preparation_settings.json"
    settings = {"seed": args.seed, "target_per_class": args.target_per_class,
                "exclude_manifest": [str(p.expanduser().resolve()) for p in args.exclude_manifest],
                "dataset": "elsaEU/ELSA_D3", "split": "train"}
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError("Resume settings differ from the first run; refusing to mix datasets")
    elif records:
        raise ValueError("Existing manifests lack preparation settings; cannot safely resume")
    else:
        settings_path.write_text(json.dumps(settings, indent=2))

    print(f"Existing counts: REAL={counts[0]}, FAKE={counts[1]}", flush=True)
    print(f"Excluded dev source IDs: {len(excluded_ids)}", flush=True)
    print("Connecting to ELSA D3 streaming...", flush=True)
    ds = load_dataset("elsaEU/ELSA_D3", split="train", streaming=True)
    for j in range(GENERATOR_SLOTS):
        ds = ds.cast_column(f"image_gen{j}", HFImage(decode=False))

    # Both files persist records after every success (even on Ctrl+C).
    train_exists = train_path.exists()
    test_exists = test_path.exists()
    failed = 0
    accepted = 0
    session = requests.Session()
    try:
        with train_path.open("a", newline="", encoding="utf-8") as tf, \
             test_path.open("a", newline="", encoding="utf-8") as ef:
            tw, ew = csv.DictWriter(tf, FIELDS), csv.DictWriter(ef, FIELDS)
            if not train_exists:
                tw.writeheader(); tf.flush()
            if not test_exists:
                ew.writeheader(); ef.flush()

            for row_index, row in enumerate(ds):
                if row_index >= args.max_rows:
                    print(f"Stopped at --max-rows={args.max_rows}")
                    break
                if counts[0] >= args.target_per_class and counts[1] >= args.target_per_class:
                    break
                sid = source_id_for_row(row)
                caption = str(row.get("original_prompt") or "")
                caption_key = clean_caption(caption)
                if sid in seen_ids or (caption_key and caption_key in seen_captions):
                    continue
                label = chosen_class(sid, args.seed)
                if counts[label] >= args.target_per_class:
                    label = 1 - label
                if counts[label] >= args.target_per_class:
                    continue
                try:
                    if label == 0:
                        data = get_real_bytes(session, unescape(str(row["url"])))
                        generator = "real"
                        stem = f"real_{counts[0]:05d}"
                    else:
                        fake_count = counts[1]
                        j = fake_count % GENERATOR_SLOTS
                        fake_data = row[f"image_gen{j}"]
                        if not isinstance(fake_data, dict) or not fake_data.get("bytes"):
                            raise ValueError(f"Missing bytes in image_gen{j}")
                        data = fake_data["bytes"]
                        generator = str(row[f"model_gen{j}"])
                        stem = f"fake_{fake_count:05d}"

                    rel = save_valid_image(output, data, stem)
                    record = {"path": rel, "label": label, "generator": generator,
                              "caption": caption, "source_id": sid}
                    split = split_for_class_index(counts[label])
                    writer, handle = (ew, ef) if split == "test" else (tw, tf)
                    writer.writerow(record)
                    handle.flush()
                    os.fsync(handle.fileno())

                    seen_ids.add(sid)
                    if caption_key:
                        seen_captions.add(caption_key)
                    counts[label] += 1
                    accepted += 1
                    if accepted % 100 == 0:
                        print(f"REAL={counts[0]}/{args.target_per_class} "
                              f"FAKE={counts[1]}/{args.target_per_class} "
                              f"failed={failed}", flush=True)
                except Exception as exc:
                    failed += 1
                    if failed <= 10 or failed % 100 == 0:
                        print(f"Skipped source row {row_index}: {type(exc).__name__}: {exc}", flush=True)
    finally:
        session.close()

    train, test = read_rows(train_path), read_rows(test_path)
    train_counts = Counter(int(r["label"]) for r in train)
    test_counts = Counter(int(r["label"]) for r in test)
    print("\n--- ELSA D3 SUMMARY ---")
    print("Train + validation:", len(train), dict(train_counts))
    print("Held-out dataset test:", len(test), dict(test_counts))
    print("Generator distribution:", dict(Counter(r["generator"] for r in train + test)))
    print("Failed in this invocation:", failed)
    if train_counts == {0: args.target_per_class * 5 // 6,
                        1: args.target_per_class * 5 // 6} and \
       test_counts == {0: args.target_per_class // 6,
                       1: args.target_per_class // 6}:
        print("SUCCESS! Dataset complete.")
    else:
        print("INCOMPLETE: Resume with the identical command. Do not train yet.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("~/data/elsa_d3_final24k"))
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                        help="Existing development manifest to exclude (repeatable)")
    parser.add_argument("--target-per-class", type=int, default=12_000)
    parser.add_argument("--max-rows", type=int, default=100_000,
                        help="Maximum streamed source rows per invocation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.target_per_class < 6 or args.target_per_class % 6:
        parser.error("--target-per-class must be a positive multiple of 6, at least 6")
    prepare(args)


if __name__ == "__main__":
    main()
