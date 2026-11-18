"""Build the shared test set: Synthbuster (fake) + RAISE-1k (real).

Every model of every student is evaluated on this set, so differences in the
results come from the models and not from the datasets. No model is trained
on it.

Output layout (written under --out-dir):
    real/<raise_id>.jpg
    fake/<generator>/<name>.jpg
    manifest.csv                 columns: path,label,generator

Images are written with preprocess_to_jpeg_bytes, so they are already in
canonical form. Load them with ManifestDataset(..., apply_preprocess=False).

Inputs:
    --synthbuster-dir  extracted synthbuster.zip (one subfolder per generator)
    real images, one of:
      --raise-dir      folder with already downloaded RAISE-1k images (TIFF/JPEG/PNG)
      --raise-csv      RAISE-1k CSV from the RAISE site; each TIFF is downloaded,
                       preprocessed and deleted one by one, so the ~tens of GB of
                       originals never sit on disk together

Usage (from the repo root; the two halves may also run separately):
    python -m scripts.prepare_shared_test --synthbuster-dir ~/data/synthbuster \
        --raise-csv ~/data/RAISE_1k.csv --out-dir ~/data/shared_test
"""

import argparse
import csv
import shutil
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image

from src.common.data import IMAGE_EXTENSIONS
from src.common.labels import FAKE, REAL
from src.common.preprocessing import PreprocessConfig, preprocess_to_jpeg_bytes


def _write_canonical(src: Path, dst: Path, config: PreprocessConfig) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        dst.write_bytes(preprocess_to_jpeg_bytes(img, config))


def process_fakes(synthbuster_dir: Path, out_dir: Path, config: PreprocessConfig) -> list[tuple]:
    """Preprocess every image of every generator subfolder."""
    rows = []
    generators = sorted(d for d in synthbuster_dir.iterdir() if d.is_dir())
    for gen_dir in generators:
        images = sorted(p for p in gen_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        for src in images:
            rel = Path("fake") / gen_dir.name / f"{src.stem}.jpg"
            if not (out_dir / rel).exists():
                _write_canonical(src, out_dir / rel, config)
            rows.append((rel.as_posix(), FAKE, gen_dir.name))
        print(f"  {gen_dir.name}: {len(images)} images")
    if not rows:
        raise FileNotFoundError(f"no generator subfolders with images in {synthbuster_dir}")
    return rows


def process_real_from_dir(raise_dir: Path, out_dir: Path, config: PreprocessConfig) -> list[tuple]:
    rows = []
    for src in sorted(p for p in raise_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        rel = Path("real") / f"{src.stem}.jpg"
        if not (out_dir / rel).exists():
            _write_canonical(src, out_dir / rel, config)
        rows.append((rel.as_posix(), REAL, "real"))
    if not rows:
        raise FileNotFoundError(f"no images found in {raise_dir}")
    return rows


def process_real_from_csv(
    raise_csv: Path, column: str, out_dir: Path, config: PreprocessConfig
) -> list[tuple]:
    """Download each URL in `column`, preprocess it, then delete the original.

    Already processed images are skipped, so an interrupted run can be resumed.
    Failed downloads are reported at the end instead of stopping the run.
    """
    with raise_csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [c.strip() for c in reader.fieldnames or []]
        if column not in fields:
            raise KeyError(f"column {column!r} not in CSV; found {fields}")
        urls = [row[next(k for k in row if k.strip() == column)].strip() for row in reader]
    urls = [u for u in urls if u]

    rows, failed = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, url in enumerate(urls, 1):
            stem = Path(url).stem
            rel = Path("real") / f"{stem}.jpg"
            if not (out_dir / rel).exists():
                tmp_file = Path(tmp) / Path(url).name
                try:
                    with urllib.request.urlopen(url, timeout=120) as resp, tmp_file.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                    _write_canonical(tmp_file, out_dir / rel, config)
                except Exception as exc:  # report and continue; one bad file must not stop 1000 downloads
                    failed.append((url, repr(exc)))
                    continue
                finally:
                    tmp_file.unlink(missing_ok=True)
            rows.append((rel.as_posix(), REAL, "real"))
            if i % 50 == 0:
                print(f"  real: {i}/{len(urls)}")

    if failed:
        print(f"WARNING: {len(failed)} real images failed:")
        for url, err in failed[:10]:
            print(f"  {url}: {err}")
    return rows


def scan_output(out_dir: Path) -> list[tuple]:
    """List every processed image under out_dir, so the manifest covers all runs so far."""
    rows = [(p.relative_to(out_dir).as_posix(), REAL, "real") for p in sorted((out_dir / "real").glob("*.jpg"))]
    for gen_dir in sorted(d for d in (out_dir / "fake").glob("*") if d.is_dir()):
        rows += [(p.relative_to(out_dir).as_posix(), FAKE, gen_dir.name) for p in sorted(gen_dir.glob("*.jpg"))]
    return rows


def write_manifest(rows: list[tuple], out_dir: Path) -> Path:
    path = out_dir / "manifest.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "generator"])
        writer.writerows(rows)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthbuster-dir", type=Path)
    real = parser.add_mutually_exclusive_group()
    real.add_argument("--raise-dir", type=Path)
    real.add_argument("--raise-csv", type=Path)
    parser.add_argument("--raise-column", default="TIFF", help="URL column of the RAISE CSV")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=PreprocessConfig.size)
    parser.add_argument("--jpeg-quality", type=int, default=PreprocessConfig.jpeg_quality)
    args = parser.parse_args(argv)
    if not (args.synthbuster_dir or args.raise_dir or args.raise_csv):
        parser.error("give --synthbuster-dir and/or one of --raise-dir / --raise-csv")

    config = PreprocessConfig(size=args.size, jpeg_quality=args.jpeg_quality)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # The two halves can run separately (e.g. RAISE while Synthbuster is still downloading);
    # the manifest is rebuilt from everything in out_dir after each run.
    if args.synthbuster_dir:
        print("Fake images (Synthbuster):")
        process_fakes(args.synthbuster_dir, args.out_dir, config)
    if args.raise_dir:
        print("Real images (RAISE-1k):")
        process_real_from_dir(args.raise_dir, args.out_dir, config)
    elif args.raise_csv:
        print("Real images (RAISE-1k):")
        process_real_from_csv(args.raise_csv, args.raise_column, args.out_dir, config)

    rows = scan_output(args.out_dir)
    n_real = sum(1 for r in rows if r[1] == REAL)
    path = write_manifest(rows, args.out_dir)
    print(f"Done: {n_real} real, {len(rows) - n_real} fake -> {path}")


if __name__ == "__main__":
    main()
