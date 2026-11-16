# Vision-Language Models for AI-Generated Image Detection

CMPE 460 Deep Learning final project (Group 5).
Comparing image-only, CLIP-based and VQA-based detectors for real vs. AI-generated images.

| Student | Role | Models | Datasets |
|---|---|---|---|
| Güney Tepeli | Image-only (`src/models/image_only/`) | ResNet-50, ViT | CIFAKE, Tiny-GenImage |
| Nisanur Üstün | CLIP-based (`src/models/clip/`) | CLIP linear probe, CLIP + CoOp | ELSA D3, AI vs. Human-Generated |
| Nisanur Kaptan | VQA-based (`src/models/vqa/`) | BLIP-base VQA, BLIP-2 + LoRA | Defactify MS COCOAI, ArtiFact |

All six models are also evaluated on a **shared test set** (Synthbuster + RAISE-1k) that no model is trained on.

## Layout

```
src/common/         shared code, owned by Güney; ask before changing
  labels.py         REAL = 0, FAKE = 1 (FAKE is the positive class)
  preprocessing.py  canonical pipeline applied to every image
  data.py           dataset contract: DetectionDataset, FolderDataset, ManifestDataset
  metrics.py        accuracy, precision, recall, F1, per-generator evaluation
  runtime.py        set_seed, get_device (CUDA > MPS > CPU)
  results.py        save_run / load_runs -> results/*.json
src/models/<role>/  each student's own models and training code
scripts/            data preparation (prepare_shared_test.py)
tests/              unit tests for the shared code
results/            one JSON per run (small, committed)
```

## The shared contract

1. **Datasets** subclass `DetectionDataset` and implement only `__len__` and `load_raw(i) -> (PIL.Image, label)`.
   `__getitem__` then applies the canonical preprocessing, checks the label and runs your model's `transform`.
2. **Labels**: always `REAL = 0`, `FAKE = 1` from `src.common.labels`. Never hard-code another convention.
3. **Metrics**: always `src.common.metrics.evaluate(y_true, y_pred)`. Do not compute accuracy/F1 yourself.
4. **Results**: save every run with `src.common.results.save_run(...)`, so the group table is built from `results/`.
5. **Seed**: call `set_seed(42)` at the start of every run.

```python
from src.common.data import FolderDataset
from src.common.metrics import evaluate
from src.common.runtime import get_device, set_seed

set_seed(42)
ds = FolderDataset("~/data/cifake/train", transform=my_model_transform)  # REAL/ and FAKE/ subfolders
...
metrics = evaluate(y_true, y_pred)
```

## Why the canonical preprocessing matters

Real and fake images often differ in format (JPEG photos vs. PNG generations), resolution, aspect ratio and EXIF
rotation. A model can learn these traces instead of generation artifacts and score close to 100% without detecting
anything. Every image therefore goes through: EXIF orientation, RGB, resize shorter side to 224, center crop 224,
JPEG re-encode at quality 95. Model-specific normalization (ImageNet/CLIP mean-std, BLIP's 384 px input) is done
afterwards in each model's own `transform`.

Related reading: *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets* (Grommelt et al., 2024).

## Shared test set

1. Download `synthbuster.zip` (12.4 GB) from <https://zenodo.org/records/10066460> and extract it.
2. Get the RAISE-1k CSV from <https://loki.disi.unitn.it/RAISE/download.html> (RAISE-1k, fill the form yourself).
3. Run:

```bash
python -m scripts.prepare_shared_test --synthbuster-dir ~/data/synthbuster --raise-csv ~/data/RAISE_1k.csv --out-dir ~/data/shared_test
```

The RAISE TIFFs are downloaded, preprocessed and deleted one by one, so the originals never fill the disk.
Load the result with `ManifestDataset("~/data/shared_test/manifest.csv", apply_preprocess=False)` and score it with
`evaluate_by_group(..., dataset.generators)`: each generator's 1000 fakes against the same 1000 real images.

## Rules

- Datasets, model weights and checkpoints never go into the repo (see `.gitignore`).
- Notebooks (Colab/Kaggle) are launchers only: clone, install, `python -m ...`. Code lives in `src/`.
- Write only in your own `src/models/<role>/` folder; changes to `src/common/` go through Güney.
- Add a dependency to `requirements.txt` only after telling the group.

## Tests

```bash
python -m unittest discover -s tests -t . -v
```
