# Vision-Language Models for AI-Generated Image Detection

CMPE 460 Deep Learning final project (Group 5).
Comparing image-only, CLIP-based and VQA-based detectors for real vs. AI-generated images.

| Student | Role | Models | Training method | Datasets |
|---|---|---|---|---|
| Güney Tepeli | Image-only (`src/models/image_only/`) | ResNet-50, ViT | Full fine-tune (both) | CIFAKE, Tiny-GenImage |
| Nisanur Üstün | Vision-language embedding (`src/models/clip/`) | CLIP, SigLIP | Linear probe (both) | ELSA D3, AI vs. Human-Generated |
| Nisanur Kaptan | VQA-based (`src/models/vqa/`) | BLIP-base VQA, Qwen2-VL-2B | LoRA (both) | Defactify MS COCOAI, ArtiFact |

Each student's two models come from different model families, and both are trained with the same method, so a
difference between them is caused by the model and not by the training recipe.

All six models are also evaluated on a **shared test set** (Synthbuster + RAISE-1k) that no model is trained on.

## Layout

```
src/common/         shared code, owned by Güney; ask before changing
  labels.py         REAL = 0, FAKE = 1 (FAKE is the positive class)
  preprocessing.py  canonical pipeline applied to every image
  data.py           dataset contract: DetectionDataset, FolderDataset, ManifestDataset
  metrics.py        accuracy, precision, recall, F1, macro-F1, ROC-AUC, per-generator evaluation
  shared_test.py    load, score and save the shared test set
  runtime.py        set_seed, get_device (CUDA > MPS > CPU)
  results.py        save_run / load_runs -> results/*.json
  splits.py         the group split rule -> splits/<dataset>.json
src/models/<role>/  each student's own models and training code
  vqa/make_vqa_tables.py  builds the VQA LaTeX tables of the report from results/*.json
scripts/            data preparation (prepare_shared_test.py)
tests/              unit tests for the shared code
results/            one JSON per run (small, committed); results/v1/ is a frozen snapshot
splits/             train/val/test indices per dataset (committed, shared by everyone)
```

## The shared contract

1. **Datasets** subclass `DetectionDataset` and implement `__len__`, `load_raw(i) -> (PIL.Image, label)` and a
   `labels` list. `__getitem__` then applies the canonical preprocessing, checks the label and runs your model's `transform`.
2. **Labels**: always `REAL = 0`, `FAKE = 1` from `src.common.labels`. Never hard-code another convention.
3. **Splits**: always `src.common.splits.get_or_create_split(...)`. The first person to run it on a dataset commits
   `splits/<dataset>.json`; everyone else then gets the same indices.
4. **Metrics**: always `src.common.metrics.evaluate(y_true, y_pred, scores=None)`. Do not compute accuracy/F1 yourself. `f1` scores the FAKE class; on imbalanced data also report `macro_f1` (mean of FAKE and REAL F1).
5. **Results**: save every run with `src.common.results.save_run(...)`, so the group table is built from `results/`.
6. **Seed**: call `set_seed(42)` at the start of every run.

```python
from torch.utils.data import Subset
from src.common.data import FolderDataset
from src.common.metrics import evaluate
from src.common.runtime import get_device, set_seed
from src.common.splits import get_or_create_split

set_seed(42)
train_ds = FolderDataset("~/data/cifake/train", transform=my_model_transform)  # REAL/ and FAKE/ subfolders
test_ds = FolderDataset("~/data/cifake/test", transform=my_model_transform)
idx = get_or_create_split("cifake", train_ds.labels, official_test_labels=test_ds.labels)
train, val, test = Subset(train_ds, idx["train"]), Subset(train_ds, idx["val"]), Subset(test_ds, idx["test"])
...
metrics = evaluate(y_true, y_pred)
```

## Split rule

| Case | Rule |
|---|---|
| Dataset has an official test split | Official test = test; val = 10% of official train (stratified) |
| No official split | Stratified 80 / 10 / 10 (train / val / test), seed 42 |
| Large dataset | Capped per class before splitting: train + val ≤ 10,000 per class, test ≤ 2,000 per class |

The cap keeps training budgets comparable: a model should not win because it saw 200k images while another saw 10k.
Saved splits store each dataset's class counts; if your local copy differs (missing files, other version),
loading the split raises an error instead of silently leaking test images into training.

## Why the canonical preprocessing matters

Real and fake images often differ in format (JPEG photos vs. PNG generations), resolution, aspect ratio and EXIF
rotation. A model can learn these traces instead of generation artifacts and score close to 100% without detecting
anything. Every image therefore goes through: EXIF orientation, RGB, resize shorter side to 224, center crop 224,
JPEG re-encode at quality 95. Model-specific normalization (ImageNet/CLIP mean-std, BLIP's 384 px input) is done
afterwards in each model's own `transform`.

Related reading: *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets* (Grommelt et al., 2024).

## Shared test set

You do not need to build it: get `shared_test.zip` (251 MB, MD5 `dce3e8e8bb7b504eb2d97cb0f18b7d6a`)
from Güney and unzip it to `~/data/shared_test`, or set `SHARED_TEST_DIR` to where you unzipped it.
It holds 9 generators x 1000 Synthbuster fakes and 999 RAISE-1k reals (one RAISE file is corrupt on the server).

Every trained model is scored on it, whatever dataset it was trained on:

```python
from src.common.shared_test import load_shared_test, save_shared_test_run

ds = load_shared_test(transform=my_eval_transform)   # images are already canonical
y_pred = ...                                          # your 0/1 predictions, in the order of ds
scores = ...                                          # optional: P(FAKE) per image, same order
save_shared_test_run("student", "model", "train_dataset", ds.labels, y_pred,
                     ds.generators, config, device, scores=scores)
```

This writes `results/<student>__<model>__<train_dataset>__shared_test.json` with the overall metrics and a
`by_generator` entry for each generator (its 1000 fakes against the same 999 reals). Overall is 9 fake : 1 real,
so compare models on `macro_f1`, not `f1`. Image-only example: `src/models/image_only/eval_shared_test.py`.

Please pass `scores` if your model gives a probability (CLIP and VQA can: the softmax or yes/no token
probability for FAKE). Then every entry also gets `auc`. AUC needs no threshold: it is the chance that a random
fake scores higher than a random real. It separates "cannot tell the classes apart" (AUC near 0.5) from
"ranks them well, but the 0.5 threshold is in the wrong place" (high AUC, low macro_f1).

To rebuild the set from the sources:

1. Download `synthbuster.zip` (12.4 GB) from <https://zenodo.org/records/10066460> and extract it.
2. Get the RAISE-1k CSV from <https://loki.disi.unitn.it/RAISE/download.html> (RAISE-1k, fill the form yourself).
3. Run:

```bash
python -m scripts.prepare_shared_test --synthbuster-dir ~/data/synthbuster --raise-csv ~/data/RAISE_1k.csv --out-dir ~/data/shared_test
```

The RAISE TIFFs are downloaded, preprocessed and deleted one by one, so the originals never fill the disk.

## Report tables

The VQA tables in the report are generated from `results/*.json`, not typed by hand. To rebuild them:

```bash
python -m src.models.vqa.make_vqa_tables --out-dir tables
```

This prints all tables and, with `--out-dir`, also writes one `.tex` file per table (`vqa_config`, `vqa_indomain`,
`vqa_shared`, `vqa_confusion`, `vqa_generators`). It uses only the standard library.

## Rules

- Datasets, model weights and checkpoints never go into the repo (see `.gitignore`).
- Notebooks (Colab/Kaggle) are launchers only: clone, install, `python -m ...`. Code lives in `src/`.
- Write only in your own `src/models/<role>/` folder; changes to `src/common/` go through Güney.
- Add a dependency to `requirements.txt` only after telling the group.

## Tests

```bash
python -m unittest discover -s tests -t . -v
```
