# STU2 — Reproducible data preparation

These scripts belong under `src/models/clip/`; they do not change `src/common/`.
**Do not commit datasets, ZIP files, embeddings, model checkpoints or API tokens.**
The final models are **OpenAI CLIP ViT-B/16 and Google SigLIP ViT-B/16-224**.

## AI vs. Human-Generated Images (Kaggle)

Attach the source Kaggle dataset (original `train.csv` beside `train_data/`).
The source label convention must be `0=REAL`, `1=FAKE`.

The **exact existing six-part selection** is fixed to `seed=42`, using:
- Pilot exclusion: 250 real + 250 fake sampled with `random_state=42` from the original CSV.
- First block: 5,000 per class sampled from the remaining pool, `random_state=42`.
- Extra block: 7,000 per class sampled from the unused pool with the same seed.
- Six source-ID-disjoint ranges: 1=(0,1250), 2=(1250,3750), 3=(3750,6250), 4=(6250,8750), 5=(8750,10000), 6=(10000,12000), all **per class**.

In a Kaggle notebook, upload this script (or clone the private repository using your own authorized access), then run:

```bash
python prepare_ai_vs_human.py --part 3 --input-root /kaggle/input --output-dir /kaggle/working
```

Do not regenerate existing successful parts needlessly. Existing Mac files may
be extracted folders rather than ZIPs. To validate the already merged dataset:

```bash
python -m src.models.clip.merge_ai_vs_human --verify-existing
```

Optional **exact-byte** duplicate audit (reads all files, can be slower):

```bash
python -m src.models.clip.merge_ai_vs_human --verify-existing --hash-content
```

To recreate from six part folders/ZIPs (only if final output is absent):

```bash
python -m src.models.clip.merge_ai_vs_human --input-root ~/Downloads \
  --output-root ~/data/ai_vs_human_final24k
```

This produces `manifest_train_pool.csv` (10,000/class) and `manifest_test.csv` (2,000/class). The group's shared `get_or_create_split` handles 90/10 split of the training pool when `official_test_labels` are supplied. Do not reshuffle manifest order after creating the saved split JSON.

Final train commands from project root:

```bash
python -m src.models.clip.train_linear_probe --model clip --dataset ai_vs_human_final24k \
  --manifest ~/data/ai_vs_human_final24k/manifest_train_pool.csv \
  --test-manifest ~/data/ai_vs_human_final24k/manifest_test.csv \
  --batch-size 8 --epochs 20 --lr 0.01
```

Use the identical arguments with `--model siglip` for the second model.

## ELSA D3 (Hugging Face streaming)

The final target is 12,000 per class: 10,000/class train/val pool and 2,000/class test. Fake images cycle through the four generator columns, real images are fetched by URL. Failed URLs are skipped. One image per source row and caption-level exclusion reduce paired-content leakage. **Existing development 500-image rows are excluded.**

```bash
python -m src.models.clip.prepare_elsa_d3 \
  --output-root ~/data/elsa_d3_final24k \
  --exclude-manifest ~/data/elsa_d3_dev500/manifest.csv
```

If interrupted, rerun the **exact same command**. CSV manifests are saved after each successful image and scanned on restart; final images are outside Git. The `--max-rows` limit bounds how far into the streaming source this invocation goes. Resume should not be attempted with a different source dataset revision, target, or seed.

Once **both** final ELSA manifests report the full target, train with:

```bash
python -m src.models.clip.train_linear_probe --model clip --dataset elsa_d3_final24k \
  --manifest ~/data/elsa_d3_final24k/manifest_train_pool.csv \
  --test-manifest ~/data/elsa_d3_final24k/manifest_test.csv \
  --batch-size 8 --epochs 20 --lr 0.01
```

## Limitations

- `source_id` uniqueness catches repeated source filenames/rows, **not** renamed or re-encoded copies of the same image. Optional SHA-256 catches identical bytes, but not perceptual duplicates.
- The AI-vs-Human selection matches the previous Kaggle cells only if its source CSV and row order have not changed.
- ELSA's real URLs may be dead/geoblocked; the collected sample is biased toward accessible URLs. The project should document this and test generalization on the independent Synthbuster+RAISE-1k set.
- The datasets have different generator/resolution distributions and should not be treated as equivalent. Canonical preprocessing from `src/common/` is applied **when training**, not when preparing these archives.
- The group's shared 9,999-image test set remains separate; it must not be used for fitting or selecting hyperparameters.
