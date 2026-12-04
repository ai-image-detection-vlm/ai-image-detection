# Results v2 — image-only detectors (Güney)

Snapshot, 2026-11-23, code at commit `8188b20` plus the uncommitted v2 options
(`--freeze-backbone`, `--exclude-generator`, `--tag`, `--jpeg-quality`, `gradcam.py`).
The 48 JSON files in this folder are copies of `results/*.json` at that point.
v1 (`results/v1/`) is unchanged.

Setup is the v1 setup (ImageNet-pretrained, AdamW lr 1e-4, cosine, batch 32,
5 epochs, patience 2, horizontal flip, MPS) unless a row says otherwise.
"Seed 42" is the v1 run; seeds 1 and 2 are new.

Shared test = Synthbuster fakes (9 x 1000) + RAISE-1k reals (999). AUC is
ROC-AUC of P(FAKE), so it ignores the 0.5 threshold; macro_f1 uses argmax.

## 1. ROC-AUC: ranking vs threshold

| Run | Shared macro_f1 | Shared AUC |
|---|---|---|
| resnet50 x cifake | 0.475 | 0.497 |
| vit_b_16 x cifake | 0.542 | 0.652 |
| resnet50 x tiny_genimage | 0.604 | 0.854 |
| vit_b_16 x tiny_genimage | 0.537 | 0.785 |

ResNet x CIFAKE cannot separate the classes at all (AUC ~0.5). The Tiny-GenImage
models rank fakes above reals fairly well; their low macro_f1 is mostly a
threshold that sits in the wrong place for the new domain.

## 2. Seed variance (Tiny-GenImage, 3 seeds: 42, 1, 2)

| Model | Own test macro_f1 | Shared macro_f1 | Shared AUC |
|---|---|---|---|
| resnet50 | 0.933 / 0.935 / 0.937 (mean 0.935, sd 0.002) | 0.604 / 0.614 / 0.594 (0.604, sd 0.010) | 0.854 / 0.852 / 0.832 (0.846, sd 0.012) |
| vit_b_16 | 0.894 / 0.888 / 0.893 (mean 0.892, sd 0.004) | 0.537 / 0.530 / 0.515 (0.527, sd 0.011) | 0.785 / 0.763 / 0.777 (0.775, sd 0.011) |

The ResNet - ViT gap (own test 0.043, shared AUC 0.071) is several times the
seed standard deviation, and every ResNet seed beats every ViT seed on all three
columns. The v1 finding "ResNet > ViT on Tiny-GenImage" holds. With 3 seeds this
is a consistent pattern, not a formal significance test.

## 3. ViT linear probe (backbone frozen, head only, lr 1e-3)

| Run | Val macro_f1 | Own test macro_f1 | Own test AUC | Shared macro_f1 | Shared AUC |
|---|---|---|---|---|---|
| vit_b_16 full fine-tune (3-seed mean) | 0.893 | 0.892 | 0.960 | 0.527 | 0.775 |
| vit_b_16 linear probe | 0.742 | 0.733 | 0.815 | 0.509 | 0.656 |

Freezing the backbone makes everything worse, on own test and on shared test.
So the v1 hypothesis "ViT overfits because too many weights are trained" is not
supported in this simple form: frozen ImageNet features do not contain enough of
the fake/real signal, and fine-tuning is needed. Why full fine-tuning ViT still
stays below ResNet remains open (candidates: locality bias, augmentation, lr).

## 4. JPEG robustness (shared test re-compressed; stored images are q95)

| Run | q95 AUC | q75 AUC | q50 AUC | q30 AUC | q95 / q30 fake recall | q95 / q30 reals correct |
|---|---|---|---|---|---|---|
| resnet50 x cifake | 0.497 | 0.500 | 0.506 | 0.508 | 1.000 / 1.000 | 1 / 1 |
| vit_b_16 x cifake | 0.652 | 0.653 | 0.651 | 0.648 | 0.978 / 0.962 | 93 / 122 |
| resnet50 x tiny_genimage | 0.854 | 0.728 | 0.622 | 0.544 | 0.714 / 0.006 | 848 / 999 |
| vit_b_16 x tiny_genimage | 0.785 | 0.772 | 0.750 | 0.734 | 0.635 / 0.442 | 780 / 858 |

ResNet x Tiny-GenImage collapses under compression: at q75 it already catches
only 14.5% of fakes, at q30 it calls almost everything REAL, and AUC falls to
chance. It relies on fine high-frequency traces that JPEG removes, and stronger
compression makes an image look "real" to it. ViT x Tiny-GenImage loses far
less (AUC -0.05 from q95 to q30). So the better clean-image model (ResNet) is
the less robust one. The CIFAKE models do not change because they were already
not using the shared-test images' content (32x32 domain shift, v1).

## 5. Leave-one-generator-out (ResNet-50, Tiny-GenImage, single seed)

The excluded generator's fakes and the same number of random reals are removed
from train and val; the test sets are untouched. Reference = the 3 full-data
seeds (own-test per-generator values from seeds 1 and 2; seed 42 was trained
before per-generator test scoring existed).

Own test, excluded generator:

| Excluded | AUC full data (seeds 1, 2) | AUC LOGO | Fake recall full data | Fake recall LOGO |
|---|---|---|---|---|
| Midjourney | 0.955, 0.962 | 0.817 | 0.761, 0.821 | 0.337 |
| SD15 | 0.981, 0.984 | 0.960 | 0.919, 0.923 | 0.831 |
| GLIDE | 0.994, 0.996 | 0.988 | 0.986, 0.986 | 0.951 |

Shared test, related generators (AUC):

| Shared-test generator | Full data (3 seeds) | no-Midjourney | no-SD15 | no-GLIDE |
|---|---|---|---|---|
| midjourney-v5 | 0.855–0.880 | 0.654 | 0.840 | 0.860 |
| dalle3 | 0.871–0.907 | **0.499** | 0.865 | 0.875 |
| stable-diffusion-1-3 | 0.856–0.895 | 0.849 | 0.779 | 0.851 |
| stable-diffusion-1-4 | 0.847–0.883 | 0.847 | 0.775 | 0.837 |
| stable-diffusion-2 | 0.775–0.834 | 0.739 | 0.733 | 0.723 |
| glide | 0.979–0.981 | 0.983 | 0.976 | 0.967 |
| overall | 0.832–0.854 | 0.747 | 0.807 | 0.825 |

- Removing Midjourney hurts most: own-test Midjourney recall drops from ~0.79 to
  0.34, and on the shared test DALL·E 3 falls to chance (0.499). Detection of
  DALL·E 3 depended on what the model learned from Midjourney images.
- Removing SD15 hurts the shared-test SD 1.3 / 1.4 (~0.87 -> ~0.78), the same
  model family, but other generators barely move.
- Removing GLIDE costs little: GLIDE is easy and other generators teach enough
  to catch it (0.98 -> 0.97).
- Limits: one seed per LOGO run, and the training set is ~14% smaller, which by
  itself can lower scores a little. The Midjourney and SD15 drops are well
  outside the 3-seed range; the GLIDE drop is at its edge.

## 6. Grad-CAM (v1 checkpoints, 3 shared-test images per group)

Figures: `results/figures/gradcam__<run>__<dataset>.png` (not in git, ~5 MB each).
First look only: ResNet heat maps sit near the image centre on reals as well as
fakes, which could be a centre bias rather than a fake-specific cue. Not yet
quantified and not yet run on the v2 checkpoints.

## Summary for the report

1. CIFAKE-trained detectors do not transfer (AUC 0.50 / 0.65); Tiny-GenImage
   training does (AUC 0.85 / 0.79) but the 0.5 threshold must be recalibrated.
2. ResNet-50 > ViT-B/16 on Tiny-GenImage, consistently over 3 seeds.
3. Freezing the ViT backbone does not help; fine-tuning is needed.
4. ResNet's advantage disappears under JPEG compression; ViT is more robust.
5. Unseen generators cost accuracy, most for Midjourney (and, through it, DALL·E 3).

## Open questions (v3 candidates)

- Threshold calibration on labelled target-domain data. Not done: the group report does not use
  shared-test labels for any threshold or model choice, so this would need a separate labelled set.
- JPEG augmentation in training: does it make ResNet robust without losing clean AUC?
- LOGO with more seeds, and for ViT.
- Grad-CAM quantified (e.g. heat mass in the centre vs border, real vs fake).
