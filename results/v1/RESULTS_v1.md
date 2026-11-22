# Results v1 — image-only detectors (Güney)

Frozen snapshot, 2026-11-22, code at commit `1eb5f3b`. The JSON files in this
folder are copies of `results/*.json` at that point; later experiments overwrite
the files in `results/`, never these.

Setup shared by all four runs: ImageNet-pretrained backbone, all weights
fine-tuned, AdamW lr 1e-4, weight decay 1e-4, cosine decay, batch 32, 5 epochs,
patience 2, seed 42, horizontal flip as the only augmentation, single run per
cell (no seed variance yet). Device: Apple MPS. Predictions use argmax (threshold 0.5).

Shared test: Synthbuster fakes (9 generators x 1000) + RAISE-1k reals (999),
so overall is 9000 fake : 999 real. Read `macro_f1` there; `f1` is the FAKE-class
F1 and is high even for a model that calls everything fake.

## Main table

| Model | Train data | Best epoch | Val macro_f1 | Test acc | Test macro_f1 | Shared acc | Shared f1 | Shared macro_f1 | Reals correct |
|---|---|---|---|---|---|---|---|---|---|
| resnet50 | cifake | 4 | 0.967 | 0.973 | 0.973 | 0.900 | 0.947 | 0.475 | 1/999 |
| vit_b_16 | cifake | 4 | 0.981 | 0.980 | 0.980 | 0.889 | 0.941 | 0.542 | 93/999 |
| resnet50 | tiny_genimage | 5 | 0.950 | 0.933 | 0.933 | 0.727 | 0.825 | 0.604 | 848/999 |
| vit_b_16 | tiny_genimage | 5 | 0.900 | 0.894 | 0.894 | 0.649 | 0.765 | 0.537 | 780/999 |

## Shared test per generator (accuracy / fake recall)

Each cell scores that generator's 1000 fakes against the same 999 reals.

| Generator | resnet50 x cifake | vit_b_16 x cifake | resnet50 x tiny_genimage | vit_b_16 x tiny_genimage |
|---|---|---|---|---|
| dalle2 | 0.501 / 1.000 | 0.523 / 0.953 | 0.686 / 0.524 | 0.667 / 0.553 |
| dalle3 | 0.501 / 1.000 | 0.544 / 0.994 | 0.837 / 0.825 | 0.726 / 0.671 |
| firefly | 0.501 / 1.000 | 0.543 / 0.992 | 0.623 / 0.397 | 0.619 / 0.458 |
| glide | 0.500 / 0.999 | 0.531 / 0.969 | 0.910 / 0.972 | 0.876 / 0.971 |
| midjourney-v5 | 0.501 / 1.000 | 0.536 / 0.979 | 0.802 / 0.756 | 0.725 / 0.669 |
| stable-diffusion-1-3 | 0.501 / 1.000 | 0.546 / 0.999 | 0.824 / 0.800 | 0.739 / 0.697 |
| stable-diffusion-1-4 | 0.501 / 1.000 | 0.546 / 0.999 | 0.804 / 0.759 | 0.722 / 0.664 |
| stable-diffusion-2 | 0.501 / 1.000 | 0.525 / 0.957 | 0.694 / 0.540 | 0.590 / 0.400 |
| stable-diffusion-xl | 0.501 / 1.000 | 0.526 / 0.958 | 0.851 / 0.853 | 0.705 / 0.630 |

## Observations (to be tested in v2)

1. CIFAKE-trained models call almost every shared-test image FAKE. Checked: the
   same images downscaled to 32x32 get FAKE rates of 42% (real), 49% (SDXL),
   70% (DALL·E 3), so the cause is the 32x32 resolution of CIFAKE (domain shift),
   not a bug.
2. Tiny-GenImage training mostly removes this: 848/999 reals correct for ResNet-50.
3. GLIDE, the only shared-test generator also present in Tiny-GenImage training,
   scores best. Unseen generators are mixed: SDXL and DALL·E 3 good; Firefly,
   DALL·E 2 and SD 2 weak.
4. On Tiny-GenImage ViT is below ResNet everywhere, while train loss fell to
   0.004 and val F1 stayed at 0.90 (overfitting). Hypothesis, not tested: 18k
   images are too few for ViT, which lacks the CNN's locality bias.

## Open questions for v2

| # | Experiment | Question |
|---|---|---|
| 1 | ROC-AUC from saved probabilities | Is the low shared-test score a ranking failure or only a wrong 0.5 threshold? |
| 2 | 3 seeds per Tiny-GenImage cell | Is the ResNet vs ViT gap larger than seed noise? |
| 3 | ViT linear probe (frozen backbone) | Does limiting trainable weights fix the overfitting? |
| 4 | JPEG robustness (shared test re-compressed at q 95/75/50) | Does the model rely on JPEG traces? |
| 5 | Leave-one-generator-out on Tiny-GenImage | How much does score drop on a generator never seen in training? |
| 6 | Grad-CAM | Which image regions drive the decision? |

Checkpoints of these four runs are kept locally in `checkpoints/v1/` (not in git).
