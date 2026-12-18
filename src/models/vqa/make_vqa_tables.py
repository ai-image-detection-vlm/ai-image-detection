"""Build the LaTeX tables for the VQA part of the group report straight from results/*.json.

Usage (from the repo root):
    python -m src.models.vqa.make_vqa_tables                  # print all tables
    python -m src.models.vqa.make_vqa_tables --out-dir tables  # also write one .tex per table

Numbers are never typed by hand, so re-running after a new result keeps the report
in sync with the repo.

Style follows the group's Overleaf project: booktabs rules, [htbp], \\small/\\footnotesize,
accuracy and recall in percent (3 / 2 decimals), F1, macro-F1 and ROC-AUC with 4 decimals.
F1 is the FAKE-class F1 (`f1` in the JSONs), the column the project's result table asks for.
"""

import argparse
import json
from pathlib import Path

# src/models/vqa/make_vqa_tables.py -> repo root is three levels up.
RESULTS = Path(__file__).resolve().parents[3] / "results"

MODELS = {"blip_vqa_base": "BLIP-base", "qwen2_vl_2b": "Qwen2-VL-2B"}
DATASETS = {"defactify": "Defactify", "artifact": "ArtiFact"}
GENERATORS = ["dalle2", "dalle3", "firefly", "glide", "midjourney-v5",
              "stable-diffusion-1-3", "stable-diffusion-1-4", "stable-diffusion-2", "stable-diffusion-xl"]
# Same generator names as the other branches' tables in the report.
GEN_NAMES = {"dalle2": "DALL-E 2", "dalle3": "DALL-E 3", "firefly": "Firefly", "glide": "GLIDE",
             "midjourney-v5": "Midjourney v5", "stable-diffusion-1-3": "Stable Diffusion 1.3",
             "stable-diffusion-1-4": "Stable Diffusion 1.4", "stable-diffusion-2": "Stable Diffusion 2",
             "stable-diffusion-xl": "Stable Diffusion XL"}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"kaptan__{name}.json").read_text())


def pct(x: float, d: int = 3) -> str:
    return f"{100 * x:.{d}f}"


def f4(x) -> str:
    return "--" if x is None else f"{x:.4f}"


def runs(zero_shot: bool):
    """(label model, label training, result-file stem) for every run, zero-shot rows first per model."""
    for m, mname in MODELS.items():
        if zero_shot:
            yield mname, "zero-shot", f"{m}_zeroshot__defactify"
        for d, dname in DATASETS.items():
            yield mname, f"LoRA / {dname}", f"{m}__{d}"


def table(label: str, caption: str, colspec: str, head: str, rows: list[str], size: str = "small",
          extra: str = "", fit: bool = True) -> str:
    """fit=True scales the tabular to the text width (\\resizebox); without it the wide
    tables overflow the margin (Overfull \\hbox in the group's Overleaf build)."""
    body = "\n".join(rows)
    open_, close = ("\\resizebox{\\linewidth}{!}{%\n", "}") if fit else ("", "")
    return (f"\\begin{{table}}[htbp]\n\\centering\\{size}\n{extra}\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"{open_}\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
            f"\\end{{tabular}}{close}\n\\end{{table}}\n")


def config_table() -> str:
    c = {m: load(f"{m}__defactify__test")["config"] for m in MODELS}
    epoch_min = {}
    for m in MODELS:
        for d in DATASETS:
            h = load(f"{m}__{d}__test")["config"]["history"]
            # Median, not sum: some epochs include time the laptop spent asleep.
            epoch_min[m, d] = sorted(x["seconds"] for x in h)[len(h) // 2] / 60
    b, q = "blip_vqa_base", "qwen2_vl_2b"
    rows = [
        r"Checkpoint & \modelid{Salesforce/blip-vqa-base} & \modelid{Qwen/Qwen2-VL-2B-Instruct} \\",
        r"Parameters (trainable) & 362.7M (1.47M, 0.41\%) & 2.21B (2.40M, 0.11\%) \\",
        f"Question & ``{c[b]['question']}'' & ``{c[q]['question']}'' \\\\",
        r"Answer $\rightarrow$ label & yes $\rightarrow$ REAL, no $\rightarrow$ FAKE & Yes $\rightarrow$ REAL, No $\rightarrow$ FAKE \\",
        r"Model input & $384\times384$ (resized from 224) & $224\times224$, 64 image tokens \\",
        r"LoRA targets & vision \texttt{qkv}; text \texttt{query}, \texttt{value} & vision \texttt{qkv}; LM \texttt{q\_proj}, \texttt{v\_proj} \\",
        r"Precision & float32 & bfloat16, gradient checkpointing \\",
        f"Epoch time (median), Defactify / ArtiFact & {epoch_min[b, 'defactify']:.0f} / {epoch_min[b, 'artifact']:.0f} min"
        f" & {epoch_min[q, 'defactify']:.0f} / {epoch_min[q, 'artifact']:.0f} min \\\\",
        r"\midrule",
        f"LoRA & \\multicolumn{{2}}{{l}}{{$r={c[b]['lora_r']}$, $\\alpha={c[b]['lora_alpha']}$, dropout {c[b]['lora_dropout']}}} \\\\",
        f"Optimizer & \\multicolumn{{2}}{{l}}{{AdamW, lr $2\\times10^{{-4}}$, weight decay {c[b]['weight_decay']}, cosine schedule}} \\\\",
        f"Batch / epochs & \\multicolumn{{2}}{{l}}{{{c[b]['batch_size']} / at most {c[b]['epochs']}, early stopping patience {c[b]['patience']} on val.\\ macro-F1}} \\\\",
        r"Augmentation & \multicolumn{2}{l}{random horizontal flip} \\",
        f"Seed / hardware & \\multicolumn{{2}}{{l}}{{{c[b]['seed']} / Apple M5 GPU (MPS), 16\\,GB unified memory}} \\\\",
    ]
    return table("tab:vqacfg", "VQA training configuration; the lower block is identical for all four LoRA runs.",
                 # p-columns sized to fit; \resizebox on p-columns shrinks the text too much.
                 r">{\raggedright\arraybackslash}p{0.22\linewidth}>{\raggedright\arraybackslash}p{0.34\linewidth}"
                 r">{\raggedright\arraybackslash}p{0.34\linewidth}",
                 r"Setting & BLIP-base & Qwen2-VL-2B", rows, size="footnotesize", fit=False)


def indomain_table() -> str:
    rows = []
    for mname, train, stem in runs(zero_shot=True):
        t = load(f"{stem}__test")
        m, cfg = t["metrics"], t["config"]
        test_set = "Defactify" if "zeroshot" in stem else train.split("/ ")[1]
        best = "--" if "zeroshot" in stem else str(cfg["best_epoch"])
        rows.append(f"{mname} & {train} & {test_set} & {best} & {m['n']:,} & {pct(m['accuracy'])} & "
                    f"{f4(m['f1'])} & {f4(m['macro_f1'])} & {f4(m.get('auc'))} \\\\")
    return table("tab:vqaindomain", "VQA held-out results on the own test split of each dataset (2,000 REAL, 2,000 FAKE). "
                 "Zero-shot rows are the pretrained models without adaptation, scored on the Defactify test split. "
                 "F1 is computed for the FAKE class.",
                 "lllrrrrrr",
                 r"Model & Training & Test set & Best epoch & Test $n$ & Acc. (\%) & F1 & Macro-F1 & ROC-AUC",
                 rows, size="footnotesize", extra="\\setlength{\\tabcolsep}{4pt}\n")


def shared_table() -> str:
    rows = []
    for mname, train, stem in runs(zero_shot=True):
        m = load(f"{stem}__shared_test")["metrics"]
        fake_rec = m["tp"] / (m["tp"] + m["fn"])
        real_rec = m["tn"] / (m["tn"] + m["fp"])
        rows.append(f"{mname} & {train} & {pct(m['accuracy'])} & {f4(m['f1'])} & {f4(m['macro_f1'])} & "
                    f"{f4(m.get('auc'))} & {pct(fake_rec, 2)} & {pct(real_rec, 2)} \\\\")
    return table("tab:vqashared", "Shared benchmark ($n=9,999$) of the VQA detectors; "
                 "F1 is computed for the FAKE class, class recalls in \\%.",
                 "llrrrrrr", r"Model & Training & Acc. (\%) & F1 & Macro-F1 & ROC-AUC & FAKE rec. & REAL rec.",
                 rows, size="footnotesize", extra="\\setlength{\\tabcolsep}{3.5pt}\n")


def confusion_table() -> str:
    rows = []
    for mname, train, stem in runs(zero_shot=False):
        m = load(f"{stem}__shared_test")["metrics"]
        rows.append(f"{mname} & {train} & {m['tp']:,} & {m['fp']:,} & {m['tn']:,} & {m['fn']:,} \\\\")
    return table("tab:vqaconfusion", "Shared-test confusion counts for the VQA LoRA models ($n=9,999$ each).",
                 "llrrrr", "Model & Training & TP & FP & TN & FN", rows, fit=False)


def generator_table() -> str:
    keys = [(m, d) for m in MODELS for d in DATASETS]
    shared = {k: load(f"{k[0]}__{k[1]}__shared_test")["metrics"]["by_generator"] for k in keys}
    head = "Generator & " + " & ".join(f"{'BLIP' if m.startswith('blip') else 'Qwen'}/{DATASETS[d]}" for m, d in keys)
    rows = [f"{GEN_NAMES[g]} & " + " & ".join(pct(shared[k][g]["recall"], 1) for k in keys) + r" \\"
            for g in GENERATORS]
    return table("tab:vqagenerators", "Shared-test FAKE recall (\\%) per generator for the VQA LoRA models "
                 "(1,000 images per generator).", "lrrrr", head, rows, size="footnotesize",
                 extra="\\setlength{\\tabcolsep}{4pt}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, help="also write <out-dir>/<table>.tex, one file per table")
    args = parser.parse_args()

    header = "% Generated by make_vqa_tables.py from results/*.json; do not edit numbers by hand.\n"
    tables = {"vqa_config": config_table(), "vqa_indomain": indomain_table(), "vqa_shared": shared_table(),
              "vqa_confusion": confusion_table(), "vqa_generators": generator_table()}
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, tex in tables.items():
            (args.out_dir / f"{name}.tex").write_text(header + tex)
    print(header + "\n".join(tables.values()), end="")


if __name__ == "__main__":
    main()
