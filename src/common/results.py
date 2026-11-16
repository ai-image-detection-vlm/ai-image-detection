"""Saving run results in one format so the group table can be built automatically."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def save_run(
    student: str,
    model: str,
    dataset: str,
    split: str,
    metrics: dict,
    config: dict,
    device: str,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Write one run to results/<student>__<model>__<dataset>__<split>.json.

    Re-running the same experiment overwrites its file, so the folder always
    holds the latest result of each (student, model, dataset, split).
    """
    record = {
        "student": student,
        "model": model,
        "dataset": dataset,
        "split": split,
        "metrics": metrics,
        "config": config,
        "device": device,
        "machine": platform.platform(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{student}__{model}__{dataset}__{split}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def load_runs(results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Read every saved run, sorted by file name."""
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]
