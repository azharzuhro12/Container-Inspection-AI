"""YOLOv8 Training & Comparative Experiment Script (Dual-YOLOv8: Damage + BIC).

Implements PRD FR-07 & Section 9:
- Loads reproducible seed and hyperparameters from `configs/experiment_config.yaml`.
- Trains `baseline` (`YOLOv8n` damage 640px), `tuned_maritime` (`YOLOv8s` damage 640px),
  and/or `bic_detector` (`YOLOv8n` single-class BIC 640px).
- Saves evaluation metrics (mAP@50, mAP@50-95, Precision, Recall, latency ms/img)
  and copies training curves, confusion matrix, and PR curve to `experiments/`.

Usage:
    python notebooks/train_yolo.py --mode baseline --data data/dataset.yaml
    python notebooks/train_yolo.py --mode bic_detector --data data/bic_dataset.yaml
    python notebooks/train_yolo.py --mode both --data data/dataset.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_single_experiment(
    exp_cfg: Dict[str, Any],
    data_yaml: str,
    seed: int,
    project_dir: Path,
    device: str = "0",
) -> Dict[str, Any]:
    """Run one Ultralytics YOLO training + validation benchmark."""
    from ultralytics import YOLO  # type: ignore

    exp_name = exp_cfg["name"]
    model_weights = exp_cfg["model"]
    aug = exp_cfg.get("augmentation", {})

    model = YOLO(model_weights)
    train_kwargs: Dict[str, Any] = {
        "data": data_yaml,
        "epochs": exp_cfg.get("epochs", 50),
        "imgsz": exp_cfg.get("imgsz", 640),
        "batch": exp_cfg.get("batch", 16),
        "optimizer": exp_cfg.get("optimizer", "auto"),
        "lr0": exp_cfg.get("lr0", 0.01),
        "cos_lr": exp_cfg.get("cos_lr", False),
        "weight_decay": exp_cfg.get("weight_decay", 0.0005),
        "seed": seed,
        "deterministic": True,
        "project": str(project_dir),
        "name": exp_name,
        "exist_ok": True,
        "device": device,
        "plots": True,
        "save_period": 5,  # Periodic checkpointing for Colab/Kaggle GPU resilience
        **aug,
    }

    t0 = time.perf_counter()
    model.train(**train_kwargs)
    train_duration_s = time.perf_counter() - t0

    val_results = model.val(data=data_yaml, imgsz=exp_cfg.get("imgsz", 640), device=device)
    box_metrics = val_results.box
    speed = getattr(val_results, "speed", {})
    infer_ms = float(speed.get("inference", 0.0)) + float(speed.get("preprocess", 0.0)) + float(speed.get("postprocess", 0.0))
    fps = (1000.0 / infer_ms) if infer_ms > 0 else 0.0

    # Copy best weights to weights/ directory if this is the tuned run
    best_pt = project_dir / exp_name / "weights" / "best.pt"
    if best_pt.exists():
        weights_out = Path("weights") / f"{exp_name}_best.pt"
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, weights_out)

    return {
        "experiment": exp_name,
        "model": model_weights,
        "imgsz": exp_cfg.get("imgsz", 640),
        "epochs": exp_cfg.get("epochs", 50),
        "mAP50": round(float(box_metrics.map50), 4),
        "mAP50_95": round(float(box_metrics.map), 4),
        "precision": round(float(box_metrics.mp), 4),
        "recall": round(float(box_metrics.mr), 4),
        "latency_ms": round(infer_ms, 2),
        "fps": round(fps, 2),
        "train_time_s": round(train_duration_s, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare YOLO container inspection models.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data", default="data/dataset.yaml")
    parser.add_argument("--mode", choices=["baseline", "tuned_maritime", "bic_detector", "both"], default="baseline")
    parser.add_argument("--device", default="cpu", help="CUDA device id (e.g. '0') or 'cpu'")
    parser.add_argument("--out-dir", default="experiments/yolo_runs")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    seed = int(cfg["project"]["seed"])
    project_dir = Path(args.out_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    modes = ["baseline", "tuned_maritime"] if args.mode == "both" else [args.mode]
    records: List[Dict[str, Any]] = []

    for mode in modes:
        print(f"\n=== Running YOLO experiment: {mode} ===")
        metrics = train_single_experiment(
            exp_cfg=cfg["yolo"][mode],
            data_yaml=args.data,
            seed=seed,
            project_dir=project_dir,
            device=args.device,
        )
        records.append(metrics)
        print(json.dumps(metrics, indent=2))

    df = pd.DataFrame(records)
    summary_csv = Path("experiments/yolo_comparison.csv")
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv, index=False)
    print(f"\n[OK] Saved YOLO experiment comparison to: {summary_csv}")


if __name__ == "__main__":
    main()

