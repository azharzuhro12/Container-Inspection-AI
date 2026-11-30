"""Dataset Download Utility for Maritime Container Inspection AI.

Supports downloading verified public datasets referenced in the PRD:
1. Container Damage Detection (Roboflow Universe — 4,666 images, YOLO format)
2. Container Damage Instance Segmentation (Roboflow Universe — 6,391 images)
3. Container Number (BIC Code) Single Class Dataset (Kaggle — 4,501 train / 1,002 val / 786 test)

Usage:
    # Roboflow dataset (requires ROBOFLOW_API_KEY env var or --rf-api-key)
    python data/download_data.py --source roboflow --workspace <ws> --project <proj> --version 1

    # Kaggle BIC dataset (requires ~/.kaggle/kaggle.json)
    python data/download_data.py --source kaggle --dataset <owner/dataset-slug>

    # Generate synthetic local sample images for quick offline testing
    python data/download_data.py --source sample
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

RAW_DIR = Path("data/raw")
SAMPLE_DIR = Path("data/samples")


def download_roboflow(
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    export_format: str = "yolov8",
    output_dir: Path = RAW_DIR / "roboflow_damage",
) -> Path:
    """Download a Roboflow Universe dataset in YOLOv8/YOLOv11 format."""
    from roboflow import Roboflow  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download(export_format, location=str(output_dir))
    print(f"[OK] Roboflow dataset downloaded to: {dataset.location}")
    return Path(dataset.location)


def download_kaggle(
    dataset_slug: str,
    output_dir: Path = RAW_DIR / "kaggle_bic",
) -> Path:
    """Download and unzip a Kaggle dataset via the Kaggle CLI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    print(f"[OK] Kaggle dataset downloaded to: {output_dir}")
    return output_dir


def create_synthetic_container_samples(output_dir: Path = SAMPLE_DIR) -> Path:
    """Generate realistic synthetic container inspection images for offline smoke testing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("sample_clean_CSQU3054383.jpg", "CSQU 305438 3", False, False),
        ("sample_rust_MSCU1234561.jpg", "MSCU 123456 1", True, False),
        ("sample_severe_HLXU2008410.jpg", "HLXU 200841 0", True, True),
    ]

    for filename, bic_text, add_rust, add_hole in scenarios:
        # Base corrugated steel container wall (maritime blue)
        img = np.full((480, 720, 3), (135, 85, 35), dtype=np.uint8)
        for x in range(0, 720, 24):
            cv2.rectangle(img, (x, 0), (x + 10, 480), (115, 70, 28), -1)

        # Stencil BIC code plate in upper right
        cv2.putText(
            img,
            bic_text,
            (370, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05,
            (245, 245, 245),
            3,
            cv2.LINE_AA,
        )

        # Optional rust patches (reddish-brown in BGR)
        if add_rust:
            cv2.ellipse(img, (210, 260), (85, 55), 12, 0, 360, (25, 65, 165), -1)
            cv2.ellipse(img, (480, 330), (65, 40), -18, 0, 360, (20, 58, 150), -1)

        # Optional structural puncture / hole
        if add_hole:
            pts = np.array([[310, 190], [395, 205], [380, 275], [295, 260]], dtype=np.int32)
            cv2.fillPoly(img, [pts], (12, 12, 15))

        cv2.imwrite(str(output_dir / filename), img)

    print(f"[OK] Generated {len(scenarios)} synthetic sample images in: {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download maritime container inspection datasets.")
    parser.add_argument("--source", choices=["roboflow", "kaggle", "sample"], default="sample")
    parser.add_argument("--rf-api-key", default=os.getenv("ROBOFLOW_API_KEY", ""))
    parser.add_argument("--workspace", default="container-damage")
    parser.add_argument("--project", default="container-damage-detection")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--dataset", default="container-number-single-class-dataset")
    args = parser.parse_args()

    if args.source == "roboflow":
        if not args.rf_api_key:
            raise SystemExit("Error: Set ROBOFLOW_API_KEY or pass --rf-api-key.")
        download_roboflow(args.rf_api_key, args.workspace, args.project, args.version)
    elif args.source == "kaggle":
        download_kaggle(args.dataset)
    else:
        create_synthetic_container_samples()


if __name__ == "__main__":
    main()

