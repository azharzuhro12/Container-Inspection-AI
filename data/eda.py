"""Exploratory Data Analysis (EDA) & Data Cleaning Audit for YOLO Datasets.

Performs automated checks specified in PRD Section 9 & 11:
- Corrupted / unreadable image detection
- Exact duplicate image detection via MD5 hash
- Empty or missing YOLO label file checks
- Out-of-bounds / malformed bounding box coordinates
- Class distribution & imbalance report
- Bounding box area distribution statistics
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_yolo_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: Dict[int, str] | None = None,
) -> Dict[str, Any]:
    """Run full data quality audit on a YOLO images/ + labels/ split."""
    img_root = Path(images_dir)
    lbl_root = Path(labels_dir)

    image_files = sorted(
        p for p in img_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    corrupt_images: List[str] = []
    duplicate_images: List[Dict[str, str]] = []
    missing_labels: List[str] = []
    empty_labels: List[str] = []
    malformed_boxes: List[str] = []
    seen_hashes: Dict[str, str] = {}

    class_counts: Counter[int] = Counter()
    box_areas: List[float] = []
    resolutions: List[tuple[int, int]] = []

    for img_path in image_files:
        # 1. Duplicate check
        digest = md5_file(img_path)
        if digest in seen_hashes:
            duplicate_images.append({"file": str(img_path), "duplicate_of": seen_hashes[digest]})
        else:
            seen_hashes[digest] = str(img_path)

        # 2. Image integrity check
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            corrupt_images.append(str(img_path))
            continue
        h, w = img.shape[:2]
        resolutions.append((w, h))

        # 3. Label existence & validity
        lbl_path = lbl_root / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(str(img_path))
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_labels.append(str(lbl_path))
            continue

        for ln_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) < 5:
                malformed_boxes.append(f"{lbl_path}:{ln_no} (too few fields)")
                continue
            try:
                cls_id = int(float(parts[0]))
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                malformed_boxes.append(f"{lbl_path}:{ln_no} (non-numeric)")
                continue

            if len(coords) == 4:
                xc, yc, bw, bh = coords
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    malformed_boxes.append(f"{lbl_path}:{ln_no} (out of range)")
                    continue
                box_areas.append(bw * bh)
            else:
                # Segmentation polygon coordinates (normalized x, y pairs)
                if any(v < 0.0 or v > 1.0 for v in coords):
                    malformed_boxes.append(f"{lbl_path}:{ln_no} (polygon out of range)")
                    continue
                xs = coords[0::2]
                ys = coords[1::2]
                box_areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))

            class_counts[cls_id] += 1

    named_distribution = {
        (class_names.get(cid, str(cid)) if class_names else str(cid)): count
        for cid, count in sorted(class_counts.items())
    }

    report: Dict[str, Any] = {
        "total_images": len(image_files),
        "corrupt_images_count": len(corrupt_images),
        "duplicate_images_count": len(duplicate_images),
        "missing_labels_count": len(missing_labels),
        "empty_labels_count": len(empty_labels),
        "malformed_boxes_count": len(malformed_boxes),
        "class_distribution": named_distribution,
        "bbox_area_stats": {
            "count": len(box_areas),
            "mean": round(float(np.mean(box_areas)), 5) if box_areas else 0.0,
            "median": round(float(np.median(box_areas)), 5) if box_areas else 0.0,
            "p90": round(float(np.percentile(box_areas, 90)), 5) if box_areas else 0.0,
        },
        "corrupt_images": corrupt_images[:20],
        "duplicate_images": duplicate_images[:20],
        "malformed_boxes": malformed_boxes[:20],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit YOLO dataset quality and class balance.")
    parser.add_argument("--images", required=True, help="Path to images directory")
    parser.add_argument("--labels", required=True, help="Path to labels directory")
    parser.add_argument("--out", default="experiments/eda_audit_report.json", help="Output JSON report path")
    args = parser.parse_args()

    default_names = {
        0: "dent",
        1: "rust",
        2: "hole",
        3: "structural_damage",
        4: "scratch",
        5: "bic_code",
    }
    report = audit_yolo_dataset(args.images, args.labels, class_names=default_names)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

