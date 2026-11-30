"""Integration tests for OpenCV preprocessing and end-to-end inspection pipeline."""

import json
from pathlib import Path

import cv2
import numpy as np

from data.download_data import create_synthetic_container_samples
from src.pipeline import ContainerInspectionPipeline, export_results_to_csv
from src.preprocessing import letterbox_resize, preprocess_bic_crop


def test_letterbox_preserves_target_dimensions() -> None:
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    out, scale, pad = letterbox_resize(img, target_size=(640, 640))
    assert out.shape == (640, 640, 3)
    assert scale > 0
    assert len(pad) == 2


def test_bic_crop_preprocessing_outputs() -> None:
    crop = np.full((40, 180, 3), 180, dtype=np.uint8)
    cv2.putText(crop, "CSQU3054383", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    out = preprocess_bic_crop(crop, return_binary=True)
    assert "processed" in out
    assert "binary" in out
    assert out["processed"].shape[0] >= 80  # upscaled to min height


def test_end_to_end_pipeline_infer_image_and_export(tmp_path: Path) -> None:
    sample_dir = create_synthetic_container_samples(tmp_path / "samples")
    severe_img = sample_dir / "sample_severe_HLXU2008410.jpg"
    clean_img = sample_dir / "sample_clean_CSQU3054383.jpg"

    pipeline = ContainerInspectionPipeline(
        yolo_weights_path=tmp_path / "nonexistent.pt",  # uses deterministic heuristic fallback
        regression_model_path=tmp_path / "nonexistent.joblib",
        conf_threshold=0.25,
        enable_ocr=False,
    )

    res_clean = pipeline.infer_image(clean_img)
    res_severe = pipeline.infer_image(severe_img)

    # Severe container must produce higher severity score than clean container
    assert res_severe.severity.severity_score > res_clean.severity.severity_score
    assert res_severe.annotated_image is not None
    assert res_severe.inference_time_ms < 300.0  # PRD NFR: <= 300 ms/image on CPU

    # Validate JSON & CSV export schema (FR-06)
    payload = json.loads(res_severe.to_json())
    for key in (
        "timestamp",
        "bic_code",
        "iso6346_status",
        "damages",
        "damage_area_ratio_pct",
        "severity_score",
        "suitability_status",
    ):
        assert key in payload

    csv_str = export_results_to_csv([res_clean, res_severe])
    assert "timestamp,source,bic_code,iso6346_status" in csv_str
    assert severe_img.name in csv_str

