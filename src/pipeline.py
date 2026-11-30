"""End-to-End Maritime Container Inspection Pipeline.

Connects:
1. Input Layer (OpenCV image/video reading)
2. Stage 1: Dual-YOLOv8 Detection Layer (`best_damage.pt` + `best_bic.pt`, or OpenCV fallback)
3. Stage 2A: BIC Code Crop -> OpenCV Preprocessing -> OCR -> ISO 6346 Validator
4. Stage 2B: Feature Extraction (Geometry + OpenCV HSV Rust) -> LightGBM Severity Regression
5. Output Layer: Annotated visualization & JSON / CSV report export
"""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from src.detection import CLASS_COLORS_BGR, ContainerDetector, Detection
from src.ocr_iso6346 import BICCodeOCR, ISO6346ValidationResult
from src.preprocessing import crop_region
from src.regression import SeverityPrediction, SeverityRegressor, extract_severity_features


@dataclass
class InspectionResult:
    """Complete structured inspection report for a single container image or video frame."""

    timestamp: str
    source: str
    image_width: int
    image_height: int
    detections: List[Detection]
    bic_result: ISO6346ValidationResult
    severity: SeverityPrediction
    inference_time_ms: float
    detector_backend: str
    annotated_image: Optional[np.ndarray] = field(default=None, repr=False)
    bic_crop_image: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def damage_detections(self) -> List[Detection]:
        return [d for d in self.detections if not d.is_bic]

    @property
    def bic_detections(self) -> List[Detection]:
        return [d for d in self.detections if d.is_bic]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "image_size": {"width": self.image_width, "height": self.image_height},
            "detector_backend": self.detector_backend,
            "inference_time_ms": round(float(self.inference_time_ms), 2),
            "bic_code": self.bic_result.cleaned_code or "UNREADABLE",
            "iso6346_status": self.bic_result.status,
            "bic_details": self.bic_result.to_dict(),
            "damage_count": len(self.damage_detections),
            "damages": [d.to_dict() for d in self.damage_detections],
            "damage_area_ratio_pct": self.severity.damage_area_ratio_pct,
            "severity_score": self.severity.severity_score,
            "suitability_status": self.severity.suitability_status,
            "regression_features": self.severity.features,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_csv_row(self) -> Dict[str, Any]:
        damage_summary = "; ".join(
            f"{d.class_name}({d.confidence:.2f})" for d in self.damage_detections
        ) or "none"
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "bic_code": self.bic_result.cleaned_code or "UNREADABLE",
            "iso6346_status": self.bic_result.status,
            "damage_count": len(self.damage_detections),
            "damages": damage_summary,
            "damage_area_ratio_pct": self.severity.damage_area_ratio_pct,
            "severity_score": self.severity.severity_score,
            "suitability_status": self.severity.suitability_status,
            "inference_time_ms": round(float(self.inference_time_ms), 2),
        }


def export_results_to_csv(results: Sequence[InspectionResult]) -> str:
    """Serialize one or more InspectionResults into a UTF-8 CSV string."""
    fieldnames = [
        "timestamp",
        "source",
        "bic_code",
        "iso6346_status",
        "damage_count",
        "damages",
        "damage_area_ratio_pct",
        "severity_score",
        "suitability_status",
        "inference_time_ms",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for res in results:
        writer.writerow(res.to_csv_row())
    return buf.getvalue()


def draw_annotations(image_bgr: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Render color-coded bounding boxes, optional segmentation polygons, and labels."""
    annotated = image_bgr.copy()
    overlay = image_bgr.copy()

    for det in detections:
        color = CLASS_COLORS_BGR.get(det.class_name, (255, 255, 0))
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]

        # Draw translucent polygon mask if instance segmentation output is present
        if det.polygon and len(det.polygon) >= 3:
            pts = np.array(det.polygon, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], color)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly1 = max(0, y1 - th - baseline - 6)
        ly2 = ly1 + th + baseline + 6
        cv2.rectangle(annotated, (x1, ly1), (x1 + tw + 8, ly2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, ly2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Blend segmentation masks gently
    cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)
    return annotated


class ContainerInspectionPipeline:
    """Unified maritime container inspection pipeline."""

    def __init__(
        self,
        yolo_weights_path: Optional[str | Path] = "weights/best_damage.pt",
        bic_weights_path: Optional[str | Path] = "weights/best_bic.pt",
        regression_model_path: Optional[str | Path] = "weights/severity_model.joblib",
        conf_threshold: float = 0.25,
        device: str = "cpu",
        enable_ocr: bool = True,
    ) -> None:
        self.detector = ContainerDetector(
            weights_path=yolo_weights_path,
            bic_weights_path=bic_weights_path,
            conf_threshold=conf_threshold,
            device=device,
        )
        self.ocr = BICCodeOCR(gpu=(device != "cpu")) if enable_ocr else None
        self.regressor = self._load_regressor(regression_model_path)

    @staticmethod
    def _load_regressor(model_path: Optional[str | Path]) -> SeverityRegressor:
        if model_path and Path(model_path).exists():
            try:
                return SeverityRegressor.load(model_path)
            except Exception:
                pass
        return SeverityRegressor(model_type="lightgbm")

    def infer_frame(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        source_name: str = "frame",
        render_annotations: bool = True,
    ) -> InspectionResult:
        """Run full end-to-end inspection on an in-memory BGR OpenCV image."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty or None.")

        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        # Stage 1: Detection (damage + BIC code area)
        detections = self.detector.detect(frame_bgr, conf_threshold=conf_threshold)

        # Stage 2A: BIC Code Crop -> OpenCV Preprocessing -> OCR -> ISO 6346
        # Filter out low-confidence false-positive BIC boxes (e.g. inspector chalk marks)
        bic_min_conf = max(0.58, float(conf_threshold or self.detector.conf_threshold))
        bic_dets = [d for d in detections if d.is_bic and d.confidence >= bic_min_conf]
        bic_crop: Optional[np.ndarray] = None
        valid_bic_dets: List[Detection] = []
        if bic_dets:
            best_bic = max(bic_dets, key=lambda d: d.confidence)
            bic_crop = crop_region(frame_bgr, best_bic.bbox_xyxy, padding_ratio=0.08)
            if self.ocr is not None:
                bic_result = self.ocr.extract_and_validate(bic_crop)
                # Only keep BIC bounding box in visualization if OCR confirms a 11-char BIC candidate
                if bic_result.status in {"VALID", "INVALID_CHECK_DIGIT"}:
                    valid_bic_dets = [best_bic]
                else:
                    bic_crop = None
            else:
                bic_result = ISO6346ValidationResult(
                    raw_text="",
                    cleaned_code=None,
                    status="UNREADABLE",
                    ocr_confidence=0.0,
                )
                valid_bic_dets = [best_bic]
        else:
            bic_result = ISO6346ValidationResult(
                raw_text="",
                cleaned_code=None,
                status="UNREADABLE",
                ocr_confidence=0.0,
            )

        # Keep damage detections + verified BIC detections only
        filtered_detections = [d for d in detections if not d.is_bic] + valid_bic_dets

        # Stage 2B: Severity Regression (geometry + OpenCV HSV rust features)
        features = extract_severity_features(frame_bgr, filtered_detections)
        severity_pred = self.regressor.predict_one(features)

        annotated = draw_annotations(frame_bgr, filtered_detections) if render_annotations else None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return InspectionResult(
            timestamp=datetime.now(timezone.utc).isoformat(),
            source=source_name,
            image_width=w,
            image_height=h,
            detections=filtered_detections,
            bic_result=bic_result,
            severity=severity_pred,
            inference_time_ms=elapsed_ms,
            detector_backend=self.detector.backend,
            annotated_image=annotated,
            bic_crop_image=bic_crop,
        )

    def infer_image(
        self,
        image_path: str | Path,
        conf_threshold: Optional[float] = None,
        render_annotations: bool = True,
    ) -> InspectionResult:
        """Read an image from disk and execute the full inspection pipeline."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to decode image file: {path}")

        return self.infer_frame(
            image_bgr,
            conf_threshold=conf_threshold,
            source_name=path.name,
            render_annotations=render_annotations,
        )

    def infer_video(
        self,
        video_path: str | Path,
        conf_threshold: Optional[float] = None,
        sample_every_n_frames: int = 15,
        max_frames: int = 20,
    ) -> List[InspectionResult]:
        """Sample frames from an MP4 video and inspect each sampled frame."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {path}")

        results: List[InspectionResult] = []
        frame_idx = 0
        try:
            while len(results) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % max(1, sample_every_n_frames) == 0:
                    res = self.infer_frame(
                        frame,
                        conf_threshold=conf_threshold,
                        source_name=f"{path.name}#frame_{frame_idx}",
                        render_annotations=True,
                    )
                    results.append(res)
                frame_idx += 1
        finally:
            cap.release()

        return results

