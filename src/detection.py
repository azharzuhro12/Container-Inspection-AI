"""Ultralytics YOLOv8 dual-model wrapper for maritime container damage & BIC detection.

Supports dedicated YOLOv8n models for damage detection (`best_damage.pt`) and
BIC code localization (`best_bic.pt`) with adaptive confidence thresholding,
plus an OpenCV heuristic fallback mode when custom `.pt` weights or Ultralytics
are not installed locally.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: "dent",
    1: "rust",
    2: "hole",
    3: "structural_damage",
    4: "scratch",
    5: "bic_code",
}

# Distinct BGR colors per class for OpenCV visualization
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "dent": (0, 165, 255),            # Orange
    "rust": (30, 80, 210),            # Rust Red-Brown
    "hole": (0, 0, 255),              # Bright Red
    "structural_damage": (180, 0, 220),  # Magenta / Purple
    "scratch": (0, 215, 255),         # Gold / Yellow
    "bic_code": (40, 200, 40),        # Green
}


@dataclass
class Detection:
    """Single detected damage region or BIC code bounding box."""

    class_name: str
    class_id: int
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    mask_area_px: Optional[float] = None
    polygon: Optional[List[Tuple[int, int]]] = field(default=None, repr=False)

    @property
    def is_bic(self) -> bool:
        return self.class_name == "bic_code"

    @property
    def box_area_px(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def effective_area_px(self) -> float:
        if self.mask_area_px is not None and self.mask_area_px > 0:
            return float(self.mask_area_px)
        return self.box_area_px

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_name": self.class_name,
            "class_id": int(self.class_id),
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "area_px": round(float(self.effective_area_px), 2),
        }


class ContainerDetector:
    """Wrapper around Ultralytics YOLO for container damage & BIC localization.

    When `weights_path` points to a valid `.pt` file and `ultralytics` is
    installed, runs PyTorch YOLO inference (supporting both bounding boxes and
    segmentation masks). Otherwise falls back to a deterministic OpenCV
    heuristic detector so local CPU demos and tests work out-of-the-box.
    """

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        bic_weights_path: Optional[str | Path] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        class_conf_overrides: Optional[Dict[str, float]] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.bic_weights_path = Path(bic_weights_path) if bic_weights_path else None
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device
        self.class_conf_overrides = class_conf_overrides or {}

        self._model: Any = None
        self._bic_model: Any = None
        self.backend: str = "heuristic_fallback"
        self.bic_backend: str = "none"
        self._load_model()

    def _load_model(self) -> None:
        if self.weights_path is None or not self.weights_path.exists():
            logger.info(
                "YOLO weights not found (%s); using OpenCV heuristic fallback detector.",
                self.weights_path,
            )
            self.backend = "heuristic_fallback"
        else:
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(str(self.weights_path))
                self.backend = "ultralytics_yolo"
                logger.info("Loaded Ultralytics YOLO damage weights from %s", self.weights_path)
            except Exception as exc:
                logger.warning(
                    "Could not load Ultralytics YOLO (%s); falling back to OpenCV heuristic detector.",
                    exc,
                )
                self._model = None
                self.backend = "heuristic_fallback"

        if self.bic_weights_path is not None and self.bic_weights_path.exists():
            try:
                from ultralytics import YOLO  # type: ignore

                self._bic_model = YOLO(str(self.bic_weights_path))
                self.bic_backend = "ultralytics_yolo_bic"
                logger.info("Loaded dedicated BIC YOLO weights from %s", self.bic_weights_path)
            except Exception as exc:
                logger.warning("Could not load BIC YOLO weights (%s).", exc)
                self._bic_model = None
                self.bic_backend = "none"

    def _effective_conf(self, class_name: str, base_conf: float) -> float:
        return float(self.class_conf_overrides.get(class_name, base_conf))

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> List[Detection]:
        """Run detection on a BGR OpenCV image with adaptive confidence thresholding."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or None.")

        threshold = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        if self.backend == "ultralytics_yolo" and self._model is not None:
            detections = self._detect_yolo(self._model, image_bgr, threshold, force_bic_class=False)
        else:
            detections = self._detect_heuristic(image_bgr, threshold)

        # Dual-model support: run dedicated BIC code detector if loaded
        if self._bic_model is not None:
            bic_dets = self._detect_yolo(self._bic_model, image_bgr, threshold, force_bic_class=True)
            if bic_dets:
                detections = [d for d in detections if not d.is_bic] + bic_dets

        return detections

    def _detect_yolo(
        self,
        model: Any,
        image_bgr: np.ndarray,
        threshold: float,
        force_bic_class: bool = False,
    ) -> List[Detection]:
        min_conf = min([threshold, *self.class_conf_overrides.values()])
        results = model.predict(
            source=image_bgr,
            conf=max(0.01, min_conf),
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        names = getattr(res, "names", DEFAULT_CLASS_NAMES)
        boxes = res.boxes
        masks = getattr(res, "masks", None)

        detections: List[Detection] = []
        if boxes is None:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        mask_data = masks.data.cpu().numpy() if masks is not None and masks.data is not None else None
        mask_polys = masks.xy if masks is not None and hasattr(masks, "xy") else None

        img_h, img_w = image_bgr.shape[:2]

        for idx in range(len(xyxy_arr)):
            cls_id = 5 if force_bic_class else int(cls_arr[idx])
            cls_name = "bic_code" if force_bic_class else str(names.get(cls_id, f"class_{cls_id}")).lower()
            conf = float(conf_arr[idx])

            if conf < self._effective_conf(cls_name, threshold):
                continue

            x1, y1, x2, y2 = [float(v) for v in xyxy_arr[idx]]
            mask_area: Optional[float] = None
            poly_pts: Optional[List[Tuple[int, int]]] = None

            if mask_data is not None and idx < len(mask_data):
                mh, mw = mask_data[idx].shape[:2]
                scale_area = (img_h * img_w) / float(max(1, mh * mw))
                mask_area = float(np.count_nonzero(mask_data[idx] > 0.5)) * scale_area

            if mask_polys is not None and idx < len(mask_polys) and len(mask_polys[idx]) >= 3:
                poly_pts = [(int(p[0]), int(p[1])) for p in mask_polys[idx]]

            detections.append(
                Detection(
                    class_name=cls_name,
                    class_id=cls_id,
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                    mask_area_px=mask_area,
                    polygon=poly_pts,
                )
            )

        return detections

    def _detect_heuristic(self, image_bgr: np.ndarray, threshold: float) -> List[Detection]:
        """Deterministic OpenCV heuristic detector for CPU demo mode without `.pt` weights.

        Detects:
        - `rust` regions via HSV reddish-orange/brown color segmentation + morphological closing.
        - `hole` / `dent` regions via dark anomalous shadow/puncture contours.
        - `bic_code` candidate region in the upper-right / upper-band stencil zone.
        """
        h, w = image_bgr.shape[:2]
        img_area = float(h * w)
        detections: List[Detection] = []

        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # 1. Rust regions via HSV color range
        m1 = cv2.inRange(hsv, np.array([2, 70, 40]), np.array([20, 255, 215]))
        m2 = cv2.inRange(hsv, np.array([170, 70, 40]), np.array([179, 255, 215]))
        rust_mask = cv2.bitwise_or(m1, m2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        rust_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_CLOSE, kernel)
        rust_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(rust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.004:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            fill_ratio = area / float(max(1, bw * bh))
            conf = min(0.95, 0.55 + 0.35 * min(1.0, area / (img_area * 0.05)) + 0.1 * fill_ratio)
            if conf >= self._effective_conf("rust", threshold):
                detections.append(
                    Detection(
                        class_name="rust",
                        class_id=1,
                        confidence=float(conf),
                        bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                        mask_area_px=float(area),
                    )
                )

        # 2. Dark puncture / hole or severe dent regions
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        dark_mask = cv2.inRange(gray, 0, 38)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        dark_contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in dark_contours:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.003 or area > img_area * 0.25:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Ignore thin border artifacts
            if x <= 2 or y <= 2 or (x + bw) >= w - 2 or (y + bh) >= h - 2:
                continue
            aspect = bw / float(max(1, bh))
            cls_name, cls_id = ("hole", 2) if 0.35 <= aspect <= 2.8 else ("dent", 0)
            conf = min(0.92, 0.50 + 0.40 * min(1.0, area / (img_area * 0.03)))
            if conf >= self._effective_conf(cls_name, threshold):
                detections.append(
                    Detection(
                        class_name=cls_name,
                        class_id=cls_id,
                        confidence=float(conf),
                        bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                        mask_area_px=float(area),
                    )
                )

        # 3. High-contrast text-band candidate for BIC code in upper half of container
        upper_h = max(1, int(h * 0.45))
        upper_gray = gray[:upper_h, :]
        grad_x = cv2.Sobel(upper_gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        _, thresh_txt = cv2.threshold(grad_x, 60, 255, cv2.THRESH_BINARY)
        txt_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
        connected = cv2.morphologyEx(thresh_txt, cv2.MORPH_CLOSE, txt_kernel)

        txt_contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_bic: Optional[Detection] = None
        best_score = 0.0
        for cnt in txt_contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.12 or bh < 14 or bh > h * 0.18:
                continue
            aspect = bw / float(max(1, bh))
            if not (2.2 <= aspect <= 12.0):
                continue
            score = min(0.93, 0.60 + 0.05 * min(aspect, 6.0))
            if score > best_score:
                best_score = score
                best_bic = Detection(
                    class_name="bic_code",
                    class_id=5,
                    confidence=float(score),
                    bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                )

        if best_bic is not None and best_bic.confidence >= self._effective_conf("bic_code", threshold):
            detections.append(best_bic)

        return detections

