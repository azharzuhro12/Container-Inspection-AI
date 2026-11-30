"""Pydantic v2 request/response contracts for TOS & Gate Operating System (GOS) integration."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "maritime-container-inspection-ai"
    version: str
    detector_backend: str
    regressor_model: str
    regressor_fitted: bool


class ISO6346ValidateRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Raw or OCR-extracted 11-char BIC code")
    apply_ocr_corrections: bool = Field(
        default=True,
        description="Apply positional OCR disambiguation (e.g. 0/O, 5/S) before check-digit validation",
    )


class ISO6346Response(BaseModel):
    raw_text: str
    cleaned_code: Optional[str] = None
    status: Literal["VALID", "INVALID_CHECK_DIGIT", "UNREADABLE"]
    expected_check_digit: Optional[int] = None
    actual_check_digit: Optional[int] = None
    owner_code: Optional[str] = None
    category_identifier: Optional[str] = None
    serial_number: Optional[str] = None
    ocr_confidence: float = 0.0


class DamageItem(BaseModel):
    class_name: str
    class_id: int
    confidence: float
    bbox_xyxy: List[float]
    area_px: float


class ImageSize(BaseModel):
    width: int
    height: int


class InspectionResponse(BaseModel):
    timestamp: str
    source: str
    image_size: ImageSize
    detector_backend: str
    inference_time_ms: float
    bic_code: str
    iso6346_status: Literal["VALID", "INVALID_CHECK_DIGIT", "UNREADABLE"]
    bic_details: ISO6346Response
    damage_count: int
    damages: List[DamageItem]
    damage_area_ratio_pct: float
    severity_score: float = Field(..., ge=0.0, le=100.0)
    suitability_status: Literal["Layak Muat", "Perlu Inspeksi Manual", "Tidak Layak Muat"]
    gate_action: Literal["AUTO_GATE_PASS", "EXCEPTION_DESK_REVIEW", "BLOCK_FOR_REPAIR"]
    regression_features: Dict[str, float]

