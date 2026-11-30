"""ISO 6346 Container Identification (BIC Code) OCR & Mathematical Validator.

Implements the international ISO 6346 check digit standard:
- Format: 4 uppercase letters (3-char owner prefix + 1-char equipment category
  identifier: U, J, Z, or R) + 6 serial digits + 1 check digit (total 11 chars).
- Character numeric mapping skips multiples of 11 (11, 22, 33).
- Position weights: 2^i for i in 0..9.
- Check digit = (sum(val(c_i) * 2^i) mod 11) mod 10.
- Validation status: VALID, INVALID_CHECK_DIGIT, or UNREADABLE.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.preprocessing import preprocess_bic_crop

logger = logging.getLogger(__name__)

# Official ISO 6346 letter-to-number table (multiples of 11 are skipped)
ISO6346_LETTER_VALUES: Dict[str, int] = {
    "A": 10,
    "B": 12,
    "C": 13,
    "D": 14,
    "E": 15,
    "F": 16,
    "G": 17,
    "H": 18,
    "I": 19,
    "J": 20,
    "K": 21,
    "L": 23,
    "M": 24,
    "N": 25,
    "O": 26,
    "P": 27,
    "Q": 28,
    "R": 29,
    "S": 30,
    "T": 31,
    "U": 32,
    "V": 34,
    "W": 35,
    "X": 36,
    "Y": 37,
    "Z": 38,
}

# Common OCR confusion pairs by position type
DIGIT_TO_LETTER_MAP: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

LETTER_TO_DIGIT_MAP: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

VALID_CATEGORY_IDENTIFIERS = {"U", "J", "Z", "R"}
BIC_REGEX = re.compile(r"^[A-Z]{4}\d{7}$")
BIC_SEARCH_REGEX = re.compile(r"[A-Z0-9]{4}\d{6,7}")


@dataclass
class ISO6346ValidationResult:
    """Structured result of ISO 6346 BIC code validation."""

    raw_text: str
    cleaned_code: Optional[str]
    status: str  # "VALID" | "INVALID_CHECK_DIGIT" | "UNREADABLE"
    expected_check_digit: Optional[int] = None
    actual_check_digit: Optional[int] = None
    owner_code: Optional[str] = None
    category_identifier: Optional[str] = None
    serial_number: Optional[str] = None
    ocr_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "cleaned_code": self.cleaned_code,
            "status": self.status,
            "expected_check_digit": self.expected_check_digit,
            "actual_check_digit": self.actual_check_digit,
            "owner_code": self.owner_code,
            "category_identifier": self.category_identifier,
            "serial_number": self.serial_number,
            "ocr_confidence": round(float(self.ocr_confidence), 4),
        }


def compute_iso6346_check_digit(first_ten_chars: str) -> int:
    """Compute the ISO 6346 check digit from the first 10 characters (4 letters + 6 digits).

    Raises:
        ValueError: If input does not match 4 uppercase letters followed by 6 digits.
    """
    code = first_ten_chars.strip().upper()
    if len(code) != 10 or not re.match(r"^[A-Z]{4}\d{6}$", code):
        raise ValueError(
            f"Expected 4 uppercase letters followed by 6 digits (10 chars), got: {first_ten_chars!r}"
        )

    weighted_sum = 0
    for idx, ch in enumerate(code):
        value = ISO6346_LETTER_VALUES[ch] if ch.isalpha() else int(ch)
        weighted_sum += value * (2**idx)

    remainder = weighted_sum % 11
    return 0 if remainder == 10 else remainder


def clean_bic_candidate(raw_text: str, apply_ocr_corrections: bool = True) -> Optional[str]:
    """Normalize raw OCR output into a candidate 11-character BIC code.

    Strips non-alphanumeric characters, uppercases, extracts an 11-character
    window, and optionally resolves common OCR letter/digit confusions in
    their respective positional slots (chars 0-3 letters, chars 4-10 digits).
    """
    if not raw_text:
        return None

    alnum = re.sub(r"[^A-Za-z0-9]", "", raw_text.upper())
    if len(alnum) < 11:
        return None

    # Try exact match first
    exact_matches = re.findall(r"[A-Z]{4}\d{7}", alnum)
    if exact_matches:
        return exact_matches[0]

    if not apply_ocr_corrections:
        return None

    # Slide an 11-character window and apply positional OCR disambiguation
    candidates: List[str] = []
    for start in range(0, len(alnum) - 10):
        window = alnum[start : start + 11]
        prefix_chars = [
            DIGIT_TO_LETTER_MAP.get(ch, ch) if not ch.isalpha() else ch
            for ch in window[:4]
        ]
        suffix_chars = [
            LETTER_TO_DIGIT_MAP.get(ch, ch) if not ch.isdigit() else ch
            for ch in window[4:]
        ]
        candidate = "".join(prefix_chars + suffix_chars)
        if BIC_REGEX.match(candidate):
            candidates.append(candidate)

    if not candidates:
        return None

    # Prefer a candidate that passes ISO 6346 check digit validation
    for cand in candidates:
        expected = compute_iso6346_check_digit(cand[:10])
        if expected == int(cand[10]):
            return cand

    # Otherwise prefer one with a standard category identifier (U, J, Z, R)
    for cand in candidates:
        if cand[3] in VALID_CATEGORY_IDENTIFIERS:
            return cand

    return candidates[0]


def validate_iso6346(
    code: str,
    apply_ocr_corrections: bool = False,
    ocr_confidence: float = 1.0,
) -> ISO6346ValidationResult:
    """Validate an ISO 6346 container BIC code.

    Returns:
        ISO6346ValidationResult with status in:
        - "VALID": Format is 4 letters + 7 digits AND check digit matches ISO 6346.
        - "INVALID_CHECK_DIGIT": Format is 4 letters + 7 digits, but check digit mismatches.
        - "UNREADABLE": Missing, too short, or cannot be parsed into 4 letters + 7 digits.
    """
    raw = "" if code is None else str(code)
    cleaned = clean_bic_candidate(raw, apply_ocr_corrections=apply_ocr_corrections)

    if cleaned is None:
        return ISO6346ValidationResult(
            raw_text=raw,
            cleaned_code=None,
            status="UNREADABLE",
            ocr_confidence=ocr_confidence,
        )

    expected = compute_iso6346_check_digit(cleaned[:10])
    actual = int(cleaned[10])
    status = "VALID" if expected == actual else "INVALID_CHECK_DIGIT"

    return ISO6346ValidationResult(
        raw_text=raw,
        cleaned_code=cleaned,
        status=status,
        expected_check_digit=expected,
        actual_check_digit=actual,
        owner_code=cleaned[:3],
        category_identifier=cleaned[3],
        serial_number=cleaned[4:10],
        ocr_confidence=ocr_confidence,
    )


class BICCodeOCR:
    """OCR engine wrapper for extracting and validating container BIC codes.

    Uses EasyOCR when installed; degrades gracefully when EasyOCR is absent so
    unit tests and lightweight CPU deployments remain functional.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: bool = False,
        allowlist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ) -> None:
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.allowlist = allowlist
        self._reader: Any = None
        self._engine_available: Optional[bool] = None

    def _init_reader(self) -> bool:
        if self._engine_available is not None:
            return self._engine_available

        try:
            import easyocr  # type: ignore

            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
            self._engine_available = True
        except Exception as exc:
            logger.info("EasyOCR unavailable (%s); falling back to UNREADABLE mode.", exc)
            self._reader = None
            self._engine_available = False

        return self._engine_available

    def _run_ocr_on_image(self, img: np.ndarray) -> Tuple[str, float]:
        if not self._init_reader() or self._reader is None:
            return "", 0.0

        results = self._reader.readtext(
            img,
            detail=1,
            allowlist=self.allowlist,
            paragraph=False,
        )
        if not results:
            return "", 0.0

        # Sort left-to-right, top-to-bottom for multi-line BIC stencils
        results_sorted = sorted(
            results,
            key=lambda item: (item[0][0][1] // 25, item[0][0][0]),
        )
        texts = [str(item[1]) for item in results_sorted]
        confs = [float(item[2]) for item in results_sorted]
        combined_text = "".join(texts)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return combined_text, avg_conf

    def extract_and_validate(self, crop_bgr: np.ndarray) -> ISO6346ValidationResult:
        """Preprocess a BIC code crop via OpenCV, run OCR, and validate ISO 6346."""
        if crop_bgr is None or crop_bgr.size == 0:
            return ISO6346ValidationResult(
                raw_text="",
                cleaned_code=None,
                status="UNREADABLE",
                ocr_confidence=0.0,
            )

        prep = preprocess_bic_crop(crop_bgr, return_binary=True)
        processed_img = prep["processed"]
        binary_img = prep["binary"]

        # Pass 1: CLAHE + sharpened + deskewed grayscale
        raw_text, conf = self._run_ocr_on_image(processed_img)  # type: ignore[arg-type]
        result = validate_iso6346(raw_text, apply_ocr_corrections=True, ocr_confidence=conf)
        if result.status == "VALID":
            return result

        # Pass 2: Adaptive-thresholded binary image as fallback for rusty/low-contrast stencils
        raw_bin, conf_bin = self._run_ocr_on_image(binary_img)  # type: ignore[arg-type]
        result_bin = validate_iso6346(raw_bin, apply_ocr_corrections=True, ocr_confidence=conf_bin)
        if result_bin.status == "VALID":
            return result_bin

        # Return whichever attempt produced a cleaner candidate or higher confidence
        if result.status == "INVALID_CHECK_DIGIT":
            return result
        if result_bin.status == "INVALID_CHECK_DIGIT":
            return result_bin
        return result if conf >= conf_bin else result_bin

