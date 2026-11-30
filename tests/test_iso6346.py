"""Unit tests for ISO 6346 BIC code validation and OCR cleaning (PRD FR-03 & FR-04)."""

import pytest

from src.ocr_iso6346 import (
    clean_bic_candidate,
    compute_iso6346_check_digit,
    validate_iso6346,
)


class TestISO6346CheckDigit:
    def test_official_iso_example_csqu3054383(self) -> None:
        # Official ISO 6346 specification example
        assert compute_iso6346_check_digit("CSQU305438") == 3
        res = validate_iso6346("CSQU3054383")
        assert res.status == "VALID"
        assert res.cleaned_code == "CSQU3054383"
        assert res.owner_code == "CSQ"
        assert res.category_identifier == "U"
        assert res.serial_number == "305438"
        assert res.expected_check_digit == 3
        assert res.actual_check_digit == 3

    def test_remainder_ten_maps_to_zero(self) -> None:
        # Find/verify a code whose weighted sum mod 11 == 10 -> check digit 0
        # Let's construct one deterministically and verify
        prefix = "ABCU000000"
        base_digit = compute_iso6346_check_digit(prefix)
        # Search small serial range for remainder == 10
        found_zero_from_ten = False
        for serial in range(100):
            cand = f"MSCU{serial:06d}"
            # Compute raw mod 11 directly
            from src.ocr_iso6346 import ISO6346_LETTER_VALUES

            total = sum(
                (ISO6346_LETTER_VALUES[ch] if ch.isalpha() else int(ch)) * (2**i)
                for i, ch in enumerate(cand)
            )
            if total % 11 == 10:
                assert compute_iso6346_check_digit(cand) == 0
                res = validate_iso6346(cand + "0")
                assert res.status == "VALID"
                found_zero_from_ten = True
                break
        assert found_zero_from_ten, "Should find a valid mod-11 == 10 test case"

    def test_invalid_check_digit_detected(self) -> None:
        res = validate_iso6346("CSQU3054389")  # True check digit is 3, not 9
        assert res.status == "INVALID_CHECK_DIGIT"
        assert res.expected_check_digit == 3
        assert res.actual_check_digit == 9

    def test_unreadable_inputs(self) -> None:
        for bad in ["", "   ", "ABC123", "12345678901", "UNREADABLE_TEXT"]:
            res = validate_iso6346(bad, apply_ocr_corrections=False)
            assert res.status == "UNREADABLE"
            assert res.cleaned_code is None

    def test_whitespace_and_punctuation_stripping(self) -> None:
        res = validate_iso6346("CSQU 305438-3")
        assert res.status == "VALID"
        assert res.cleaned_code == "CSQU3054383"

    def test_ocr_confusion_correction(self) -> None:
        # Simulate noisy OCR: '0' misread as 'O' in serial, 'S' misread as '5' in owner code
        noisy = "C5QU 3O5438 3"
        cleaned = clean_bic_candidate(noisy, apply_ocr_corrections=True)
        assert cleaned == "CSQU3054383"
        res = validate_iso6346(noisy, apply_ocr_corrections=True)
        assert res.status == "VALID"

    def test_invalid_length_raises_on_compute(self) -> None:
        with pytest.raises(ValueError):
            compute_iso6346_check_digit("CSQU3054")

