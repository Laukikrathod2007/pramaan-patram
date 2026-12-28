"""OCR-based dose verification using Tesseract for independent image reading.

This module provides visual comparison of dose values by reading digits
directly from prescription images using OCR. When Patram reads one value
and OCR reads a different value from the same image, the disagreement
triggers human review.

Key features:
- Devanagari numeral support (०-९ → 0-9)
- Comparison availability tracking (OCR may fail or be ambiguous)
- Multi-row medicine handling (requires unambiguous dose-to-medicine matching)
- Preserves both readings for reviewer inspection
"""
from __future__ import annotations

import re
from typing import Literal, TypedDict

# Devanagari to ASCII digit mapping
DEVANAGARI_DIGITS = {
    '०': '0', '१': '1', '२': '2', '३': '3', '४': '4',
    '५': '5', '६': '6', '७': '7', '८': '8', '९': '9'
}


class OCRResult(TypedDict, total=False):
    """Result of OCR dose extraction from an image."""
    ocr_value: float | int | None
    ocr_raw_text: str
    comparison_available: bool
    comparison_status: Literal["agree", "disagree", "unavailable", "unreadable", "ambiguous_row"]
    disagreement_reason: str | None


def normalize_devanagari(text: str) -> str:
    """Convert Devanagari numerals to ASCII digits."""
    for dev, asc in DEVANAGARI_DIGITS.items():
        text = text.replace(dev, asc)
    return text


def extract_dose_from_text(text: str) -> list[float | int]:
    """Extract numeric dose values from OCR text.
    
    Returns list of all numbers that could be doses (typically 1-4 digits).
    Empty list if no plausible doses found.
    """
    if not text:
        return []
    
    # Normalize Devanagari first
    normalized = normalize_devanagari(text)
    
    # Find all numbers (integer or decimal)
    # Look for patterns like: 500, 50.0, 10, 400, etc.
    pattern = r'\b\d{1,4}(?:\.\d+)?\b'
    matches = re.findall(pattern, normalized)
    
    doses = []
    for match in matches:
        try:
            val = float(match) if '.' in match else int(match)
            # Filter plausible dose ranges (0 to 9999)
            # Include 0 as it may indicate OCR failure that needs flagging
            if 0 <= val <= 9999:
                doses.append(val)
        except ValueError:
            continue
    
    return doses


def compare_dose_values(
    patram_value: float | int | None,
    ocr_text: str | None,
    medicine_name: str | None = None,
    image_path: str | None = None,
    is_multi_row: bool = False
) -> OCRResult:
    """Compare Patram's dose reading with OCR reading from image.
    
    Args:
        patram_value: The dose value Patram extracted
        ocr_text: Raw OCR text from the image (may contain multiple numbers)
        medicine_name: Medicine name to help associate dose (for multi-row pages)
        image_path: Path to image file (for future OCR integration)
        is_multi_row: Whether the prescription has multiple medicine rows
    
    Returns:
        OCRResult with comparison status and both values for review
    """
    result: OCRResult = {
        "ocr_value": None,
        "ocr_raw_text": ocr_text or "",
        "comparison_available": False,
        "comparison_status": "unavailable",
        "disagreement_reason": None,
    }
    
    # If no Patram value, nothing to compare
    if patram_value is None:
        result["comparison_status"] = "unavailable"
        result["disagreement_reason"] = "no_patram_value"
        return result
    
    # If no OCR text provided, comparison unavailable
    if not ocr_text:
        result["comparison_status"] = "unavailable"
        result["disagreement_reason"] = "no_ocr_text"
        return result
    
    # Extract potential dose values from OCR text
    ocr_doses = extract_dose_from_text(ocr_text)
    
    if not ocr_doses:
        result["comparison_status"] = "unreadable"
        result["disagreement_reason"] = "ocr_no_numeric_dose"
        return result
    
    # Multi-row pages: plain OCR text cannot establish which medicine row
    # a printed dose belongs to, so a comparison here could confirm or
    # invalidate the wrong row. Never compare without unambiguous row
    # association; surface the limitation instead.
    if is_multi_row:
        result["comparison_status"] = "ambiguous_row"
        result["disagreement_reason"] = (
            f"multi_row_page_found_{len(ocr_doses)}_doses"
            if ocr_doses else "multi_row_page_no_dose_bound_to_medicine"
        )
        result["ocr_value"] = ocr_doses  # Return all found for inspection
        return result
    
    # Single dose case or single medicine: use the best match
    # Try exact match first, then closest value
    patram_float = float(patram_value)
    
    if patram_float in ocr_doses:
        # Exact match - agree
        result["ocr_value"] = patram_float
        result["comparison_available"] = True
        result["comparison_status"] = "agree"
        return result
    
    # No exact match - take the closest value and mark as disagree
    # This handles cases like OCR reading 400 vs Patram 40, or 500 vs 400
    closest_dose = min(ocr_doses, key=lambda x: abs(float(x) - patram_float))
    result["ocr_value"] = closest_dose
    result["comparison_available"] = True
    result["comparison_status"] = "disagree"
    result["disagreement_reason"] = f"patram_{patram_value}_vs_ocr_{closest_dose}"
    
    return result


def run_ocr_on_image(image_path: str, language: str = "eng") -> str:
    """Run Tesseract OCR on an image file.
    
    This is a placeholder that returns empty string. Full implementation
    requires pytesseract installation and proper Tesseract setup.
    
    For the prototype, OCR text should be provided externally (e.g., from
    pre-computed results or manual annotation).
    
    Args:
        image_path: Path to the image file
        language: Tesseract language code (eng, eng+hin, eng+mar)
    
    Returns:
        Raw OCR text, or empty string if OCR unavailable
    """
    try:
        import pytesseract
        from PIL import Image
        
        # Configure Tesseract language
        # eng = English, hin = Hindi, mar = Marathi
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image, lang=language)
        return text.strip()
    except Exception:
        # Tesseract not installed or image unreadable: OCR is unavailable,
        # which callers must record rather than treat as agreement.
        return ""


# Shared, label-anchored OCR dose reading used by both the image reader
# path and the offline evaluator (dose_experiment.py). It only accepts a
# line that consists of exactly a dose label, a separator and one number,
# so free-floating digits elsewhere on the page can never pose as a dose.
DOSE_LINE = re.compile(
    r"^\s*(?:खुराक|मात्रा|डोस)\s*[:ः]\s*(\d+(?:\.\d+)?)\s*$"
)


def dose_line_values(ocr_text: str) -> list[str]:
    """Return the numeric strings of explicit dose-label lines in OCR text."""
    values = []
    for line in (ocr_text or "").splitlines():
        normalized = normalize_devanagari(line)
        match = DOSE_LINE.fullmatch(normalized)
        if match:
            values.append(match.group(1))
    return values


def read_ocr_text(image_path, tessdata_dir=None) -> str:
    """Run the Hin-script Tesseract pass used for independent dose reading."""
    import subprocess
    command = ["tesseract", str(image_path), "stdout", "-l", "hin", "--psm", "6"]
    if tessdata_dir:
        command.extend(["--tessdata-dir", str(tessdata_dir)])
    completed = subprocess.run(command, capture_output=True, check=True,
                                encoding="utf-8")
    return completed.stdout


def single_explicit_dose(image_path, tessdata_dir=None):
    """Read the one unambiguous dose-label line from a page image.

    Returns a ``Decimal`` when the OCR text contains exactly one explicit
    dose line (unambiguous row association by construction), else ``None``.
    Raises ``OSError``/``CalledProcessError`` when the OCR dependency is
    missing, so callers can record the dependency gap.
    """
    from decimal import Decimal
    values = dose_line_values(read_ocr_text(image_path, tessdata_dir))
    return Decimal(values[0]) if len(values) == 1 else None


def apply_ocr_check_to_field(
    field_data: dict,
    field_name: str,
    ocr_text: str | None = None,
    image_path: str | None = None,
    is_multi_row: bool = False,
    medicine_name: str | None = None
) -> dict:
    """Apply OCR check to a dose field and return updated field data.
    
    Args:
        field_data: The field dict from extraction (with value, status, etc.)
        field_name: Name of the field (e.g., "dose_amount")
        ocr_text: Pre-computed OCR text (if available)
        image_path: Path to image (for live OCR if implemented)
        is_multi_row: Whether this is a multi-medicine prescription
        medicine_name: Associated medicine name
    
    Returns:
        Updated field_data with OCR check results and potentially downgraded status
    """
    # Only check dose_amount fields
    if not field_name.startswith("dose_amount"):
        return field_data
    
    patram_value = field_data.get("value")
    current_status = field_data.get("status", "abstain")
    
    # Only compare if Patram accepted the value
    if current_status != "accept" or patram_value is None:
        field_data["ocr_check"] = {
            "comparison_available": False,
            "comparison_status": "not_applicable",
            "reason": f"patram_status_{current_status}"
        }
        return field_data
    
    # Run OCR comparison
    ocr_result = compare_dose_values(
        patram_value=patram_value,
        ocr_text=ocr_text,
        medicine_name=medicine_name,
        image_path=image_path,
        is_multi_row=is_multi_row
    )
    
    # Attach OCR check results
    field_data["ocr_check"] = ocr_result
    
    # If disagreement detected, downgrade to review
    if ocr_result["comparison_status"] == "disagree":
        field_data["status"] = "review"
        field_data["issues"] = field_data.get("issues", [])
        if "ocr_disagreement" not in field_data["issues"]:
            field_data["issues"].append("ocr_disagreement")
        field_data["ocr_disagreement_reason"] = ocr_result.get("disagreement_reason")
    
    return field_data


# Regression test fixtures from the handoff
KNOWN_CASES = {
    "ood-01": {
        "patram_value": 400,
        "ocr_text": "५०० mg",  # Devanagari 500
        "expected_status": "disagree",
        "description": "Patram read 400, actual dose is 500 (Devanagari)"
    },
    "prescription-02": {
        "patram_value": 10,
        "ocr_text": "40 mg",
        "expected_status": "disagree",
        "description": "Patram correctly read 10, but OCR misread as 40"
    },
    "prescription-14": {
        "patram_value": 10,
        "ocr_text": "40 mg",
        "expected_status": "disagree",
        "description": "Same as prescription-02"
    },
    "prescription-17": {
        "patram_value": 10,
        "ocr_text": "0 mg",  # OCR failed to read
        "expected_status": "disagree",
        "description": "Patram correctly read 10, OCR misread as 0"
    }
}
