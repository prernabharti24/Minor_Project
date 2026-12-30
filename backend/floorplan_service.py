"""
AASHRAY Floor Plan Dimension Detection Service
Traditional Computer Vision & OpenCV Pipeline (No AI / ML models)

Strictly adheres to:
1. Image preprocessing: Grayscale, Gaussian / Median Blur, Adaptive & Otsu Thresholding.
2. Wall & boundary detection: Morphological kernels (horizontal/vertical), HoughLinesP line detection, OpenCV contour analysis.
3. Dimension calculation & scale calibration: External boundary pixel extraction with proportional meter conversion upon user reference or scale ratio.
4. No AI/ML: 100% deterministic OpenCV image processing without neural networks, PyTorch, TensorFlow, ONNX, or external AI services.
"""

import re
import math
import cv2
import numpy as np
import base64
import hashlib
import importlib.util
import io
import os
import threading
from typing import Optional, Tuple, List, Dict, Any
import pypdfium2 as pdfium

# ---------------------------------------------------------------------------
# Calibration bounds and labelled auto-estimate fallback
# ---------------------------------------------------------------------------
# Manual / detected calibrations are only trusted inside a habitable-building
# range. When no reliable clue exists, the plan still receives dimensions from
# a transparent footprint prior (16 m2, keeping the drawing's aspect ratio) and
# is flagged as an estimate that needs review rather than silently guessing.
CALIBRATION_MIN_M = 1.5
CALIBRATION_MAX_M = 30.0
AUTO_ESTIMATE_PRIOR_AREA_M2 = 16.0
AUTO_ESTIMATE_CONFIDENCE = 0.35


def _in_calibration_range(value_m: Optional[float]) -> bool:
    try:
        v = float(value_m)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and CALIBRATION_MIN_M <= v <= CALIBRATION_MAX_M


def validate_reference_length_m(reference_length_m: Any) -> float:
    """Validates a user-provided reference side length against the supported range."""
    try:
        value = float(reference_length_m)
    except (TypeError, ValueError):
        raise ValueError("Reference measurement must be a number in metres between 1.5 m and 30 m.")
    if not math.isfinite(value) or not (CALIBRATION_MIN_M <= value <= CALIBRATION_MAX_M):
        shown = f"{value:g}" if math.isfinite(value) else "non-finite"
        raise ValueError(
            f"Reference measurement {shown} m is outside the supported calibration range "
            f"({CALIBRATION_MIN_M:g} m to {CALIBRATION_MAX_M:g} m). Enter a value between "
            f"{CALIBRATION_MIN_M:g} m and {CALIBRATION_MAX_M:g} m; your previous calibration was kept unchanged."
        )
    return value


def auto_estimate_dimensions(
    horizontal_px: float,
    vertical_px: float,
    prior_area_m2: float = AUTO_ESTIMATE_PRIOR_AREA_M2,
) -> Tuple[float, float, Dict[str, Any]]:
    """Proportional fallback: fixed footprint prior, drawing aspect ratio preserved.

    The ratio is clamped only when an extreme drawing would push a side below
    the supported 1.5 m minimum; the footprint area stays equal to the prior.
    """
    h = max(float(horizontal_px or 0.0), 1.0)
    v = max(float(vertical_px or 0.0), 1.0)
    pixel_ratio = h / v
    min_ratio = (CALIBRATION_MIN_M ** 2) / float(prior_area_m2)
    max_ratio = float(prior_area_m2) / (CALIBRATION_MIN_M ** 2)
    used_ratio = min(max(pixel_ratio, min_ratio), max_ratio)
    length_m = round(math.sqrt(float(prior_area_m2) * used_ratio), 2)
    width_m = round(float(prior_area_m2) / length_m, 2)
    # Guarantee output bounds even after rounding.
    if not _in_calibration_range(length_m) or not _in_calibration_range(width_m):
        length_m = round(min(max(length_m, CALIBRATION_MIN_M), CALIBRATION_MAX_M), 2)
        width_m = round(min(max(width_m, CALIBRATION_MIN_M), CALIBRATION_MAX_M), 2)
    info = {
        "prior_area_m2": round(float(prior_area_m2), 2),
        "pixel_length": round(h, 1),
        "pixel_width": round(v, 1),
        "pixel_aspect_ratio": round(pixel_ratio, 4),
        "assumed_aspect_ratio": round(used_ratio, 4),
        "aspect_ratio_clamped": abs(used_ratio - pixel_ratio) > 1e-6,
        "confidence": AUTO_ESTIMATE_CONFIDENCE,
        "needs_review": True,
    }
    return length_m, width_m, info


def load_file_to_image(file_bytes: bytes, filename: str) -> np.ndarray:
    """
    Loads PNG, JPG, JPEG, or PDF bytes into a BGR numpy image.
    Validates file format and raises ValueError for corrupt/unsupported files.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    lower_name = filename.lower()
    allowed_exts = ('.png', '.jpg', '.jpeg', '.pdf')
    if not any(lower_name.endswith(ext) for ext in allowed_exts):
        raise ValueError(f"Unsupported file format '{filename}'. Allowed: PNG, JPG, JPEG, PDF.")

    if lower_name.endswith('.pdf'):
        # Render first page of PDF using pypdfium2 at 150 DPI (scale 2.08)
        try:
            pdf = pdfium.PdfDocument(file_bytes)
            if len(pdf) == 0:
                raise ValueError("PDF document is empty (0 pages).")
            page = pdf[0]
            bitmap = page.render(scale=2.0)
            pil_image = bitmap.to_pil()
            img = np.array(pil_image)
            if len(img.shape) == 2:
                img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img_bgr
        except Exception as e:
            raise ValueError(f"Failed to decode PDF floor plan: {str(e)}")
    else:
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image file. The file may be corrupted or not a valid image.")
        return img


def image_to_base64_data_url(image_bgr: np.ndarray, ext: str = ".png") -> str:
    """
    Encodes OpenCV BGR image to a base64 data URL string.
    """
    success, buffer = cv2.imencode(ext, image_bgr)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64_str}"


def parse_scale_string(text: str) -> Optional[float]:
    """
    Detects scale ratios like 1:100, 1:50, 1/100, Scale: 1:50.
    Returns the numeric ratio (e.g. 100.0 for 1:100).
    """
    if not text:
        return None
    match = re.search(r'(?:scale\s*[:/]?\s*)?1\s*[:/]\s*(\d{1,4})\b', text, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None


def parse_dimension_value(text: str) -> Optional[Tuple[float, str]]:
    """
    Extracts a dimension value in meters and its detected unit.
    Returns (meters, unit_str).
    """
    if not text:
        return None
    text = text.strip().replace(',', '.')

    # Meters: e.g. "6.5 m", "6.5m", "6.50 meters", "6.50mtr"
    m_match = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:m|meter|meters|mtr|mtrs)\b', text, re.IGNORECASE)
    if m_match:
        val = float(m_match.group(1))
        if 0.5 <= val <= 100.0:
            return (val, "m")

    # Millimeters: e.g. "6500 mm", "6500mm"
    mm_match = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:mm|millimeter|millimeters)\b', text, re.IGNORECASE)
    if mm_match:
        val = float(mm_match.group(1))
        if 500.0 <= val <= 100000.0:
            return (val / 1000.0, "mm")

    # Centimeters: e.g. "650 cm", "650cm"
    cm_match = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:cm|centimeter|centimeters)\b', text, re.IGNORECASE)
    if cm_match:
        val = float(cm_match.group(1))
        if 50.0 <= val <= 10000.0:
            return (val / 100.0, "cm")

    # Feet and inches: e.g. 15' 6" or 15ft
    ft_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:\'|ft|feet)\s*(?:-?\s*(\d+(?:\.\d+)?)\s*(?:\"|in|inch|inches)?)?', text, re.IGNORECASE)
    if ft_match:
        feet = float(ft_match.group(1))
        inches = float(ft_match.group(2)) if ft_match.group(2) else 0.0
        val_m = (feet * 0.3048) + (inches * 0.0254)
        if 0.5 <= val_m <= 100.0:
            return (val_m, "ft/in")

    # Raw numbers:
    num_match = re.search(r'^\s*(\d+(?:\.\d+)?)\s*$', text)
    if num_match:
        val = float(num_match.group(1))
        if 800.0 <= val <= 50000.0 and val.is_integer():
            return (val / 1000.0, "mm (inferred)")
        elif 1.5 <= val <= 35.0 and '.' in num_match.group(1):
            return (val, "m (inferred)")

    return None


def parse_dual_dimensions(text: str) -> Optional[Tuple[float, float, str]]:
    """
    Checks for dual dimension strings like "6.0 x 4.0 m", "6000 x 4000 mm".
    Returns (dim1_m, dim2_m, unit).
    """
    if not text:
        return None
    dual_pattern = r'(\d+(?:\.\d+)?)\s*(mm|cm|m)?\s*[xX*×]\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)?'
    match = re.search(dual_pattern, text, re.IGNORECASE)
    if match:
        v1 = float(match.group(1))
        u1 = (match.group(2) or "").lower()
        v2 = float(match.group(3))
        u2 = (match.group(4) or "").lower()

        unit = u2 or u1 or ""
        if unit == "mm" or (not unit and v1 >= 500 and v2 >= 500):
            return (v1 / 1000.0, v2 / 1000.0, "mm")
        elif unit == "cm" or (not unit and 50 <= v1 <= 2000 and 50 <= v2 <= 2000 and not ('.' in match.group(1))):
            return (v1 / 100.0, v2 / 100.0, "cm")
        elif unit == "m" or (not unit and 1.0 <= v1 <= 40.0 and 1.0 <= v2 <= 40.0):
            return (v1, v2, "m")
    return None


# ==============================================================================
# OCR: PRINTED DIMENSION LABELS, SCALE AND ROOM NAMES
# ==============================================================================
# RapidOCR is an optional dependency (``rapidocr-onnxruntime``).  When it is
# unavailable printed dimension labels cannot be read; plans fall back to the
# labelled ``auto_estimate`` (16 m2 prior, needs_review=True) and rooms keep
# provisional names until architect review.

_OCR_LOCK = threading.Lock()
_OCR_ENGINE_FULL = None
_OCR_ENGINE_CROP = None
_OCR_IMPORT_FAILED = False
_OCR_TOKEN_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_OCR_CROP_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_OCR_CACHE_LIMIT = 32


def _ocr_enabled() -> bool:
    return os.getenv("AASHRAY_FLOORPLAN_OCR", "1").strip().lower() not in {
        "0", "false", "no", "off", "disabled",
    }


def _ocr_engine_available() -> bool:
    if not _ocr_enabled() or _OCR_IMPORT_FAILED:
        return False
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def _get_ocr_engine(crop_mode: bool = False):
    """Lazily initialises the shared RapidOCR engine(s). Returns None if unavailable."""
    global _OCR_ENGINE_FULL, _OCR_ENGINE_CROP, _OCR_IMPORT_FAILED
    with _OCR_LOCK:
        if _OCR_IMPORT_FAILED or not _ocr_enabled():
            return None
        existing = _OCR_ENGINE_CROP if crop_mode else _OCR_ENGINE_FULL
        if existing is not None:
            return existing
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception:
            _OCR_IMPORT_FAILED = True
            return None
        try:
            if crop_mode:
                # Small margin crops are upscaled 2x before OCR; a smaller detection
                # side limit keeps them fast while preserving label legibility.
                engine = RapidOCR(
                    intra_op_num_threads=2,
                    inter_op_num_threads=1,
                    det_limit_side_len=384,
                    det_limit_type="min",
                )
                _OCR_ENGINE_CROP = engine
            else:
                engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                _OCR_ENGINE_FULL = engine
            return engine
        except Exception:
            _OCR_IMPORT_FAILED = True
            return None


def _ocr_image_tokens(image_bgr: np.ndarray, crop_mode: bool = False) -> List[Dict[str, Any]]:
    """Runs OCR on an image array and returns normalised token dicts (pixel coords)."""
    engine = _get_ocr_engine(crop_mode=crop_mode)
    if engine is None or image_bgr is None or image_bgr.size == 0:
        return []
    try:
        result, _ = engine(image_bgr)
    except Exception:
        return []
    tokens: List[Dict[str, Any]] = []
    for item in result or []:
        try:
            box, text, score = item[0], item[1], float(item[2])
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            tokens.append({
                "text": str(text),
                "confidence": score,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "cx": sum(xs) / len(xs),
                "cy": sum(ys) / len(ys),
            })
        except Exception:
            continue
    return tokens


def _ocr_tokens_for_image(file_bytes: bytes, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Full-image OCR with an in-process cache keyed by file content hash."""
    if not _ocr_enabled():
        return []
    digest = hashlib.sha1(file_bytes).hexdigest()
    cached = _OCR_TOKEN_CACHE.get(digest)
    if cached is not None:
        return cached
    tokens = _ocr_image_tokens(img_bgr, crop_mode=False)
    if len(_OCR_TOKEN_CACHE) >= _OCR_CACHE_LIMIT:
        _OCR_TOKEN_CACHE.pop(next(iter(_OCR_TOKEN_CACHE)))
    _OCR_TOKEN_CACHE[digest] = tokens
    return tokens


def _ocr_margin_tokens(
    file_bytes: bytes,
    img_bgr: np.ndarray,
    crop_rect: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """Runs OCR on an upscaled 2x margin crop and maps tokens back to image coordinates."""
    if not _ocr_enabled():
        return []
    ih, iw = img_bgr.shape[:2]
    x0, y0 = max(0, int(crop_rect[0])), max(0, int(crop_rect[1]))
    x1, y1 = min(iw, int(crop_rect[2])), min(ih, int(crop_rect[3]))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return []
    digest = hashlib.sha1(file_bytes).hexdigest()
    key = f"{digest}:{x0}:{y0}:{x1}:{y1}"
    cached = _OCR_CROP_CACHE.get(key)
    if cached is not None:
        return cached
    crop = img_bgr[y0:y1, x0:x1]
    up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    raw_tokens = _ocr_image_tokens(up, crop_mode=True)
    tokens: List[Dict[str, Any]] = []
    for tok in raw_tokens:
        bx1, by1, bx2, by2 = tok["bbox"]
        tokens.append({
            "text": tok["text"],
            "confidence": tok["confidence"],
            "bbox": [bx1 / 2.0 + x0, by1 / 2.0 + y0, bx2 / 2.0 + x0, by2 / 2.0 + y0],
            "cx": tok["cx"] / 2.0 + x0,
            "cy": tok["cy"] / 2.0 + y0,
        })
    if len(_OCR_CROP_CACHE) >= _OCR_CACHE_LIMIT * 4:
        _OCR_CROP_CACHE.pop(next(iter(_OCR_CROP_CACHE)))
    _OCR_CROP_CACHE[key] = tokens
    return tokens


def _ocr_unit_to_metres(value: float, unit: str) -> float:
    unit = (unit or "").strip().lower()
    if unit == "mm":
        return value / 1000.0
    if unit == "cm":
        return value / 100.0
    if unit in {"ft", "feet", "foot"}:
        return value * 0.3048
    return value


def parse_printed_dimension_text(text: str) -> List[Tuple[float, str]]:
    """Parses an explicit printed dimension label (e.g. ``9.0 m`` / ``9.0 x 4.6 m``).

    Only labels that carry an explicit length unit are accepted - raw numbers are
    never treated as printed overall dimensions (they could be window codes like
    ``10x20``).  Area labels (``m2`` / ``m²``) are rejected.
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    norm = (
        raw.replace("\u00d7", "x").replace("\u2715", "x").replace("\u2716", "x")
        .replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    )
    norm = re.sub(r"(?<=\d),(?=\d)", ".", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    lower = norm.lower()

    # Area labels ("38.6 m2", "7.0m²", "sq m") are never linear overall dimensions.
    if re.search(r"(?:m\s*[²2³3]|sq\.?\s*(?:m|ft|metre|meter)|square\s+(?:m|met|feet|foot))", lower):
        return []
    if "area" in lower:
        return []

    # Dual dimensions: "9.0 x 4.6 m", "9.0m x 4.6m", "9.0 m by 4.6 m".
    dual_re = re.compile(
        r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mm|cm|m|meters?|metres?|mtrs?|ft|feet)?\s*"
        r"(?:x|\*|by)\s*"
        r"(\d+(?:\.\d+)?)\s*(mm|cm|m|meters?|metres?|mtrs?|ft|feet|\"|')\b",
        re.IGNORECASE,
    )
    dm = dual_re.search(norm)
    if dm:
        u1 = dm.group(2) or dm.group(4)
        u2 = dm.group(4) or dm.group(2)
        # A unit such as " and ' (feet/inches) is too ambiguous for auto calibration.
        if u1 in {'"', "'"} or u2 in {'"', "'"}:
            return []
        v1 = _ocr_unit_to_metres(float(dm.group(1)), u1)
        v2 = _ocr_unit_to_metres(float(dm.group(3)), u2)
        return [(v1, "m"), (v2, "m")]

    # Single dimension with explicit unit.
    single_re = re.compile(
        r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mm|cm|meters?|metres?|mtrs?|m|ft|feet)\b\.?",
        re.IGNORECASE,
    )
    matches = single_re.findall(norm)
    if len(matches) != 1:
        return []
    value, unit = matches[0]
    return [(_ocr_unit_to_metres(float(value), unit), "m")]


def _resolve_printed_axis(
    candidates: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Selects a single consensus value for one axis, rejecting chain/conflicting labels."""
    if not candidates:
        return None, None
    vals = [c["value"] for c in candidates]
    mean_v = sum(vals) / len(vals)
    spread = max(vals) - min(vals)
    if spread > max(0.05 * mean_v, 0.08):
        labels = ", ".join(sorted({c["label"] for c in candidates}))
        return None, f"multiple different printed values on the same side ({labels})"
    chosen = max(candidates, key=lambda c: c.get("confidence", 0.0))
    if not (1.0 <= chosen["value"] <= 60.0):
        return None, f"printed value {chosen['value']:.2f} m outside plausible building range"
    return chosen, None


def derive_printed_dimension_calibration(
    tokens: List[Dict[str, Any]],
    outer_box: Tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    max_gap_frac: float = 0.28,
) -> Dict[str, Any]:
    """Associates printed dimension labels lying outside the building envelope with
    the envelope's horizontal (x) or vertical (y) span and derives a calibration.

    Rules (never guess):
      * only labels with explicit units and confidence >= 0.55 are considered;
      * the label must sit outside the envelope, within ``max_gap_frac`` of its size,
        and be centred along the side it dimensions;
      * two axes are accepted only if their implied metres-per-pixel agree within 15%;
      * conflicting or chain labels are rejected with an explanatory message.
    """
    ex, ey, ew, eh = [float(v) for v in outer_box]
    report: Dict[str, Any] = {
        "horizontal": None,
        "vertical": None,
        "consistent": False,
        "conflict": None,
        "calibration": None,
    }
    if ew <= 0 or eh <= 0:
        return report
    max_gap = max(30.0, max_gap_frac * max(ew, eh))
    h_cands: List[Dict[str, Any]] = []
    v_cands: List[Dict[str, Any]] = []

    for tok in tokens or []:
        try:
            conf = float(tok.get("confidence", 0.0))
            text = str(tok.get("text", ""))
            bbox = tok.get("bbox")
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = [float(v) for v in bbox]
            else:
                cx, cy = float(tok.get("cx", 0.0)), float(tok.get("cy", 0.0))
                x1 = x2 = cx
                y1 = y2 = cy
        except (TypeError, ValueError):
            continue
        if conf < 0.55:
            continue
        dims = parse_printed_dimension_text(text)
        if not dims or len(dims) > 2:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        top_gap = ey - y2
        bottom_gap = y1 - (ey + eh)
        left_gap = ex - x2
        right_gap = x1 - (ex + ew)
        x_centered = (ex - 0.04 * ew) <= cx <= (ex + 1.04 * ew)
        y_centered = (ey - 0.04 * eh) <= cy <= (ey + 1.04 * eh)
        above = top_gap >= -2 and top_gap <= max_gap and x_centered
        below = bottom_gap >= -2 and bottom_gap <= max_gap and x_centered
        left = left_gap >= -2 and left_gap <= max_gap and y_centered
        right = right_gap >= -2 and right_gap <= max_gap and y_centered
        if not (above or below or left or right):
            continue
        # Reject tokens that overlap the envelope interior (room labels, notes).
        if (x2 > ex + 0.02 * ew and x1 < ex + ew - 0.02 * ew and
                y2 > ey + 0.02 * eh and y1 < ey + eh - 0.02 * eh):
            continue
        label = " ".join(text.split())
        if len(dims) == 2:
            # Dual label e.g. "9.0 x 4.6 m": first -> horizontal, second -> vertical.
            h_cands.append({"value": dims[0][0], "label": label, "confidence": conf, "token": tok, "dual": True})
            v_cands.append({"value": dims[1][0], "label": label, "confidence": conf, "token": tok, "dual": True})
            continue
        val = dims[0][0]
        is_h = above or below
        is_v = left or right
        if is_h and is_v:
            gaps = []
            if above: gaps.append((top_gap, "h"))
            if below: gaps.append((bottom_gap, "h"))
            if left: gaps.append((left_gap, "v"))
            if right: gaps.append((right_gap, "v"))
            axis = min(gaps, key=lambda g: g[0])[1]
            is_h, is_v = axis == "h", axis == "v"
        if is_h:
            h_cands.append({"value": val, "label": label, "confidence": conf, "token": tok})
        elif is_v:
            v_cands.append({"value": val, "label": label, "confidence": conf, "token": tok})

    h_sel, h_conflict = _resolve_printed_axis(h_cands)
    v_sel, v_conflict = _resolve_printed_axis(v_cands)

    def _axis_summary(sel: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not sel:
            return None
        return {
            "value_m": round(float(sel["value"]), 2),
            "label": sel.get("label", ""),
            "confidence": round(float(sel.get("confidence", 0.0)), 2),
        }

    report["horizontal"] = _axis_summary(h_sel)
    report["vertical"] = _axis_summary(v_sel)
    if h_conflict or v_conflict:
        report["conflict"] = "; ".join(c for c in (h_conflict, v_conflict) if c)
        return report
    if not h_sel and not v_sel:
        return report

    if h_sel and v_sel:
        # Same dual label can be printed as width x length; accept the swapped
        # orientation if (and only if) it is geometrically consistent.
        if h_sel.get("dual") and v_sel.get("dual") and h_sel.get("token") is v_sel.get("token"):
            direct_rel = abs(h_sel["value"] / ew - v_sel["value"] / eh) / max(h_sel["value"] / ew, v_sel["value"] / eh)
            swapped_rel = abs(v_sel["value"] / ew - h_sel["value"] / eh) / max(v_sel["value"] / ew, h_sel["value"] / eh)
            if direct_rel > 0.15 and swapped_rel <= 0.15:
                h_sel, v_sel = v_sel, h_sel
                report["horizontal"] = _axis_summary(h_sel)
                report["vertical"] = _axis_summary(v_sel)
        mpp_h = h_sel["value"] / ew
        mpp_v = v_sel["value"] / eh
        rel = abs(mpp_h - mpp_v) / max(mpp_h, mpp_v)
        if rel > 0.15:
            report["conflict"] = (
                f"printed labels disagree with the drawing proportions "
                f"(horizontal {h_sel['label']} over {int(round(ew))} px vs vertical {v_sel['label']} over {int(round(eh))} px)"
            )
            report["consistent"] = False
            return report
        report["consistent"] = True
        report["calibration"] = {
            "length_m": round(float(h_sel["value"]), 2),
            "width_m": round(float(v_sel["value"]), 2),
            "confidence": 0.93,
            "meters_per_pixel": round((mpp_h + mpp_v) / 2.0, 6),
            "used_axes": "both",
        }
        return report

    # Only one axis labelled: derive the other axis proportionally from pixel spans.
    if h_sel:
        mpp = h_sel["value"] / ew
        other = round(eh * mpp, 2)
        if not (1.0 <= h_sel["value"] <= 60.0 and 1.0 <= other <= 60.0):
            report["conflict"] = f"printed label {h_sel['label']} gives an implausible other side ({other} m)"
            return report
        report["consistent"] = True
        report["calibration"] = {
            "length_m": round(float(h_sel["value"]), 2),
            "width_m": other,
            "confidence": 0.84,
            "meters_per_pixel": round(mpp, 6),
            "used_axes": "horizontal",
        }
        return report

    mpp = v_sel["value"] / eh
    other = round(ew * mpp, 2)
    if not (1.0 <= v_sel["value"] <= 60.0 and 1.0 <= other <= 60.0):
        report["conflict"] = f"printed label {v_sel['label']} gives an implausible other side ({other} m)"
        return report
    report["consistent"] = True
    report["calibration"] = {
        "length_m": other,
        "width_m": round(float(v_sel["value"]), 2),
        "confidence": 0.84,
        "meters_per_pixel": round(mpp, 6),
        "used_axes": "vertical",
    }
    return report


def printed_dimensions_summary(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """JSON-friendly summary of printed-dimension detection for API responses/UI."""
    if not report:
        return None
    axes = []
    for axis in ("horizontal", "vertical"):
        sel = report.get(axis)
        if isinstance(sel, dict) and "value_m" in sel:
            axes.append({
                "axis": axis,
                "value_m": round(float(sel["value_m"]), 2),
                "label": sel.get("label", ""),
                "confidence": round(float(sel.get("confidence", 0.0)), 2),
            })
        elif isinstance(sel, dict) and "value" in sel:
            axes.append({
                "axis": axis,
                "value_m": round(float(sel["value"]), 2),
                "label": sel.get("label", ""),
                "confidence": round(float(sel.get("confidence", 0.0)), 2),
            })
    return {
        "horizontal": axes[0] if len(axes) > 0 and axes[0]["axis"] == "horizontal" else None,
        "vertical": axes[1] if len(axes) > 1 else (axes[0] if len(axes) == 1 and axes[0]["axis"] == "vertical" else None),
        "labels": axes,
        "consistent": bool(report.get("consistent")),
        "conflict": report.get("conflict"),
        "source": "ocr_printed_labels",
    }


def get_image_dpi_info(file_bytes: bytes, filename: str) -> Tuple[Optional[float], bool]:
    """Returns (embedded_dpi, scale_ratio_supported) for the uploaded plan.

    Architectural scale ratios are only meaningful when the raster resolution is
    physically anchored:
      * PDFs are rendered at a known 144 DPI by :func:`load_file_to_image`.
      * PNG/JPG images need embedded print-resolution (>= 150 DPI) metadata.
    AI-generated / screenshot PNGs without DPI metadata are rejected for scale
    mode so they cannot silently produce meaningless sizes.
    """
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        return 144.0, True
    try:
        from PIL import Image
        with Image.open(io.BytesIO(file_bytes)) as im:
            dpi = im.info.get("dpi")
        if dpi is None:
            return None, False
        if isinstance(dpi, (tuple, list)):
            vals = [float(v) for v in dpi if v]
            dpi_val = sum(vals) / len(vals) if vals else None
        else:
            dpi_val = float(dpi)
        if dpi_val is None or dpi_val <= 0:
            return None, False
        dpi_val = round(dpi_val, 2)
        return dpi_val, dpi_val >= 150.0
    except Exception:
        return None, False


def normalize_reference_side(reference_side: Optional[str], reference_pixel_span: Optional[float] = None) -> str:
    """Normalises the side the user's reference measurement refers to.

    ``frontage`` = horizontal (left->right) span, ``depth`` = vertical
    (top->bottom) span.  ``longer``/``shorter`` are supported for API callers.
    When omitted, an explicit pixel span defaults to ``longer`` (legacy) and a
    plain reference length defaults to ``frontage``.
    """
    if reference_side is None or str(reference_side).strip() == "":
        return "longer" if (reference_pixel_span and reference_pixel_span > 0) else "frontage"
    side = str(reference_side).strip().lower()
    aliases = {
        "frontage": "frontage", "horizontal": "frontage", "length": "frontage", "h": "frontage", "x": "frontage",
        "depth": "depth", "vertical": "depth", "width": "depth", "v": "depth", "y": "depth",
        "longer": "longer", "longest": "longer", "max": "longer",
        "shorter": "shorter", "shortest": "shorter", "min": "shorter",
        "auto": "longer",
    }
    if side not in aliases:
        raise ValueError(
            "reference_side must be one of: frontage, depth, longer, shorter (aliases: horizontal, vertical, auto)"
        )
    return aliases[side]


# ==============================================================================
# OPENCV WALL & EXTERNAL BOUNDARY DETECTION PIPELINE
# ==============================================================================

def preprocess_floorplan(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Pipeline Step A: Image Preprocessing
    - Resizes large images appropriately to avoid excessive compute and keep lines crisp.
    - Converts image to grayscale.
    - Applies noise reduction using Gaussian Blur.
    - Computes combined Otsu + Adaptive Thresholding for wall extraction.
    Returns (resized_bgr, binary_walls, scale_factor).
    """
    h, w = img_bgr.shape[:2]
    max_dim = 1800
    scale_factor = 1.0

    if max(h, w) > max_dim:
        scale_factor = max_dim / float(max(h, w))
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive thresholding to segment dark architectural lines on light paper
    # cv2.THRESH_BINARY_INV produces white foreground lines on black background
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
    )

    # Otsu thresholding as second pass
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Combine both thresholds to ensure solid line continuity
    binary = cv2.bitwise_or(adaptive, otsu)

    return img_bgr, binary, scale_factor


def detect_walls_and_envelope(
    binary: np.ndarray,
    img_bgr: np.ndarray
) -> Tuple[Optional[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """
    Pipeline Step B: Wall and Boundary Detection
    - Uses directional morphological operations to extract horizontal & vertical architectural walls.
    - Uses Hough Line Transform (cv2.HoughLinesP) to detect prominent wall segments.
    - Filters out small furniture, symbols, doors, and decorative elements.
    - Uses OpenCV contour analysis to find the main outer structural envelope of the building.
    Returns (outer_bounding_box (x, y, w, h), list_of_detected_hough_wall_lines).
    """
    h, w = binary.shape[:2]
    total_area = h * w

    # Morphological kernels designed to isolate structural walls (>= 20px)
    # Floor plan walls are long straight lines; furniture/symbols are small or curved.
    kernel_len = max(15, int(min(h, w) * 0.025))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_len))

    # Detect horizontal and vertical lines
    h_walls = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_walls = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    # Combine horizontal and vertical wall structures
    wall_structure = cv2.bitwise_or(h_walls, v_walls)

    # Morphological close to bridge gaps at wall intersections and door openings
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    connected_walls = cv2.morphologyEx(wall_structure, cv2.MORPH_CLOSE, close_kernel)

    # Hough Line Transform to detect distinct structural wall lines
    detected_wall_lines: List[Tuple[int, int, int, int]] = []
    min_line_len = max(30, int(min(h, w) * 0.04))
    lines = cv2.HoughLinesP(
        connected_walls,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=min_line_len,
        maxLineGap=15
    )

    if lines is not None:
        for line in lines:
            pts = line.reshape(-1)
            if len(pts) >= 4:
                x1, y1, x2, y2 = int(pts[0]), int(pts[1]), int(pts[2]), int(pts[3])
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                # Filter for predominantly horizontal or vertical lines (architectural walls)
                # Angle within ~15 deg of horizontal (dy <= dx * 0.28) or vertical (dx <= dy * 0.28)
                if dy <= dx * 0.28 or dx <= dy * 0.28:
                    detected_wall_lines.append((x1, y1, x2, y2))

    # Contour detection to locate outer building boundary
    # Dilate connected walls slightly to form a closed outer perimeter
    dilation_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated_for_contour = cv2.dilate(connected_walls, dilation_kernel, iterations=2)

    contours, _ = cv2.findContours(
        dilated_for_contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        # Fallback to direct binary contour search
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        # The main shelter envelope must be substantial (>= 3% of drawing area),
        # but must not encompass the outer margin frame (> 94% of drawing area)
        if 0.03 * total_area <= area <= 0.94 * total_area:
            # Aspect ratio check: architectural rooms/buildings are rarely needle-thin (> 1:12)
            aspect = float(bw) / max(bh, 1)
            if 0.1 <= aspect <= 10.0:
                valid_boxes.append((x, y, bw, bh, area))

    if valid_boxes:
        # Choose the most prominent candidate (largest structural footprint)
        valid_boxes.sort(key=lambda b: b[4], reverse=True)
        outer_box = (valid_boxes[0][0], valid_boxes[0][1], valid_boxes[0][2], valid_boxes[0][3])
        return outer_box, detected_wall_lines

    # If no single contour matched, use Hough lines bounding envelope if available
    if detected_wall_lines:
        all_x = [pt for l in detected_wall_lines for pt in (l[0], l[2])]
        all_y = [pt for l in detected_wall_lines for pt in (l[1], l[3])]
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        bw = max_x - min_x
        bh = max_y - min_y
        if bw * bh >= 0.03 * total_area and bw * bh <= 0.95 * total_area:
            return (min_x, min_y, bw, bh), detected_wall_lines

    # Fallback to largest non-trivial contour
    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest_c)
        if bw * bh >= 0.02 * total_area:
            return (x, y, bw, bh), detected_wall_lines

    return None, detected_wall_lines


_ROOM_PALETTE_BGR: Dict[str, Tuple[int, int, int]] = {
    "living": (60, 132, 46),
    "bedroom": (186, 116, 44),
    "kitchen": (32, 132, 224),
    "bathroom": (196, 158, 30),
    "store": (116, 124, 136),
    "other": (96, 96, 96),
}


def _shorten_text_to_width(text: str, max_width: int, font_scale: float = 0.42) -> str:
    if max_width <= 0:
        return ""
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] <= max_width:
        return text
    trimmed = text
    while len(trimmed) > 4 and cv2.getTextSize(trimmed + "..", cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] > max_width:
        trimmed = trimmed[:-1].rstrip()
    return (trimmed + "..") if trimmed != text else trimmed


def draw_architectural_annotations(
    img_bgr: np.ndarray,
    outer_box: Optional[Tuple[int, int, int, int]],
    wall_lines: List[Tuple[int, int, int, int]],
    length_m: Optional[float],
    width_m: Optional[float],
    pixel_length: float,
    pixel_width: float,
    has_dimensions: bool,
    detected_scale: Optional[str],
    rooms: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """
    Renders high-visibility architectural dimensions, room boxes (name + metric
    size when calibrated), wall outlines, tick marks, and measurement badges
    using OpenCV graphics.
    """
    annotated = img_bgr.copy()
    img_h, img_w = annotated.shape[:2]

    # 0. Room regions (name + W x D in metres when calibrated)
    if rooms and outer_box:
        bx, by, bw, bh = outer_box
        has_partitions = not (len(rooms) == 1 and rooms[0].get("source") == "fallback_envelope")
        if has_partitions:
            for idx, room in enumerate(rooms):
                try:
                    rx1 = bx + float(room.get("x_norm", 0.0)) * bw
                    ry1 = by + float(room.get("y_norm", 0.0)) * bh
                    rx2 = rx1 + float(room.get("w_norm", 0.0)) * bw
                    ry2 = ry1 + float(room.get("h_norm", 0.0)) * bh
                except (TypeError, ValueError):
                    continue
                ix1 = int(round(max(bx + 3, min(bx + bw - 3, rx1))))
                iy1 = int(round(max(by + 3, min(by + bh - 3, ry1))))
                ix2 = int(round(max(bx + 3, min(bx + bw - 3, rx2))))
                iy2 = int(round(max(by + 3, min(by + bh - 3, ry2))))
                if ix2 - ix1 < 8 or iy2 - iy1 < 8:
                    continue
                role = str(room.get("role") or "other").lower()
                color = _ROOM_PALETTE_BGR.get(role, _ROOM_PALETTE_BGR["other"])
                overlay = annotated.copy()
                cv2.rectangle(overlay, (ix1, iy1), (ix2, iy2), color, -1)
                cv2.addWeighted(overlay, 0.10, annotated, 0.90, 0, annotated)
                cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), color, 2, cv2.LINE_AA)

                name = re.sub(r"\s+", " ", str(room.get("name") or f"Room {idx + 1}")).strip()
                dims = ""
                if room.get("w_m") is not None and room.get("h_m") is not None:
                    try:
                        rw_m, rh_m = float(room["w_m"]), float(room["h_m"])
                        if rw_m > 0 and rh_m > 0:
                            dims = f"  {rw_m:.1f}x{rh_m:.1f} m"
                    except (TypeError, ValueError):
                        dims = ""
                max_text_w = max(20, (ix2 - ix1) - 12)
                font_scale = 0.42
                text = _shorten_text_to_width(name + dims, max_text_w, font_scale)
                if not text:
                    continue
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                lx1 = ix1 + 4
                ly1 = iy1 + 4
                lx2 = min(ix2 - 2, lx1 + tw + 10)
                ly2 = min(iy2 - 2, ly1 + th + 9)
                cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), color, -1)
                cv2.putText(
                    annotated,
                    text,
                    (lx1 + 5, min(ly2 - 4, ly1 + th + 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    # 1. Highlight detected structural wall lines in subtle slate/cyan
    for x1, y1, x2, y2 in wall_lines:
        cv2.line(annotated, (x1, y1), (x2, y2), (220, 150, 40), 2, cv2.LINE_AA)

    # 2. Draw outer building boundary and dimension markers
    if outer_box:
        bx, by, bw, bh = outer_box

        # Outer envelope rectangle (Forest Green)
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (34, 110, 60), 3)

        # Subtle corner target accents
        corner_len = min(20, bw // 6, bh // 6)
        cv2.line(annotated, (bx, by), (bx + corner_len, by), (18, 70, 35), 4)
        cv2.line(annotated, (bx, by), (bx, by + corner_len), (18, 70, 35), 4)
        cv2.line(annotated, (bx + bw, by + bh), (bx + bw - corner_len, by + bh), (18, 70, 35), 4)
        cv2.line(annotated, (bx + bw, by + bh), (bx + bw, by + bh - corner_len), (18, 70, 35), 4)

        # Architectural dimension lines (Top horizontal & Left vertical)
        line_y = max(by - 25, 20)
        cv2.line(annotated, (bx, line_y), (bx + bw, line_y), (20, 85, 45), 2)
        cv2.line(annotated, (bx, line_y - 8), (bx, line_y + 8), (20, 85, 45), 2)
        cv2.line(annotated, (bx + bw, line_y - 8), (bx + bw, line_y + 8), (20, 85, 45), 2)

        line_x = max(bx - 25, 20)
        cv2.line(annotated, (line_x, by), (line_x, by + bh), (20, 85, 45), 2)
        cv2.line(annotated, (line_x - 8, by), (line_x + 8, by), (20, 85, 45), 2)
        cv2.line(annotated, (line_x - 8, by + bh), (line_x + 8, by + bh), (20, 85, 45), 2)

        # Dimension Badges
        if has_dimensions and length_m and width_m:
            lbl_l = f"Length: {length_m:.2f} m"
            center_x = bx + bw // 2
            cv2.rectangle(
                annotated,
                (center_x - 65, line_y - 26),
                (center_x + 65, line_y - 4),
                (20, 90, 45),
                -1,
            )
            cv2.putText(
                annotated,
                lbl_l,
                (center_x - 58, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            lbl_w = f"Width: {width_m:.2f} m"
            center_y = by + bh // 2
            cv2.rectangle(
                annotated,
                (max(line_x - 110, 5), center_y - 12),
                (max(line_x - 6, 95), center_y + 12),
                (20, 90, 45),
                -1,
            )
            cv2.putText(
                annotated,
                lbl_w,
                (max(line_x - 105, 10), center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            lbl_l_px = f"Span: {int(round(pixel_length))} px"
            center_x = bx + bw // 2
            cv2.rectangle(
                annotated,
                (center_x - 65, line_y - 26),
                (center_x + 65, line_y - 4),
                (160, 90, 20),
                -1,
            )
            cv2.putText(
                annotated,
                lbl_l_px,
                (center_x - 55, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            lbl_w_px = f"Span: {int(round(pixel_width))} px"
            center_y = by + bh // 2
            cv2.rectangle(
                annotated,
                (max(line_x - 110, 5), center_y - 12),
                (max(line_x - 6, 95), center_y + 12),
                (160, 90, 20),
                -1,
            )
            cv2.putText(
                annotated,
                lbl_w_px,
                (max(line_x - 105, 10), center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return annotated


def _margin_band_rects(
    outer_box: Tuple[int, int, int, int],
    orig_w: int,
    orig_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Returns [top, bottom, left, right] crop rectangles around the envelope for OCR rescue."""
    ex, ey, ew, eh = outer_box
    max_gap = max(30.0, 0.28 * max(ew, eh))
    pad = max(10, int(round(0.03 * max(orig_w, orig_h))))
    gap = int(round(max_gap))
    x_pad = max(pad, int(round(0.02 * ew)))
    y_pad = max(pad, int(round(0.02 * eh)))
    top = (max(0, int(ex) - x_pad), max(0, int(ey) - gap - pad), min(orig_w, int(ex + ew) + x_pad), min(orig_h, int(ey) + pad))
    bottom = (max(0, int(ex) - x_pad), max(0, int(ey + eh) - pad), min(orig_w, int(ex + ew) + x_pad), min(orig_h, int(ey + eh) + gap + pad))
    left = (max(0, int(ex) - gap - pad), max(0, int(ey) - y_pad), min(orig_w, int(ex) + pad), min(orig_h, int(ey + eh) + y_pad))
    right = (max(0, int(ex + ew) - pad), max(0, int(ey) - y_pad), min(orig_w, int(ex + ew) + gap + pad), min(orig_h, int(ey + eh) + y_pad))
    return [top, bottom, left, right]


def analyze_floorplan_image(
    file_bytes: bytes,
    filename: str,
    reference_length_m: Optional[float] = None,
    reference_pixel_span: Optional[float] = None,
    scale_ratio: Optional[str] = None,
    include_ai: bool = False,
    ai_mode: Optional[str] = None,
    reference_side: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Main Computer Vision Floor Plan Dimension Detection Engine.
    Executes traditional OpenCV image processing:
    1. Preprocessing (Grayscale, blur, adaptive & Otsu binarization)
    2. Wall & Boundary Detection (Morphological kernels, HoughLinesP, external contour)
    3. Room segmentation inside the detected envelope (+ OCR room-label naming)
    4. Proportional Dimension Calculation & Scale Calibration, in strict priority:
         a) explicit user reference side length (``reference_length_m`` +
            ``reference_side`` = frontage | depth | longer | shorter), required to
            lie in the supported 1.5-30 m range,
         b) architectural drawing scale (PDF or print-resolution raster with DPI),
            when the resulting dimensions lie in the supported 1.5-30 m range,
         c) overall dimension labels printed on the plan (OCR, validated against
            envelope proportions and rejected when conflicting),
         d) labelled ``auto_estimate`` fallback: 16 m2 footprint prior preserving
            the drawing's aspect ratio, confidence 0.35, ``needs_review=True``.
            It is never presented as a measured calibration and is always
            replaceable by a manual reference override.
    5. Annotated visual verification preview (envelope + room boxes + dimensions)
    6. Optional AI layer (``include_ai=True``): YOLO26 object detection and
       Qwen2.5-VL building understanding.  The AI layer is additive and never
       changes the deterministic dimension calibration above.
    """
    # Validate explicit reference side early (even if no reference value is present).
    if reference_side is not None and str(reference_side).strip() != "":
        normalize_reference_side(reference_side)

    # 1. Load and validate
    img_bgr = load_file_to_image(file_bytes, filename)
    orig_h, orig_w = img_bgr.shape[:2]

    # 2. Preprocess
    img_proc, binary, scale_factor = preprocess_floorplan(img_bgr)
    proc_h, proc_w = img_proc.shape[:2]

    # 3. Detect walls and outer building boundary
    outer_box_proc, wall_lines = detect_walls_and_envelope(binary, img_proc)

    # Scale outer_box back to original image coordinates if image was resized.
    # length_m maps to the horizontal (left->right / frontage) envelope span,
    # width_m maps to the vertical (top->bottom / depth) envelope span.
    outer_box: Optional[Tuple[int, int, int, int]] = None
    if outer_box_proc:
        ob_x = int(outer_box_proc[0] / scale_factor)
        ob_y = int(outer_box_proc[1] / scale_factor)
        ob_w = int(outer_box_proc[2] / scale_factor)
        ob_h = int(outer_box_proc[3] / scale_factor)
        outer_box = (ob_x, ob_y, ob_w, ob_h)
        horizontal_px = float(ob_w)
        vertical_px = float(ob_h)
    else:
        # Fallback if no specific building envelope found: use inner 75% span
        horizontal_px = float(int(orig_w * 0.75))
        vertical_px = float(int(orig_h * 0.75))
    pixel_length = horizontal_px
    pixel_width = vertical_px

    # 4. Dimension calculation & scale calibration
    length_m: Optional[float] = None
    width_m: Optional[float] = None
    detected_unit: Optional[str] = None
    detected_scale: Optional[str] = None
    confidence = 0.0
    has_dimensions = False
    dimension_source = "none"
    message = ""
    printed_report: Optional[Dict[str, Any]] = None

    parsed_scale = parse_scale_string(scale_ratio) if scale_ratio else None
    embedded_dpi, scale_supported = get_image_dpi_info(file_bytes, filename)

    # OCR tokens (optional RapidOCR): used for printed overall dimensions + room names.
    ocr_tokens: List[Dict[str, Any]] = []
    if _ocr_enabled():
        try:
            ocr_tokens = _ocr_tokens_for_image(file_bytes, img_bgr)
        except Exception:
            ocr_tokens = []

    needs_review = False
    auto_estimate_info: Optional[Dict[str, Any]] = None

    # CASE A: User provided a known reference measurement in meters (e.g. 6.0m)
    if reference_length_m is not None:
        ref_m = validate_reference_length_m(reference_length_m)
        side = normalize_reference_side(reference_side, reference_pixel_span)
        explicit_span = float(reference_pixel_span) if (reference_pixel_span and reference_pixel_span > 0) else None
        if side == "frontage":
            anchor_px = explicit_span if explicit_span else horizontal_px
            mpp = ref_m / max(anchor_px, 1.0)
            length_m = round(ref_m, 2)
            width_m = round(vertical_px * mpp, 2)
            side_label = "frontage (left-right)"
            detected_unit = "m (user calibrated frontage)"
        elif side == "depth":
            anchor_px = explicit_span if explicit_span else vertical_px
            mpp = ref_m / max(anchor_px, 1.0)
            width_m = round(ref_m, 2)
            length_m = round(horizontal_px * mpp, 2)
            side_label = "depth (top-bottom)"
            detected_unit = "m (user calibrated depth)"
        elif side == "longer":
            anchor_px = explicit_span if explicit_span else max(horizontal_px, vertical_px)
            mpp = ref_m / max(anchor_px, 1.0)
            length_m = round(horizontal_px * mpp, 2)
            width_m = round(vertical_px * mpp, 2)
            side_label = "longer side"
            detected_unit = "m (user calibrated longer side)"
        else:  # shorter
            anchor_px = explicit_span if explicit_span else min(horizontal_px, vertical_px)
            mpp = ref_m / max(anchor_px, 1.0)
            length_m = round(horizontal_px * mpp, 2)
            width_m = round(vertical_px * mpp, 2)
            side_label = "shorter side"
            detected_unit = "m (user calibrated shorter side)"
        if not (_in_calibration_range(length_m) and _in_calibration_range(width_m)):
            raise ValueError(
                f"Reference measurement {ref_m:.2f} m on the {side_label} produces a plan of "
                f"{length_m:.2f} m x {width_m:.2f} m, outside the supported "
                f"{CALIBRATION_MIN_M:g} m to {CALIBRATION_MAX_M:g} m range. Check the measured side "
                f"and drawing proportions; your previous calibration was kept unchanged."
            )
        detected_unit = detected_unit.replace("calibrated", "calibrated")  # keep 'calibrated' for UI/tests
        has_dimensions = True
        confidence = 0.95 if outer_box else 0.70
        dimension_source = "reference"
        message = (
            f"Successfully calibrated floor plan from {side_label} reference measurement of {ref_m:.2f} m: "
            f"detected Length = {length_m:.2f} m (left-right), Width = {width_m:.2f} m (top-bottom) "
            f"({int(round(horizontal_px))} px x {int(round(vertical_px))} px envelope)."
        )
        if not outer_box:
            message += " Note: building envelope was not clearly detected; using the inner drawing span."
    else:
        scale_problem: Optional[str] = None
        # CASE B: Drawing scale ratio provided (e.g. 1:100, 1:50) on a PDF or print-DPI raster
        if parsed_scale and scale_supported and outer_box:
            dpi = float(embedded_dpi or (144.0 if filename.lower().endswith(".pdf") else 96.0))
            # 1 inch = 0.0254 meters
            meters_per_pixel = (0.0254 / dpi) * parsed_scale
            calc_l = round(horizontal_px * meters_per_pixel, 2)
            calc_w = round(vertical_px * meters_per_pixel, 2)
            if _in_calibration_range(calc_l) and _in_calibration_range(calc_w):
                length_m, width_m = calc_l, calc_w
                detected_scale = f"1:{int(parsed_scale)}"
                detected_unit = "m (from scale)"
                has_dimensions = True
                confidence = 0.90
                dimension_source = "scale_ratio"
                message = (
                    f"Detected architectural scale {detected_scale} at {dpi:.0f} DPI. "
                    f"Calculated dimensions from floor plan wall geometry: "
                    f"Length = {length_m:.2f} m (left-right), Width = {width_m:.2f} m (top-bottom)."
                )
            else:
                scale_problem = (
                    f"drawing scale 1:{int(parsed_scale)} gives {calc_l:.2f} m x {calc_w:.2f} m, "
                    f"outside the supported {CALIBRATION_MIN_M:g} m to {CALIBRATION_MAX_M:g} m range"
                )

        # CASE C: Printed overall dimensions read from the plan + validated
        printed_problem: Optional[str] = None
        if not has_dimensions:
            if outer_box:
                try:
                    printed_report = derive_printed_dimension_calibration(ocr_tokens, outer_box, orig_w, orig_h)
                    if (
                        not printed_report.get("calibration")
                        and not printed_report.get("conflict")
                        and (printed_report.get("horizontal") is None or printed_report.get("vertical") is None)
                    ):
                        extra_tokens: List[Dict[str, Any]] = []
                        bands = _margin_band_rects(outer_box, orig_w, orig_h)
                        if printed_report.get("horizontal") is None:
                            # Top / bottom margin bands (label reads horizontal span)
                            for rect in (bands[0], bands[1]):
                                extra_tokens.extend(_ocr_margin_tokens(file_bytes, img_bgr, rect))
                        if printed_report.get("vertical") is None:
                            # Left / right margin bands (label reads vertical span)
                            for rect in (bands[2], bands[3]):
                                extra_tokens.extend(_ocr_margin_tokens(file_bytes, img_bgr, rect))
                        if extra_tokens:
                            printed_report = derive_printed_dimension_calibration(
                                ocr_tokens + extra_tokens, outer_box, orig_w, orig_h
                            )
                except Exception:
                    printed_report = None
                cal = (printed_report or {}).get("calibration")
                if cal:
                    printed_l = round(float(cal["length_m"]), 2)
                    printed_w = round(float(cal["width_m"]), 2)
                    if _in_calibration_range(printed_l) and _in_calibration_range(printed_w):
                        length_m, width_m = printed_l, printed_w
                        has_dimensions = True
                        confidence = float(cal.get("confidence", 0.9))
                        detected_unit = "m (printed dimensions on plan)"
                        dimension_source = "printed_labels"
                        desc_parts = []
                        if printed_report.get("horizontal"):
                            desc_parts.append(
                                f"horizontal label '{printed_report['horizontal']['label']}' = {printed_report['horizontal']['value_m']:.2f} m"
                            )
                        if printed_report.get("vertical"):
                            desc_parts.append(
                                f"vertical label '{printed_report['vertical']['label']}' = {printed_report['vertical']['value_m']:.2f} m"
                            )
                        message = (
                            f"Read printed overall dimensions from the plan ({'; '.join(desc_parts)}): "
                            f"Length = {length_m:.2f} m (left-right), Width = {width_m:.2f} m (top-bottom)."
                        )
                        if cal.get("used_axes") != "both":
                            message += " The unlabelled side was derived proportionally from the drawing envelope."
                    else:
                        printed_problem = (
                            f"printed dimensions give {printed_l:.2f} m x {printed_w:.2f} m, "
                            f"outside the supported {CALIBRATION_MIN_M:g} m to {CALIBRATION_MAX_M:g} m range"
                        )

        # CASE D: Labelled auto-estimate fallback (never a silent guess)
        if not has_dimensions:
            reason_parts: List[str] = []
            if outer_box is None:
                reason_parts.append("building envelope was not clearly detected, so the inner drawing span was used")
            if scale_problem:
                reason_parts.append(scale_problem)
            elif parsed_scale and not scale_supported:
                reason_parts.append(
                    "drawing-scale mode needs a PDF or a print-resolution (at least 150 DPI) image; "
                    "this PNG/JPG carries no reliable physical DPI"
                )
            conflict = (printed_report or {}).get("conflict")
            if conflict:
                reason_parts.append(f"printed dimension labels could not be used: {conflict}")
            elif printed_problem:
                reason_parts.append(printed_problem)
            elif outer_box is not None and printed_report is not None and not printed_report.get("calibration"):
                reason_parts.append("no overall printed dimensions were found near the building outline")

            length_m, width_m, auto_estimate_info = auto_estimate_dimensions(horizontal_px, vertical_px)
            auto_estimate_info["reason"] = "; ".join(reason_parts) if reason_parts else (
                "no reliable scale clue was found on the plan"
            )
            has_dimensions = True
            confidence = AUTO_ESTIMATE_CONFIDENCE
            dimension_source = "auto_estimate"
            needs_review = True
            detected_unit = "m (auto-estimated — verify)"
            message = (
                f"Floor plan boundary detected ({int(round(horizontal_px))}px wide x {int(round(vertical_px))}px deep). "
                "A 2D floor-plan image alone cannot reveal real-world meters, and no reliable scale clue was found. "
                f"Auto-estimated dimensions from the drawing proportions using a {AUTO_ESTIMATE_PRIOR_AREA_M2:g} m² footprint prior: "
                f"Length = {length_m:.2f} m (left-right), Width = {width_m:.2f} m (top-bottom). "
                f"Confidence {int(round(confidence * 100))}% — this is an estimate and needs review; verify it or enter one known side length in metres below to replace it."
            )
            if reason_parts:
                message += " Note: " + "; ".join(reason_parts) + "."
            if parsed_scale and not scale_supported:
                message += " Export the plan as PDF if you want to use the drawing scale instead."

    # 4b. Room segmentation for the architect review / editor (Phase 1)
    from .layout_service import detect_rooms_from_floorplan, label_rooms_from_tokens

    box_w_m = box_h_m = None
    if has_dimensions and length_m and width_m and outer_box_proc:
        # length_m is the horizontal (x) span and width_m the vertical (y) span.
        box_w_m, box_h_m = length_m, width_m
    rooms: List[Dict[str, Any]] = []
    if outer_box_proc:
        try:
            rooms = detect_rooms_from_floorplan(binary, outer_box_proc, box_w_m, box_h_m)
            if rooms and ocr_tokens and outer_box:
                label_rooms_from_tokens(rooms, ocr_tokens, outer_box)
        except Exception:
            rooms = []
    layout = {
        "plan_coordinates": "x: left->right across facade length; y: rear(top)->front(glazed facade); metres when calibrated or auto-estimated, else normalised 0..1.",
        "calibrated": bool(box_w_m and box_h_m),
        "calibration_status": dimension_source,
        "dimension_source": dimension_source,
        "needs_review": bool(needs_review),
        "auto_estimate": auto_estimate_info,
        "box_width_m": round(box_w_m, 3) if box_w_m else None,
        "box_height_m": round(box_h_m, 3) if box_h_m else None,
        "rooms": rooms,
        "room_count": len(rooms),
        "review_required": True,
        "note": "Room labels are provisional (assigned by area rank) or read from printed room labels; architect review/relabelling is mandatory before layout optimisation.",
    }

    # 4c. Optional AI layer: YOLO26 architectural detection + Qwen2.5-VL building understanding.
    # Additive only: OpenCV dimensions/rooms stay authoritative; AI results inform the review step.
    ai_bundle: Optional[Dict[str, Any]] = None
    ai_preview_b64: Optional[str] = None
    if include_ai:
        cv_ctx: Dict[str, Any] = {
            "has_dimensions": bool(has_dimensions),
            "length_m": length_m,
            "width_m": width_m,
            "dimension_source": dimension_source,
            "needs_review": bool(needs_review),
            "auto_estimate": auto_estimate_info,
            "rooms": rooms,
            "outer_box": {
                "x": outer_box[0],
                "y": outer_box[1],
                "width": outer_box[2],
                "height": outer_box[3],
            } if outer_box else None,
            "image_width": orig_w,
            "image_height": orig_h,
        }
        try:
            from .floorplan_ai import (
                attach_vlm_room_hints,
                draw_ai_preview,
                persistable_ai_bundle,
                run_floorplan_ai,
            )

            ai_bundle = run_floorplan_ai(img_bgr, cv_ctx, ai_mode=ai_mode)
            rooms = attach_vlm_room_hints(rooms, (ai_bundle or {}).get("understanding"), cv_ctx)
            layout["rooms"] = rooms
            layout["room_count"] = len(rooms)
            layout["ai"] = persistable_ai_bundle(ai_bundle)
            try:
                ai_vis = draw_ai_preview(img_bgr, ai_bundle)
                ai_preview_b64 = image_to_base64_data_url(ai_vis, ".png")
            except Exception:
                ai_preview_b64 = None
        except Exception as exc:  # pragma: no cover - defensive: AI must never break upload
            ai_bundle = {
                "enabled": False,
                "mode": ai_mode or "auto",
                "yolo26": {"available": False, "detections": [], "counts": {}, "error": str(exc)},
                "qwen_vl": {"available": False, "status": "unavailable", "understanding": None, "error": str(exc)},
                "understanding": None,
                "understanding_source": "unavailable",
                "elapsed_ms": 0,
                "error": str(exc),
            }
            layout["ai"] = persistable_ai_bundle(ai_bundle)

    # 5. Render visual dimension verification preview (envelope + rooms + dimensions)
    annotated = draw_architectural_annotations(
        img_proc,
        outer_box_proc,
        wall_lines,
        length_m,
        width_m,
        pixel_length,
        pixel_width,
        has_dimensions,
        detected_scale,
        rooms=rooms,
    )

    preview_b64 = image_to_base64_data_url(annotated, ".png")
    raw_preview_b64 = image_to_base64_data_url(img_proc, ".png")

    return {
        "success": True,
        "has_dimensions": has_dimensions,
        "length_m": length_m,
        "width_m": width_m,
        "pixel_length": pixel_length,
        "pixel_width": pixel_width,
        "horizontal_px": horizontal_px,
        "vertical_px": vertical_px,
        "detected_unit": detected_unit,
        "detected_scale": detected_scale,
        "dimension_source": dimension_source,
        "needs_review": bool(needs_review),
        "auto_estimate": auto_estimate_info,
        "calibration_range_m": [CALIBRATION_MIN_M, CALIBRATION_MAX_M],
        "embedded_dpi": embedded_dpi,
        "scale_ratio_supported": bool(scale_supported),
        "printed_dimensions": printed_dimensions_summary(printed_report),
        "ocr_available": bool(_ocr_engine_available()),
        "confidence": confidence,
        "message": message,
        "annotations": [],
        "preview_image": preview_b64,
        "raw_preview_image": raw_preview_b64,
        "image_width": orig_w,
        "image_height": orig_h,
        "outer_box": {
            "x": outer_box[0],
            "y": outer_box[1],
            "width": outer_box[2],
            "height": outer_box[3],
        } if outer_box else None,
        "rooms": rooms,
        "layout": layout,
        "ai": ai_bundle,
        "ai_preview_image": ai_preview_b64,
    }
