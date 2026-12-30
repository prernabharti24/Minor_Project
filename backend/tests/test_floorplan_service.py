import pytest
import cv2
import numpy as np
import io
import os
import sys

# Support running from root or inside Aashray
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from backend import floorplan_service
    from backend.floorplan_service import (
        analyze_floorplan_image,
        auto_estimate_dimensions,
        derive_printed_dimension_calibration,
        get_image_dpi_info,
        normalize_reference_side,
        parse_dimension_value,
        parse_printed_dimension_text,
        parse_scale_string,
        parse_dual_dimensions,
        printed_dimensions_summary,
        load_file_to_image,
        preprocess_floorplan,
        detect_walls_and_envelope
    )
except ImportError:
    import floorplan_service
    from floorplan_service import (
        analyze_floorplan_image,
        auto_estimate_dimensions,
        derive_printed_dimension_calibration,
        get_image_dpi_info,
        normalize_reference_side,
        parse_dimension_value,
        parse_printed_dimension_text,
        parse_scale_string,
        parse_dual_dimensions,
        printed_dimensions_summary,
        load_file_to_image,
        preprocess_floorplan,
        detect_walls_and_envelope
    )


def create_synthetic_floorplan_image(size=(600, 800), wall_box=(150, 100, 500, 380), noisy=False):
    """
    Creates a realistic architectural floor plan image with walls using OpenCV.
    """
    h, w = size
    # White background paper
    img = np.ones((h, w, 3), dtype=np.uint8) * 255

    wall_x, wall_y, wall_w, wall_h = wall_box
    wall_color = (30, 30, 30)
    # External load-bearing walls (thick lines)
    cv2.rectangle(img, (wall_x, wall_y), (wall_x + wall_w, wall_y + wall_h), wall_color, 8)

    # Interior partition wall
    cv2.line(img, (wall_x + 280, wall_y), (wall_x + 280, wall_y + wall_h), wall_color, 4)
    # Door opening in partition
    cv2.line(img, (wall_x + 280, wall_y + 120), (wall_x + 280, wall_y + 180), (255, 255, 255), 6)

    # Dimension witness lines
    cv2.line(img, (wall_x, wall_y - 25), (wall_x + wall_w, wall_y - 25), (70, 70, 70), 1)
    cv2.line(img, (wall_x, wall_y - 35), (wall_x, wall_y - 15), (70, 70, 70), 1)
    cv2.line(img, (wall_x + wall_w, wall_y - 35), (wall_x + wall_w, wall_y - 15), (70, 70, 70), 1)

    if noisy:
        # Add salt-and-pepper / scan noise
        noise = np.random.randint(0, 40, (h, w, 3), dtype=np.uint8)
        img = cv2.subtract(img, noise)

    _, buffer = cv2.imencode(".png", img)
    return buffer.tobytes()


def test_parse_dimension_value():
    assert parse_dimension_value("6.50 m") == (6.5, "m")
    assert parse_dimension_value("6000 mm") == (6.0, "mm")
    assert parse_dimension_value("450 cm") == (4.5, "cm")
    assert parse_dimension_value("4500") == (4.5, "mm (inferred)")
    assert parse_dimension_value("5.20") == (5.2, "m (inferred)")


def test_parse_scale_string():
    assert parse_scale_string("Scale 1:100") == 100.0
    assert parse_scale_string("1:50") == 50.0
    assert parse_scale_string("1/200") == 200.0
    assert parse_scale_string("") is None


def test_parse_dual_dimensions():
    res = parse_dual_dimensions("6.0 x 4.0 m")
    assert res is not None
    d1, d2, unit = res
    assert d1 == 6.0 and d2 == 4.0 and unit == "m"

    res_mm = parse_dual_dimensions("6000 x 4000 mm")
    assert res_mm is not None
    d1_mm, d2_mm, unit_mm = res_mm
    assert d1_mm == 6.0 and d2_mm == 4.0 and unit_mm == "mm"


def test_opencv_wall_boundary_detection():
    # Verify pure OpenCV pipeline extracts the outer wall envelope accurately
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    img_bgr = load_file_to_image(img_bytes, "floorplan.png")
    proc_img, binary, scale = preprocess_floorplan(img_bgr)
    outer_box, wall_lines = detect_walls_and_envelope(binary, proc_img)

    assert outer_box is not None
    x, y, w, h = outer_box
    # Bounding box should closely encompass the 500x380 wall rectangle
    assert abs(w - 500) < 25
    assert abs(h - 380) < 25
    assert len(wall_lines) >= 4  # detected horizontal and vertical wall segments


def test_uncalibrated_returns_labelled_auto_estimate():
    # Without calibration/scale, dimensions come from a transparent 16 m2 prior
    # and are explicitly labelled as an estimate needing review (never silent).
    img_bytes = create_synthetic_floorplan_image()
    result = analyze_floorplan_image(img_bytes, "uncalibrated_plan.png")
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "auto_estimate"
    assert result["needs_review"] is True
    assert result["confidence"] == pytest.approx(0.35)
    assert result["length_m"] > 0 and result["width_m"] > 0
    assert result["length_m"] * result["width_m"] == pytest.approx(16.0, abs=0.15)
    assert result["length_m"] / result["width_m"] == pytest.approx(
        result["horizontal_px"] / result["vertical_px"], rel=0.02
    )
    assert result["pixel_length"] > 0
    assert result["pixel_width"] > 0
    assert result["calibration_range_m"] == [1.5, 30.0]
    assert result["auto_estimate"]["prior_area_m2"] == 16.0
    assert result["auto_estimate"]["needs_review"] is True
    assert "A 2D floor-plan image alone cannot reveal real-world meters" in result["message"]
    assert "auto-estimated" in result["message"].lower()
    assert "needs review" in result["message"].lower()
    assert "auto-estimated" in result["detected_unit"].lower()
    assert result["layout"]["calibration_status"] == "auto_estimate"
    assert result["layout"]["needs_review"] is True
    # Rooms carry metric coordinates from the estimate so the user can review them.
    assert result["rooms"] and all(room.get("w_m") for room in result["rooms"])
    assert result["preview_image"].startswith("data:image/png;base64,")


def test_auto_estimate_dimensions_prior_and_clamping():
    length_m, width_m, info = auto_estimate_dimensions(500.0, 380.0)
    assert length_m * width_m == pytest.approx(16.0, abs=0.05)
    assert length_m / width_m == pytest.approx(500.0 / 380.0, rel=0.01)
    assert info["aspect_ratio_clamped"] is False
    assert info["prior_area_m2"] == 16.0

    # Extreme aspect ratio: one side would fall under 1.5 m, so the ratio is
    # clamped while keeping both sides in range and the area at the prior.
    length_m, width_m, info = auto_estimate_dimensions(5000.0, 50.0)
    assert info["aspect_ratio_clamped"] is True
    assert 1.5 <= length_m <= 30.0 and 1.5 <= width_m <= 30.0
    assert length_m * width_m == pytest.approx(16.0, abs=0.2)


def test_scale_calibration_with_reference_measurement():
    # Calibrate floor plan using reference measurement (e.g. 7.5 meters frontage)
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    result = analyze_floorplan_image(
        img_bytes,
        "floorplan.png",
        reference_length_m=7.5
    )
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["length_m"] == 7.5
    assert result["width_m"] is not None
    assert 5.0 <= result["width_m"] <= 6.5  # Proportionally ~ 7.5 * (380 / 500) = 5.7m
    assert "calibrated" in result["detected_unit"].lower()


def _png_with_dpi(img_bgr, dpi):
    from PIL import Image
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", dpi=(dpi, dpi))
    return buf.getvalue()


def _synthetic_pdf_bytes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    rect = plt.Rectangle((0.2, 0.2), 0.6, 0.5, fill=False, edgecolor='black', linewidth=4)
    ax.add_patch(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def test_scale_without_physical_dpi_falls_back_to_auto_estimate():
    # AI-generated / screenshot PNGs carry no DPI metadata: a 1:100 scale cannot
    # be trusted (a 96-DPI assumption silently produced bogus metres). The plan
    # falls back to the labelled auto-estimate and says why.
    img_bytes = create_synthetic_floorplan_image(wall_box=(100, 100, 400, 300))
    result = analyze_floorplan_image(img_bytes, "floorplan.png", scale_ratio="1:100")
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "auto_estimate"
    assert result["needs_review"] is True
    assert result["confidence"] == pytest.approx(0.35)
    assert result["scale_ratio_supported"] is False
    assert result["embedded_dpi"] is None
    assert result["length_m"] * result["width_m"] == pytest.approx(16.0, abs=0.15)
    assert "print-resolution" in result["message"] and "150 DPI" in result["message"]
    assert "auto-estimated" in result["message"].lower()
    assert "drawing-scale" in result["auto_estimate"]["reason"].lower()


def test_scale_calibration_with_embedded_dpi_png():
    img_bytes = create_synthetic_floorplan_image(wall_box=(100, 100, 400, 300))
    arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    data = _png_with_dpi(arr, 300.0)
    dpi, supported = get_image_dpi_info(data, "scan_300dpi.png")
    assert dpi == pytest.approx(300.0) and supported is True

    result = analyze_floorplan_image(data, "scan_300dpi.png", scale_ratio="1:100")
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "scale_ratio"
    assert result["detected_scale"] == "1:100"
    assert result["embedded_dpi"] == pytest.approx(300.0)
    assert result["scale_ratio_supported"] is True
    assert result["length_m"] == pytest.approx(result["horizontal_px"] * (0.0254 / 300.0) * 100.0, abs=0.02)
    assert result["width_m"] == pytest.approx(result["vertical_px"] * (0.0254 / 300.0) * 100.0, abs=0.02)
    # ~400 x 300 px envelope at 300 DPI & 1:100 -> ~3.4 x 2.5 m
    assert 3.2 <= result["length_m"] <= 3.6
    assert 2.4 <= result["width_m"] <= 2.7


def test_scale_calibration_with_pdf_uses_known_render_dpi():
    pdf_bytes = _synthetic_pdf_bytes()
    dpi, supported = get_image_dpi_info(pdf_bytes, "plan.pdf")
    assert dpi == 144.0 and supported is True
    result = analyze_floorplan_image(pdf_bytes, "plan.pdf", scale_ratio="1:100")
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "scale_ratio"
    assert result["detected_scale"] == "1:100"
    assert result["length_m"] > 0 and result["width_m"] > 0


def test_portrait_axes_length_is_horizontal_width_is_vertical():
    # Portrait plan: horizontal (frontage / x) is the shorter pixel span.
    img_bytes = create_synthetic_floorplan_image(size=(900, 600), wall_box=(100, 150, 380, 600))
    result = analyze_floorplan_image(img_bytes, "portrait_plan.png", reference_length_m=9.0)
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "reference"
    assert result["horizontal_px"] < result["vertical_px"]
    # Default side for a plain reference length is the frontage (left-right).
    assert result["length_m"] == 9.0
    assert result["width_m"] == pytest.approx(9.0 * result["vertical_px"] / result["horizontal_px"], abs=0.05)
    assert result["width_m"] > 9.0

    depth = analyze_floorplan_image(
        img_bytes, "portrait_plan.png", reference_length_m=9.0, reference_side="depth"
    )
    assert depth["width_m"] == 9.0
    assert depth["length_m"] == pytest.approx(9.0 * depth["horizontal_px"] / depth["vertical_px"], abs=0.05)
    assert depth["length_m"] < 9.0
    assert "depth" in depth["message"].lower()


def test_noisy_low_quality_image():
    # Test noisy image with texture/scanning artifacts
    img_bytes = create_synthetic_floorplan_image(noisy=True)
    result = analyze_floorplan_image(
        img_bytes,
        "noisy_plan.png",
        reference_length_m=6.0
    )
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["length_m"] == 6.0
    assert result["width_m"] is not None
    assert result["width_m"] > 0


def test_invalid_file_handling():
    # Corrupt or non-image bytes should raise a clear ValueError
    with pytest.raises(ValueError, match="Could not decode image file"):
        load_file_to_image(b"not an image file data content", "corrupted.png")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_file_to_image(b"content", "file.txt")

    with pytest.raises(ValueError, match="Uploaded file is empty"):
        load_file_to_image(b"", "empty.png")


def test_pdf_upload_analysis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    rect = plt.Rectangle((0.2, 0.2), 0.6, 0.5, fill=False, edgecolor='black', linewidth=4)
    ax.add_patch(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=150)
    plt.close(fig)
    pdf_bytes = buf.getvalue()

    result = analyze_floorplan_image(pdf_bytes, "floorplan.pdf", reference_length_m=8.0)
    assert result["success"] is True
    assert result["has_dimensions"] is True
    assert result["length_m"] == 8.0
    assert result["width_m"] is not None
    assert result["preview_image"].startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# Printed dimension labels (OCR) + reference side selection
# ---------------------------------------------------------------------------

def _tok(text, cx, cy, half_w=30, half_h=10, conf=0.99):
    return {
        "text": text,
        "confidence": conf,
        "bbox": [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
        "cx": cx,
        "cy": cy,
    }


def test_parse_printed_dimension_text():
    assert parse_printed_dimension_text("9.0 m") == [(9.0, "m")]
    assert parse_printed_dimension_text("8.9m") == [(8.9, "m")]
    assert parse_printed_dimension_text("9.4 m.") == [(9.4, "m")]
    assert parse_printed_dimension_text("450 cm") == [(4.5, "m")]
    assert parse_printed_dimension_text("1500 mm") == [(1.5, "m")]
    ft = parse_printed_dimension_text("12 ft")
    assert ft and ft[0][1] == "m" and ft[0][0] == pytest.approx(3.6576, abs=1e-3)
    dual = parse_printed_dimension_text("9.0m x 4.6m")
    assert dual == [(9.0, "m"), (4.6, "m")]
    dual2 = parse_printed_dimension_text("9.0 x 4.6 m")
    assert dual2 == [(9.0, "m"), (4.6, "m")]
    # Area labels, room names, compass/arrow tokens and unit-less codes are rejected.
    for text in ("38.6 m2", "7.0m\u00b2", "8.5 m2 area", "24.0 sq m", "BEDROOM", "LIVING ROOM",
                 "N", "UP", "10x20", "Store 1", ""):
        assert parse_printed_dimension_text(text) == [], f"should reject {text!r}"


def test_normalize_reference_side():
    assert normalize_reference_side(None) == "frontage"
    assert normalize_reference_side(None, 512) == "longer"
    assert normalize_reference_side("horizontal") == "frontage"
    assert normalize_reference_side("length") == "frontage"
    assert normalize_reference_side("frontage") == "frontage"
    assert normalize_reference_side("vertical") == "depth"
    assert normalize_reference_side("width") == "depth"
    assert normalize_reference_side("depth") == "depth"
    assert normalize_reference_side("shorter") == "shorter"
    with pytest.raises(ValueError, match="reference_side"):
        normalize_reference_side("diagonal")


def test_derive_printed_calibration_both_axes_consistent():
    outer_box = (100, 150, 600, 400)  # 600 x 400 px envelope
    tokens = [_tok("9.0 m", 400, 120), _tok("6.0 m", 730, 350)]
    report = derive_printed_dimension_calibration(tokens, outer_box, 1000, 800)
    assert report["consistent"] is True
    assert report["conflict"] is None
    cal = report["calibration"]
    assert cal["length_m"] == 9.0 and cal["width_m"] == 6.0
    assert cal["used_axes"] == "both"
    assert cal["meters_per_pixel"] == pytest.approx(0.015, abs=1e-4)
    assert report["horizontal"]["value_m"] == 9.0 and report["vertical"]["value_m"] == 6.0

    summary = printed_dimensions_summary(report)
    assert summary["consistent"] is True
    assert summary["horizontal"]["value_m"] == 9.0 and summary["vertical"]["value_m"] == 6.0
    assert summary["source"] == "ocr_printed_labels"


def test_derive_printed_calibration_single_axis_derives_other_proportionally():
    outer_box = (100, 150, 600, 400)
    report_h = derive_printed_dimension_calibration([_tok("9.0 m", 400, 120)], outer_box, 1000, 800)
    assert report_h["consistent"] is True and report_h["calibration"]["used_axes"] == "horizontal"
    assert report_h["calibration"]["length_m"] == 9.0
    assert report_h["calibration"]["width_m"] == pytest.approx(6.0, abs=0.01)
    assert report_h["vertical"] is None

    report_v = derive_printed_dimension_calibration([_tok("6.0 m", 730, 350)], outer_box, 1000, 800)
    assert report_v["consistent"] is True and report_v["calibration"]["used_axes"] == "vertical"
    assert report_v["calibration"]["width_m"] == 6.0
    assert report_v["calibration"]["length_m"] == pytest.approx(9.0, abs=0.01)
    assert report_v["horizontal"] is None


def test_derive_printed_calibration_rejects_conflicting_or_unreliable_labels():
    outer_box = (100, 150, 600, 400)
    # Two axes whose implied scales disagree by > 15%
    conflict = derive_printed_dimension_calibration(
        [_tok("9.0 m", 400, 120), _tok("5.0 m", 730, 350)], outer_box, 1000, 800
    )
    assert conflict["calibration"] is None and conflict["consistent"] is False
    assert "disagree" in conflict["conflict"]

    # Two different labels on the same side (chain dimensions) -> rejected
    chain = derive_printed_dimension_calibration(
        [_tok("9.0 m", 300, 120), _tok("12.0 m", 520, 120)], outer_box, 1000, 800
    )
    assert chain["calibration"] is None and chain["consistent"] is False
    assert "multiple different printed values" in chain["conflict"]

    # Area labels are never linear dimensions
    area = derive_printed_dimension_calibration([_tok("36.0 m2", 400, 120)], outer_box, 1000, 800)
    assert area["calibration"] is None and area["horizontal"] is None and area["vertical"] is None
    assert area["conflict"] is None

    # Labels inside the envelope or too far away are ignored
    inside = derive_printed_dimension_calibration([_tok("9.0 m", 400, 350)], outer_box, 1000, 800)
    assert inside["calibration"] is None
    far_box = (100, 150, 300, 200)  # max gap for this envelope = 84 px
    far = derive_printed_dimension_calibration([_tok("5.0 m", 250, 40)], far_box, 1000, 800)
    assert far["calibration"] is None

    # Low-confidence OCR tokens are ignored
    low = derive_printed_dimension_calibration([_tok("9.0 m", 400, 120, conf=0.40)], outer_box, 1000, 800)
    assert low["calibration"] is None


def test_derive_printed_calibration_dual_label_and_swapped_orientation():
    # Wide envelope (600 x 400 px): "9.0 x 6.0 m" maps directly.
    direct = derive_printed_dimension_calibration([_tok("9.0 x 6.0 m", 400, 120)], (100, 150, 600, 400), 1000, 800)
    assert direct["consistent"] is True
    assert direct["calibration"]["length_m"] == 9.0 and direct["calibration"]["width_m"] == 6.0

    # Portrait envelope (400 x 600 px): the same printed order is width x length and
    # is accepted only after swapping because the swapped geometry is consistent.
    swapped = derive_printed_dimension_calibration([_tok("9.0 x 6.0 m", 300, 120)], (100, 140, 400, 600), 1000, 900)
    assert swapped["consistent"] is True
    assert swapped["calibration"]["length_m"] == 6.0 and swapped["calibration"]["width_m"] == 9.0
    assert swapped["horizontal"]["value_m"] == 6.0 and swapped["vertical"]["value_m"] == 9.0


def test_analyze_reads_printed_dimensions_from_ocr_tokens(monkeypatch):
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    img = load_file_to_image(img_bytes, "plan.png")
    proc, binary, _ = preprocess_floorplan(img)
    outer_box, _ = detect_walls_and_envelope(binary, proc)
    ox, oy, bw, bh = outer_box
    vertical_m = round(6.0 * bh / bw, 2)
    tokens = [
        _tok("6.0 m", ox + bw // 2, oy - 40),
        _tok(f"{vertical_m:.2f} m", ox + bw + 50, oy + bh // 2),
    ]
    monkeypatch.setattr(floorplan_service, "_ocr_enabled", lambda: True)
    monkeypatch.setattr(floorplan_service, "_ocr_engine_available", lambda: True)
    monkeypatch.setattr(floorplan_service, "_ocr_tokens_for_image", lambda data, image: tokens)
    monkeypatch.setattr(floorplan_service, "_ocr_margin_tokens", lambda data, image, rect: [])

    result = analyze_floorplan_image(img_bytes, "plan.png")
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "printed_labels"
    assert result["length_m"] == 6.0
    assert result["width_m"] == pytest.approx(vertical_m, abs=0.02)
    assert result["ocr_available"] is True
    assert result["printed_dimensions"]["consistent"] is True
    assert result["printed_dimensions"]["horizontal"]["label"] == "6.0 m"
    assert "Read printed overall dimensions" in result["message"]
    # Rooms are now metric (calibrated) and carry per-room sizes.
    assert result["rooms"]
    for room in result["rooms"]:
        assert room.get("w_m") and room.get("h_m")


def test_analyze_single_printed_dimension_derives_other_side(monkeypatch):
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    img = load_file_to_image(img_bytes, "plan.png")
    proc, binary, _ = preprocess_floorplan(img)
    outer_box, _ = detect_walls_and_envelope(binary, proc)
    ox, oy, bw, bh = outer_box
    tokens = [_tok("6.0 m", ox + bw // 2, oy - 40)]
    monkeypatch.setattr(floorplan_service, "_ocr_enabled", lambda: True)
    monkeypatch.setattr(floorplan_service, "_ocr_tokens_for_image", lambda data, image: tokens)

    result = analyze_floorplan_image(img_bytes, "plan.png")
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "printed_labels"
    assert result["length_m"] == 6.0
    assert result["width_m"] == pytest.approx(6.0 * bh / bw, abs=0.03)
    assert result["printed_dimensions"]["vertical"] is None
    assert "derived proportionally" in result["message"]


def test_analyze_conflicting_printed_dimensions_fall_back_to_auto_estimate(monkeypatch):
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    img = load_file_to_image(img_bytes, "plan.png")
    proc, binary, _ = preprocess_floorplan(img)
    outer_box, _ = detect_walls_and_envelope(binary, proc)
    ox, oy, bw, bh = outer_box
    # 6.0 m over the horizontal span vs 9.0 m over the vertical span is geometrically inconsistent.
    tokens = [
        _tok("6.0 m", ox + bw // 2, oy - 40),
        _tok("9.0 m", ox + bw + 50, oy + bh // 2),
    ]
    monkeypatch.setattr(floorplan_service, "_ocr_enabled", lambda: True)
    monkeypatch.setattr(floorplan_service, "_ocr_tokens_for_image", lambda data, image: tokens)
    monkeypatch.setattr(floorplan_service, "_ocr_margin_tokens", lambda data, image, rect: [])

    result = analyze_floorplan_image(img_bytes, "plan.png")
    # Conflicting labels are never used; the result is a labelled auto-estimate.
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "auto_estimate"
    assert result["needs_review"] is True
    assert result["length_m"] * result["width_m"] == pytest.approx(16.0, abs=0.15)
    assert "A 2D floor-plan image alone cannot reveal real-world meters" in result["message"]
    assert "could not be used" in result["message"]
    assert "auto-estimated" in result["message"].lower()
    assert result["printed_dimensions"]["consistent"] is False


def test_manual_reference_outside_supported_range_is_rejected():
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    for bad in (0, -2, 1.0, 1.49, 30.01, 60.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="1.5 m and 30 m"):
            analyze_floorplan_image(img_bytes, "plan.png", reference_length_m=bad)

    # Both endpoints of the supported range are accepted when the derived side
    # also stays inside [1.5, 30] m.
    lo = analyze_floorplan_image(
        img_bytes, "plan.png", reference_length_m=1.5, reference_side="depth"
    )
    assert lo["dimension_source"] == "reference"
    assert lo["width_m"] == 1.5 and 1.5 <= lo["length_m"] <= 30.0
    hi = analyze_floorplan_image(
        img_bytes, "plan.png", reference_length_m=30.0, reference_side="frontage"
    )
    assert hi["dimension_source"] == "reference"
    assert hi["length_m"] == 30.0 and 1.5 <= hi["width_m"] <= 30.0


def test_reference_override_takes_priority_over_printed_labels(monkeypatch):
    img_bytes = create_synthetic_floorplan_image(wall_box=(150, 100, 500, 380))
    monkeypatch.setattr(floorplan_service, "_ocr_enabled", lambda: True)
    monkeypatch.setattr(floorplan_service, "_ocr_tokens_for_image", lambda data, image: [
        _tok("99.0 m", 400, 60),  # absurd OCR value that must be ignored when user calibrated
    ])
    result = analyze_floorplan_image(
        img_bytes, "plan.png", reference_length_m=5.0, reference_side="frontage"
    )
    assert result["has_dimensions"] is True
    assert result["dimension_source"] == "reference"
    assert result["length_m"] == 5.0
    assert result["width_m"] == pytest.approx(5.0 * result["vertical_px"] / result["horizontal_px"], abs=0.05)
