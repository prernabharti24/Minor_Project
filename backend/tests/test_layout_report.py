"""Tests for Phase 1-5: room review, sun/climate strategy, full analysis and 6-page PDF.

Elmer itself is NOT started here.  The PDF test replays a real Elmer analysis
bundle captured from the repository (``fixtures/ladakh_analysis_bundle.json``),
and the HTTP tests replace the slow Elmer calls with recording stubs.
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend import crud
from backend.database import SessionLocal, init_db
from backend.layout_service import (
    analyse_sun,
    build_layout_plan,
    build_material_strategy,
    build_proposed_rooms,
    classify_climate,
    detect_rooms_from_floorplan,
    normalise_reviewed_rooms,
)
from backend.main import analysis_service, app
from backend.material_service import get_verified_materials_catalog
from backend.models import ShelterDesign
from backend.report_pdf import build_five_page_report_pdf
from backend.seed_data import seed_database
from backend.thermal_simulation.material_properties import resolve_shelter_materials
from backend.weather_service import get_verified_reference_climates

FIXTURE = Path(__file__).parent / "fixtures" / "ladakh_analysis_bundle.json"


def _climate(cid: str) -> dict:
    return copy.deepcopy(next(c for c in get_verified_reference_climates() if c["id"] == cid))


def _temperate_climate() -> dict:
    """15 h at 16.6 deg C + 9 h at 29.3 deg C -> mean 21.4 C, cooling 20.7 < heating 21.0 <= 1.15*20.7."""
    temps = [16.6] * 15 + [29.3] * 9
    return {
        "id": "temperate_test",
        "name": "Temperate Test Station",
        "latitude": 28.6,
        "longitude": 77.2,
        "design_day": "Winter / Spring Transition (TMY Design Day)",
        "hourly_outdoor_temp": temps,
    }


def _design(**overrides) -> ShelterDesign:
    base = dict(
        id="shelter_layout_test",
        name="Layout Test Shelter",
        location_id="ladakh",
        length_m=4.5,
        width_m=3.6,
        height_m=2.8,
        orientation_deg=180.0,
        wall_material_id="red_brick",
        roof_material_id="rcc_concrete",
        insulation_id="none",
        glazing_id="single_clear",
        window_count=2,
        window_width_m=1.2,
        window_height_m=1.0,
    )
    base.update(overrides)
    return ShelterDesign(**base)


@pytest.fixture(scope="module", autouse=True)
def _db_ready():
    init_db()
    seed_database()


# ---------------------------------------------------------------------------
# Floor plan room detection / review normalisation
# ---------------------------------------------------------------------------

def test_detect_rooms_from_synthetic_three_room_plan():
    # binary has walls in white (255), free space black (0)
    img = np.zeros((500, 640), dtype=np.uint8)
    x0, y0, x1, y1 = 60, 50, 580, 450
    cv2 = pytest.importorskip("cv2")
    cv2.rectangle(img, (x0, y0), (x1, y1), 255, 10)
    cv2.line(img, (320, y0), (320, y1), 255, 8)       # vertical partition
    cv2.line(img, (x0, 250), (320, 250), 255, 8)      # splits left half in two
    outer = (x0, y0, x1 - x0, y1 - y0)

    rooms = detect_rooms_from_floorplan(img, outer, 6.0, 4.8)
    assert len(rooms) >= 2, f"expected segmented rooms, got {rooms}"
    for room in rooms:
        for key in ("x_norm", "y_norm", "w_norm", "h_norm"):
            assert 0.0 <= room[key] <= 1.0
        assert room["polygon_norm"] and len(room["polygon_norm"]) >= 3
        assert room["area_m2"] is None or room["area_m2"] > 0
        assert room["role"] in {"living", "bedroom", "kitchen", "bathroom", "store"}
    # rooms must stay inside the outer envelope
    assert all(r["x_norm"] + r["w_norm"] <= 1.02 for r in rooms)


def test_detect_rooms_falls_back_to_single_envelope():
    img = np.zeros((300, 400), dtype=np.uint8)  # completely open plan
    rooms = detect_rooms_from_floorplan(img, (20, 20, 360, 260), 5.0, 4.0)
    assert len(rooms) == 1
    assert rooms[0]["area_fraction"] == 1.0
    assert rooms[0]["x_norm"] == 0.0 and rooms[0]["y_norm"] == 0.0
    assert rooms[0]["w_norm"] == 1.0 and rooms[0]["h_norm"] == 1.0


def test_detect_rooms_bridges_interior_door_gap():
    # Two rooms separated by a vertical partition with a door opening: the door gap
    # must be bridged instead of merging both rooms into one component.
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((400, 600), dtype=np.uint8)
    x0, y0, x1, y1 = 60, 40, 560, 360
    cv2.rectangle(img, (x0, y0), (x1, y1), 255, 8)
    cv2.line(img, (310, y0), (310, 167), 255, 7)
    cv2.line(img, (310, 193), (310, y1), 255, 7)
    outer = (x0, y0, x1 - x0, y1 - y0)

    rooms = detect_rooms_from_floorplan(img, outer, 8.0, 6.4)
    assert len(rooms) == 2, f"door gap merged rooms: {rooms}"
    for room in rooms:
        # Free interior area excludes the wall thickness, so allow ~0.3 m slack.
        assert room["w_m"] == pytest.approx(4.0, abs=0.3)
        assert room["h_m"] == pytest.approx(6.4, abs=0.4)
        assert room["area_m2"] and room["area_m2"] > 19
    xs = sorted(room["x_norm"] for room in rooms)
    assert xs[0] < 0.1 and xs[1] > 0.4

    # Uncalibrated plans keep normalised geometry only (no invented metres).
    rooms_px = detect_rooms_from_floorplan(img, outer, None, None)
    assert len(rooms_px) == 2
    assert all("x_m" not in r and "w_m" not in r for r in rooms_px)
    assert all(r["area_m2"] is None for r in rooms_px)


def test_label_rooms_from_tokens_assigns_ocr_names_and_roles():
    from backend.layout_service import label_rooms_from_tokens, role_from_room_label

    rooms = [
        {"id": "room_1", "role": "living", "name": "Living Room",
         "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0, "role_auto_assigned": True},
        {"id": "room_2", "role": "bedroom", "name": "Bedroom",
         "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0, "role_auto_assigned": True},
    ]
    outer_box = (100, 50, 600, 400)
    tokens = [
        {"text": "LIVING ROOM", "confidence": 0.98, "bbox": [180, 220, 300, 250]},
        {"text": "GUEST rOOM", "confidence": 0.86, "bbox": [430, 220, 550, 250]},
        {"text": "12.4 m2", "confidence": 0.99, "bbox": [200, 260, 280, 285]},
        {"text": "N", "confidence": 1.0, "bbox": [55, 55, 70, 75]},
        {"text": "9.0 m", "confidence": 1.0, "bbox": [350, 10, 410, 30]},  # outside envelope
    ]
    out = label_rooms_from_tokens(rooms, tokens, outer_box)
    assert out[0]["name"] == "Living Room" and out[0]["role"] == "living"
    assert out[0]["role_source"] == "ocr_label" and out[0]["role_auto_assigned"] is True
    assert out[1]["name"] == "Guest Room" and out[1]["role"] == "bedroom"
    assert out[1]["role_source"] == "ocr_label" and out[1]["label_text"] == "GUEST rOOM"
    # Geometry untouched by labelling
    assert out[1]["x_norm"] == 0.5 and out[1]["w_norm"] == 0.5

    assert role_from_room_label("DINING") == "kitchen"
    assert role_from_room_label("UTILITY") == "store"
    assert role_from_room_label("TOILET") == "bathroom"
    assert role_from_room_label("WASHROOM") == "bathroom"
    assert role_from_room_label("STUDY") == "bedroom"
    assert role_from_room_label("MASTER BEDROOM") == "bedroom"
    assert role_from_room_label("HALL") == "living"
    assert role_from_room_label("N") is None
    assert role_from_room_label("8.5 m2") is None


def test_normalise_reviewed_rooms_converts_normalised_and_metric():
    L, W = 5.0, 4.0
    rooms = [
        {"id": "r1", "role": "bedroom", "name": "Bedroom", "x_norm": 0.0, "y_norm": 0.0,
         "w_norm": 0.5, "h_norm": 0.5, "area_fraction": 0.25},
        {"id": "r2", "role": "garage-ish", "x_m": 2.5, "y_m": 0.0, "w_m": 2.5, "h_m": 4.0,
         "area_m2": 10.0},
    ]
    out = normalise_reviewed_rooms(rooms, L, W)
    assert len(out) == 2
    r1, r2 = out
    assert (r1["x_m"], r1["y_m"], r1["w_m"], r1["h_m"]) == (0.0, 0.0, 2.5, 2.0)
    assert r1["area_m2"] == 5.0
    assert r1["centroid_m"] == [1.25, 1.0]
    assert r1["source"] == "reviewed"
    # unknown roles are coerced to store; metric coordinates are clamped to footprint
    assert r2["role"] == "store"
    assert (r2["x_m"], r2["y_m"], r2["w_m"], r2["h_m"]) == (2.5, 0.0, 2.5, 4.0)

    # out-of-range rooms are clamped inside the footprint
    bad = normalise_reviewed_rooms([{"role": "living", "x_m": 4.8, "y_m": 3.9, "w_m": 3.0, "h_m": 3.0}], L, W)
    assert bad[0]["x_m"] + bad[0]["w_m"] <= L + 1e-6
    assert bad[0]["y_m"] + bad[0]["h_m"] <= W + 1e-6


def test_normalise_reviewed_rooms_without_input_returns_full_envelope():
    out = normalise_reviewed_rooms(None, 4.2, 3.0)
    assert len(out) == 1
    r = out[0]
    assert (r["x_m"], r["y_m"], r["w_m"], r["h_m"]) == (0.0, 0.0, 4.2, 3.0)
    assert r["area_m2"] == pytest.approx(12.6, abs=0.05)


# ---------------------------------------------------------------------------
# Climate / sun orientation semantics
# ---------------------------------------------------------------------------

def test_cold_climate_prefers_south_facing_side_regardless_of_upload_rotation():
    ladakh = _climate("ladakh")
    # Uploaded with the glazed front due south (180): the front side is preferred.
    s180 = analyse_sun(ladakh, _design(location_id="ladakh", orientation_deg=180.0))
    assert s180["recommended_orientation_deg"] == 180.0
    assert s180["recommended_cardinal"] == "S"
    assert s180["preferred_side"] == "front"
    assert s180["buffer_side"] == "back"
    assert s180["facade_sides"]["front"]["azimuth_deg"] == 180.0
    # Larger sun exposure on the south front than on the north back.
    assert s180["facade_sides"]["front"]["exposure"] > s180["facade_sides"]["back"]["exposure"]
    assert s180["best_cardinal"] == "S"
    assert s180["least_cardinal"] == "N"

    # Same building uploaded facing north (0): the side facing south is the BACK side.
    s0 = analyse_sun(ladakh, _design(location_id="ladakh", orientation_deg=0.0))
    assert s0["preferred_side"] == "back"
    assert s0["buffer_side"] == "front"
    assert s0["facade_sides"]["back"]["azimuth_deg"] == 180.0
    assert s0["best_side"] == "back"
    assert s0["least_side"] == "front"

    # Facing east (90): south is the RIGHT side (front+90).
    s90 = analyse_sun(ladakh, _design(location_id="ladakh", orientation_deg=90.0))
    assert s90["preferred_side"] == "right"
    assert s90["buffer_side"] == "left"
    assert s90["facade_sides"]["right"]["azimuth_deg"] == 180.0


def test_hot_climate_prefers_north_facing_side():
    jaisalmer = _climate("jaisalmer")
    # Uploaded facing south (180) because of a conventional layout: north is the BACK side.
    s = analyse_sun(jaisalmer, _design(location_id="jaisalmer", orientation_deg=180.0))
    assert s["recommended_orientation_deg"] == 0.0
    assert s["recommended_cardinal"] == "N"
    assert s["preferred_side"] == "back"
    assert s["buffer_side"] == "front"
    assert s["facade_sides"]["back"]["azimuth_deg"] == 0.0
    # Factual exposure statistics stay measured, independent of the placement preference.
    assert s["best_side"] in {"right", "left", "front", "back"}
    assert s["least_side"] != s["best_side"]
    # On the May design day the sun passes north of the zenith at 26.9 N around noon, so the
    # measured facade exposure is highest on the west/east sides and lowest on the south side.
    assert s["best_cardinal"] == "W"
    assert s["least_cardinal"] == "S"
    assert s["compass_exposure"]["S"] < s["compass_exposure"]["N"] < s["compass_exposure"]["W"]

    # Uploaded facing north already: the front side faces north and is preferred.
    s0 = analyse_sun(jaisalmer, _design(location_id="jaisalmer", orientation_deg=0.0))
    assert s0["preferred_side"] == "front"
    assert s0["buffer_side"] == "back"

    # Sun geometry should be realistic for the May design day in the Thar desert.
    assert 5.5 < s["sunrise_hour"] < 6.5
    assert 19.0 < s["sunset_hour"] < 20.0
    assert s["peak_altitude_deg"] > 75.0


def test_cold_climate_sun_geometry_is_realistic_for_january_ladakh():
    ladakh = _climate("ladakh")
    sun = analyse_sun(ladakh, _design(location_id="ladakh", orientation_deg=180.0))
    # Mid-January at 34 N: sunrise about 07:20, sunset about 17:30, low noon altitude (~35 deg).
    assert 7.0 < sun["sunrise_hour"] < 7.8
    assert 17.2 < sun["sunset_hour"] < 18.0
    assert 30.0 < sun["peak_altitude_deg"] < 40.0
    assert 9.0 < sun["daylight_hours"] < 11.0
    # Compass exposure: south dominates; north is least exposed.
    assert sun["compass_exposure"]["S"] > sun["compass_exposure"]["N"]


# ---------------------------------------------------------------------------
# Material strategy: property-driven, cold stores heat, hot reflects heat
# ---------------------------------------------------------------------------

def test_material_strategy_cold_stores_heat():
    ladakh = _climate("ladakh")
    profile = classify_climate(ladakh)
    assert profile["is_cold"] and profile["strategy"] == "heat_storage"
    design = _design(location_id="ladakh")
    sun = analyse_sun(ladakh, design)
    ms = build_material_strategy(design, ladakh, sun)
    assert ms["strategy"] == "cold_heat_storage"
    # Strategy reports the selected wall material's own database properties
    # (rammed earth alpha = 0.70, emissivity = 0.90), not a hard-coded value.
    wall = ms["recommended"]["wall"]
    assert wall["material_id"] == "rammed_earth"
    assert ms["solar_absorptance"] == pytest.approx(0.70)
    assert ms["thermal_absorptance"] == pytest.approx(0.90)
    assert ms["infiltration_rate_ach"] == 0.6
    assert ms["recommended"]["roof"]["material_id"] == "rcc_concrete"  # existing roof kept (score within 15%)
    assert ms["recommended"]["insulation"]["material_id"] == "xps_100"
    assert ms["recommended"]["glazing"]["material_id"] == "double_low_e"
    # Rammed earth is a heat-storage core: positive areal heat capacity.
    cap = wall["areal_heat_capacity_kj_m2k"]
    assert cap is not None and cap > 700.0
    assert wall["r_value_m2k_w"] > 0
    assert ms["selection_basis"]["method"] == "verified_property_score"
    assert ms["selection_basis"]["layers"]["wall"]["kept_existing"] is False
    assert ms["selection_basis"]["layers"]["wall"]["existing_id"] == "red_brick"
    # Existing design values are preserved for the before column.
    assert ms["existing"]["wall"]["material_id"] == "red_brick"
    assert ms["existing"]["insulation"]["material_id"] == "none"


def test_material_strategy_hot_reflects_heat():
    jaisalmer = _climate("jaisalmer")
    profile = classify_climate(jaisalmer)
    assert profile["is_hot"] and profile["strategy"] == "heat_reflection"
    design = _design(location_id="jaisalmer")
    sun = analyse_sun(jaisalmer, design)
    ms = build_material_strategy(design, jaisalmer, sun)
    assert ms["strategy"] == "hot_heat_reflection"
    wall = ms["recommended"]["wall"]
    # Low-absorption AAC block (alpha 0.55) scores best for a hot climate; the
    # reported alpha/emissivity come straight from that material's DB record.
    assert wall["material_id"] == "brick_aac_600"
    assert ms["solar_absorptance"] == pytest.approx(0.55)
    assert ms["thermal_absorptance"] == pytest.approx(0.88)
    assert ms["recommended"]["roof"]["material_id"] == "thatch_bamboo"
    assert ms["recommended"]["insulation"]["material_id"] == "xps_100"
    assert ms["recommended"]["glazing"]["material_id"] == "double_low_e"
    assert ms["orientation"]["recommended_deg"] == 0.0
    assert ms["orientation"]["recommended_cardinal"] == "N"
    assert "reflect" in ms["summary"].lower()


def test_material_strategy_temperate_balances():
    temperate = _temperate_climate()
    profile = classify_climate(temperate)
    assert profile["climate_class"] == "temperate", profile
    design = _design(location_id="temperate_test")
    sun = analyse_sun(temperate, design)
    ms = build_material_strategy(design, temperate, sun)
    assert ms["strategy"] == "balanced_mass_insulation"
    assert ms["recommended"]["wall"]["material_id"] == "rammed_earth"
    assert ms["recommended"]["roof"]["material_id"] == "thatch_bamboo"
    assert ms["recommended"]["insulation"]["material_id"] == "xps_100"
    assert ms["recommended"]["glazing"]["material_id"] == "double_low_e"
    assert ms["solar_absorptance"] == pytest.approx(0.70)
    assert ms["infiltration_rate_ach"] == 0.8


def test_material_strategy_metrics_come_from_verified_database():
    catalog = get_verified_materials_catalog()
    by_id = {m["id"]: m for grp in catalog.values() for m in grp}
    ladakh = _climate("ladakh")
    design = _design(location_id="ladakh")
    ms = build_material_strategy(design, ladakh, analyse_sun(ladakh, design))
    wall = ms["recommended"]["wall"]
    db = by_id["rammed_earth"]
    assert wall["conductivity_w_mk"] == pytest.approx(db["conductivity_w_mk"])
    assert wall["density_kg_m3"] == pytest.approx(db["density_kg_m3"])
    assert wall["specific_heat_j_kgk"] == pytest.approx(db["specific_heat_j_kgk"])
    assert wall["solar_absorptance"] == pytest.approx(db["solar_absorptance"])
    assert wall["thermal_absorptance"] == pytest.approx(db["emissivity"])
    expected_cap = db["thickness_m"] * db["density_kg_m3"] * db["specific_heat_j_kgk"] / 1000.0
    assert wall["areal_heat_capacity_kj_m2k"] == pytest.approx(expected_cap, abs=0.2)
    expected_eff = (db["conductivity_w_mk"] * db["density_kg_m3"] * db["specific_heat_j_kgk"]) ** 0.5
    assert wall["thermal_effusivity_j_m2k_s05"] == pytest.approx(expected_eff, rel=0.01)
    expected_diff = db["conductivity_w_mk"] / (db["density_kg_m3"] * db["specific_heat_j_kgk"]) * 1e6
    assert wall["thermal_diffusivity_mm2_s"] == pytest.approx(expected_diff, rel=0.01)
    # Every layer records which candidate count and weights produced the score.
    for layer in ("wall", "roof", "insulation", "glazing"):
        basis = ms["selection_basis"]["layers"][layer]
        assert basis["candidates_evaluated"] >= 1
        assert basis["source"] in ("property_selected", "retained_from_design")
        assert basis["weights"]


def test_material_strategy_keeps_good_user_choice_and_replaces_poor_one():
    ladakh = _climate("ladakh")
    good = _design(location_id="ladakh", wall_material_id="rammed_earth", glazing_id="double_low_e")
    ms_good = build_material_strategy(good, ladakh, analyse_sun(ladakh, good))
    wall_sel = ms_good["selection_basis"]["layers"]["wall"]
    glaz_sel = ms_good["selection_basis"]["layers"]["glazing"]
    assert ms_good["recommended"]["wall"]["material_id"] == "rammed_earth"
    assert wall_sel["kept_existing"] is True
    assert wall_sel["source"] == "retained_from_design"
    assert any(a.lower().startswith("keep") and "rammed earth" in a.lower() for a in ms_good["actions"])
    assert ms_good["recommended"]["glazing"]["material_id"] == "double_low_e"
    assert glaz_sel["kept_existing"] is True

    # The same climate with a different user-selected wall gives a different result:
    # the poor thermal-mass wall is replaced and the action compares real properties.
    poor = _design(location_id="ladakh", wall_material_id="brick_aac_600")
    ms_poor = build_material_strategy(poor, ladakh, analyse_sun(ladakh, poor))
    wall_sel_poor = ms_poor["selection_basis"]["layers"]["wall"]
    assert ms_poor["recommended"]["wall"]["material_id"] == "rammed_earth"
    assert wall_sel_poor["kept_existing"] is False
    assert wall_sel_poor["existing_id"] == "brick_aac_600"
    assert wall_sel_poor["existing_score"] < wall_sel_poor["best_score"]
    assert any("rammed earth" in a.lower() and ("aac" in a.lower() or "aerated" in a.lower()) for a in ms_poor["actions"])

    # In a hot climate the reflective AAC block is retained when the user picks it.
    jaisalmer = _climate("jaisalmer")
    hot_good = _design(location_id="jaisalmer", wall_material_id="brick_aac_600")
    ms_hot = build_material_strategy(hot_good, jaisalmer, analyse_sun(jaisalmer, hot_good))
    assert ms_hot["recommended"]["wall"]["material_id"] == "brick_aac_600"
    assert ms_hot["selection_basis"]["layers"]["wall"]["kept_existing"] is True
    assert ms_hot["solar_absorptance"] == pytest.approx(0.55)


def test_modified_design_simulation_uses_selected_material_properties():
    ladakh = _climate("ladakh")
    design = _design(location_id="ladakh")
    plan = build_layout_plan(design, ladakh)
    mod = plan["modified_design"]
    ms = plan["material_strategy"]
    # No hard-coded alpha override: the simulation resolves alpha/emissivity from
    # the selected wall material's database record.
    adv = mod.get("advanced_settings") or {}
    assert adv.get("solar_absorptance_override") is None
    assert mod["wall_material_id"] == ms["recommended"]["wall"]["material_id"]
    assert mod["roof_material_id"] == ms["recommended"]["roof"]["material_id"]
    assert mod["insulation_id"] == ms["recommended"]["insulation"]["material_id"]
    assert mod["glazing_id"] == ms["recommended"]["glazing"]["material_id"]

    resolved = resolve_shelter_materials(ShelterDesign(**mod), get_verified_materials_catalog())
    wall_layer = resolved.wall_layers[0]
    assert wall_layer.material_id == "rammed_earth"
    assert wall_layer.solar_absorptance == pytest.approx(0.70)
    assert wall_layer.thermal_absorptance == pytest.approx(0.90)
    assert wall_layer.conductivity_w_mk == pytest.approx(0.82)
    assert resolved.roof_layers[0].material_id == ms["recommended"]["roof"]["material_id"]
    assert resolved.glazing_u_value == pytest.approx(ms["recommended"]["glazing"]["u_value_w_m2k"])
    assert resolved.glazing_shgc == pytest.approx(ms["recommended"]["glazing"]["shgc"])
    assert resolved.insulation_id == "xps_100"


def test_proposed_rooms_carry_material_rationale_tied_to_facade_and_sun():
    for cid, cc in (("ladakh", "cold"), ("jaisalmer", "hot")):
        climate = _climate(cid)
        design = _design(location_id=cid)
        plan = build_layout_plan(design, climate)
        ms = plan["material_strategy"]
        wall = ms["recommended"]["wall"]
        sun = plan["sun_analysis"]
        rooms = plan["proposed_rooms"]
        assert len(rooms) == 5
        for room in rooms:
            exp = room["sun_exposure"]
            assert exp["primary_side"] in sun["facade_sides"]
            assert exp["primary_cardinal"] == sun["facade_sides"][exp["primary_side"]]["cardinal"]
            assert exp["primary_sun_score"] == pytest.approx(
                sun["facade_sides"][exp["primary_side"]]["exposure"], abs=1e-3)
            assert exp["exposed_sides"] and all("sun_score" in s for s in exp["exposed_sides"])
            mats = room["materials"]
            assert set(mats) == {"wall", "roof", "insulation", "glazing"}
            assert mats["wall"]["material_id"] == wall["material_id"]
            assert mats["wall"]["solar_absorptance"] == pytest.approx(wall["solar_absorptance"])
            assert mats["wall"]["areal_heat_capacity_kj_m2k"] > 0
            rationale = room["material_rationale"]
            assert room["name"] in rationale
            assert f"{wall['solar_absorptance']:.2f}" in rationale
            assert f"{mats['wall']['areal_heat_capacity_kj_m2k']:.0f}" in rationale
            assert exp["primary_cardinal"] in rationale or {"N": "north", "S": "south", "E": "east", "W": "west"}[exp["primary_cardinal"]] in rationale
            assert exp["primary_side"] in rationale
        habitable = [r for r in rooms if r["zone"] == "primary_habitable"]
        buffers = [r for r in rooms if r["zone"] == "buffer_service"]
        # Living/Bedroom rationale is tied to the preferred (sun-facing or shaded) band,
        # service rooms to the opposite buffer band.
        for r in habitable:
            assert r["sun_exposure"]["primary_side"] == sun["preferred_side"]
        for r in buffers:
            assert r["sun_exposure"]["primary_side"] == sun["buffer_side"]
        hab_text = " ".join(r["material_rationale"] for r in habitable).lower()
        buf_text = " ".join(r["material_rationale"] for r in buffers).lower()
        assert hab_text != buf_text
        if cc == "cold":
            assert "absorbs" in hab_text and "releasing" in hab_text
            assert "resist" in buf_text
        else:
            assert "reflects" in buf_text or "reflects more sun" in buf_text
            assert "radiat" in buf_text
            assert "less-sunlit" in hab_text or "absorbed sun low" in hab_text


# ---------------------------------------------------------------------------
# Proposed room placement / layout invariants
# ---------------------------------------------------------------------------

def test_proposed_rooms_fill_footprint_and_sit_on_preferred_side():
    for cid, orientation, expected_pref in (("ladakh", 180.0, "front"), ("ladakh", 0.0, "back"),
                                            ("jaisalmer", 180.0, "back"), ("jaisalmer", 0.0, "front")):
        climate = _climate(cid)
        design = _design(location_id=cid, orientation_deg=orientation)
        plan = build_layout_plan(design, climate)
        rooms = plan["proposed_rooms"]
        L, W = design.length_m, design.width_m
        assert [r["role"] for r in rooms] == ["living", "bedroom", "kitchen", "bathroom", "store"]
        # 1) everything is inside the footprint
        for r in rooms:
            assert -1e-6 <= r["x_m"] and r["x_m"] + r["w_m"] <= L + 1e-6
            assert -1e-6 <= r["y_m"] and r["y_m"] + r["h_m"] <= W + 1e-6
            assert r["area_m2"] == pytest.approx(r["w_m"] * r["h_m"], abs=0.02)
        # 2) areas partition the footprint exactly
        assert sum(r["area_m2"] for r in rooms) == pytest.approx(L * W, abs=0.05)
        # 3) no overlapping rectangles
        for i, a in enumerate(rooms):
            for b in rooms[i + 1:]:
                ox = max(0.0, min(a["x_m"] + a["w_m"], b["x_m"] + b["w_m"]) - max(a["x_m"], b["x_m"]))
                oy = max(0.0, min(a["y_m"] + a["h_m"], b["y_m"] + b["h_m"]) - max(a["y_m"], b["y_m"]))
                assert ox * oy < 1e-4, f"rooms overlap: {a['name']} / {b['name']}"
        # 4) habitable rooms sit on the preferred side; services on the opposite side
        sun = plan["sun_analysis"]
        assert sun["preferred_side"] == expected_pref
        assert sun["buffer_side"] == ("back" if expected_pref == "front" else "front")
        band = W * 0.55
        for r in rooms:
            if r["zone"] == "primary_habitable":
                if expected_pref == "front":
                    assert r["y_m"] >= W - band - 1e-6
                else:
                    assert r["y_m"] + r["h_m"] <= band + 1e-6
            else:
                if expected_pref == "front":
                    assert r["y_m"] + r["h_m"] <= W - band + 1e-6
                else:
                    assert r["y_m"] >= band - 1e-6
        # 5) the modified design keeps the surveyed envelope and switches to the strategy palette
        mod = plan["modified_design"]
        assert (mod["length_m"], mod["width_m"], mod["height_m"]) == (L, W, design.height_m)
        assert mod["orientation_deg"] == sun["recommended_orientation_deg"]
        assert mod["wall_material_id"] == plan["material_strategy"]["recommended"]["wall"]["material_id"]
        assert mod["insulation_id"] == plan["material_strategy"]["recommended"]["insulation"]["material_id"]
        assert plan["footprint"]["area_m2"] == pytest.approx(L * W, abs=0.01)


def test_layout_plan_accepts_reviewed_rooms_and_keeps_them_as_existing():
    climate = _climate("ladakh")
    design = _design(location_id="ladakh", orientation_deg=0.0)
    reviewed = [
        {"id": "a", "role": "bedroom", "name": "Bedroom", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
        {"id": "b", "role": "living", "name": "Living Room", "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
    ]
    plan = build_layout_plan(design, climate, detected_rooms=reviewed)
    assert plan["existing_room_count"] == 2
    ex = plan["existing_rooms"]
    assert [r["role"] for r in ex] == ["bedroom", "living"]
    assert ex[0]["w_m"] == pytest.approx(design.length_m / 2.0, abs=0.01)
    assert ex[0]["h_m"] == pytest.approx(design.width_m, abs=0.01)
    # Proposal still has 5 rooms on the preferred (back -> south-facing) band
    assert plan["proposed_room_count"] == 5
    assert plan["sun_analysis"]["preferred_side"] == "back"
    assert any("Retained the uploaded floor plan" in m for m in plan["modifications"])


def test_build_proposed_rooms_handles_left_and_right_preferences():
    # Orientation 90 deg in a cold climate -> preferred = right (east-facing upload, south is right)
    climate = _climate("ladakh")
    sun = analyse_sun(climate, _design(location_id="ladakh", orientation_deg=90.0))
    assert sun["preferred_side"] == "right"
    rooms = build_proposed_rooms(4.5, 3.6, sun, classify_climate(climate))
    L, W = 4.5, 3.6
    assert len(rooms) == 5
    assert sum(r["area_m2"] for r in rooms) == pytest.approx(L * W, abs=0.05)
    for r in rooms:
        if r["zone"] == "primary_habitable":
            assert r["x_m"] >= L * 0.45 - 1e-6
        else:
            assert r["x_m"] + r["w_m"] <= L * 0.45 + 1e-6


# ---------------------------------------------------------------------------
# 6-page PDF from a real Elmer analysis bundle
# ---------------------------------------------------------------------------

def _pdf_pages_text(pdf_bytes: bytes):
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        pages = []
        for i in range(len(pdf)):
            page = pdf[i]
            tp = page.get_textpage()
            pages.append(tp.get_text_range())
            tp.close()
            page.close()
        return len(pdf), pages
    finally:
        pdf.close()


def _pdf_link_target_pages(pdf_bytes: bytes):
    """Return (source_page, target_page) for every internal PDF link annotation."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_ids = {page.indirect_reference.idnum: i + 1 for i, page in enumerate(reader.pages)}
    links = []
    for src, page in enumerate(reader.pages, start=1):
        for annot in (page.get("/Annots") or []):
            obj = annot.get_object()
            dest = obj.get("/Dest")
            if dest and dest[0].idnum in page_ids:
                links.append((src, page_ids[dest[0].idnum]))
    return links


def _bundle_with_plan(bundle: dict, climate: dict, design: ShelterDesign) -> dict:
    """Patch the fixture's design-dependent metadata with the current pipeline plan."""
    plan = build_layout_plan(design, climate)
    bundle["climate"] = climate
    bundle["climate_profile"] = plan["climate_profile"]
    bundle["sun_analysis"] = plan["sun_analysis"]
    bundle["material_strategy"] = plan["material_strategy"]
    bundle["modified_design"] = plan["modified_design"]
    bundle["layout"] = {k: plan[k] for k in ("footprint", "existing_rooms", "proposed_rooms", "room_guidance",
                                             "modifications", "existing_room_count", "proposed_room_count")}
    return bundle


def test_five_page_pdf_structure_and_content():
    bundle = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bundle = _bundle_with_plan(bundle, bundle["climate"], ShelterDesign(**bundle["design"]))
    pdf_bytes = build_five_page_report_pdf(bundle)
    assert pdf_bytes[:5] == b"%PDF-"
    assert len(pdf_bytes) > 100_000
    n_pages, pages = _pdf_pages_text(pdf_bytes)
    assert n_pages == 6, f"expected exactly 6 pages, got {n_pages}"
    compact = [" ".join(p.split()) for p in pages]

    expected_headers = [
        "Page 1 | Thermal Calculation",
        "Page 2 | Sun Orientation & Ideal Room Placement",
        "Page 3 | Existing vs Modified Floor Plan",
        "Page 4 | Climate-Responsive Materials",
        "Page 5 | Before / After Results & Verification",
        "Page 6 | 2D Heat-Flow Map (Top View)",
    ]
    for idx, (header, text) in enumerate(zip(expected_headers, compact), start=1):
        assert header in text, f"missing '{header}' on page {idx}"
        assert f"Page {idx} of 6" in text
        assert "AASHRAY" in text
        assert "Elmer" in text

    # Page 1 no longer shows the heat-loss table: it has a clickable button
    # jumping to the 2D top-view heat-flow map on Page 6.
    assert "Open the 2D heat-flow map" in compact[0]
    assert "Share of total flow" not in compact[0]
    assert "What this path is" not in compact[0]
    assert "Average heat flow (W)" not in compact[0]
    link_targets = _pdf_link_target_pages(pdf_bytes)
    assert (1, 6) in link_targets, f"Page 1 button must jump to Page 6, got {link_targets}"
    assert (6, 1) in link_targets, f"Page 6 back button must jump to Page 1, got {link_targets}"

    # Page 1: real Elmer numbers & reporting window
    base = bundle["baseline"]["elmer_result"]
    mod = bundle["modified"]["elmer_result"]
    assert f"{base['mean_indoor_temp_c']:.2f}" in compact[0]
    assert f"{base['min_indoor_temp_c']:.2f}" in compact[0]
    assert "Reporting window" in compact[0] or "reporting window" in compact[0]
    assert "How Elmer computed" in compact[0] or "How Elmer calculated" in compact[0]
    # Page 2: solar geometry + room programme
    assert "Sunrise" in compact[1] and "Sunset" in compact[1]
    assert "Living Room" in compact[1] and "Bedroom" in compact[1]
    assert "Kitchen" in compact[1] and "Bathroom" in compact[1]
    assert "preferred" in compact[1].lower() or "favourable" in compact[1].lower()
    # Page 3: existing vs modified and same footprint (chart titles are raster images, so the
    # text assertions target the comparison table and attribute rows)
    assert "Existing plan" in compact[2] and "Modified plan" in compact[2]
    assert "Outer footprint" in compact[2]
    assert "(unchanged)" in compact[2]
    assert "4.50 × 3.60 × 2.80 m" in compact[2] or "4.50 x 3.60 x 2.80 m" in compact[2]
    assert "Proposed room schedule" in compact[2]
    # Page 4: property-driven store-heat strategy with verified material provenance
    assert "store heat" in compact[3].lower()
    assert "rammed earth" in compact[3].lower()
    assert "extruded polystyrene" in compact[3].lower() or "xps" in compact[3].lower()
    assert "0.70" in compact[3]      # selected wall's database solar absorptance
    assert "805" in compact[3]       # wall areal heat capacity kJ/m2K
    assert "3.45" in compact[3]      # insulation R-value
    assert "source" in compact[3].lower() or "verified" in compact[3].lower()
    # Page 4: room-by-room material rationale tied to facade/sun exposure
    assert "room-by-room material & thermal rationale" in compact[3].lower()
    assert "one Elmer air zone" in compact[3]
    assert "absorbs winter sun" in compact[3].lower()
    assert "releases it slowly" in compact[3].lower()
    assert "Living Room" in compact[3] and "Bedroom" in compact[3]
    assert "Kitchen" in compact[3] and "Store / Buffer" in compact[3]
    assert "sun 6.86" in compact[3]   # preferred facade sun score from solar geometry
    assert "N buffer" in compact[3] or "buffer, sun 0.00" in compact[3]
    # Page 5: before/after metrics, verification verdict and solver integrity
    assert f"{mod['mean_indoor_temp_c']:.2f}" in compact[4]
    verdict = bundle["verification"]["verdict"]
    assert verdict.lower() in compact[4].lower()
    assert f"{bundle['verification']['passed_count']} of {bundle['verification']['total_checks']} checks passed" in compact[4]
    assert "Elmer VTU flux" in compact[4]
    assert "Elmer solver" in compact[4] or "solver" in compact[4].lower()
    assert "None" not in compact[0] and "nan" not in compact[0].lower().split()
    # Page 6: 2D top-view heat-flow visualization page (figure text is raster,
    # so assert the explanation, the real Elmer values in the key box, and the
    # colour/direction legend in the caption).
    assert "arrows pointing away from the house are heat leaving" in compact[5].lower()
    assert "Figure 6" in compact[5] and "top view" in compact[5].lower()
    assert f"{base['total_solar_gain_kwh']:.2f} kWh" in compact[5]
    assert "opaque walls" in compact[5].lower()
    assert "Page 1" in compact[5]


def test_hot_climate_pdf_uses_reflective_strategy(monkeypatch):
    """The same builder must switch narrative/strategy for a hot bundle."""
    bundle = json.loads(FIXTURE.read_text(encoding="utf-8"))
    jaisalmer = _climate("jaisalmer")
    design = _design(location_id="jaisalmer", orientation_deg=180.0)
    plan = build_layout_plan(design, jaisalmer)
    # Patch only the climate-dependent parts; Elmer numbers themselves are illustrative here.
    bundle["climate"] = jaisalmer
    bundle["climate_profile"] = plan["climate_profile"]
    bundle["sun_analysis"] = plan["sun_analysis"]
    bundle["material_strategy"] = plan["material_strategy"]
    bundle["modified_design"] = plan["modified_design"]
    bundle["layout"] = {k: plan[k] for k in ("footprint", "existing_rooms", "proposed_rooms", "room_guidance",
                                             "modifications", "existing_room_count", "proposed_room_count")}
    n_pages, pages = _pdf_pages_text(build_five_page_report_pdf(bundle))
    compact = [" ".join(p.split()) for p in pages]
    assert n_pages == 6
    assert "reflect heat" in compact[3].lower()
    assert "white lime" in compact[3].lower() or "0.35" in compact[3]
    # Recommended low-absorption AAC wall drives the simulated alpha (0.55).
    assert "aerated concrete" in compact[3].lower() or "aac" in compact[3].lower()
    assert "0.55" in compact[3]
    assert "room-by-room material & thermal rationale" in compact[3].lower()
    assert "radiates" in compact[3].lower()
    assert "limits sun" in compact[3].lower()
    assert "buffer, sun" in compact[3].lower()
    assert "cooling-dominated" in compact[1].lower()
    assert "due North" in compact[1] or "0 deg (N)" in compact[1]
    assert "back side facing" in compact[1].lower() or "back band" in compact[1].lower() or "rear band" in compact[1].lower()


# ---------------------------------------------------------------------------
# Nine-room uploaded plan: every room kept in both plans; 6-page PDF stays intact
# ---------------------------------------------------------------------------
NINE_ROOM_PLAN = [
    {"id": "room_1", "role": "living", "name": "Living Room", "x_m": 1.584, "y_m": 0.153, "w_m": 6.057, "h_m": 4.802, "area_m2": 29.09},
    {"id": "room_2", "role": "bedroom", "name": "Bedroom", "x_m": 0.063, "y_m": 5.004, "w_m": 4.077, "h_m": 1.9, "area_m2": 7.75},
    {"id": "room_3", "role": "kitchen", "name": "Kitchen", "x_m": 7.776, "y_m": 2.756, "w_m": 1.161, "h_m": 4.141, "area_m2": 4.81},
    {"id": "room_4", "role": "bathroom", "name": "Bathroom", "x_m": 0.162, "y_m": 0.153, "w_m": 2.835, "h_m": 1.9, "area_m2": 5.39},
    {"id": "room_5", "role": "store", "name": "Store / Buffer", "x_m": 4.266, "y_m": 2.756, "w_m": 3.375, "h_m": 2.54, "area_m2": 8.57},
    {"id": "room_6", "role": "store", "name": "Store / Buffer", "x_m": 0.162, "y_m": 2.185, "w_m": 2.718, "h_m": 2.68, "area_m2": 7.28},
    {"id": "room_7", "role": "store", "name": "Store / Buffer", "x_m": 7.776, "y_m": 0.153, "w_m": 0.981, "h_m": 2.471, "area_m2": 2.42},
    {"id": "room_8", "role": "store", "name": "Store / Buffer", "x_m": 6.336, "y_m": 5.401, "w_m": 1.305, "h_m": 1.406, "area_m2": 1.83},
    {"id": "room_new_1798625568331", "role": "store", "name": "Room 9", "x_m": 5.04, "y_m": 3.898, "w_m": 1.8, "h_m": 1.392, "area_m2": 2.51},
]
NINE_ROOM_NAMES = ["Living Room", "Bedroom", "Kitchen", "Bathroom",
                   "Store / Buffer", "Store / Buffer", "Store / Buffer", "Store / Buffer", "Room 9"]


def _assert_clean_partition(rooms: list, length_m: float, width_m: float) -> None:
    for room in rooms:
        assert -1e-6 <= room["x_m"] and room["x_m"] + room["w_m"] <= length_m + 1e-6
        assert -1e-6 <= room["y_m"] and room["y_m"] + room["h_m"] <= width_m + 1e-6
        assert room["area_m2"] == pytest.approx(room["w_m"] * room["h_m"], abs=0.02)
    assert sum(r["area_m2"] for r in rooms) == pytest.approx(length_m * width_m, abs=0.08)
    for i, a in enumerate(rooms):
        for b in rooms[i + 1:]:
            ox = max(0.0, min(a["x_m"] + a["w_m"], b["x_m"] + b["w_m"]) - max(a["x_m"], b["x_m"]))
            oy = max(0.0, min(a["y_m"] + a["h_m"], b["y_m"] + b["h_m"]) - max(a["y_m"], b["y_m"]))
            assert ox * oy < 1e-4, f"rooms overlap: {a['name']} / {b['name']}"


def _assert_zones_separated(rooms: list, preferred: str) -> None:
    hab = [r for r in rooms if r["zone"] == "primary_habitable"]
    buf = [r for r in rooms if r["zone"] != "primary_habitable"]
    assert hab and buf
    if preferred == "front":
        assert min(r["y_m"] for r in hab) >= max(r["y_m"] + r["h_m"] for r in buf) - 1e-6
    elif preferred == "back":
        assert max(r["y_m"] + r["h_m"] for r in hab) <= min(r["y_m"] for r in buf) + 1e-6
    elif preferred == "left":
        assert max(r["x_m"] + r["w_m"] for r in hab) <= min(r["x_m"] for r in buf) + 1e-6
    elif preferred == "right":
        assert min(r["x_m"] for r in hab) >= max(r["x_m"] + r["w_m"] for r in buf) - 1e-6


def test_nine_room_plan_retains_every_room_in_existing_and_proposed():
    climate = _climate("jaisalmer")
    design = _design(location_id="jaisalmer", orientation_deg=180.0, length_m=9.0, width_m=6.96)
    plan = build_layout_plan(design, climate, detected_rooms=copy.deepcopy(NINE_ROOM_PLAN))
    L, W = design.length_m, design.width_m
    existing, proposed = plan["existing_rooms"], plan["proposed_rooms"]
    assert plan["existing_room_count"] == 9
    assert plan["proposed_room_count"] == 9
    assert [r["name"] for r in existing] == NINE_ROOM_NAMES
    assert [r["name"] for r in proposed] == NINE_ROOM_NAMES
    assert [r["id"] for r in existing] == [r["id"] for r in NINE_ROOM_PLAN]
    # Detector boxes in the upload overlap; both plans must come out as a clean partition.
    assert any(r.get("boundary_normalised") for r in existing)
    _assert_clean_partition(existing, L, W)
    _assert_clean_partition(proposed, L, W)
    # Solar zoning drives placement: living/bedroom on the preferred (back) band, services buffering the front.
    assert plan["sun_analysis"]["preferred_side"] == "back"
    for room in proposed:
        expected = "primary_habitable" if room["role"] in ("living", "bedroom") else "buffer_service"
        assert room["zone"] == expected
    _assert_zones_separated(proposed, "back")
    # Wording is driven by the actual room mix, not a fixed 5-room template.
    mods = " ".join(plan["modifications"])
    assert "Retained all 9 rooms" in mods
    assert "Living Room and Bedroom" in mods and "Store / Buffer x4 and Room 9" in mods


@pytest.mark.parametrize("orientation,preferred", [(0.0, "front"), (90.0, "left"), (180.0, "back"), (270.0, "right")])
def test_nine_room_proposal_follows_each_preferred_side(orientation, preferred):
    climate = _climate("jaisalmer")
    design = _design(location_id="jaisalmer", orientation_deg=orientation, length_m=9.0, width_m=6.96)
    plan = build_layout_plan(design, climate, detected_rooms=copy.deepcopy(NINE_ROOM_PLAN))
    assert plan["sun_analysis"]["preferred_side"] == preferred
    proposed = plan["proposed_rooms"]
    assert len(proposed) == 9
    assert [r["name"] for r in proposed] == NINE_ROOM_NAMES
    _assert_clean_partition(proposed, design.length_m, design.width_m)
    _assert_zones_separated(proposed, preferred)


def _nine_room_bundle():
    bundle = json.loads(FIXTURE.read_text(encoding="utf-8"))
    climate = _climate("jaisalmer")
    design = _design(location_id="jaisalmer", orientation_deg=180.0, length_m=9.0, width_m=6.96)
    plan = build_layout_plan(design, climate, detected_rooms=copy.deepcopy(NINE_ROOM_PLAN))
    bundle["design"] = design.model_dump(mode="json")
    bundle["climate"] = climate
    bundle["climate_profile"] = plan["climate_profile"]
    bundle["sun_analysis"] = plan["sun_analysis"]
    bundle["material_strategy"] = plan["material_strategy"]
    bundle["modified_design"] = plan["modified_design"]
    bundle["layout"] = {k: plan[k] for k in ("footprint", "existing_rooms", "proposed_rooms", "room_guidance",
                                             "modifications", "existing_room_count", "proposed_room_count")}
    return bundle, plan


def test_nine_room_pdf_is_exactly_six_pages_with_dynamic_room_mix():
    bundle, plan = _nine_room_bundle()
    pdf_bytes = build_five_page_report_pdf(bundle)
    n_pages, pages = _pdf_pages_text(pdf_bytes)
    compact = [" ".join(p.split()) for p in pages]
    assert n_pages == 6, f"expected exactly 6 pages for a 9-room plan, got {n_pages}"
    for idx in range(6):
        assert f"Page {idx + 1} of 6" in compact[idx]
    # Page 2: all nine rooms in the placement table and dynamic wording.
    assert "Room 9" in compact[1]
    assert "Store / Buffer x4" in compact[1]
    assert "Living Room and Bedroom are on the back (bottom) edge" in compact[1]
    assert "buffer on the front (top) edge" in compact[1]
    # Page 3: both plans keep 9 rooms and list every room name.
    assert "9 → 9" in compact[2]
    assert "Retained all 9 rooms" in compact[2]
    assert "Room 9" in compact[2] and "Store / Buffer ×4" in compact[2]
    assert "Living Room 26.2" in compact[2]
    assert "(overlapping boxes re-fitted to clean, non-overlapping boundaries)" in compact[2]
    # Page 4: nine rows of room material rationale still fit on one page.
    assert "Room 9" in compact[3] and "Store / Buffer" in compact[3]
    # Page 6 back-link still points at Page 1 and Page 1 button points at Page 6.
    links = _pdf_link_target_pages(pdf_bytes)
    assert (1, 6) in links and (6, 1) in links


def test_nine_room_plans_draw_a_label_for_every_room(monkeypatch):
    import matplotlib.axes

    from backend.report_pdf import _floorplan_chart, _heat_flow_diagram

    calls: list = []
    original_text = matplotlib.axes.Axes.text

    def record_text(self, x, y, s, *args, **kwargs):
        calls.append(" ".join(str(s).split()))
        return original_text(self, x, y, s, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "text", record_text)
    bundle, plan = _nine_room_bundle()
    L, W = plan["footprint"]["length_m"], plan["footprint"]["width_m"]

    def assert_all_named() -> None:
        for name in NINE_ROOM_NAMES:
            assert any(name == c or name in c for c in calls), f"missing label for {name} in {calls[:12]}"

    calls.clear()
    _floorplan_chart(plan["existing_rooms"], L, W, "BEFORE", figsize=(3.55, 2.56), flip_y=True, show_legend=True)
    assert_all_named()

    calls.clear()
    _floorplan_chart(plan["proposed_rooms"], L, W, "AFTER", sun=plan["sun_analysis"], figsize=(3.55, 2.56), show_legend=True)
    assert_all_named()

    calls.clear()
    _heat_flow_diagram(bundle)
    assert_all_named()


# ---------------------------------------------------------------------------
# HTTP endpoints (Elmer calls stubbed for speed)
# ---------------------------------------------------------------------------

def test_layout_plan_endpoint_ladakh_and_jaisalmer():
    with TestClient(app) as client:
        ladakh_req = {"design": _design(location_id="ladakh", orientation_deg=180.0).model_dump(mode="json")}
        r = client.post("/api/layout/plan", json=ladakh_req)
        assert r.status_code == 200, r.text
        body = r.json()
        for key in ("footprint", "climate_profile", "sun_analysis", "material_strategy", "existing_rooms",
                    "proposed_rooms", "modifications", "modified_design", "design_id", "rooms_source"):
            assert key in body, f"missing {key}"
        assert body["rooms_source"] == "none"
        assert body["climate_profile"]["climate_class"] == "cold"
        assert body["sun_analysis"]["preferred_side"] == "front"
        cold_ms = body["material_strategy"]
        cold_wall = cold_ms["recommended"]["wall"]
        assert cold_wall["material_id"] == "rammed_earth"
        assert cold_ms["solar_absorptance"] == pytest.approx(cold_wall["solar_absorptance"])
        assert cold_ms["solar_absorptance"] == pytest.approx(0.70)
        assert cold_ms["selection_basis"]["method"] == "verified_property_score"
        assert body["proposed_room_count"] == 5
        assert body["modified_design"]["orientation_deg"] == 180.0
        assert body["modified_design"]["advanced_settings"].get("solar_absorptance_override") is None
        assert all("material_rationale" in rm and "materials" in rm for rm in body["proposed_rooms"])
        assert body["proposed_rooms"][0]["materials"]["wall"]["material_id"] == "rammed_earth"

        hot_req = {"design": _design(id="shelter_hot_test", location_id="jaisalmer", orientation_deg=180.0).model_dump(mode="json")}
        r2 = client.post("/api/layout/plan", json=hot_req)
        assert r2.status_code == 200, r2.text
        hot = r2.json()
        assert hot["climate_profile"]["climate_class"] == "hot"
        assert hot["sun_analysis"]["preferred_side"] == "back"
        assert hot["sun_analysis"]["recommended_cardinal"] == "N"
        hot_wall = hot["material_strategy"]["recommended"]["wall"]
        assert hot_wall["material_id"] == "brick_aac_600"
        assert hot["material_strategy"]["solar_absorptance"] == pytest.approx(hot_wall["solar_absorptance"])
        assert hot["material_strategy"]["solar_absorptance"] == pytest.approx(0.55)
        assert hot["modified_design"]["orientation_deg"] == 0.0
        assert hot["modified_design"]["advanced_settings"].get("solar_absorptance_override") is None
        # rooms supplied as reviewed are echoed as existing rooms
        reviewed = [{"id": "x1", "role": "living", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 1.0, "h_norm": 1.0}]
        r3 = client.post("/api/layout/plan", json={"design": hot_req["design"], "rooms": reviewed})
        assert r3.status_code == 200, r3.text
        assert r3.json()["rooms_source"] == "reviewed_rooms"
        assert r3.json()["existing_room_count"] == 1


def test_analysis_run_endpoint_wiring_with_stub(monkeypatch):
    recorded = {}

    def fake_run(design, rooms=None, climate_override=None, run_baseline_if_available=True):
        recorded["design"] = design
        recorded["rooms"] = rooms
        return {
            "analysis_id": "ana_stub_0001",
            "design": design.model_dump(mode="json"),
            "layout": {"proposed_rooms": [], "existing_rooms": rooms or []},
            "verification": {"verdict": "Verified", "passed_count": 5, "total_checks": 5},
        }

    monkeypatch.setattr(analysis_service, "run_full_analysis", fake_run)
    design = _design(id="shelter_analysis_stub", location_id="ladakh", orientation_deg=180.0)
    rooms = [
        {"id": "r1", "role": "bedroom", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
        {"id": "r2", "role": "living", "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
    ]
    with TestClient(app) as client:
        r = client.post("/api/analysis/run", json={
            "design": design.model_dump(mode="json"),
            "rooms": rooms,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["analysis_id"] == "ana_stub_0001"
        assert body["layout"]["existing_rooms"] and len(body["layout"]["existing_rooms"]) == 2
        # rooms were normalised to metric before being handed to the analysis service
        assert recorded["design"].id == "shelter_analysis_stub"
        assert recorded["rooms"][0]["w_m"] == pytest.approx(design.length_m / 2.0, abs=0.01)
        assert recorded["rooms"][0]["h_m"] == pytest.approx(design.width_m, abs=0.01)
        # shelter row was persisted (create_shelter is idempotent/upsert)
        db = SessionLocal()
        try:
            saved = crud.get_shelter_by_id(db, "shelter_analysis_stub")
            assert saved is not None
        finally:
            db.close()


def test_pdf_and_cached_analysis_endpoints_with_stub(monkeypatch):
    captured = {}

    def fake_generate(design, rooms=None, analysis_id=None):
        captured.update({"design": design, "rooms": rooms, "analysis_id": analysis_id})
        return b"%PDF-1.4\n%stub report\n", "AASHRAY_Report_stub.pdf"

    def fake_cached(aid):
        if aid == "ana_stub_cached":
            return {"analysis_id": aid, "verification": {"verdict": "Verified"}}
        return None

    monkeypatch.setattr(analysis_service, "generate_pdf", fake_generate)
    monkeypatch.setattr(analysis_service, "get_cached", fake_cached)
    design = _design(id="shelter_pdf_stub", location_id="ladakh", orientation_deg=180.0)

    with TestClient(app) as client:
        r = client.post("/api/analysis/report.pdf", json={
            "design": design.model_dump(mode="json"),
            "analysis_id": "ana_stub_cached",
        })
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("application/pdf")
        assert "AASHRAY_Report_stub.pdf" in r.headers["content-disposition"]
        assert r.headers["x-aashray-report-pages"] == "6"
        assert r.content.startswith(b"%PDF-1.4")
        assert captured["analysis_id"] == "ana_stub_cached"
        assert captured["design"].id == "shelter_pdf_stub"

        r_ok = client.get("/api/analysis/ana_stub_cached")
        assert r_ok.status_code == 200
        assert r_ok.json()["analysis_id"] == "ana_stub_cached"

        r_missing = client.get("/api/analysis/ana_does_not_exist")
        assert r_missing.status_code == 404


def test_floorplan_room_review_roundtrip():
    design = _design(id="shelter_rooms_test", location_id="ladakh", orientation_deg=0.0, length_m=5.0, width_m=4.0)
    db = SessionLocal()
    try:
        crud.create_shelter(db, design)
        fp = crud.create_floorplan(db, {
            "filename": "review_test.png",
            "shelter_id": design.id,
            "calibrated_length_m": 5.0,
            "calibrated_width_m": 4.0,
            "detection_status": "detected",
        })
        fp_id = fp.id
    finally:
        db.close()

    rooms = [
        {"id": "r1", "role": "living", "name": "Living Room", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
        {"id": "r2", "role": "bedroom", "name": "Bedroom", "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
    ]
    with TestClient(app) as client:
        # floorplan has no saved layout yet
        g0 = client.get(f"/api/floorplans/{fp_id}")
        assert g0.status_code == 200
        assert g0.json()["rooms"] == []

        rot = client.post(f"/api/floorplan/{fp_id}/rooms", json={"rooms": rooms, "length_m": 5.0, "width_m": 4.0})
        assert rot.status_code == 200, rot.text
        out = rot.json()
        assert out["status"] == "saved"
        assert len(out["rooms"]) == 2
        assert out["rooms"][0]["source"] == "reviewed"
        assert out["rooms"][0]["w_m"] == pytest.approx(2.5, abs=0.01)
        assert out["rooms"][0]["h_m"] == pytest.approx(4.0, abs=0.01)
        assert out["layout"]["review_required"] is False
        assert out["layout"]["room_count"] == 2

        g1 = client.get(f"/api/floorplans/{fp_id}")
        assert g1.status_code == 200
        saved = g1.json()
        assert saved["detection_status"] == "reviewed"
        assert len(saved["rooms"]) == 2
        assert saved["layout"]["review_required"] is False
        assert saved["layout"]["rooms"][1]["role"] == "bedroom"

        # missing floorplan -> 404
        r404 = client.post("/api/floorplan/fp_missing_xyz/rooms", json={"rooms": rooms})
        assert r404.status_code == 404
