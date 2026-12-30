"""Feature engineering shared by the Phase 6 XGBoost surrogate, its trainer and the optimizer.

The surrogate is a *screening* model only.  Its inputs are derived from the
same verified climate, material catalogue and design fields that the Elmer FEM
pipeline consumes, so a candidate can be scored in milliseconds before the
winning design is re-simulated with Elmer.

No value in this module is used by the 5-page PDF report.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .layout_service import _lookup_material, classify_climate
from .thermal_simulation.solar_geometry import facade_solar_exposure

# Target order is part of the model artefact contract: each target has its own
# XGBoost booster saved as ``backend/models/surrogate/<target>.json``.
TARGET_NAMES: List[str] = [
    "min_indoor_temp_c",
    "max_indoor_temp_c",
    "mean_indoor_temp_c",
    "total_heat_loss_kwh",
    "thermal_damping_ratio",
    "comfortable_percent",
]

# Feature order is frozen in metadata.json and checked on every load so a model
# can never be scored with mis-aligned columns.
FEATURE_NAMES: List[str] = [
    # Climate boundary conditions (built-in / uploaded design-day weather)
    "climate_out_mean_c",
    "climate_out_min_c",
    "climate_out_max_c",
    "climate_out_swing_c",
    "climate_hdd18_c_h",
    "climate_cdd27_c_h",
    "climate_ground_temp_c",
    "climate_rh_mean_pct",
    "climate_wind_mean_m_s",
    "climate_ghi_mean_w_m2",
    "climate_ghi_max_w_m2",
    "climate_h_out_mean_w_m2k",
    "climate_latitude_deg",
    "climate_is_cold",
    "climate_is_hot",
    "climate_is_temperate",
    # Orientation / solar exposure
    "orientation_deg",
    "orientation_sin",
    "orientation_cos",
    "front_solar_exposure",
    "back_solar_exposure",
    "left_solar_exposure",
    "right_solar_exposure",
    "max_facade_solar_exposure",
    "mean_facade_solar_exposure",
    # Geometry and openings
    "length_m",
    "width_m",
    "height_m",
    "floor_area_m2",
    "volume_m3",
    "gross_wall_area_m2",
    "net_wall_area_m2",
    "window_count",
    "window_area_m2",
    "window_to_wall_ratio",
    "window_to_floor_ratio",
    # Wall assembly
    "wall_thickness_m",
    "wall_conductivity_w_mk",
    "wall_density_kg_m3",
    "wall_cp_j_kgk",
    "wall_r_m2k_w",
    "wall_areal_capacity_kj_m2k",
    "wall_alpha",
    "wall_emissivity",
    "wall_r_total_m2k_w",
    "wall_u_w_m2k",
    # Roof assembly
    "roof_thickness_m",
    "roof_conductivity_w_mk",
    "roof_density_kg_m3",
    "roof_cp_j_kgk",
    "roof_r_m2k_w",
    "roof_areal_capacity_kj_m2k",
    "roof_alpha",
    "roof_emissivity",
    "roof_r_total_m2k_w",
    "roof_u_w_m2k",
    # Insulation assembly
    "insulation_thickness_m",
    "insulation_conductivity_w_mk",
    "insulation_density_kg_m3",
    "insulation_cp_j_kgk",
    "insulation_r_m2k_w",
    # Glazing
    "glazing_u_w_m2k",
    "glazing_shgc",
    "glazing_area_shgc_m2",
    # Operation / advanced settings
    "infiltration_ach",
    "infiltration_heat_capacity_w_k",
    "internal_heat_gain_w",
    "internal_gain_density_w_m2",
    "internal_convection_coeff",
    "external_convection_coeff",
    "ground_coupling_factor",
    # Pre-combined UA / solar terms (help tree models with small datasets)
    "wall_ua_w_k",
    "roof_ua_w_k",
    "window_ua_w_k",
    "floor_ua_w_k",
    "total_envelope_ua_w_k",
    "alpha_wall_area_m2",
    "alpha_roof_area_m2",
    "front_solar_aperture_m2_exposure",
]


def _f(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        out = float(value)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _first_num(*values: Any, default: float = 0.0) -> float:
    for v in values:
        if v is not None:
            try:
                out = float(v)
                if math.isfinite(out):
                    return out
            except (TypeError, ValueError):
                continue
    return float(default)


def _mean(values: Sequence[float], default: float = 0.0) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else float(default)


def _h_out(wind_speed_m_s: float, base_h_out: float = 22.0) -> float:
    """Same McAdams blend used by :mod:`backend.thermal_simulation.boundary_conditions`."""
    v = max(0.0, min(20.0, _f(wind_speed_m_s)))
    h_mcadams = 5.7 + 3.8 * v if v <= 5.0 else 7.6 * (v ** 0.78)
    return max(8.0, min(45.0, 0.5 * base_h_out + 0.5 * h_mcadams))


def _material(catalog: Optional[Mapping[str, Any]], group: str, material_id: str) -> Dict[str, Any]:
    return _lookup_material(dict(catalog) if catalog else None, group, material_id)


def extract_design_features(
    design: Any,
    climate: Mapping[str, Any],
    materials_catalog: Optional[Mapping[str, Any]],
) -> Dict[str, float]:
    """Build the fixed-order feature map for one design under one climate.

    Returns a plain ``dict`` whose keys equal :data:`FEATURE_NAMES`.
    """
    adv = getattr(design, "advanced_settings", None)
    adv_d = adv.model_dump() if hasattr(adv, "model_dump") else (adv or {})

    L = _f(getattr(design, "length_m", None), 4.0)
    W = _f(getattr(design, "width_m", None), 3.0)
    H = _f(getattr(design, "height_m", None), 2.8)
    orient = _f(getattr(design, "orientation_deg", None), 180.0) % 360.0
    w_count = max(0, int(round(_f(getattr(design, "window_count", None), 0))))
    w_width = _f(getattr(design, "window_width_m", None), 1.0)
    w_height = _f(getattr(design, "window_height_m", None), 1.0)

    # --- climate ---------------------------------------------------------
    temps = [float(t) for t in (climate.get("hourly_outdoor_temp") or [])[:24] if t is not None]
    if not temps:
        temps = [15.0]
    rh = [float(x) if x is not None else 50.0 for x in (climate.get("hourly_relative_humidity") or [])[:24]]
    if not rh:
        rh = [50.0] * 24
    ghi = [float(x) for x in (climate.get("hourly_solar_irradiance") or [])[:24] if x is not None]
    if not ghi:
        ghi = [0.0] * 24
    winds = [float(x) for x in (climate.get("hourly_wind_speed") or [])[:24] if x is not None]
    if not winds:
        winds = [0.0] * 24
    profile = classify_climate(dict(climate))
    mean_out = _mean(temps, 15.0)
    min_out = min(temps)
    max_out = max(temps)
    ground_temp = _first_num(climate.get("ground_temp"), default=mean_out)
    hdd = sum(max(0.0, 18.0 - t) for t in temps)
    cdd = sum(max(0.0, t - 27.0) for t in temps)
    base_h_out = _f(adv_d.get("external_convection_coeff"), 22.0)
    h_out_series = [_h_out(w, base_h_out) for w in winds]
    h_out_mean = _mean(h_out_series, _h_out(0.0, base_h_out))

    # --- solar exposure --------------------------------------------------
    exposure = facade_solar_exposure(dict(climate), orient)
    ex_front = _f(exposure.get("front"))
    ex_back = _f(exposure.get("back"))
    ex_left = _f(exposure.get("left"))
    ex_right = _f(exposure.get("right"))
    ex_values = [ex_front, ex_back, ex_left, ex_right]

    # --- geometry --------------------------------------------------------
    floor_area = L * W
    volume = floor_area * H
    gross_wall = 2.0 * (L + W) * H
    win_area = w_count * w_width * w_height
    net_wall = max(1.0, gross_wall - win_area)

    # --- material assemblies --------------------------------------------
    wall = _material(materials_catalog, "wall_materials", getattr(design, "wall_material_id", ""))
    roof = _material(materials_catalog, "roof_materials", getattr(design, "roof_material_id", ""))
    insul = _material(materials_catalog, "insulation_materials", getattr(design, "insulation_id", ""))
    glazing = _material(materials_catalog, "glazing_types", getattr(design, "glazing_id", ""))

    w_t = _f(wall.get("thickness_m"), 0.2)
    w_k = _f(wall.get("conductivity_w_mk"), 0.8)
    w_rho = _f(wall.get("density_kg_m3"), 1600.0)
    w_cp = _f(wall.get("specific_heat_j_kgk"), 1000.0)
    w_r = w_t / w_k if w_k > 0 else 0.0
    w_cap = w_t * w_rho * w_cp / 1000.0 if w_t > 0 else 0.0
    wall_default_alpha = _f(wall.get("solar_absorptance"), 0.65)
    wall_alpha_override = adv_d.get("solar_absorptance_override")
    w_alpha = _f(wall_alpha_override, wall_default_alpha) if wall_alpha_override is not None else wall_default_alpha
    w_eps = _first_num(wall.get("thermal_absorptance"), wall.get("emissivity"), default=0.90)

    r_t = _f(roof.get("thickness_m"), 0.15)
    r_k = _f(roof.get("conductivity_w_mk"), 0.4)
    r_rho = _f(roof.get("density_kg_m3"), 1200.0)
    r_cp = _f(roof.get("specific_heat_j_kgk"), 1200.0)
    r_val = r_t / r_k if r_k > 0 else 0.0
    r_cap = r_t * r_rho * r_cp / 1000.0 if r_t > 0 else 0.0
    roof_default_alpha = _f(roof.get("solar_absorptance"), 0.70)
    r_alpha = _f(wall_alpha_override, roof_default_alpha) if wall_alpha_override is not None else roof_default_alpha
    r_eps = _first_num(roof.get("thermal_absorptance"), roof.get("emissivity"), default=0.90)

    i_id = str(getattr(design, "insulation_id", "") or "")
    i_t = _f(insul.get("thickness_m"), 0.0)
    i_k = _f(insul.get("conductivity_w_mk"), 0.0)
    if i_id == "none" or i_t <= 0.0:
        i_r = 0.0
    else:
        i_r = i_t / i_k if i_k > 0 else 0.0
    i_rho = _f(insul.get("density_kg_m3") if i_id != "none" else 0.0, 0.0)
    i_cp = _f(insul.get("specific_heat_j_kgk") if i_id != "none" else 0.0, 0.0)

    g_u = _first_num(glazing.get("u_value_w_m2k"), glazing.get("u_value"), default=2.8)
    g_shgc = _f(glazing.get("shgc"), 0.7)

    # --- steady U-values / capacities (Elmer 1D reference conventions) ----
    h_in = _f(adv_d.get("internal_convection_coeff"), 8.0)
    film_in = 1.0 / h_in if h_in > 0 else 0.0
    film_out = 1.0 / h_out_mean if h_out_mean > 0 else 0.0
    wall_r_total = w_r + i_r + film_in + film_out
    roof_r_total = r_val + i_r + film_in + film_out
    wall_u = 1.0 / wall_r_total if wall_r_total > 0 else 0.0
    roof_u = 1.0 / roof_r_total if roof_r_total > 0 else 0.0

    ach = _f(adv_d.get("infiltration_rate_ach"), 1.0)
    infil_cap = ach * volume * 1.204 / 3600.0 * 1005.0  # W/K, same as boundary_conditions.py
    ground_coupling = _f(adv_d.get("ground_coupling_factor"), 0.7)
    floor_u = 0.8 * ground_coupling
    internal_gain = _f(adv_d.get("internal_heat_gain_w"), 150.0)

    wall_ua = wall_u * net_wall
    roof_ua = roof_u * floor_area
    window_ua = g_u * win_area if w_count > 0 else 0.0
    floor_ua = floor_u * floor_area
    total_ua = wall_ua + roof_ua + window_ua + floor_ua + infil_cap

    features: Dict[str, float] = {
        "climate_out_mean_c": mean_out,
        "climate_out_min_c": min_out,
        "climate_out_max_c": max_out,
        "climate_out_swing_c": max_out - min_out,
        "climate_hdd18_c_h": hdd,
        "climate_cdd27_c_h": cdd,
        "climate_ground_temp_c": ground_temp,
        "climate_rh_mean_pct": _mean(rh, 50.0),
        "climate_wind_mean_m_s": _mean(winds, 0.0),
        "climate_ghi_mean_w_m2": _mean(ghi, 0.0),
        "climate_ghi_max_w_m2": max(ghi) if ghi else 0.0,
        "climate_h_out_mean_w_m2k": h_out_mean,
        "climate_latitude_deg": _f(climate.get("latitude"), 28.6),
        "climate_is_cold": 1.0 if profile["climate_class"] == "cold" else 0.0,
        "climate_is_hot": 1.0 if profile["climate_class"] == "hot" else 0.0,
        "climate_is_temperate": 1.0 if profile["climate_class"] == "temperate" else 0.0,
        "orientation_deg": orient,
        "orientation_sin": math.sin(math.radians(orient)),
        "orientation_cos": math.cos(math.radians(orient)),
        "front_solar_exposure": ex_front,
        "back_solar_exposure": ex_back,
        "left_solar_exposure": ex_left,
        "right_solar_exposure": ex_right,
        "max_facade_solar_exposure": max(ex_values),
        "mean_facade_solar_exposure": sum(ex_values) / 4.0,
        "length_m": L,
        "width_m": W,
        "height_m": H,
        "floor_area_m2": floor_area,
        "volume_m3": volume,
        "gross_wall_area_m2": gross_wall,
        "net_wall_area_m2": net_wall,
        "window_count": float(w_count),
        "window_area_m2": win_area,
        "window_to_wall_ratio": win_area / gross_wall if gross_wall > 0 else 0.0,
        "window_to_floor_ratio": win_area / floor_area if floor_area > 0 else 0.0,
        "wall_thickness_m": w_t,
        "wall_conductivity_w_mk": w_k,
        "wall_density_kg_m3": w_rho,
        "wall_cp_j_kgk": w_cp,
        "wall_r_m2k_w": w_r,
        "wall_areal_capacity_kj_m2k": w_cap,
        "wall_alpha": w_alpha,
        "wall_emissivity": w_eps,
        "wall_r_total_m2k_w": wall_r_total,
        "wall_u_w_m2k": wall_u,
        "roof_thickness_m": r_t,
        "roof_conductivity_w_mk": r_k,
        "roof_density_kg_m3": r_rho,
        "roof_cp_j_kgk": r_cp,
        "roof_r_m2k_w": r_val,
        "roof_areal_capacity_kj_m2k": r_cap,
        "roof_alpha": r_alpha,
        "roof_emissivity": r_eps,
        "roof_r_total_m2k_w": roof_r_total,
        "roof_u_w_m2k": roof_u,
        "insulation_thickness_m": i_t if i_id != "none" else 0.0,
        "insulation_conductivity_w_mk": i_k if i_id != "none" else 0.0,
        "insulation_density_kg_m3": i_rho,
        "insulation_cp_j_kgk": i_cp,
        "insulation_r_m2k_w": i_r,
        "glazing_u_w_m2k": g_u,
        "glazing_shgc": g_shgc,
        "glazing_area_shgc_m2": win_area * g_shgc,
        "infiltration_ach": ach,
        "infiltration_heat_capacity_w_k": infil_cap,
        "internal_heat_gain_w": internal_gain,
        "internal_gain_density_w_m2": internal_gain / floor_area if floor_area > 0 else 0.0,
        "internal_convection_coeff": h_in,
        "external_convection_coeff": base_h_out,
        "ground_coupling_factor": ground_coupling,
        "wall_ua_w_k": wall_ua,
        "roof_ua_w_k": roof_ua,
        "window_ua_w_k": window_ua,
        "floor_ua_w_k": floor_ua,
        "total_envelope_ua_w_k": total_ua,
        "alpha_wall_area_m2": w_alpha * net_wall,
        "alpha_roof_area_m2": r_alpha * floor_area,
        "front_solar_aperture_m2_exposure": win_area * g_shgc * ex_front,
    }
    # Guard against accidental drift between FEATURE_NAMES and this builder.
    missing = [k for k in FEATURE_NAMES if k not in features]
    extra = [k for k in features if k not in FEATURE_NAMES]
    if missing or extra:
        raise RuntimeError(f"Surrogate feature contract mismatch: missing={missing}, extra={extra}")
    return {k: features[k] for k in FEATURE_NAMES}


def feature_row(
    design: Any,
    climate: Mapping[str, Any],
    materials_catalog: Optional[Mapping[str, Any]],
) -> List[float]:
    """Ordered numeric feature row matching :data:`FEATURE_NAMES`."""
    d = extract_design_features(design, climate, materials_catalog)
    return [float(d[k]) for k in FEATURE_NAMES]


def comfortable_percent_from_hourly(hourly: Sequence[Any], low: float = 18.0, high: float = 27.0) -> float:
    """Share of reporting-day hours inside the 18-27 deg C comfort band."""
    if not hourly:
        return 0.0
    comfortable = 0
    for p in hourly:
        t = p.get("indoor_temp_c") if isinstance(p, Mapping) else getattr(p, "indoor_temp_c", None)
        if t is not None and low <= float(t) <= high:
            comfortable += 1
    return round(100.0 * comfortable / len(hourly), 2)


def extract_targets(elmer_result: Any) -> Dict[str, float]:
    """Extract the six continuous surrogate targets from a completed Elmer result."""
    get = (lambda k, d=None: elmer_result.get(k, d)) if isinstance(elmer_result, Mapping) else (lambda k, d=None: getattr(elmer_result, k, d))
    hourly = get("hourly_data") or []
    status = str(get("status", "completed"))
    if status != "completed":
        raise ValueError(f"Elmer result is not completed (status={status!r}); cannot create a training target.")
    return {
        "min_indoor_temp_c": round(float(get("min_indoor_temp_c")), 4),
        "max_indoor_temp_c": round(float(get("max_indoor_temp_c")), 4),
        "mean_indoor_temp_c": round(float(get("mean_indoor_temp_c")), 4),
        "total_heat_loss_kwh": round(float(get("total_heat_loss_kwh")), 4),
        "thermal_damping_ratio": round(float(get("thermal_damping_ratio")), 5),
        "comfortable_percent": comfortable_percent_from_hourly(hourly),
    }


def matrix_from_feature_dicts(rows: Sequence[Mapping[str, float]]) -> List[List[float]]:
    """Convert feature dicts to ordered rows (list-of-lists, no numpy dependency)."""
    return [[float(r.get(k, 0.0)) for k in FEATURE_NAMES] for r in rows]
