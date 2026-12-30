"""End-to-end AASHRAY analysis orchestrator (Phases 2-5).

Runs the complete "upload plan -> understand structure -> simulate -> report" chain:

1. Climate + verified material catalogue resolution.
2. Layout / sun / material strategy (:mod:`backend.layout_service`).
3. Baseline Elmer FEM transient simulation (3 spin-up days + 24 h reporting day).
4. Modified design Elmer FEM simulation (same outer footprint, climate-responsive
   materials, re-zoned rooms and optimised orientation).
5. Before/after comparison metrics + verification checks.
6. Six-page PDF dossier generation (5 analysis pages + 2D heat-flow map, :mod:`backend.report_pdf`).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from . import crud
from .database import SessionLocal
from .layout_service import build_layout_plan, classify_climate
from .models import ShelterDesign
from .thermal_simulation.simulation_models import ThermalSimulationRunRequest
from .thermal_simulation.simulation_service import ThermalSimulationService

COMFORT_LOW_C = 18.0
COMFORT_HIGH_C = 27.0


def _legacy(service: ThermalSimulationService, elmer_result: Any) -> Any:
    return service.to_comparison_simulation_result(elmer_result)


def build_comparison_metrics(cur_elmer: Any, rec_elmer: Any, cur_legacy: Any, rec_legacy: Any, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    is_cold = bool(profile.get("is_cold"))
    cur_cold = cur_elmer.critical_points.get("coldest_indoor", {})
    rec_cold = rec_elmer.critical_points.get("coldest_indoor", {})
    cur_warm = cur_elmer.critical_points.get("warmest_indoor", {})
    rec_warm = rec_elmer.critical_points.get("warmest_indoor", {})

    temp_diff = round(rec_elmer.min_indoor_temp_c - cur_elmer.min_indoor_temp_c, 2)
    warm_diff = round(rec_elmer.max_indoor_temp_c - cur_elmer.max_indoor_temp_c, 2)
    mean_diff = round(rec_elmer.mean_indoor_temp_c - cur_elmer.mean_indoor_temp_c, 2)
    loss_diff = round(rec_legacy.total_heat_loss_kwh - cur_legacy.total_heat_loss_kwh, 2)
    solar_diff = round(rec_legacy.total_solar_gain_kwh - cur_legacy.total_solar_gain_kwh, 2)
    damping_diff = round((rec_legacy.thermal_damping_ratio - cur_legacy.thermal_damping_ratio) * 100.0, 1)

    metrics = [
        {
            "metric": f"Coldest Indoor Temperature ({cur_cold.get('time_label', 'critical hour')})",
            "unit": "°C",
            "current_value": round(cur_elmer.min_indoor_temp_c, 2),
            "recommended_value": round(rec_elmer.min_indoor_temp_c, 2),
            "difference": temp_diff,
            "is_better": (temp_diff > 0) if is_cold else (temp_diff < 0),
            "explanation": (
                f"Minimum reporting-day indoor air temperature from Elmer FEM; the critical hour moves from "
                f"{cur_cold.get('time_label', 'n/a')} to {rec_cold.get('time_label', 'n/a')}."
            ),
        },
        {
            "metric": f"Warmest Indoor Temperature ({cur_warm.get('time_label', 'peak hour')})",
            "unit": "°C",
            "current_value": round(cur_elmer.max_indoor_temp_c, 2),
            "recommended_value": round(rec_elmer.max_indoor_temp_c, 2),
            "difference": warm_diff,
            "is_better": (warm_diff > 0) if is_cold else (warm_diff < 0),
            "explanation": (
                f"Maximum reporting-day indoor air temperature; the peak hour moves from "
                f"{cur_warm.get('time_label', 'n/a')} to {rec_warm.get('time_label', 'n/a')}."
            ),
        },
        {
            "metric": "Mean Indoor Temperature",
            "unit": "°C",
            "current_value": round(cur_elmer.mean_indoor_temp_c, 2),
            "recommended_value": round(rec_elmer.mean_indoor_temp_c, 2),
            "difference": mean_diff,
            "is_better": (mean_diff > 0) if is_cold else (mean_diff < 0),
            "explanation": "24-hour mean indoor air temperature over the reporting day (after 3 spin-up days).",
        },
        {
            "metric": "Outward Envelope Heat Loss (24 h)",
            "unit": "kWh",
            "current_value": cur_legacy.total_heat_loss_kwh,
            "recommended_value": rec_legacy.total_heat_loss_kwh,
            "difference": loss_diff,
            "is_better": loss_diff < 0,
            "explanation": "Time-integrated outward conductive & infiltration heat transfer from Elmer VTU flux surfaces.",
        },
        {
            "metric": "Passive Solar Gain (24 h)",
            "unit": "kWh",
            "current_value": cur_legacy.total_solar_gain_kwh,
            "recommended_value": rec_legacy.total_solar_gain_kwh,
            "difference": solar_diff,
            "is_better": (solar_diff > 0) if is_cold else (solar_diff < 0),
            "explanation": "Window-transmitted solar heat injected into the Elmer indoor-air body force (SHGC x facade incidence).",
        },
        {
            "metric": "Thermal Damping Ratio",
            "unit": "%",
            "current_value": round(cur_legacy.thermal_damping_ratio * 100.0, 1),
            "recommended_value": round(rec_legacy.thermal_damping_ratio * 100.0, 1),
            "difference": damping_diff,
            "is_better": rec_legacy.thermal_damping_ratio >= cur_legacy.thermal_damping_ratio,
            "explanation": "Attenuation of outdoor diurnal swing via envelope thermal mass (1 - indoor swing / outdoor swing).",
        },
        {
            "metric": "Thermal Lag",
            "unit": "h",
            "current_value": round(cur_legacy.thermal_lag_hours, 1),
            "recommended_value": round(rec_legacy.thermal_lag_hours, 1),
            "difference": round(rec_legacy.thermal_lag_hours - cur_legacy.thermal_lag_hours, 1),
            "is_better": rec_legacy.thermal_lag_hours >= cur_legacy.thermal_lag_hours,
            "explanation": "Circular cross-correlation lag of the indoor temperature wave relative to the outdoor wave.",
        },
    ]
    return metrics


def _comfort_hours(elmer: Any) -> Dict[str, Any]:
    pts = elmer.hourly_data
    n = max(1, len(pts))
    comfortable = sum(1 for p in pts if COMFORT_LOW_C <= p.indoor_temp_c <= COMFORT_HIGH_C)
    below = sum(1 for p in pts if p.indoor_temp_c < COMFORT_LOW_C)
    above = sum(1 for p in pts if p.indoor_temp_c > COMFORT_HIGH_C)
    return {
        "total_hours": len(pts),
        "comfortable_hours": comfortable,
        "comfortable_percent": round(100.0 * comfortable / n, 1),
        "below_comfort_hours": below,
        "above_comfort_hours": above,
        "comfort_band_c": [COMFORT_LOW_C, COMFORT_HIGH_C],
    }


def build_verification(cur_elmer: Any, rec_elmer: Any, profile: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    is_cold = bool(profile.get("is_cold"))
    cur_comfort = _comfort_hours(cur_elmer)
    rec_comfort = _comfort_hours(rec_elmer)

    # 1. Critical indoor temperature direction
    if is_cold:
        d_val = round(rec_elmer.min_indoor_temp_c - cur_elmer.min_indoor_temp_c, 2)
        passed = d_val >= 0.0
        target = "Coldest indoor temperature must not fall (heating-dominated climate)."
    else:
        d_val = round(rec_elmer.max_indoor_temp_c - cur_elmer.max_indoor_temp_c, 2)
        passed = d_val <= 0.0
        target = "Warmest indoor temperature must not rise (cooling-dominated climate)."
    checks.append({
        "check": "Critical indoor temperature",
        "target": target,
        "before": round(cur_elmer.min_indoor_temp_c if is_cold else cur_elmer.max_indoor_temp_c, 2),
        "after": round(rec_elmer.min_indoor_temp_c if is_cold else rec_elmer.max_indoor_temp_c, 2),
        "delta": d_val,
        "unit": "°C",
        "passed": bool(passed),
        "note": "Elmer FEM reporting-day extreme (3 spin-up days completed before the reporting window).",
    })

    # 2. Comfortable hours
    c_diff = round(rec_comfort["comfortable_percent"] - cur_comfort["comfortable_percent"], 1)
    checks.append({
        "check": "Occupied-comfort hours (18-27 °C)",
        "target": "Share of reporting-day hours inside the 18-27 °C comfort band should increase or stay equal.",
        "before": cur_comfort["comfortable_percent"],
        "after": rec_comfort["comfortable_percent"],
        "delta": c_diff,
        "unit": "%",
        "passed": c_diff >= 0.0,
        "note": f"{cur_comfort['comfortable_hours']} h -> {rec_comfort['comfortable_hours']} h out of {rec_comfort['total_hours']} h.",
    })

    # 3. Envelope heat loss
    loss_diff = round(rec_elmer.total_heat_loss_kwh - cur_elmer.total_heat_loss_kwh, 2)
    checks.append({
        "check": "Outward envelope heat loss",
        "target": "24-hour outward heat transfer should decrease with extra insulation / airtightness.",
        "before": cur_elmer.total_heat_loss_kwh,
        "after": rec_elmer.total_heat_loss_kwh,
        "delta": loss_diff,
        "unit": "kWh",
        "passed": loss_diff <= 0.0,
        "note": "Surface-integrated Elmer flux on walls, roof, window/infiltration patch and floor.",
    })

    # 4. Thermal damping
    checks.append({
        "check": "Diurnal thermal damping",
        "target": "Heat-storage mass must maintain or improve attenuation of the outdoor swing.",
        "before": round(cur_elmer.thermal_damping_ratio * 100.0, 1),
        "after": round(rec_elmer.thermal_damping_ratio * 100.0, 1),
        "delta": round((rec_elmer.thermal_damping_ratio - cur_elmer.thermal_damping_ratio) * 100.0, 1),
        "unit": "%",
        "passed": rec_elmer.thermal_damping_ratio >= cur_elmer.thermal_damping_ratio - 1e-6,
        "note": "Damping ratio = 1 - indoor diurnal range / outdoor diurnal range.",
    })

    # 5. Solver integrity
    integrity_ok = bool(
        cur_elmer.status == "completed" and rec_elmer.status == "completed"
        and cur_elmer.solver_metadata.mesh_nodes > 100
        and rec_elmer.solver_metadata.mesh_nodes > 100
        and len(cur_elmer.hourly_data) == len(cur_elmer.solver_metadata.vtu_files)
        and len(rec_elmer.hourly_data) == len(rec_elmer.solver_metadata.vtu_files)
    )
    checks.append({
        "check": "Elmer solver & output integrity",
        "target": "Both runs complete with 3D mesh, VTU nodal field for every reporting step and matching scalar probes.",
        "before": f"{cur_elmer.solver_metadata.mesh_nodes} nodes / {len(cur_elmer.hourly_data)} steps",
        "after": f"{rec_elmer.solver_metadata.mesh_nodes} nodes / {len(rec_elmer.hourly_data)} steps",
        "delta": None,
        "unit": "",
        "passed": integrity_ok,
        "note": "Mesh + VTU + scalars.dat cross-checked; reporting window = 3 spin-up days + 24 h.",
    })

    passed_count = sum(1 for c in checks if c["passed"])
    if integrity_ok and passed_count == len(checks):
        overall = "verified"
        verdict_text = "All verification checks passed against Elmer FEM before/after simulations."
    elif integrity_ok and passed_count >= len(checks) - 1:
        overall = "verified_with_notes"
        verdict_text = f"{passed_count}/{len(checks)} checks passed; review the flagged criterion before construction."
    else:
        overall = "requires_review"
        verdict_text = f"{passed_count}/{len(checks)} checks passed; the proposed design needs further tuning."
    return {
        "overall": overall,
        "verdict": verdict_text,
        "passed_count": passed_count,
        "total_checks": len(checks),
        "checks": checks,
        "comfort_before": cur_comfort,
        "comfort_after": rec_comfort,
    }


class FullAnalysisService:
    """Orchestrates baseline + modified Elmer runs, strategy and PDF report generation."""

    def __init__(self, thermal_service: Optional[ThermalSimulationService] = None, max_cache: int = 12):
        self.thermal = thermal_service or ThermalSimulationService()
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._cache_order: List[str] = []
        self._max_cache = max_cache

    # -- data loading -----------------------------------------------------
    @staticmethod
    def load_context(design: ShelterDesign, db: Optional[Session] = None, climate_override: Optional[Dict[str, Any]] = None) -> tuple[Dict[str, Any], Dict[str, Any]]:
        if db is not None:
            climate = climate_override or crud.get_climate_by_id(db, design.location_id)
            materials = crud.get_materials_dict(db)
            return climate or {}, materials or {}
        with SessionLocal() as s:
            climate = climate_override or crud.get_climate_by_id(s, design.location_id)
            materials = crud.get_materials_dict(s)
        return climate or {}, materials or {}

    # -- caching ----------------------------------------------------------
    def _store_cache(self, analysis_id: str, bundle: Dict[str, Any]) -> None:
        with self._lock:
            self._cache[analysis_id] = bundle
            self._cache_order.append(analysis_id)
            while len(self._cache_order) > self._max_cache:
                old = self._cache_order.pop(0)
                self._cache.pop(old, None)

    def get_cached(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._cache.get(analysis_id)

    # -- planning without simulation (fast) ------------------------------
    def build_plan(
        self,
        design: ShelterDesign,
        climate: Optional[Dict[str, Any]] = None,
        materials_catalog: Optional[Dict[str, Any]] = None,
        rooms: Optional[List[Dict[str, Any]]] = None,
        db: Optional[Session] = None,
    ) -> Dict[str, Any]:
        if climate is None or materials_catalog is None:
            climate_db, mats = self.load_context(design, db=db)
            climate = climate or climate_db
            materials_catalog = materials_catalog or mats
        plan = build_layout_plan(design, climate, materials_catalog, detected_rooms=rooms)
        plan["climate_id"] = climate.get("id")
        plan["climate_name"] = climate.get("name")
        plan["climate_source"] = {
            "data_type": climate.get("data_type"),
            "source_name": climate.get("source_name"),
            "source_reference": climate.get("source_reference"),
            "design_day": climate.get("design_day"),
            "latitude": climate.get("latitude"),
            "longitude": climate.get("longitude"),
            "altitude_m": climate.get("altitude_m"),
        }
        plan["materials_catalog_used"] = bool(materials_catalog)
        return plan

    # -- full analysis ----------------------------------------------------
    def run_full_analysis(
        self,
        design: ShelterDesign,
        rooms: Optional[List[Dict[str, Any]]] = None,
        climate_override: Optional[Dict[str, Any]] = None,
        run_baseline_if_available: bool = True,
    ) -> Dict[str, Any]:
        climate, mats = self.load_context(design, climate_override=climate_override)
        if not climate:
            raise ValueError(f"Climate data not found for location_id='{design.location_id}'.")
        plan = self.build_plan(design, climate=climate, materials_catalog=mats, rooms=rooms)
        modified_design = ShelterDesign(**plan["modified_design"])

        baseline_elmer = self.thermal.execute_simulation(
            ThermalSimulationRunRequest(design=design, simulation_type="transient")
        )
        modified_elmer = self.thermal.execute_simulation(
            ThermalSimulationRunRequest(design=modified_design, simulation_type="transient")
        )

        cur_legacy = _legacy(self.thermal, baseline_elmer)
        mod_legacy = _legacy(self.thermal, modified_elmer)
        profile = plan["climate_profile"]
        metrics = build_comparison_metrics(baseline_elmer, modified_elmer, cur_legacy, mod_legacy, profile)
        verification = build_verification(baseline_elmer, modified_elmer, profile)

        analysis_id = f"ana_{uuid.uuid4().hex[:12]}"
        bundle: Dict[str, Any] = {
            "analysis_id": analysis_id,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "design": design.model_dump(mode="json"),
            "climate": climate,
            "climate_profile": profile,
            "sun_analysis": plan["sun_analysis"],
            "material_strategy": plan["material_strategy"],
            "layout": {
                "footprint": plan["footprint"],
                "existing_rooms": plan["existing_rooms"],
                "proposed_rooms": plan["proposed_rooms"],
                "room_guidance": plan["room_guidance"],
                "modifications": plan["modifications"],
                "existing_room_count": plan["existing_room_count"],
                "proposed_room_count": plan["proposed_room_count"],
            },
            "modified_design": plan["modified_design"],
            "baseline": {
                "elmer_result": baseline_elmer.model_dump(mode="json"),
                "legacy_result": cur_legacy.model_dump(mode="json"),
            },
            "modified": {
                "elmer_result": modified_elmer.model_dump(mode="json"),
                "legacy_result": mod_legacy.model_dump(mode="json"),
            },
            "comparison": {
                "metrics": metrics,
                "architectural_reasoning": plan["material_strategy"]["actions"] + plan["modifications"],
            },
            "verification": verification,
            "engine": {
                "name": "Elmer FEM HeatSolve 3D transient",
                "solver_version": baseline_elmer.solver_metadata.solver_version,
                "mesh_nodes": baseline_elmer.solver_metadata.mesh_nodes,
                "mesh_elements": baseline_elmer.solver_metadata.mesh_elements,
                "spin_up_days": baseline_elmer.reporting_window.get("spin_up_days"),
                "reporting_window": baseline_elmer.reporting_window,
            },
        }
        self._store_cache(analysis_id, bundle)
        return bundle

    # -- PDF --------------------------------------------------------------
    def generate_pdf(self, design: ShelterDesign, rooms: Optional[List[Dict[str, Any]]] = None, analysis_id: Optional[str] = None) -> tuple[bytes, str]:
        from .report_pdf import build_five_page_report_pdf

        bundle = self.get_cached(analysis_id) if analysis_id else None
        if bundle is None:
            bundle = self.run_full_analysis(design, rooms=rooms)
        pdf_bytes = build_five_page_report_pdf(bundle)
        filename = f"AASHRAY_Report_{design.id}_{bundle['analysis_id']}.pdf"
        return pdf_bytes, filename
