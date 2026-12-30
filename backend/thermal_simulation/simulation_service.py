import json
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from .. import crud
from ..database import SessionLocal
from ..models import ShelterDesign
from .boundary_conditions import build_boundary_conditions
from .elmer_config import ElmerConfig, get_elmer_working_dir, require_elmer_config
from .elmer_service import run_elmer_solver
from .material_properties import resolve_shelter_materials
from .mesh_generator import generate_shelter_3d_mesh
from .result_parser import (
    compute_surface_heat_transfer_from_vtu,
    extract_probe_columns,
    extract_surface_temperatures_from_vtu,
    list_vtu_files,
    parse_elmer_scalars,
)
from .sif_generator import generate_shelter_3d_sif
from .solar_geometry import climate_sun_times, facade_solar_exposure, solar_position
from .simulation_models import (
    ElmerHourlyPoint,
    ElmerSolverMetadata,
    MaterialThermalContribution,
    SurfaceThermalPerformance,
    ThermalSimulationResult,
    ThermalSimulationRunRequest,
    ThermalSimulationStatusResponse,
)
from .validation import compute_analytical_1d_heat_flux, validate_elmer_temperatures, validate_simulation_inputs

SIMULATIONS_ROOT = get_elmer_working_dir()


class ThermalSimulationService:
    """
    Coordinates the complete Elmer FEM thermal simulation workflow:
    1. Input & config validation (ElmerSolver + ElmerGrid).
    2. Retrieve verified Open-Meteo / EPW climate & verified MySQL materials.
    3. Reconstruct 3D Shelter Finite Element Mesh via ElmerGrid.
    4. Generate .sif solver configuration (steady_state or transient).
    5. Execute ElmerSolver in isolated directory.
    6. Parse real .vtu and scalars.dat outputs.
    7. Persist metadata & results to MySQL thermal_simulations table.
    """

    def __init__(self):
        self.simulations_root = get_elmer_working_dir()
        os.makedirs(self.simulations_root, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def _set_job_state(
        self,
        sim_id: str,
        shelter_id: str,
        sim_type: str,
        status: str,
        stage: str,
        error: Optional[str] = None,
        result: Optional[ThermalSimulationResult] = None,
    ) -> None:
        with self._lock:
            entry = self._jobs.setdefault(
                sim_id,
                {
                    "simulation_id": sim_id,
                    "shelter_id": shelter_id,
                    "simulation_type": sim_type,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "completed_at": None,
                },
            )
            entry["status"] = status
            entry["progress_stage"] = stage
            entry["error_message"] = error
            if status in ("completed", "failed"):
                entry["completed_at"] = datetime.now(timezone.utc).isoformat()
            if result is not None:
                entry["result"] = result

    def create_queued_job(
        self,
        req: ThermalSimulationRunRequest,
        user_id: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> str:
        sim_id = f"elmer_{uuid.uuid4().hex[:12]}"
        self._set_job_state(sim_id, req.design.id, req.simulation_type, "queued", "Queued for Elmer FEM execution")
        if db is not None:
            crud.create_thermal_simulation_record(
                db,
                {
                    "simulation_id": sim_id,
                    "user_id": user_id or req.design.user_id,
                    "shelter_id": req.design.id,
                    "simulation_type": req.simulation_type,
                    "simulation_status": "queued",
                    "input_parameters": req.model_dump(exclude={"climate_override"}),
                },
            )
        return sim_id

    def get_job_status(self, sim_id: str, db: Optional[Session] = None) -> Optional[ThermalSimulationStatusResponse]:
        with self._lock:
            job = self._jobs.get(sim_id)
            if job:
                return ThermalSimulationStatusResponse(
                    simulation_id=sim_id,
                    shelter_id=job["shelter_id"],
                    simulation_type=job["simulation_type"],
                    status=job["status"],
                    progress_stage=job["progress_stage"],
                    error_message=job.get("error_message"),
                    created_at=job.get("created_at"),
                    completed_at=job.get("completed_at"),
                )
        if db is not None:
            rec = crud.get_thermal_simulation_by_id(db, sim_id)
            if rec:
                return ThermalSimulationStatusResponse(
                    simulation_id=rec.simulation_id,
                    shelter_id=rec.shelter_id,
                    simulation_type=rec.simulation_type,
                    status=rec.simulation_status,
                    progress_stage=rec.simulation_status.capitalize(),
                    created_at=str(rec.created_at) if rec.created_at else None,
                    completed_at=str(rec.completed_at) if rec.completed_at else None,
                )
        return None

    def get_job_result(self, sim_id: str, db: Optional[Session] = None) -> Optional[ThermalSimulationResult]:
        with self._lock:
            job = self._jobs.get(sim_id)
            if job and job.get("result") is not None:
                return job["result"]
        if db is not None:
            rec = crud.get_thermal_simulation_by_id(db, sim_id)
            if rec and rec.result_location and os.path.isfile(rec.result_location):
                with open(rec.result_location, "r", encoding="utf-8") as f:
                    return ThermalSimulationResult(**json.load(f))
        return None

    def run_background(self, sim_id: str, req: ThermalSimulationRunRequest, user_id: Optional[str] = None) -> None:
        try:
            with SessionLocal() as db:
                try:
                    self.execute_simulation(req, sim_id=sim_id, user_id=user_id, db=db)
                except Exception as exc:
                    self._set_job_state(sim_id, req.design.id, req.simulation_type, "failed", "Simulation failed", error=str(exc))
                    try:
                        crud.update_thermal_simulation_record(
                            db,
                            sim_id,
                            {
                                "simulation_status": "failed",
                                "completed_at": datetime.utcnow(),
                            },
                        )
                    except Exception:
                        pass
        except Exception as db_exc:
            self._set_job_state(
                sim_id,
                req.design.id,
                req.simulation_type,
                "failed",
                "Database error",
                error=f"MySQL database error: {db_exc}",
            )

    def execute_simulation(
        self,
        req: ThermalSimulationRunRequest,
        sim_id: Optional[str] = None,
        user_id: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> ThermalSimulationResult:
        cfg: ElmerConfig = require_elmer_config()
        design = req.design
        validate_simulation_inputs(design, req.simulation_type)

        sim_id = sim_id or f"elmer_{uuid.uuid4().hex[:12]}"
        sim_dir = os.path.join(self.simulations_root, sim_id)
        results_dir = os.path.join(sim_dir, "results")
        os.makedirs(results_dir, exist_ok=True)

        self._set_job_state(sim_id, design.id, req.simulation_type, "running", "Resolving verified weather & materials")
        if db is not None:
            existing = crud.get_thermal_simulation_by_id(db, sim_id)
            if not existing:
                crud.create_thermal_simulation_record(
                    db,
                    {
                        "simulation_id": sim_id,
                        "user_id": user_id or design.user_id,
                        "shelter_id": design.id,
                        "simulation_type": req.simulation_type,
                        "simulation_status": "running",
                        "input_parameters": req.model_dump(exclude={"climate_override"}),
                    },
                )
            else:
                crud.update_thermal_simulation_record(db, sim_id, {"simulation_status": "running"})

        # 1. Load Climate & Materials
        if req.climate_override:
            climate = req.climate_override
        elif db is not None:
            climate = crud.get_climate_by_id(db, design.location_id)
        else:
            with SessionLocal() as s:
                climate = crud.get_climate_by_id(s, design.location_id)

        if db is not None:
            materials_db = crud.get_materials_dict(db)
        else:
            with SessionLocal() as s:
                materials_db = crud.get_materials_dict(s)

        resolved_mats = resolve_shelter_materials(
            design=design,
            materials_db=materials_db,
            wall_thickness_override=req.wall_thickness_m,
            roof_thickness_override=req.roof_thickness_m,
            insulation_thickness_override=req.insulation_thickness_m,
            extra_wall_layers=req.extra_wall_layers,
            extra_roof_layers=req.extra_roof_layers,
        )

        # 2. Build 3D Shelter Finite Element Mesh via ElmerGrid
        self._set_job_state(sim_id, design.id, req.simulation_type, "running", "Generating 3D Finite Element Mesh (ElmerGrid)")
        has_insul = resolved_mats.insulation_id != "none" and len(resolved_mats.wall_layers) > 1
        d_insul = resolved_mats.wall_layers[1].thickness_m if has_insul else 0.0
        d_wall_struct = resolved_mats.wall_layers[0].thickness_m
        d_roof_struct = resolved_mats.roof_layers[0].thickness_m
        has_windows = design.window_count > 0

        mesh_info = generate_shelter_3d_mesh(
            work_dir=sim_dir,
            length_m=design.length_m,
            width_m=design.width_m,
            height_m=design.height_m,
            wall_thickness_m=d_wall_struct,
            roof_thickness_m=d_roof_struct,
            insulation_thickness_m=d_insul,
            floor_thickness_m=resolved_mats.floor_layer.thickness_m,
            has_windows=has_windows,
            mesh_name="shelter_mesh",
            config=cfg,
        )

        # 3. Build Boundary Conditions from Open-Meteo / EPW climate
        # Transient runs simulate `spin_up_days` full weather cycles before the
        # reporting window so the result no longer depends on the initial guess.
        is_transient = req.simulation_type == "transient"
        spin_up_days = int(req.spin_up_days) if is_transient else 0
        report_hours = int(req.duration_hours) if is_transient else 24
        total_hours = spin_up_days * 24 + report_hours if is_transient else 24

        self._set_job_state(sim_id, design.id, req.simulation_type, "running", "Generating ElmerSolver .sif & boundary conditions")
        bc_series = build_boundary_conditions(
            design=design,
            climate=climate,
            resolved_mats=resolved_mats,
            window_mesh_area_m2=mesh_info.window_mesh_area_m2,
            indoor_air_volume_m3=mesh_info.indoor_air_volume_m3,
            duration_hours=total_hours,
        )

        daily_outdoor_mean = sum(bc_series.outdoor_temp_c[:24]) / 24.0
        t_init = (
            float(req.initial_temp_c)
            if req.initial_temp_c is not None
            else round(daily_outdoor_mean, 2)
        )
        if is_transient:
            steps = max(1, int(round(total_hours * 3600.0 / req.time_step_sec)))
        else:
            steps = 1

        generate_shelter_3d_sif(
            work_dir=sim_dir,
            mesh_info=mesh_info,
            resolved_mats=resolved_mats,
            bc_series=bc_series,
            simulation_type=req.simulation_type,
            steady_state_hour=req.steady_state_hour,
            timestep_size_sec=req.time_step_sec,
            timestep_intervals=steps,
            initial_temp_c=t_init,
            ground_coupling_factor=design.advanced_settings.ground_coupling_factor,
            has_windows=has_windows,
            sif_filename="shelter.sif",
            results_dir="results",
        )

        # 4. Execute ElmerSolver
        self._set_job_state(sim_id, design.id, req.simulation_type, "running", "Executing ElmerSolver (Heat Equation FEM)")
        exec_res = run_elmer_solver("shelter.sif", work_dir=sim_dir, config=cfg, timeout_sec=180)

        # 5. Parse Actual Elmer Outputs (scalars.dat + VTU XML)
        self._set_job_state(sim_id, design.id, req.simulation_type, "running", "Parsing Elmer VTU & scalar results")
        scalars = parse_elmer_scalars(results_dir)
        probes = extract_probe_columns(scalars)
        vtu_files = list_vtu_files(results_dir)
        if not vtu_files:
            raise RuntimeError("ElmerSolver finished without generating VTU output files.")
        vtu_paths = [os.path.join(results_dir, vf) for vf in vtu_files]
        probe_times = probes.get("time") or []

        # Restrict transient analysis to the reporting window at the end of the
        # run.  With spin_up_days > 0 the solver outputs states at
        # t = ts, 2*ts, ...; the first state of the reporting day (00:00 local
        # clock) is the final step of the spin-up period.
        report_step_count = max(1, int(round(report_hours * 3600.0 / req.time_step_sec))) if is_transient else 1
        report_start_index = 0
        report_end_index = len(vtu_paths)
        if is_transient:
            if len(probe_times) != len(vtu_paths) or len(probe_times) == 0:
                raise RuntimeError(
                    f"Timestep mismatch: Elmer produced {len(vtu_paths)} VTU files and {len(probe_times)} scalar rows."
                )
            if spin_up_days > 0:
                report_start_index = max(0, int(round(spin_up_days * 24 * 3600.0 / req.time_step_sec)) - 1)
                report_end_index = report_start_index + report_step_count
                if report_end_index > len(vtu_paths):
                    raise RuntimeError(
                        f"Reporting window [{report_start_index}, {report_end_index}) exceeds Elmer output rows ({len(vtu_paths)})."
                    )
            else:
                report_start_index = 0
                report_end_index = len(vtu_paths)
            report_vtu_paths = vtu_paths[report_start_index:report_end_index]
            report_probes: Dict[str, List[float]] = {}
            for key, series in probes.items():
                if isinstance(series, list) and len(series) == len(vtu_paths):
                    report_probes[key] = series[report_start_index:report_end_index]
                else:
                    report_probes[key] = series
            report_probe_times = report_probes.get("time") or []
            if spin_up_days > 0:
                step_weights: Optional[List[float]] = [float(req.time_step_sec)] * len(report_vtu_paths)
            else:
                step_weights = []
                for idx, t_sec in enumerate(report_probe_times):
                    dt = t_sec if idx == 0 else max(1.0, t_sec - report_probe_times[idx - 1])
                    step_weights.append(dt)
        else:
            report_vtu_paths = vtu_paths
            report_probes = probes
            step_weights = None

        vtu_surface_data = compute_surface_heat_transfer_from_vtu(
            mesh_dir=mesh_info.mesh_dir,
            vtu_paths=report_vtu_paths,
            step_weights=step_weights,
        )
        last_vtu = vtu_surface_data["last_vtu"]
        validate_elmer_temperatures(last_vtu.temperatures, "3D shelter VTU temperatures")

        y_roof_top = resolved_mats.floor_layer.thickness_m + design.height_m + d_insul + d_roof_struct
        surface_temps_3d = extract_surface_temperatures_from_vtu(
            vtu=last_vtu,
            length_m=design.length_m,
            width_m=design.width_m,
            y_roof_top=y_roof_top,
            d_wall_total=d_wall_struct + d_insul,
            d_floor=resolved_mats.floor_layer.thickness_m,
        )

        # 6. Build Structured Thermal Metrics & Hourly Series from Elmer Results
        report_vtu_files = [os.path.basename(p) for p in report_vtu_paths]
        result = self._assemble_result(
            sim_id=sim_id,
            req=req,
            climate=climate,
            resolved_mats=resolved_mats,
            bc_series=bc_series,
            probes=report_probes,
            last_vtu=last_vtu,
            vtu_surface_data=vtu_surface_data,
            surface_temps_3d=surface_temps_3d,
            mesh_info=mesh_info,
            exec_res=exec_res,
            vtu_files=report_vtu_files,
            sim_dir=sim_dir,
            cfg=cfg,
            spin_up_days=spin_up_days,
            report_hours=report_hours,
            total_hours=total_hours,
            report_step_count=len(report_vtu_paths),
            report_start_index=report_start_index,
            initial_temp_c=t_init,
        )

        result_json_path = os.path.join(sim_dir, "elmer_result.json")
        with open(result_json_path, "w", encoding="utf-8") as rf:
            json.dump(result.model_dump(), rf, indent=2)

        if db is not None:
            crud.update_thermal_simulation_record(
                db,
                sim_id,
                {
                    "simulation_status": "completed",
                    "weather_conditions": {
                        "location_id": climate.get("id"),
                        "location_name": climate.get("name"),
                        "data_type": climate.get("data_type"),
                        "source_name": climate.get("source_name"),
                        "observation_period": climate.get("observation_period"),
                    },
                    "material_configuration": {
                        "wall": [l.__dict__ for l in resolved_mats.wall_layers],
                        "roof": [l.__dict__ for l in resolved_mats.roof_layers],
                        "glazing": resolved_mats.glazing_name,
                        "insulation": resolved_mats.insulation_name,
                    },
                    "result_location": result_json_path,
                    "solver_log_location": exec_res.log_path,
                    "completed_at": datetime.utcnow(),
                },
            )

        self._set_job_state(sim_id, design.id, req.simulation_type, "completed", "Completed", result=result)
        return result

    @staticmethod
    def _interp_series(times_sec: List[float], values: List[float], target_t: float) -> float:
        if not times_sec or not values or len(times_sec) != len(values):
            raise ValueError("Boundary condition time series is missing or misaligned.")
        if target_t <= times_sec[0]:
            return float(values[0])
        if target_t >= times_sec[-1]:
            return float(values[-1])
        for i in range(len(times_sec) - 1):
            t0, t1 = times_sec[i], times_sec[i + 1]
            if t0 <= target_t <= t1:
                if abs(t1 - t0) <= 1e-9:
                    return float(values[i])
                alpha = (target_t - t0) / (t1 - t0)
                return float(values[i] + alpha * (values[i + 1] - values[i]))
        return float(values[-1])

    @staticmethod
    def _phase_lag_hours(in_temps: List[float], out_temps: List[float], step_hours: float) -> float:
        """Circular cross-correlation lag (hours) of indoor temperature relative to outdoor temperature.

        Uses the full periodic reporting day so the estimate is independent of which hour
        happens to be the warmest.  Positive values mean the indoor peak follows the outdoor
        peak (thermal mass phase lag).  Returns 0.0 when either series is flat or the
        correlation peak is too weak to be meaningful.
        """
        n = len(in_temps)
        if n < 4 or step_hours <= 0.0:
            return 0.0
        in_mean = sum(in_temps) / n
        out_mean = sum(out_temps) / n
        in_dev = [v - in_mean for v in in_temps]
        out_dev = [v - out_mean for v in out_temps]
        in_var = sum(v * v for v in in_dev)
        out_var = sum(v * v for v in out_dev)
        if in_var <= 1e-6 or out_var <= 1e-6:
            return 0.0
        denom = math.sqrt(in_var * out_var)
        best_lag = 0
        best_corr = -2.0
        for lag in range(n):
            s = 0.0
            for i in range(n):
                s += in_dev[i] * out_dev[(i - lag) % n]
            corr = s / denom
            if corr > best_corr + 1e-9:
                best_corr = corr
                best_lag = lag
        if best_corr <= 0.05:
            return 0.0
        return float(best_lag) * step_hours

    def _assemble_result(
        self,
        *,
        sim_id: str,
        req: ThermalSimulationRunRequest,
        climate: Dict[str, Any],
        resolved_mats: Any,
        bc_series: Any,
        probes: Dict[str, List[float]],
        last_vtu: Any,
        vtu_surface_data: Dict[str, Any],
        surface_temps_3d: Dict[str, float],
        mesh_info: Any,
        exec_res: Any,
        vtu_files: List[str],
        sim_dir: str,
        cfg: ElmerConfig,
        spin_up_days: int = 0,
        report_hours: int = 24,
        total_hours: int = 24,
        report_step_count: int = 24,
        report_start_index: int = 0,
        initial_temp_c: Optional[float] = None,
    ) -> ThermalSimulationResult:
        design = req.design
        is_transient = req.simulation_type == "transient"
        L, W, H = design.length_m, design.width_m, design.height_m
        area_roof_geom = L * W
        area_win_geom = design.window_count * design.window_width_m * design.window_height_m
        area_walls_geom = max(1.0, 2.0 * (L + W) * H - area_win_geom)

        h_in = design.advanced_settings.internal_convection_coeff
        h_out_mean = sum(bc_series.h_out_w_m2k[:24]) / 24.0
        r_wall_cond = sum(l.r_value for l in resolved_mats.wall_layers)
        r_roof_cond = sum(l.r_value for l in resolved_mats.roof_layers)
        r_wall_tot = r_wall_cond + (1.0 / h_in) + (1.0 / h_out_mean)
        r_roof_tot = r_roof_cond + (1.0 / h_in) + (1.0 / h_out_mean)
        u_wall = 1.0 / r_wall_tot
        u_roof = 1.0 / r_roof_tot
        u_win = resolved_mats.glazing_u_value if design.window_count > 0 else 0.0
        u_floor = 0.8 * design.advanced_settings.ground_coupling_factor

        indoor_series = probes.get("indoor_temp")
        if not indoor_series:
            raise RuntimeError("Elmer scalars.dat is missing indoor probe temperature series.")

        surf_map = vtu_surface_data["surfaces"]
        ts_series = vtu_surface_data["timestep_series"]
        n_vtu = len(ts_series["net_envelope_transfer_w"])
        n_rows = len(indoor_series)

        if req.simulation_type == "transient":
            probe_times = probes.get("time")
            if not probe_times or len(probe_times) != n_rows:
                raise RuntimeError("Elmer scalars.dat is missing 'Time' column aligned with probe rows.")
            if n_vtu != n_rows:
                raise RuntimeError(
                    f"Timestep mismatch between VTU files ({n_vtu}) and scalars.dat rows ({n_rows})."
                )
        else:
            probe_times = [float((req.steady_state_hour % 24) * 3600)]

        solar_meta = climate_sun_times(climate)
        sunrise_hour = float(solar_meta["sunrise_hour"])
        sunset_hour = float(solar_meta["sunset_hour"])
        daylight_hours = float(solar_meta.get("daylight_hours", 0.0))
        lat_c = float(climate.get("latitude", 28.6))
        lon_c = float(climate.get("longitude", 77.2))
        tz_c = float(climate.get("timezone_offset_hours", 5.5))
        doy_c = int(solar_meta["day_of_year"])
        if daylight_hours > 0.0:
            noon_hours = (sunrise_hour + daylight_hours / 2.0) % 24.0
            noon_pos = solar_position(lat_c, lon_c, doy_c, noon_hours, tz_c)
            solar_meta["solar_noon_hour"] = round(noon_hours, 3)
            solar_meta["peak_altitude_deg"] = noon_pos["altitude_deg"]
            solar_meta["noon_azimuth_deg"] = noon_pos["azimuth_deg"]
        else:
            solar_meta["solar_noon_hour"] = 12.0
            solar_meta["peak_altitude_deg"] = 0.0
            solar_meta["noon_azimuth_deg"] = 0.0
        solar_meta["facade_exposure"] = facade_solar_exposure(climate, design.orientation_deg, doy_c)
        solar_meta["orientation_deg"] = design.orientation_deg

        def _near_hour(hour_float: float, target: float, window: float) -> bool:
            diff = abs(((hour_float - target + 12.0) % 24.0) - 12.0)
            return diff <= window

        hourly_points: List[ElmerHourlyPoint] = []
        total_loss_wh = 0.0
        total_solar_wh = 0.0

        if req.simulation_type == "steady_state":
            h = req.steady_state_hour % 24
            t_sec = float(h * 3600)
            t_in = indoor_series[-1]
            t_out = bc_series.outdoor_temp_c[h]
            q_net_w = ts_series["net_envelope_transfer_w"][-1]
            # Use the exact window-transmitted solar power injected into the solver.
            q_sol_w = max(0.0, float(bc_series.solar_gain_w[h]))
            total_loss_wh = max(0.0, q_net_w) * 24.0
            total_solar_wh = q_sol_w * 24.0

            hourly_points.append(
                ElmerHourlyPoint(
                    hour=h,
                    time_label=f"{h:02d}:00",
                    time_sec=t_sec,
                    outdoor_temp_c=round(t_out, 2),
                    sol_air_roof_c=round(bc_series.sol_air_roof_c[h], 2),
                    indoor_temp_c=round(t_in, 2),
                    wall_ext_temp_c=round(ts_series["walls_ext_temp_c"][-1], 2),
                    wall_int_temp_c=round(ts_series["walls_int_temp_c"][-1], 2),
                    roof_ext_temp_c=round(ts_series["roof_ext_temp_c"][-1], 2),
                    roof_int_temp_c=round(ts_series["roof_int_temp_c"][-1], 2),
                    solar_irradiance_w_m2=round(bc_series.solar_irradiance_w_m2[h], 1),
                    relative_humidity_pct=bc_series.relative_humidity_pct[h],
                    wind_speed_m_s=bc_series.wind_speed_m_s[h],
                    wind_direction_deg=bc_series.wind_direction_deg[h],
                    wall_heat_flux_w_m2=round(ts_series["walls_flux_w_m2"][-1], 2),
                    roof_heat_flux_w_m2=round(ts_series["roof_flux_w_m2"][-1], 2),
                    total_heat_loss_w=round(q_net_w, 1),
                    solar_gain_w=round(q_sol_w, 1),
                    is_sunset=_near_hour(float(h), sunset_hour, 0.5),
                    is_2am=(h == 2),
                    is_sunrise=_near_hour(float(h), sunrise_hour, 0.5),
                )
            )
        else:
            step_hours_nominal = req.time_step_sec / 3600.0
            for idx in range(n_rows):
                t_sec = float(probe_times[idx])
                if spin_up_days > 0:
                    # The state at T0 represents the interval [T0, T0 + dt).
                    step_hours = step_hours_nominal
                else:
                    dt_sec = t_sec if idx == 0 else max(1.0, t_sec - float(probe_times[idx - 1]))
                    step_hours = dt_sec / 3600.0

                total_minutes = int(round(t_sec / 60.0))
                tod_minutes = total_minutes % 1440
                hh = tod_minutes // 60
                mm = tod_minutes % 60
                # Legacy single-day runs (no spin-up) traditionally label midnight as 24:00.
                if spin_up_days == 0 and idx == n_rows - 1 and idx > 0 and mm == 0 and hh == 0:
                    hh = 24
                time_label = f"{hh:02d}:{mm:02d}"
                hour_val = hh % 24
                hour_float = (t_sec / 3600.0) % 24.0

                t_in = indoor_series[idx]
                t_out = self._interp_series(bc_series.times_sec, bc_series.outdoor_temp_c, t_sec)
                sol_air_roof = self._interp_series(bc_series.times_sec, bc_series.sol_air_roof_c, t_sec)
                ghi = self._interp_series(bc_series.times_sec, bc_series.solar_irradiance_w_m2, t_sec)
                rh = self._interp_series(bc_series.times_sec, bc_series.relative_humidity_pct, t_sec)
                wind_spd = self._interp_series(bc_series.times_sec, bc_series.wind_speed_m_s, t_sec)
                wind_dir = self._interp_series(bc_series.times_sec, bc_series.wind_direction_deg, t_sec)

                q_net_w = ts_series["net_envelope_transfer_w"][idx]
                # Report the solar power that was actually injected through the
                # window boundary (same directional series used in the .sif body force).
                q_sol_w = max(0.0, self._interp_series(bc_series.times_sec, bc_series.solar_gain_w, t_sec))
                total_loss_wh += max(0.0, q_net_w) * step_hours
                total_solar_wh += q_sol_w * step_hours

                hourly_points.append(
                    ElmerHourlyPoint(
                        hour=hour_val,
                        time_label=time_label,
                        time_sec=round(t_sec, 1),
                        outdoor_temp_c=round(t_out, 2),
                        sol_air_roof_c=round(sol_air_roof, 2),
                        indoor_temp_c=round(t_in, 2),
                        wall_ext_temp_c=round(ts_series["walls_ext_temp_c"][idx], 2),
                        wall_int_temp_c=round(ts_series["walls_int_temp_c"][idx], 2),
                        roof_ext_temp_c=round(ts_series["roof_ext_temp_c"][idx], 2),
                        roof_int_temp_c=round(ts_series["roof_int_temp_c"][idx], 2),
                        solar_irradiance_w_m2=round(ghi, 1),
                        relative_humidity_pct=round(rh, 1),
                        wind_speed_m_s=round(wind_spd, 2),
                        wind_direction_deg=round(wind_dir, 1),
                        wall_heat_flux_w_m2=round(ts_series["walls_flux_w_m2"][idx], 2),
                        roof_heat_flux_w_m2=round(ts_series["roof_flux_w_m2"][idx], 2),
                        total_heat_loss_w=round(q_net_w, 1),
                        solar_gain_w=round(q_sol_w, 1),
                        is_sunset=_near_hour(hour_float, sunset_hour, max(0.25, step_hours / 2.0)),
                        is_2am=(hh % 24 == 2 and mm == 0),
                        is_sunrise=_near_hour(hour_float, sunrise_hour, max(0.25, step_hours / 2.0)),
                    )
                )

        in_temps = [p.indoor_temp_c for p in hourly_points]
        out_temps = [p.outdoor_temp_c for p in hourly_points]
        mean_in = sum(in_temps) / len(in_temps)
        min_in = min(in_temps)
        max_in = max(in_temps)
        mean_out = sum(out_temps) / len(out_temps)
        p_2am = next((p for p in hourly_points if p.is_2am), None)
        if p_2am is None:
            if is_transient:
                p_2am = min(hourly_points, key=lambda p: min(abs(p.hour - 2), 24 - abs(p.hour - 2)))
            else:
                p_2am = hourly_points[0]

        coldest_in_pt = min(hourly_points, key=lambda p: p.indoor_temp_c)
        warmest_in_pt = max(hourly_points, key=lambda p: p.indoor_temp_c)
        coldest_out_pt = min(hourly_points, key=lambda p: p.outdoor_temp_c)
        peak_loss_pt = max(hourly_points, key=lambda p: p.total_heat_loss_w)
        critical_points = {
            "coldest_indoor": {
                "value_c": coldest_in_pt.indoor_temp_c,
                "hour": coldest_in_pt.hour,
                "time_label": coldest_in_pt.time_label,
                "time_sec": coldest_in_pt.time_sec,
            },
            "warmest_indoor": {
                "value_c": warmest_in_pt.indoor_temp_c,
                "hour": warmest_in_pt.hour,
                "time_label": warmest_in_pt.time_label,
                "time_sec": warmest_in_pt.time_sec,
            },
            "coldest_outdoor": {
                "value_c": coldest_out_pt.outdoor_temp_c,
                "hour": coldest_out_pt.hour,
                "time_label": coldest_out_pt.time_label,
                "time_sec": coldest_out_pt.time_sec,
            },
            "peak_heat_loss": {
                "value_w": peak_loss_pt.total_heat_loss_w,
                "value_kw": round(peak_loss_pt.total_heat_loss_w / 1000.0, 3),
                "hour": peak_loss_pt.hour,
                "time_label": peak_loss_pt.time_label,
                "time_sec": peak_loss_pt.time_sec,
            },
        }

        delta_in = max_in - min_in
        delta_out = max(out_temps) - min(out_temps)
        if is_transient and len(hourly_points) > 1 and delta_out > 0.1:
            damping = max(0.0, min(0.95, 1.0 - (delta_in / delta_out)))
        else:
            damping = 0.0

        if is_transient and len(hourly_points) > 1:
            sample_step_hours = max(1.0, report_hours * 3600.0 / len(hourly_points)) / 3600.0
            lag_h = self._phase_lag_hours(in_temps, out_temps, sample_step_hours)
        else:
            lag_h = 0.0

        # Surface-integrated heat flux & transfer from Elmer VTU FluxSolver (Q = integral(q . n) dA)
        walls_vtu = surf_map["walls_envelope"]
        roof_vtu = surf_map["roof_deck"]
        win_vtu = surf_map["windows_glazing"]
        floor_vtu = surf_map["floor_ground"]

        mean_wall_flux = walls_vtu["heat_flux_w_m2"]
        mean_roof_flux = roof_vtu["heat_flux_w_m2"]

        surface_perf = [
            SurfaceThermalPerformance(
                surface_id="walls_envelope",
                name="Exterior Walls (N/S/E/W)",
                area_m2=walls_vtu["area_m2"],
                thickness_m=round(resolved_mats.wall_total_thickness, 4),
                u_value_w_m2k=round(u_wall, 3),
                r_total_m2k_w=round(r_wall_tot, 4),
                mean_exterior_temp_c=walls_vtu["mean_exterior_temp_c"],
                mean_interior_temp_c=walls_vtu["mean_interior_temp_c"],
                min_exterior_temp_c=walls_vtu["min_exterior_temp_c"],
                max_exterior_temp_c=walls_vtu["max_exterior_temp_c"],
                heat_flux_w_m2=walls_vtu["heat_flux_w_m2"],
                heat_transfer_w=walls_vtu["heat_transfer_w"],
                heat_loss_percent=walls_vtu["heat_loss_percent"],
                flux_method=walls_vtu["flux_method"],
                heat_transfer_direction=walls_vtu["heat_transfer_direction"],
            ),
            SurfaceThermalPerformance(
                surface_id="roof_deck",
                name="Roof Assembly",
                area_m2=roof_vtu["area_m2"],
                thickness_m=round(resolved_mats.roof_total_thickness, 4),
                u_value_w_m2k=round(u_roof, 3),
                r_total_m2k_w=round(r_roof_tot, 4),
                mean_exterior_temp_c=roof_vtu["mean_exterior_temp_c"],
                mean_interior_temp_c=roof_vtu["mean_interior_temp_c"],
                min_exterior_temp_c=roof_vtu["min_exterior_temp_c"],
                max_exterior_temp_c=roof_vtu["max_exterior_temp_c"],
                heat_flux_w_m2=roof_vtu["heat_flux_w_m2"],
                heat_transfer_w=roof_vtu["heat_transfer_w"],
                heat_loss_percent=roof_vtu["heat_loss_percent"],
                flux_method=roof_vtu["flux_method"],
                heat_transfer_direction=roof_vtu["heat_transfer_direction"],
            ),
            SurfaceThermalPerformance(
                surface_id="windows_glazing",
                name=(
                    f"Windows & Infiltration ({design.window_count}x {resolved_mats.glazing_name})"
                    if design.window_count > 0
                    else "Air Infiltration Boundary Patch (No Windows)"
                ),
                area_m2=win_vtu["area_m2"],
                thickness_m=0.02 if design.window_count > 0 else round(resolved_mats.wall_total_thickness, 4),
                u_value_w_m2k=round(u_win, 3),
                r_total_m2k_w=round(1.0 / u_win, 4) if u_win > 0.0 else 0.0,
                mean_exterior_temp_c=win_vtu["mean_exterior_temp_c"],
                mean_interior_temp_c=win_vtu["mean_interior_temp_c"],
                min_exterior_temp_c=win_vtu["min_exterior_temp_c"],
                max_exterior_temp_c=win_vtu["max_exterior_temp_c"],
                heat_flux_w_m2=win_vtu["heat_flux_w_m2"],
                heat_transfer_w=win_vtu["heat_transfer_w"],
                heat_loss_percent=win_vtu["heat_loss_percent"],
                flux_method=win_vtu["flux_method"],
                heat_transfer_direction=win_vtu["heat_transfer_direction"],
            ),
            SurfaceThermalPerformance(
                surface_id="floor_ground",
                name="Floor Slab & Ground Coupling",
                area_m2=floor_vtu["area_m2"],
                thickness_m=resolved_mats.floor_layer.thickness_m,
                u_value_w_m2k=round(u_floor, 3),
                r_total_m2k_w=round(1.0 / max(0.1, u_floor), 4),
                mean_exterior_temp_c=floor_vtu["mean_exterior_temp_c"],
                mean_interior_temp_c=floor_vtu["mean_interior_temp_c"],
                min_exterior_temp_c=floor_vtu["min_exterior_temp_c"],
                max_exterior_temp_c=floor_vtu["max_exterior_temp_c"],
                heat_flux_w_m2=floor_vtu["heat_flux_w_m2"],
                heat_transfer_w=floor_vtu["heat_transfer_w"],
                heat_loss_percent=floor_vtu["heat_loss_percent"],
                flux_method=floor_vtu["flux_method"],
                heat_transfer_direction=floor_vtu["heat_transfer_direction"],
            ),
        ]

        mat_perf: List[MaterialThermalContribution] = []
        for idx, wl in enumerate(resolved_mats.wall_layers):
            cap_kj = (area_walls_geom * wl.thickness_m * wl.density_kg_m3 * wl.specific_heat_j_kgk) / 1000.0
            mat_perf.append(
                MaterialThermalContribution(
                    component=f"Wall Layer {idx + 1}",
                    material_id=wl.material_id,
                    material_name=wl.name,
                    material_family=wl.material_family,
                    thickness_m=wl.thickness_m,
                    conductivity_w_mk=wl.conductivity_w_mk,
                    density_kg_m3=wl.density_kg_m3,
                    specific_heat_j_kgk=wl.specific_heat_j_kgk,
                    thermal_resistance_m2k_w=round(wl.r_value, 4),
                    thermal_capacitance_kj_k=round(cap_kj, 1),
                    verification_status=wl.verification_status,
                )
            )
        for idx, rl in enumerate(resolved_mats.roof_layers):
            cap_kj = (area_roof_geom * rl.thickness_m * rl.density_kg_m3 * rl.specific_heat_j_kgk) / 1000.0
            mat_perf.append(
                MaterialThermalContribution(
                    component=f"Roof Layer {idx + 1}",
                    material_id=rl.material_id,
                    material_name=rl.name,
                    material_family=rl.material_family,
                    thickness_m=rl.thickness_m,
                    conductivity_w_mk=rl.conductivity_w_mk,
                    density_kg_m3=rl.density_kg_m3,
                    specific_heat_j_kgk=rl.specific_heat_j_kgk,
                    thermal_resistance_m2k_w=round(rl.r_value, 4),
                    thermal_capacitance_kj_k=round(cap_kj, 1),
                    verification_status=rl.verification_status,
                )
            )

        if min_in < 10.0:
            verdict = "Severe Cold Discomfort — Elmer FEM indicates sub-10°C indoor temperatures; add envelope insulation & airtightness."
        elif min_in < 16.0:
            verdict = "Moderately Cool — Envelope mass dampens swings, but nighttime heat retention can be improved."
        elif max_in > 32.0:
            verdict = "Overheating Risk — High solar/ambient heat load; increase shading and thermal mass lag."
        else:
            verdict = "Thermally Comfortable — Indoor air remains within acceptable comfort bounds."

        suggestions: List[str] = []
        if surface_perf[1].heat_loss_percent >= 30.0:
            suggestions.append(f"Roof drives {surface_perf[1].heat_loss_percent}% of envelope heat transfer (U={u_roof:.2f} W/m²K): add or thicken roof thermal insulation.")
        if surface_perf[0].heat_loss_percent >= 30.0:
            suggestions.append(f"Walls drive {surface_perf[0].heat_loss_percent}% of envelope heat transfer (U={u_wall:.2f} W/m²K): increase wall thickness or use lower-k earth/insulated masonry.")
        if resolved_mats.glazing_id == "single_clear" and area_win_geom > 0:
            suggestions.append("Single glazing has U=5.7 W/m²K: upgrade to Double Glazed Low-E Argon IGU (U=1.6 W/m²K).")
        if not suggestions:
            suggestions.append("Envelope thermal resistance and capacitance are well balanced for this climate.")

        analytical_wall = compute_analytical_1d_heat_flux(
            resolved_mats.wall_layers,
            t_exterior_c=mean_out,
            t_interior_c=mean_in,
            h_exterior_w_m2k=h_out_mean,
            h_interior_w_m2k=h_in,
        )

        last_point = hourly_points[-1]
        first_point = hourly_points[0]
        reporting_window = {
            "spin_up_days": spin_up_days,
            "reporting_hours": report_hours,
            "total_simulated_hours": total_hours,
            "time_step_sec": req.time_step_sec if is_transient else None,
            "reporting_steps": len(hourly_points),
            "report_start_time_sec": first_point.time_sec,
            "report_end_time_sec": last_point.time_sec,
            "report_start_label": first_point.time_label,
            "report_end_label": last_point.time_label,
            "initial_temp_c": round(float(initial_temp_c), 2) if initial_temp_c is not None else None,
            "weather_cycle_hours": 24,
            "note": (
                f"{spin_up_days} full 24 h weather cycle(s) simulated before the reporting window; "
                "all reported metrics, hourly series and critical points are taken from the reporting window only."
                if spin_up_days > 0
                else "Single-day run without spin-up; reporting window starts at the beginning of the simulation."
            ),
        }
        nodal_range = {
            "min_c": round(min(last_vtu.temperatures), 2),
            "max_c": round(max(last_vtu.temperatures), 2),
            "mean_c": round(sum(last_vtu.temperatures) / len(last_vtu.temperatures), 2),
            "timestep_index": len(vtu_files),
            "reporting_step_index": len(hourly_points),
            "time_sec": last_point.time_sec,
            "time_label": last_point.time_label,
            "vtu_file": vtu_files[-1],
            "node_count": len(last_vtu.temperatures),
        }
        timestep_meta = {
            "simulation_type": req.simulation_type,
            "time_step_sec": req.time_step_sec if req.simulation_type == "transient" else None,
            "duration_hours": report_hours if req.simulation_type == "transient" else None,
            "spin_up_days": spin_up_days,
            "total_simulated_hours": total_hours if req.simulation_type == "transient" else None,
            "total_timesteps": len(hourly_points),
            "start_time_sec": first_point.time_sec,
            "end_time_sec": last_point.time_sec,
            "start_time_label": first_point.time_label,
            "end_time_label": last_point.time_label,
            "nodal_snapshot_vtu_file": vtu_files[-1],
            "nodal_snapshot_time_label": last_point.time_label,
            "nodal_snapshot_time_sec": last_point.time_sec,
            "flux_integration_method": "boundary_surface_integral_q_dot_n",
        }

        return ThermalSimulationResult(
            simulation_id=sim_id,
            shelter_id=design.id,
            shelter_name=design.name,
            simulation_type=req.simulation_type,
            engine_used="Elmer FEM Heat Equation Solver (HeatSolve)",
            status="completed",
            mean_indoor_temp_c=round(mean_in, 2),
            min_indoor_temp_c=round(min_in, 2),
            max_indoor_temp_c=round(max_in, 2),
            initial_temp_c=reporting_window["initial_temp_c"],
            indoor_temp_at_2am_c=round(p_2am.indoor_temp_c, 2),
            outdoor_temp_at_2am_c=round(p_2am.outdoor_temp_c, 2),
            mean_outdoor_temp_c=round(mean_out, 2),
            total_heat_loss_kwh=round(total_loss_wh / 1000.0, 2),
            peak_heat_loss_kw=round(max(0.0, max(p.total_heat_loss_w for p in hourly_points)) / 1000.0, 2),
            total_solar_gain_kwh=round(total_solar_wh / 1000.0, 2),
            mean_wall_heat_flux_w_m2=round(mean_wall_flux, 2),
            mean_roof_heat_flux_w_m2=round(mean_roof_flux, 2),
            thermal_damping_ratio=round(damping, 3),
            thermal_lag_hours=round(lag_h, 1),
            comfort_verdict=verdict,
            surface_performance=surface_perf,
            material_performance=mat_perf,
            hourly_data=hourly_points,
            surface_temperatures_3d=surface_temps_3d,
            directional_heat_flows=vtu_surface_data.get("directional_heat_flows", []),
            nodal_temperature_range_c=nodal_range,
            timestep_metadata=timestep_meta,
            reporting_window=reporting_window,
            critical_points=critical_points,
            solar_metadata=solar_meta,
            simulation_assumptions={
                "initial_temp_c": reporting_window["initial_temp_c"],
                "reporting_window": reporting_window,
                "directly_simulated_fields": [
                    "3D nodal temperature field T(x,y,z,t) from ElmerSolver HeatSolve",
                    "3D heat flux vector q = -k*grad(T) from ElmerSolver FluxSolver",
                    "Surface-integrated heat transfer Q = integral(q . n) dA and mean surface flux per envelope element",
                    "Transient indoor air, wall, and roof probe temperatures from SaveScalars (scalars.dat)",
                ],
                "post_processed_estimates": [
                    "1D steady-state analytical wall U-value and thermal resistance check",
                    "Transmitted window passive solar gain total (SHGC * GHI * glazing area)",
                    "Diurnal thermal damping ratio and peak-to-peak phase lag hours",
                ],
                "spatial_zoning": "Single-zone 3D indoor air cavity (Body 6) coupled to exterior walls, roof, insulation, floor plinth, and window/infiltration patch; room-level subdivision is not modeled in the 3D mesh.",
                "units": {
                    "temperature": "degC",
                    "heat_flux": "W/m2",
                    "heat_transfer": "W",
                    "energy": "kWh",
                    "conductivity": "W/(m*K)",
                    "density": "kg/m3",
                    "specific_heat": "J/(kg*K)",
                },
                "sign_convention": "Positive heat_flux_w_m2 / heat_transfer_w indicates outward_loss; negative indicates inward_gain.",
            },
            weather_provenance={
                "location_id": climate.get("id"),
                "location_name": climate.get("name"),
                "latitude": climate.get("latitude"),
                "longitude": climate.get("longitude"),
                "altitude_m": climate.get("altitude_m"),
                "data_type": climate.get("data_type", "typical_meteorological"),
                "source_name": climate.get("source_name"),
                "source_reference": climate.get("source_reference"),
                "observation_period": climate.get("observation_period") or climate.get("design_day"),
            },
            solver_metadata=ElmerSolverMetadata(
                solver_executable=cfg.solver_path or "ElmerSolver",
                solver_version=cfg.solver_version,
                mesh_nodes=mesh_info.nodes,
                mesh_elements=mesh_info.elements,
                mesh_boundary_elements=mesh_info.boundary_elements,
                execution_time_sec=exec_res.duration_sec,
                simulation_dir=sim_dir,
                vtu_files=vtu_files,
                scalars_file=os.path.join(sim_dir, "results", "scalars.dat"),
                solver_log_file=exec_res.log_path,
            ),
            design_suggestions=suggestions,
            analytical_check=analytical_wall,
        )

    def to_comparison_simulation_result(self, res: ThermalSimulationResult):
        from ..models import HeatLossBreakdown, HourlyPoint, SimulationResult

        walls_surf = next((s for s in res.surface_performance if s.surface_id == "walls_envelope"), None)
        roof_surf = next((s for s in res.surface_performance if s.surface_id == "roof_deck"), None)
        win_surf = next((s for s in res.surface_performance if s.surface_id == "windows_glazing"), None)
        floor_surf = next((s for s in res.surface_performance if s.surface_id == "floor_ground"), None)

        w_pct = walls_surf.heat_loss_percent if walls_surf else 0.0
        r_pct = roof_surf.heat_loss_percent if roof_surf else 0.0
        # The window boundary patch carries both glazing conduction and the
        # scheduled air-infiltration conductance in Elmer, so infiltration heat
        # transfer is already included in `windows_percent`.  Do not invent a
        # separate residual ventilation share.
        win_pct = win_surf.heat_loss_percent if win_surf else 0.0
        g_pct = floor_surf.heat_loss_percent if floor_surf else 0.0
        v_pct = 0.0

        candidates = [
            ("Roof", r_pct),
            ("Walls", w_pct),
            ("Windows", win_pct),
            ("Ground", g_pct),
        ]
        dom_name, dom_val = max(candidates, key=lambda x: x[1])

        return SimulationResult(
            design_id=res.shelter_id,
            design_name=res.shelter_name,
            engine_used=res.engine_used,
            is_reduced_order=False,
            transparency_disclaimer="Calculated via Elmer FEM HeatSolve finite element thermal simulation.",
            mean_indoor_temp=round(res.mean_indoor_temp_c, 1),
            min_indoor_temp=round(res.min_indoor_temp_c, 1),
            max_indoor_temp=round(res.max_indoor_temp_c, 1),
            temp_at_2am=round(res.indoor_temp_at_2am_c, 1),
            outdoor_temp_at_2am=round(res.outdoor_temp_at_2am_c, 1),
            total_heat_loss_kwh=round(res.total_heat_loss_kwh, 2),
            peak_heat_loss_kw=round(res.peak_heat_loss_kw, 2),
            total_solar_gain_kwh=round(res.total_solar_gain_kwh, 2),
            thermal_damping_ratio=round(res.thermal_damping_ratio, 2),
            thermal_lag_hours=round(res.thermal_lag_hours, 1),
            comfort_verdict=res.comfort_verdict,
            hourly_data=[
                HourlyPoint(
                    hour=p.hour,
                    time_label=p.time_label,
                    outdoor_temp=p.outdoor_temp_c,
                    indoor_temp=p.indoor_temp_c,
                    solar_irradiance=p.solar_irradiance_w_m2,
                    solar_gain_w=p.solar_gain_w,
                    heat_loss_w=p.total_heat_loss_w,
                    relative_humidity=p.relative_humidity_pct,
                    wind_speed=p.wind_speed_m_s,
                    wind_direction=p.wind_direction_deg,
                    is_sunset=p.is_sunset,
                    is_2am=p.is_2am,
                    is_sunrise=p.is_sunrise,
                )
                for p in res.hourly_data
            ],
            heat_loss_breakdown=HeatLossBreakdown(
                roof_percent=r_pct,
                roof_watts=roof_surf.heat_transfer_w if roof_surf else 0.0,
                walls_percent=w_pct,
                walls_watts=walls_surf.heat_transfer_w if walls_surf else 0.0,
                windows_percent=win_pct,
                windows_watts=win_surf.heat_transfer_w if win_surf else 0.0,
                ventilation_percent=v_pct,
                ventilation_watts=0.0,
                ground_percent=g_pct,
                ground_watts=floor_surf.heat_transfer_w if floor_surf else 0.0,
                dominant_path=f"{dom_name} ({dom_val}%)",
            ),
            design_suggestions=res.design_suggestions,
            weather_provenance=res.weather_provenance,
        )

    def generate_elmer_recommendation(self, current_design: ShelterDesign, db: Optional[Session] = None):
        from ..models import ComparisonMetric, ComparisonResponse

        climate = (
            crud.get_climate_by_id(db, current_design.location_id)
            if db is not None
            else None
        )
        if climate is None:
            with SessionLocal() as s:
                climate = crud.get_climate_by_id(s, current_design.location_id)

        cur_elmer = self.execute_simulation(
            ThermalSimulationRunRequest(design=current_design, simulation_type="transient"),
            db=db,
        )
        cur_legacy = self.to_comparison_simulation_result(cur_elmer)

        rec_dict = current_design.model_dump()
        rec_dict["id"] = f"{current_design.id}_optimized"
        rec_dict["name"] = f"AASHRAY Elmer-Optimized Design ({current_design.shelter_type})"
        adv = rec_dict.setdefault("advanced_settings", {})
        adv["infiltration_rate_ach"] = min(0.6, float(adv.get("infiltration_rate_ach", 1.0)))

        hourly_t = (climate or {}).get("hourly_outdoor_temp", [])
        mean_out = (sum(hourly_t) / len(hourly_t)) if hourly_t else 10.0
        min_out = min(hourly_t) if hourly_t else 0.0
        is_cold = (
            current_design.location_id in ["ladakh", "dras", "shillong"]
            or str((climate or {}).get("design_day", "")).lower().find("winter") >= 0
            or mean_out < 16.0
            or min_out < 8.0
        )

        reasons: List[str] = []
        if is_cold:
            if rec_dict["wall_material_id"] in ["red_brick", "concrete_block", "local_stone", "rcc_wall_m25", "cseb_blocks"]:
                rec_dict["wall_material_id"] = "adobe_mud"
                reasons.append("Replaced high-conductivity masonry with 300 mm Sun-Dried Adobe Mud brick (k=0.52 W/mK) for higher thermal resistance and capacitance.")
            if rec_dict["roof_material_id"] in ["rcc_concrete", "rcc_concrete_m25", "rcc_m30_dense", "cgi_sheet"]:
                rec_dict["roof_material_id"] = "mud_straw_timber"
                reasons.append("Upgraded roof to Mud-Plastered Poplar Timber & Straw assembly (R=0.43 m²K/W) to cut overhead conductive heat loss.")
            if rec_dict["insulation_id"] == "none":
                rec_dict["insulation_id"] = "xps_100"
                reasons.append("Added 100 mm XPS insulation lining (R=3.45 m²K/W) to walls and roof to reduce envelope heat loss.")
            if rec_dict["glazing_id"] != "double_low_e":
                rec_dict["glazing_id"] = "double_low_e"
                reasons.append("Upgraded fenestration to Double Glazed Low-E Argon IGU (U=1.6 W/m²K) to retain heat at night.")
            rec_dict["orientation_deg"] = 180.0
            reasons.append("Oriented the window facade due South (180°) for maximum winter passive solar gain.")
            adv["solar_absorptance_override"] = max(0.78, float(adv.get("solar_absorptance_override") or 0.0)) if adv.get("solar_absorptance_override") is not None else 0.78
            reasons.append("Specified dark solar-absorbing exterior finish (α≈0.78) to harvest low-angle winter sun on walls and roof.")
            reasons.append("Tightened air infiltration to 0.6 ACH to limit cold draughts.")
        else:
            if rec_dict["wall_material_id"] in ["red_brick", "concrete_block", "local_stone", "rcc_wall_m25", "cseb_blocks", "sandstone_masonry"]:
                rec_dict["wall_material_id"] = "adobe_mud"
                reasons.append("Replaced high-conductivity masonry with 300 mm Sun-Dried Adobe Mud brick for thermal mass and lower daytime heat transmission.")
            if rec_dict["roof_material_id"] in ["rcc_concrete", "rcc_concrete_m25", "rcc_m30_dense", "cgi_sheet"]:
                rec_dict["roof_material_id"] = "mud_straw_timber"
                reasons.append("Upgraded roof to Mud-Plastered Poplar Timber & Straw assembly (R=0.43 m²K/W) with a light reflective top coat.")
            if rec_dict["insulation_id"] in ["none", "straw_woodwool"]:
                rec_dict["insulation_id"] = "xps_100"
                reasons.append("Added 100 mm XPS insulation lining (R=3.45 m²K/W) to curb conductive heat gain from the hot exterior.")
            if rec_dict["glazing_id"] != "double_low_e":
                rec_dict["glazing_id"] = "double_low_e"
                reasons.append("Upgraded fenestration to Double Glazed Low-E Argon IGU (U=1.6 W/m²K, SHGC=0.55) to cut solar heat gain.")
            rec_dict["orientation_deg"] = 0.0
            reasons.append("Turned the window facade to North (0°) to avoid direct solar exposure from the east, south and west.")
            adv["solar_absorptance_override"] = min(0.35, float(adv.get("solar_absorptance_override") or 1.0)) if adv.get("solar_absorptance_override") is not None else 0.35
            reasons.append("Specified a white lime-wash / reflective exterior finish (α≈0.35) to reject desert solar radiation.")
            reasons.append("Tightened air infiltration to 0.6 ACH to limit hot dusty air ingress.")

        rec_design = ShelterDesign(**rec_dict)
        rec_elmer = self.execute_simulation(
            ThermalSimulationRunRequest(design=rec_design, simulation_type="transient"),
            db=None,
        )
        rec_legacy = self.to_comparison_simulation_result(rec_elmer)

        cur_cold_pt = cur_elmer.critical_points.get("coldest_indoor", {})
        rec_cold_pt = rec_elmer.critical_points.get("coldest_indoor", {})
        cur_warm_pt = cur_elmer.critical_points.get("warmest_indoor", {})
        rec_warm_pt = rec_elmer.critical_points.get("warmest_indoor", {})

        cold_cur = cur_elmer.min_indoor_temp_c
        cold_rec = rec_elmer.min_indoor_temp_c
        warm_cur = cur_elmer.max_indoor_temp_c
        warm_rec = rec_elmer.max_indoor_temp_c
        temp_diff = round(cold_rec - cold_cur, 2)
        warm_diff = round(warm_rec - warm_cur, 2)
        loss_diff = round(rec_legacy.total_heat_loss_kwh - cur_legacy.total_heat_loss_kwh, 2)
        solar_diff = round(rec_legacy.total_solar_gain_kwh - cur_legacy.total_solar_gain_kwh, 2)

        metrics = [
            ComparisonMetric(
                metric=f"Coldest Indoor Temp ({cur_cold_pt.get('time_label', 'critical hour')})",
                unit="°C",
                current_value=round(cold_cur, 2),
                recommended_value=round(cold_rec, 2),
                difference=temp_diff,
                is_better=(temp_diff > 0 if is_cold else temp_diff < 0),
                explanation=(
                    f"Minimum outdoor - design-hour indoor air temperature from the reporting-day Elmer FEM series; "
                    f"critical hour shifts to {rec_cold_pt.get('time_label', 'n/a')} after the retrofit."
                ),
            ),
            ComparisonMetric(
                metric=f"Warmest Indoor Temp ({cur_warm_pt.get('time_label', 'peak hour')})",
                unit="°C",
                current_value=round(warm_cur, 2),
                recommended_value=round(warm_rec, 2),
                difference=warm_diff,
                is_better=(warm_diff > 0 if is_cold else warm_diff < 0),
                explanation="Maximum reporting-day indoor air temperature from Elmer FEM HeatSolve.",
            ),
            ComparisonMetric(
                metric="Outward Envelope Heat Loss (24 h)",
                unit="kWh",
                current_value=cur_legacy.total_heat_loss_kwh,
                recommended_value=rec_legacy.total_heat_loss_kwh,
                difference=loss_diff,
                is_better=(loss_diff < 0),
                explanation="Time-integrated outward conductive & infiltration heat transfer over the reporting day from Elmer VTU flux surfaces.",
            ),
            ComparisonMetric(
                metric="Passive Solar Gain (24 h)",
                unit="kWh",
                current_value=cur_legacy.total_solar_gain_kwh,
                recommended_value=rec_legacy.total_solar_gain_kwh,
                difference=solar_diff,
                is_better=(solar_diff > 0 if is_cold else solar_diff < 0),
                explanation="Window-transmitted solar heat actually injected into the Elmer indoor-air body force (SHGC × facade incidence).",
            ),
            ComparisonMetric(
                metric="Thermal Damping Ratio",
                unit="%",
                current_value=round(cur_legacy.thermal_damping_ratio * 100, 1),
                recommended_value=round(rec_legacy.thermal_damping_ratio * 100, 1),
                difference=round((rec_legacy.thermal_damping_ratio - cur_legacy.thermal_damping_ratio) * 100, 1),
                is_better=(rec_legacy.thermal_damping_ratio >= cur_legacy.thermal_damping_ratio),
                explanation="Attenuation of outdoor diurnal swings via FEM thermal mass (1 - indoor swing / outdoor swing).",
            ),
        ]

        return ComparisonResponse(
            current_design=current_design,
            recommended_design=rec_design,
            current_result=cur_legacy,
            recommended_result=rec_legacy,
            current_elmer_result=cur_elmer.model_dump(mode="json"),
            recommended_elmer_result=rec_elmer.model_dump(mode="json"),
            metrics=metrics,
            architectural_reasoning=reasons,
        )

    def generate_elmer_report(self, design: ShelterDesign, db: Optional[Session] = None):
        from ..models import DesignReport

        climate = (
            crud.get_climate_by_id(db, design.location_id)
            if db is not None
            else None
        )
        if climate is None:
            with SessionLocal() as s:
                climate = crud.get_climate_by_id(s, design.location_id)

        comp = self.generate_elmer_recommendation(design, db=db)
        return DesignReport(
            title=f"AASHRAY Elmer FEM Thermal Performance Dossier — {design.name}",
            generated_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            design=design,
            climate_info=climate or {},
            simulation_result=comp.current_result,
            comparison=comp,
            elmer_result=comp.current_elmer_result,
            recommended_elmer_result=comp.recommended_elmer_result,
            materials_summary={
                "wall": design.wall_material_id,
                "roof": design.roof_material_id,
                "insulation": design.insulation_id,
                "glazing": design.glazing_id,
            },
            engineering_assumptions=[
                "3D Finite Element Method (ElmerSolver HeatSolve) solving rho*Cp*dT/dt = div(k*grad(T)) + Q across conforming hexahedral mesh generated by ElmerGrid.",
                "Time-dependent Sol-Air exterior boundary temperatures and McAdams wind-modulated external convection coefficients.",
                "Verified construction material thermal conductivities, densities, and specific heat capacities from AASHRAY engineering database.",
            ],
            limitations=[
                "Simplified rectangular 3D shelter geometry with lumped window/infiltration patch representation on primary facade.",
                "Internal air modeled as well-mixed conductive/capacitive cavity without full Navier-Stokes CFD buoyancy stratification.",
            ],
        )
