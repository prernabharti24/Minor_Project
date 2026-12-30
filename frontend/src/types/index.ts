export interface AdvancedSettings {
  solar_absorptance_override?: number;
  internal_convection_coeff: number;
  external_convection_coeff: number;
  infiltration_rate_ach: number;
  internal_heat_gain_w: number;
  ground_coupling_factor: number;
  time_step_sec: number;
}

export interface ShelterDesign {
  id: string;
  name: string;
  user_id?: string;
  location_id: string;
  shelter_type: string;
  length_m: number;
  width_m: number;
  height_m: number;
  orientation_deg: number;
  wall_material_id: string;
  roof_material_id: string;
  insulation_id: string;
  window_count: number;
  window_width_m: number;
  window_height_m: number;
  glazing_id: string;
  advanced_settings: AdvancedSettings;
  floorplan_id?: string;
  status?: 'in_progress' | 'completed';
  redesigned_config?: any;
  last_active_step?: string;
  created_at?: string;
  updated_at?: string;
}

export interface User {
  id: string;
  email: string;
  name: string;
  role: string;
}

export interface ArchitectProfile extends User {
  total_projects: number;
  in_progress_projects: number;
  completed_projects: number;
  created_at?: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  user_id?: string;
  location_id: string;
  location_name?: string;
  region?: string;
  shelter_type: string;
  length_m: number;
  width_m: number;
  height_m: number;
  orientation_deg: number;
  wall_material_id: string;
  wall_material_name?: string;
  roof_material_id: string;
  roof_material_name?: string;
  insulation_id: string;
  insulation_name?: string;
  window_count: number;
  window_width_m: number;
  window_height_m: number;
  glazing_id: string;
  glazing_name?: string;
  advanced_settings?: AdvancedSettings;
  floorplan_id?: string;
  status: 'in_progress' | 'completed';
  redesigned_config?: any;
  last_active_step: string;
  created_at?: string;
  updated_at?: string;
  has_simulation?: boolean;
  mean_indoor_temp?: number;
  temp_at_2am?: number;
  peak_heat_loss_kw?: number;
  comfort_verdict?: string;
  simulation_id?: string;
}

export interface ProjectDetailResponse {
  project: ProjectSummary;
  design: ShelterDesign;
  latest_simulation?: SimulationResult | null;
  latest_thermal_simulation?: ThermalSimulationResult | null;
}

export interface SurfaceThermalPerformance {
  surface_id: string;
  name: string;
  area_m2: number;
  thickness_m: number;
  u_value_w_m2k: number;
  r_total_m2k_w: number;
  mean_exterior_temp_c: number;
  mean_interior_temp_c: number;
  min_exterior_temp_c: number;
  max_exterior_temp_c: number;
  heat_flux_w_m2: number;
  heat_transfer_w: number;
  heat_loss_percent: number;
  flux_method?: string;
  heat_transfer_direction?: string;
}

export interface MaterialThermalContribution {
  component: string;
  material_id: string;
  material_name: string;
  material_family?: string | null;
  thickness_m: number;
  conductivity_w_mk: number;
  density_kg_m3: number;
  specific_heat_j_kgk: number;
  thermal_resistance_m2k_w: number;
  thermal_capacitance_kj_k: number;
  verification_status: string;
}

export interface ElmerHourlyPoint {
  hour: number;
  time_label: string;
  time_sec?: number | null;
  outdoor_temp_c: number;
  sol_air_roof_c: number;
  indoor_temp_c: number;
  wall_ext_temp_c: number;
  wall_int_temp_c: number;
  roof_ext_temp_c: number;
  roof_int_temp_c: number;
  solar_irradiance_w_m2: number;
  relative_humidity_pct?: number | null;
  wind_speed_m_s: number;
  wind_direction_deg?: number | null;
  wall_heat_flux_w_m2: number;
  roof_heat_flux_w_m2: number;
  total_heat_loss_w: number;
  solar_gain_w: number;
  is_sunset: boolean;
  is_2am: boolean;
  is_sunrise: boolean;
}

export interface ElmerSolverMetadata {
  solver_executable: string;
  solver_version?: string | null;
  mesh_nodes: number;
  mesh_elements: number;
  mesh_boundary_elements: number;
  execution_time_sec: number;
  simulation_dir: string;
  vtu_files: string[];
  scalars_file?: string | null;
  solver_log_file?: string | null;
}

export interface DirectionalHeatFlow {
  element_id: string;
  label: string;
  area_m2: number;
  mean_exterior_temp_c: number;
  snapshot_exterior_temp_c?: number;
  heat_flux_w_m2: number;
  heat_transfer_w: number;
  heat_transfer_direction: 'outward_loss' | 'inward_gain' | string;
  snapshot_heat_flux_w_m2?: number;
  snapshot_heat_transfer_w?: number;
  snapshot_direction?: 'outward_loss' | 'inward_gain' | string;
  outward_normal: number[];
  source: string;
}

export interface ThermalSimulationResult {
  simulation_id: string;
  shelter_id: string;
  shelter_name: string;
  simulation_type: 'steady_state' | 'transient' | string;
  engine_used: string;
  status: string;
  mean_indoor_temp_c: number;
  min_indoor_temp_c: number;
  max_indoor_temp_c: number;
  initial_temp_c?: number | null;
  indoor_temp_at_2am_c: number;
  outdoor_temp_at_2am_c: number;
  mean_outdoor_temp_c: number;
  total_heat_loss_kwh: number;
  peak_heat_loss_kw: number;
  total_solar_gain_kwh: number;
  mean_wall_heat_flux_w_m2: number;
  mean_roof_heat_flux_w_m2: number;
  thermal_damping_ratio: number;
  thermal_lag_hours: number;
  comfort_verdict: string;
  surface_performance: SurfaceThermalPerformance[];
  material_performance: MaterialThermalContribution[];
  hourly_data: ElmerHourlyPoint[];
  surface_temperatures_3d: Record<string, number>;
  directional_heat_flows?: DirectionalHeatFlow[];
  nodal_temperature_range_c: {
    min_c?: number;
    max_c?: number;
    mean_c?: number;
    timestep_index?: number;
    time_sec?: number | null;
    time_label?: string;
    vtu_file?: string;
    node_count?: number;
    [key: string]: any;
  };
  timestep_metadata?: Record<string, any>;
  simulation_assumptions?: Record<string, any>;
  reporting_window?: {
    spin_up_days?: number;
    reporting_hours?: number;
    total_simulated_hours?: number;
    report_start_label?: string;
    report_end_label?: string;
    reporting_steps?: number;
    initial_temp_c?: number | null;
    [key: string]: any;
  };
  critical_points?: {
    coldest_indoor?: { value_c: number; hour: number; time_label: string; time_sec?: number | null };
    warmest_indoor?: { value_c: number; hour: number; time_label: string; time_sec?: number | null };
    coldest_outdoor?: { value_c: number; hour: number; time_label: string; time_sec?: number | null };
    peak_heat_loss?: { value_w: number; value_kw: number; hour: number; time_label: string; time_sec?: number | null };
    [key: string]: any;
  };
  solar_metadata?: {
    latitude?: number;
    longitude?: number;
    day_of_year?: number;
    sunrise_hour?: number;
    sunset_hour?: number;
    daylight_hours?: number;
    solar_noon_hour?: number;
    peak_altitude_deg?: number;
    noon_azimuth_deg?: number;
    orientation_deg?: number;
    facade_exposure?: { front: number; back: number; left: number; right: number };
    [key: string]: any;
  };
  weather_provenance: Record<string, any>;
  solver_metadata: ElmerSolverMetadata;
  design_suggestions: string[];
  analytical_check?: Record<string, any> | null;
}

export interface ThermalSimulationStatus {
  simulation_id: string;
  shelter_id: string;
  simulation_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_stage: string;
  error_message?: string | null;
  created_at?: string | null;
  completed_at?: string | null;
}

export interface ElmerHealthStatus {
  solver_path?: string | null;
  grid_path?: string | null;
  gui_path?: string | null;
  solver_available: boolean;
  grid_available: boolean;
  gui_available: boolean;
  solver_version?: string | null;
  error_message?: string | null;
}

export interface CreateProjectInput {
  name: string;
  location_id: string;
  shelter_type: string;
  length_m: number;
  width_m: number;
  height_m: number;
  orientation_deg?: number;
  wall_material_id?: string;
  roof_material_id?: string;
  insulation_id?: string;
  window_count?: number;
  window_width_m?: number;
  window_height_m?: number;
  glazing_id?: string;
  advanced_settings?: Partial<AdvancedSettings>;
  floorplan_id?: string;
  status?: 'in_progress' | 'completed';
}

export type WeatherDataType = 'live_weather' | 'historical_observations' | 'typical_meteorological';

export interface Climate {
  id: string;
  name: string;
  region: string;
  altitude_m: number;
  description: string;
  latitude: number;
  longitude?: number;
  design_day: string;
  hourly_outdoor_temp: number[];
  hourly_relative_humidity?: number[];
  hourly_solar_irradiance: number[];
  hourly_dni?: number[];
  hourly_dhi?: number[];
  hourly_wind_speed: number[];
  hourly_wind_direction?: number[];
  ground_temp: number;
  recommended_focus: string;
  data_type?: WeatherDataType;
  source_name?: string;
  source_reference?: string;
  observation_period?: string;
  verification_status?: 'verified' | 'unavailable';
}

export interface PropertyRecord {
  value: any;
  unit: string;
  source_name?: string | null;
  reference?: string | null;
  test_conditions?: string | null;
  verification_status: 'verified' | 'user_verified' | 'datasheet_uploaded' | 'unavailable';
  verified_by?: string | null;
  notes?: string | null;
}

export interface MaterialItem {
  id: string;
  name: string;
  category: string;
  material_type?: 'wall' | 'roof' | 'insulation' | 'glazing';
  material_family?: string;
  grade_variant?: string;
  moisture_level?: string;
  manufacturing_process?: string;
  is_local_earth: boolean;
  description: string;
  thickness_m?: number | null;
  conductivity_w_mk?: number | null;
  density_kg_m3?: number | null;
  specific_heat_j_kgk?: number | null;
  thermal_resistance_m2k_w?: number | null;
  solar_absorptance?: number | null;
  thermal_absorptance?: number | null;
  emissivity?: number | null;
  u_value_w_m2k?: number | null;
  u_reduction_factor?: number | null;
  u_value?: number | null;
  shgc?: number | null;
  thermal_mass_rating?: string | null;
  moisture_properties?: Record<string, any> | null;
  structural_strength?: Record<string, any> | null;
  durability_properties?: Record<string, any> | null;
  property_records?: Record<string, PropertyRecord> | null;
  verification_status?: 'verified' | 'partial' | 'pending_architect_verification' | 'unavailable';
  datasheet_filename?: string | null;
}

export interface MaterialsDB {
  wall_materials: MaterialItem[];
  roof_materials: MaterialItem[];
  insulation_materials: MaterialItem[];
  glazing_types: MaterialItem[];
}

export interface HourlyPoint {
  hour: number;
  time_label: string;
  outdoor_temp: number;
  indoor_temp: number;
  solar_irradiance: number;
  solar_gain_w: number;
  heat_loss_w: number;
  relative_humidity?: number | null;
  wind_speed?: number | null;
  wind_direction?: number | null;
  is_sunset: boolean;
  is_2am: boolean;
  is_sunrise: boolean;
}

export interface HeatLossBreakdown {
  roof_percent: number;
  roof_watts: number;
  walls_percent: number;
  walls_watts: number;
  windows_percent: number;
  windows_watts: number;
  ventilation_percent: number;
  ventilation_watts: number;
  ground_percent: number;
  ground_watts: number;
  dominant_path: string;
}

export interface SimulationResult {
  design_id: string;
  design_name: string;
  engine_used: string;
  is_reduced_order: boolean;
  transparency_disclaimer: string;
  mean_indoor_temp: number;
  min_indoor_temp: number;
  max_indoor_temp: number;
  temp_at_2am: number;
  outdoor_temp_at_2am: number;
  total_heat_loss_kwh: number;
  peak_heat_loss_kw: number;
  total_solar_gain_kwh: number;
  thermal_damping_ratio: number;
  thermal_lag_hours: number;
  comfort_verdict: string;
  hourly_data: HourlyPoint[];
  heat_loss_breakdown: HeatLossBreakdown;
  design_suggestions: string[];
  weather_provenance?: {
    location_id?: string;
    location_name?: string;
    latitude?: number;
    longitude?: number;
    altitude_m?: number;
    data_type?: WeatherDataType;
    source_name?: string;
    source_reference?: string;
    observation_period?: string;
    verification_status?: string;
  };
  material_provenance?: Record<string, any>;
}

export interface ComparisonMetric {
  metric: string;
  unit: string;
  current_value: number;
  recommended_value: number;
  difference: number;
  is_better: boolean;
  explanation: string;
}

export interface ComparisonResponse {
  current_design: ShelterDesign;
  recommended_design: ShelterDesign;
  current_result: SimulationResult;
  recommended_result: SimulationResult;
  current_elmer_result?: ThermalSimulationResult | null;
  recommended_elmer_result?: ThermalSimulationResult | null;
  metrics: ComparisonMetric[];
  architectural_reasoning: string[];
}

export interface DesignReport {
  title: string;
  generated_at: string;
  design: ShelterDesign;
  climate_info: Climate;
  simulation_result: SimulationResult;
  comparison?: ComparisonResponse;
  elmer_result?: ThermalSimulationResult | null;
  recommended_elmer_result?: ThermalSimulationResult | null;
  materials_summary: Record<string, string>;
  engineering_assumptions: string[];
  limitations: string[];
}

export interface DetectedAnnotation {
  text: string;
  box: number[][];
  value_m?: number;
  unit?: string;
  orientation?: string;
}

export interface FloorPlanAIRoom {
  name: string;
  role: string;
  approx_bbox_norm?: number[];
  evidence?: string;
}

export interface FloorPlanUnderstanding {
  building_type?: string;
  storeys?: number;
  summary?: string;
  rooms?: FloorPlanAIRoom[];
  entrances?: { location: string; facing: string }[];
  windows?: { count: number; locations: string[]; facade_notes?: string };
  features?: string[];
  text_found?: string[];
  orientation_notes?: string;
  uncertainties?: string[];
  confidence?: number;
  source?: string;
  parsed?: boolean;
}

export interface Yolo26Detection {
  class_name: string;
  confidence: number;
  bbox_px?: number[];
  bbox_norm?: number[];
  area_px?: number;
}

export interface Yolo26Result {
  available: boolean;
  skipped?: boolean;
  model?: string;
  weights?: string;
  device?: string;
  domain_trained?: boolean;
  counts?: Record<string, number>;
  detections?: Yolo26Detection[];
  conf_threshold?: number;
  elapsed_ms?: number;
  error?: string | null;
}

export interface QwenVLResult {
  available: boolean;
  status?: string;
  provider?: string;
  model?: string;
  understanding?: FloorPlanUnderstanding | null;
  raw_text?: string | null;
  elapsed_ms?: number;
  error?: string | null;
}

export interface FloorPlanAIBundle {
  enabled: boolean;
  mode?: string;
  yolo26?: Yolo26Result;
  qwen_vl?: QwenVLResult;
  understanding?: FloorPlanUnderstanding | null;
  understanding_source?: string;
  elapsed_ms?: number;
  error?: string | null;
}

export interface FloorPlanDetectedRoom {
  id?: string;
  role?: string;
  name?: string;
  source?: string;
  x_norm?: number;
  y_norm?: number;
  w_norm?: number;
  h_norm?: number;
  x_m?: number;
  y_m?: number;
  w_m?: number;
  h_m?: number;
  polygon_norm?: number[][];
  centroid_norm?: number[];
  area_fraction?: number;
  area_m2?: number | null;
  zone?: string;
  zone_note?: string;
  guidance?: string;
  vlm_role_hint?: string;
  vlm_name_hint?: string;
  vlm_iou?: number;
  role_auto_assigned?: boolean;
  /** "area_rank" (provisional) | "ocr_label" (read from printed room name) | "fallback_envelope" */
  role_source?: string;
  /** Raw OCR text of the printed room label when role_source is "ocr_label". */
  label_text?: string;
  label_confidence?: number;
  /** Envelope material summary applied to this room (from the property-scored strategy). */
  materials?: Record<string, MaterialSummary>;
  /** Sun exposure of the facade(s) this room touches. */
  sun_exposure?: {
    primary_side: string;
    primary_cardinal?: string | null;
    primary_azimuth_deg?: number | null;
    primary_sun_score?: number | null;
    exposed_sides?: Array<{
      side: string;
      cardinal?: string | null;
      azimuth_deg?: number | null;
      sun_score?: number | null;
    }>;
  };
  /** Property-based thermal rationale tied to this room's facade orientation. */
  material_rationale?: string;
}

export interface SavedRoomReviewResponse {
  status: string;
  floorplan_id: string;
  layout: Record<string, unknown>;
  rooms: FloorPlanDetectedRoom[];
}

export interface SunFacadeSide {
  azimuth_deg: number;
  cardinal: string;
  exposure: number;
}

export interface SunAnalysis {
  latitude: number;
  longitude: number;
  timezone_offset_hours?: number;
  day_of_year: number;
  sunrise_hour: number;
  sunset_hour: number;
  daylight_hours: number;
  solar_noon_hour: number;
  peak_altitude_deg: number;
  noon_azimuth_deg?: number;
  method?: string;
  orientation_deg: number;
  facade_exposure: Record<string, number>;
  facade_sides: Record<string, SunFacadeSide>;
  compass_exposure: Record<string, number>;
  best_cardinal: string;
  least_cardinal: string;
  best_side: string;
  least_side: string;
  preferred_side: string;
  buffer_side: string;
  recommended_orientation_deg: number;
  recommended_cardinal: string;
  recommendation_reason: string;
  window_advice: string;
  [key: string]: any;
}

export interface ClimateProfile {
  climate_class: 'cold' | 'hot' | 'temperate' | string;
  label: string;
  strategy: string;
  is_cold: boolean;
  is_hot: boolean;
  mean_outdoor_c: number;
  min_outdoor_c: number;
  max_outdoor_c: number;
  diurnal_swing_c: number;
  heating_degree_hours_c: number;
  cooling_degree_hours_c: number;
  design_day?: string;
  comfort_band_c?: number[];
}

export interface MaterialSummary {
  material_id: string;
  name: string;
  material_family?: string | null;
  thickness_m?: number | null;
  conductivity_w_mk?: number | null;
  density_kg_m3?: number | null;
  specific_heat_j_kgk?: number | null;
  r_value_m2k_w?: number | null;
  u_value_w_m2k?: number | null;
  shgc?: number | null;
  solar_absorptance?: number | null;
  thermal_absorptance?: number | null;
  source_name?: string | null;
  reference?: string | null;
  verification_status?: string;
  areal_heat_capacity_kj_m2k?: number | null;
  thermal_effusivity_j_m2k_s05?: number | null;
  thermal_diffusivity_mm2_s?: number | null;
  volumetric_heat_capacity_kj_m3k?: number | null;
}

export interface MaterialSelectionBasisLayer {
  existing_id?: string | null;
  existing_score?: number | null;
  selected_id?: string | null;
  selected_score?: number | null;
  kept_existing?: boolean;
  best_id?: string | null;
  best_score?: number | null;
  source?: string | null;
  candidates_evaluated?: number;
  weights?: Record<string, number>;
  score_components?: Record<string, number>;
}

export interface MaterialStrategy {
  strategy: string;
  strategy_name: string;
  climate_class: string;
  summary: string;
  principle?: string;
  actions: string[];
  finish_note?: string;
  solar_absorptance?: number;
  thermal_absorptance?: number;
  infiltration_rate_ach?: number;
  recommended: Record<string, MaterialSummary>;
  existing: Record<string, MaterialSummary>;
  selection_basis?: {
    method: string;
    description?: string;
    climate_class?: string;
    keep_existing_ratio?: number;
    layers: Record<string, MaterialSelectionBasisLayer>;
  };
  orientation?: {
    recommended_deg: number;
    recommended_cardinal: string;
    reason: string;
  };
}

export interface RoomGuidance {
  role: string;
  name: string;
  zone: string;
  guidance: string;
}

export interface LayoutPlan {
  design_id?: string;
  footprint: {
    length_m: number;
    width_m: number;
    area_m2: number;
    note?: string;
  };
  climate_profile: ClimateProfile;
  sun_analysis: SunAnalysis;
  material_strategy: MaterialStrategy;
  existing_rooms: FloorPlanDetectedRoom[];
  proposed_rooms: FloorPlanDetectedRoom[];
  existing_room_count: number;
  proposed_room_count: number;
  room_guidance: RoomGuidance[];
  modifications: string[];
  modified_design: ShelterDesign;
  climate_id?: string;
  climate_name?: string;
  climate_source?: Record<string, any>;
  materials_catalog_used?: boolean;
  rooms_source?: string;
}

export interface VerificationCheck {
  check: string;
  target: string;
  before: number | string;
  after: number | string;
  delta: number | null;
  unit: string;
  passed: boolean;
  note?: string;
}

export interface VerificationResult {
  overall: 'verified' | 'verified_with_notes' | 'requires_review' | string;
  verdict: string;
  passed_count: number;
  total_checks: number;
  checks: VerificationCheck[];
  comfort_before: Record<string, any>;
  comfort_after: Record<string, any>;
}

export interface FullAnalysisBundle {
  analysis_id: string;
  generated_at: string;
  design: ShelterDesign;
  climate: Climate;
  climate_profile: ClimateProfile;
  sun_analysis: SunAnalysis;
  material_strategy: MaterialStrategy;
  layout: {
    footprint: LayoutPlan['footprint'];
    existing_rooms: FloorPlanDetectedRoom[];
    proposed_rooms: FloorPlanDetectedRoom[];
    room_guidance: RoomGuidance[];
    modifications: string[];
    existing_room_count: number;
    proposed_room_count: number;
  };
  modified_design: ShelterDesign;
  baseline: {
    elmer_result: ThermalSimulationResult;
    legacy_result: SimulationResult;
  };
  modified: {
    elmer_result: ThermalSimulationResult;
    legacy_result: SimulationResult;
  };
  comparison: {
    metrics: ComparisonMetric[];
    architectural_reasoning: string[];
  };
  verification: VerificationResult;
  engine: {
    name: string;
    solver_version?: string | null;
    mesh_nodes: number;
    mesh_elements: number;
    spin_up_days?: number;
    reporting_window?: Record<string, any>;
  };
}

export interface SurrogateTargetEstimates {
  min_indoor_temp_c: number;
  max_indoor_temp_c: number;
  mean_indoor_temp_c: number;
  total_heat_loss_kwh: number;
  thermal_damping_ratio: number;
  comfortable_percent: number;
}

export interface HybridOptimizationStatus {
  available: boolean;
  model_name: string;
  model_dir?: string;
  metadata_path?: string;
  feature_count?: number;
  target_names?: string[];
  xgboost_installed: boolean;
  xgboost_version?: string | null;
  model_version?: string | null;
  trained_at?: string | null;
  n_samples?: number | null;
  n_features?: number | null;
  dataset?: Record<string, any> | null;
  training?: Record<string, any> | null;
  metrics?: {
    cv?: Record<string, { mae: number; rmse: number; r2: number; mae_pct_of_range?: number }>;
    cv_overall?: { mean_r2?: number; min_r2?: number; mean_mae_pct_of_range?: number };
    train?: Record<string, any>;
  } | null;
  top_features?: Array<{ feature: string; gain_share: number; weight_share?: number }>;
  label_source?: string | null;
  disclaimer: string;
  report_policy?: string;
  reason?: string | null;
}

export interface OptimizationDesignSummary {
  wall: { id: string; name: string };
  roof: { id: string; name: string };
  insulation: { id: string; name: string };
  glazing: { id: string; name: string };
  orientation_deg: number;
  orientation_cardinal: string;
  solar_absorptance: number | null;
  solar_absorptance_mode: 'override' | 'auto' | string;
  infiltration_rate_ach: number;
  window_count: number;
  window_area_m2: number;
  length_m: number;
  width_m: number;
  height_m: number;
}

export interface OptimizationCandidate {
  rank: number;
  candidate_id: string;
  title: string;
  kind: 'baseline' | 'recommended' | 'alternative' | string;
  palette_id: string;
  is_baseline: boolean;
  is_climate_recommended: boolean;
  changes: string[];
  design_summary: OptimizationDesignSummary;
  design: ShelterDesign;
  surrogate_estimate: SurrogateTargetEstimates;
  score: number;
  score_components: Record<string, number>;
  selected_for_elmer_verification: boolean;
  estimate_label: string;
}

export interface HybridOptimizationVerification {
  engine: string;
  status: string;
  verified_by_elmer: boolean;
  simulation_id: string;
  shelter_id: string;
  elapsed_sec: number;
  metrics: {
    min_indoor_temp_c: number;
    max_indoor_temp_c: number;
    mean_indoor_temp_c: number;
    total_heat_loss_kwh: number;
    peak_heat_loss_kw: number;
    total_solar_gain_kwh: number;
    thermal_damping_ratio: number;
    thermal_lag_hours: number;
    comfortable_percent: number;
    comfort_verdict: string;
  };
  surrogate_residuals: SurrogateTargetEstimates;
  surrogate_residual_note: string;
  solver_metadata?: {
    solver_version?: string | null;
    mesh_nodes?: number;
    mesh_elements?: number;
    execution_time_sec?: number;
    vtu_files?: number;
  };
  reporting_window?: Record<string, any>;
  verified_design: ShelterDesign;
  verified_design_summary: OptimizationDesignSummary;
  elmer_result: ThermalSimulationResult;
}

export interface HybridOptimizationResponse {
  optimization_id: string;
  generated_at: string;
  design: ShelterDesign;
  climate_id?: string | null;
  climate_name?: string | null;
  climate_profile: ClimateProfile;
  objective: {
    label: string;
    weights: Record<string, number>;
    directions: Record<string, 'higher' | 'lower' | string>;
    labels: Record<string, string>;
    normalisation: string;
    cold?: string;
    hot?: string;
    temperate?: string;
  };
  surrogate: {
    model: string;
    model_version?: string | null;
    trained_at?: string | null;
    n_samples?: number | null;
    xgboost_version?: string | null;
    cv_overall?: Record<string, any>;
    is_estimate: boolean;
    disclaimer: string;
  };
  screened_candidates: number;
  shortlist_size: number;
  screening_elapsed_ms: number;
  screening_elapsed_sec: number;
  baseline: OptimizationCandidate | null;
  shortlist: OptimizationCandidate[];
  selected_candidate_id: string;
  selected_title: string;
  verification: HybridOptimizationVerification | null;
  report_policy: string;
}

export interface FloorPlanPrintedDimensionAxis {
  axis: 'horizontal' | 'vertical' | string;
  value_m: number;
  label: string;
  confidence: number;
}

export interface FloorPlanPrintedDimensions {
  horizontal?: FloorPlanPrintedDimensionAxis | null;
  vertical?: FloorPlanPrintedDimensionAxis | null;
  labels?: FloorPlanPrintedDimensionAxis[];
  consistent?: boolean;
  conflict?: string | null;
  source?: string;
}

export interface FloorPlanAnalysisResponse {
  success: boolean;
  has_dimensions: boolean;
  length_m?: number;
  width_m?: number;
  pixel_length?: number;
  pixel_width?: number;
  /** Envelope span in pixels for the horizontal (frontage / length) side. */
  horizontal_px?: number;
  /** Envelope span in pixels for the vertical (depth / width) side. */
  vertical_px?: number;
  floorplan_id?: string;
  shelter_id?: string;
  detected_unit?: string;
  detected_scale?: string;
  /** "none" | "reference" | "scale_ratio" | "printed_labels" | "auto_estimate" */
  dimension_source?: string;
  /** True when dimensions are an automatic fallback estimate that needs verification. */
  needs_review?: boolean;
  /** Details of the labelled auto_estimate fallback (16 m² prior, aspect-ratio preserved). */
  auto_estimate?: {
    prior_area_m2: number;
    pixel_length: number;
    pixel_width: number;
    pixel_aspect_ratio: number;
    assumed_aspect_ratio: number;
    aspect_ratio_clamped: boolean;
    confidence: number;
    needs_review: boolean;
    reason?: string;
  } | null;
  /** Supported manual calibration bounds in metres: [1.5, 30]. */
  calibration_range_m?: number[];
  /** Render DPI: fixed 144 for PDFs; embedded print DPI for raster images (may be null). */
  embedded_dpi?: number | null;
  /** True when a drawing-scale ratio can be applied (PDF or raster with embedded DPI >= 150). */
  scale_ratio_supported?: boolean;
  printed_dimensions?: FloorPlanPrintedDimensions | null;
  ocr_available?: boolean;
  confidence: number;
  message: string;
  annotations: DetectedAnnotation[];
  preview_image: string;
  raw_preview_image: string;
  image_width: number;
  image_height: number;
  outer_box?: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  rooms?: FloorPlanDetectedRoom[];
  layout?: Record<string, unknown> | null;
  ai?: FloorPlanAIBundle | null;
  ai_preview_image?: string | null;
}

export interface FloorPlanRecord {
  id: string;
  shelter_id?: string;
  filename: string;
  calibrated_length_m?: number;
  calibrated_width_m?: number;
  ceiling_height_m?: number;
  user_corrected_length_m?: number;
  user_corrected_width_m?: number;
  user_corrected_height_m?: number;
  detection_status?: string;
  scale_ratio?: string;
  created_at?: string;
}
