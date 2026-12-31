import React, { createContext, useContext, useState, useEffect, useRef } from 'react';
import type {
  ShelterDesign,
  SimulationResult,
  ThermalSimulationResult,
  ThermalSimulationStatus,
  ElmerHealthStatus,
  ComparisonResponse,
  Climate,
  MaterialsDB,
  User,
  ArchitectProfile,
  ProjectSummary,
  ProjectDetailResponse,
  CreateProjectInput,
  LayoutPlan,
  FullAnalysisBundle,
  FloorPlanDetectedRoom
} from '../types';
import {
  DEFAULT_SHELTER,
  DEFAULT_CLIMATES,
  DEFAULT_MATERIALS,
  fetchClimates,
  fetchMaterials,
  checkElmerHealthApi,
  runThermalSimulationApi,
  getThermalSimulationStatusApi,
  getThermalSimulationResultsApi,
  fetchRecommendationApi,
  fetchFloorplanApi,
  fetchLayoutPlanApi,
  runFullAnalysisApi,
  downloadAnalysisReportPdfApi,
  triggerBlobDownload,
  getAuthToken,
  setAuthToken,
  fetchCurrentUserApi,
  fetchProjectByIdApi,
  createArchitectProjectApi,
  updateArchitectProjectApi
} from '../services/api';

function designSignature(d: ShelterDesign): string {
  const adv = d.advanced_settings || ({} as Partial<ShelterDesign['advanced_settings']>);
  return JSON.stringify([
    d.location_id,
    d.shelter_type,
    d.length_m,
    d.width_m,
    d.height_m,
    d.orientation_deg,
    d.wall_material_id,
    d.roof_material_id,
    d.insulation_id,
    d.window_count,
    d.window_width_m,
    d.window_height_m,
    d.glazing_id,
    // Canonical defaults: the backend echoes back every field (e.g. `solar_absorptance_override: null`),
    // so compare a fixed field list instead of the raw object to avoid false "stale" flags.
    [
      adv.solar_absorptance_override ?? null,
      adv.internal_convection_coeff ?? 8,
      adv.external_convection_coeff ?? 22,
      adv.infiltration_rate_ach ?? 1,
      adv.internal_heat_gain_w ?? 150,
      adv.ground_coupling_factor ?? 0.7,
      adv.time_step_sec ?? 3600
    ]
  ]);
}

function roomsSignature(rooms: FloorPlanDetectedRoom[] | null | undefined): string {
  if (!rooms || rooms.length === 0) return 'none';
  const r3 = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 1000) / 1000 : '');
  return rooms
    .map(r =>
      [
        r.id ?? '',
        r.role ?? '',
        r.name ?? '',
        r.x_m != null ? r3(r.x_m) : r3(r.x_norm),
        r.y_m != null ? r3(r.y_m) : r3(r.y_norm),
        r.w_m != null ? r3(r.w_m) : r3(r.w_norm),
        r.h_m != null ? r3(r.h_m) : r3(r.h_norm)
      ].join(':')
    )
    .join('|');
}

export interface RunThermalOptions {
  simulationType?: 'steady_state' | 'transient';
  wallThicknessM?: number;
  roofThicknessM?: number;
  insulationThicknessM?: number;
  initialTempC?: number;
  steadyStateHour?: number;
  runInBackground?: boolean;
}

function thermalToLegacySummary(res: ThermalSimulationResult): SimulationResult {
  const wallsSurf = res.surface_performance.find(s => s.surface_id === 'walls_envelope');
  const roofSurf = res.surface_performance.find(s => s.surface_id === 'roof_deck');
  const winSurf = res.surface_performance.find(s => s.surface_id === 'windows_glazing');
  const floorSurf = res.surface_performance.find(s => s.surface_id === 'floor_ground');

  const wPct = wallsSurf?.heat_loss_percent ?? 0;
  const rPct = roofSurf?.heat_loss_percent ?? 0;
  const winPct = winSurf?.heat_loss_percent ?? 0;
  const gPct = floorSurf?.heat_loss_percent ?? 0;
  // Infiltration is part of the window boundary patch in the Elmer model.
  const vPct = 0;
  const candidates = [
    { name: 'Roof', val: rPct },
    { name: 'Walls', val: wPct },
    { name: 'Windows', val: winPct },
    { name: 'Ground', val: gPct },
  ];
  const dom = candidates.reduce((a, b) => (b.val > a.val ? b : a), candidates[0]);

  return {
    design_id: res.shelter_id,
    design_name: res.shelter_name,
    engine_used: res.engine_used,
    is_reduced_order: false,
    transparency_disclaimer: `Calculated by Elmer FEM (${res.solver_metadata.solver_version || 'ElmerSolver'}) on ${res.solver_metadata.mesh_elements} 3D hexahedral elements.`,
    mean_indoor_temp: res.mean_indoor_temp_c,
    min_indoor_temp: res.min_indoor_temp_c,
    max_indoor_temp: res.max_indoor_temp_c,
    temp_at_2am: res.indoor_temp_at_2am_c,
    outdoor_temp_at_2am: res.outdoor_temp_at_2am_c,
    total_heat_loss_kwh: res.total_heat_loss_kwh,
    peak_heat_loss_kw: res.peak_heat_loss_kw,
    total_solar_gain_kwh: res.total_solar_gain_kwh,
    thermal_damping_ratio: res.thermal_damping_ratio,
    thermal_lag_hours: res.thermal_lag_hours,
    comfort_verdict: res.comfort_verdict,
    hourly_data: res.hourly_data.map(p => ({
      hour: p.hour,
      time_label: p.time_label,
      outdoor_temp: p.outdoor_temp_c,
      indoor_temp: p.indoor_temp_c,
      solar_irradiance: p.solar_irradiance_w_m2,
      solar_gain_w: p.solar_gain_w,
      heat_loss_w: p.total_heat_loss_w,
      relative_humidity: p.relative_humidity_pct,
      wind_speed: p.wind_speed_m_s,
      wind_direction: p.wind_direction_deg,
      is_sunset: p.is_sunset,
      is_2am: p.is_2am,
      is_sunrise: p.is_sunrise,
    })),
    heat_loss_breakdown: {
      roof_percent: rPct,
      roof_watts: roofSurf?.heat_transfer_w ?? 0,
      walls_percent: wPct,
      walls_watts: wallsSurf?.heat_transfer_w ?? 0,
      windows_percent: winPct,
      windows_watts: winSurf?.heat_transfer_w ?? 0,
      ventilation_percent: vPct,
      ventilation_watts: 0,
      ground_percent: gPct,
      ground_watts: floorSurf?.heat_transfer_w ?? 0,
      dominant_path: `${dom.name} (${dom.val}%)`,
    },
    design_suggestions: res.design_suggestions,
    weather_provenance: res.weather_provenance,
  };
}

interface ShelterContextType {
  currentDesign: ShelterDesign;
  setCurrentDesign: (design: ShelterDesign) => void;
  updateDesign: (patch: Partial<ShelterDesign>) => void;
  activePage: string;
  setActivePage: (page: string) => void;
  simulationResult: SimulationResult | null;
  setSimulationResult: (res: SimulationResult | null) => void;
  thermalResult: ThermalSimulationResult | null;
  setThermalResult: (res: ThermalSimulationResult | null) => void;
  elmerHealth: ElmerHealthStatus | null;
  refreshElmerHealth: () => Promise<void>;
  simulationStatus: ThermalSimulationStatus | null;
  comparisonResult: ComparisonResponse | null;
  setComparisonResult: (res: ComparisonResponse | null) => void;
  isOnboardingOpen: boolean;
  setIsOnboardingOpen: (open: boolean) => void;
  /** Opens the design wizard for signed-in users; guests are sent to login first. */
  startDesign: () => void;
  /** True when a guest was sent to login from a "start design" action. */
  pendingDesignStart: boolean;
  /** Continues into the design wizard after login when a design start was pending. */
  resumeDesignAfterLogin: () => boolean;
  /** Clears a pending design intent (e.g. when the guest leaves the login page). */
  cancelDesignIntent: () => void;
  isComparisonOpen: boolean;
  setIsComparisonOpen: (open: boolean) => void;
  isReportOpen: boolean;
  setIsReportOpen: (open: boolean) => void;
  climates: Climate[];
  addCustomClimate: (climate: Climate) => void;
  materials: MaterialsDB;
  refreshMaterials: () => Promise<void>;
  isLoading: boolean;
  hasSimulated: boolean;
  runSimulation: (initialTemp?: number) => Promise<SimulationResult>;
  runThermalSimulation: (options?: RunThermalOptions) => Promise<ThermalSimulationResult>;
  runComparison: () => Promise<ComparisonResponse>;
  applyRecommendedDesign: (recDesign: ShelterDesign) => void;

  // Phases 1-5: room review, layout/sun/materials plan, full Elmer analysis & 5-page PDF
  reviewedRooms: FloorPlanDetectedRoom[] | null;
  setReviewedRooms: (rooms: FloorPlanDetectedRoom[] | null) => void;
  layoutPlan: LayoutPlan | null;
  layoutError: string | null;
  isPlanningLayout: boolean;
  refreshLayoutPlan: (options?: { design?: ShelterDesign; rooms?: FloorPlanDetectedRoom[] | null }) => Promise<LayoutPlan | null>;
  analysisBundle: FullAnalysisBundle | null;
  analysisError: string | null;
  isRunningAnalysis: boolean;
  runFullAnalysis: (options?: { design?: ShelterDesign; rooms?: FloorPlanDetectedRoom[] | null }) => Promise<FullAnalysisBundle>;
  isGeneratingReport: boolean;
  generateReportPdf: (options?: { design?: ShelterDesign; rooms?: FloorPlanDetectedRoom[] | null }) => Promise<{ filename: string }>;
  clearAnalysis: () => void;

  // Architect Workspace & Auth
  currentUser: ArchitectProfile | null;
  authToken: string | null;
  currentProjectId: string | null;
  activeProjectSummary: ProjectSummary | null;
  login: (
    token: string,
    user: User,
    rememberMe?: boolean,
    options?: { navigate?: boolean }
  ) => Promise<void>;
  logout: () => void;
  loadProject: (projectId: string) => Promise<ProjectDetailResponse>;
  createNewProject: (input: CreateProjectInput) => Promise<ProjectSummary>;
  saveCurrentProject: () => Promise<ProjectSummary | null>;
  refreshProfile: () => Promise<void>;
}

const ShelterContext = createContext<ShelterContextType | undefined>(undefined);

export const ShelterProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [currentDesign, setCurrentDesign] = useState<ShelterDesign>(DEFAULT_SHELTER);
  const [activePage, setActivePage] = useState<string>('home');
  const [simulationResult, setSimulationResult] = useState<SimulationResult | null>(null);
  const [thermalResult, setThermalResult] = useState<ThermalSimulationResult | null>(null);
  const [elmerHealth, setElmerHealth] = useState<ElmerHealthStatus | null>(null);
  const [simulationStatus, setSimulationStatus] = useState<ThermalSimulationStatus | null>(null);
  const [comparisonResult, setComparisonResult] = useState<ComparisonResponse | null>(null);
  const [isOnboardingOpen, setIsOnboardingOpen] = useState<boolean>(false);
  const [pendingDesignStart, setPendingDesignStart] = useState<boolean>(false);
  const [isComparisonOpen, setIsComparisonOpen] = useState<boolean>(false);
  const [isReportOpen, setIsReportOpen] = useState<boolean>(false);
  const [climates, setClimates] = useState<Climate[]>(DEFAULT_CLIMATES);
  const [materials, setMaterials] = useState<MaterialsDB>(DEFAULT_MATERIALS);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [hasSimulated, setHasSimulated] = useState<boolean>(false);

  // Phases 1-5 state
  const [reviewedRooms, setReviewedRooms] = useState<FloorPlanDetectedRoom[] | null>(null);
  const [layoutPlan, setLayoutPlan] = useState<LayoutPlan | null>(null);
  const [layoutError, setLayoutError] = useState<string | null>(null);
  const [isPlanningLayout, setIsPlanningLayout] = useState<boolean>(false);
  const [analysisBundle, setAnalysisBundle] = useState<FullAnalysisBundle | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [isRunningAnalysis, setIsRunningAnalysis] = useState<boolean>(false);
  const [isGeneratingReport, setIsGeneratingReport] = useState<boolean>(false);

  const unmountedRef = useRef<boolean>(false);
  const activeSimRunIdRef = useRef<number>(0);
  const inFlightSimRef = useRef<boolean>(false);
  const analysisContextRef = useRef<{ designSig: string; roomsSig: string; analysisId: string } | null>(null);
  const layoutRequestRef = useRef<number>(0);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  // Architect Workspace state
  const [currentUser, setCurrentUser] = useState<ArchitectProfile | null>(null);
  const [authToken, setAuthTokenState] = useState<string | null>(getAuthToken());
  const [currentProjectId, setCurrentProjectId] = useState<string | null>(null);
  const [activeProjectSummary, setActiveProjectSummary] = useState<ProjectSummary | null>(null);

  const refreshElmerHealth = async () => {
    try {
      const h = await checkElmerHealthApi();
      setElmerHealth(h);
    } catch {
      setElmerHealth({
        solver_available: false,
        grid_available: false,
        gui_available: false,
        error_message: 'Cannot reach backend /api/thermal-simulation/health endpoint.'
      });
    }
  };

  useEffect(() => {
    async function loadData() {
      try {
        const [c, m] = await Promise.all([fetchClimates(), fetchMaterials()]);
        setClimates(c);
        setMaterials(m);
      } catch (err) {
        console.warn("Could not load backend datasets, using defaults", err);
      }
      refreshElmerHealth();
    }
    loadData();

    // Check for existing authenticated session
    const token = getAuthToken();
    if (token) {
      fetchCurrentUserApi()
        .then(profile => {
          setCurrentUser(profile);
          setAuthTokenState(token);
        })
        .catch(err => {
          console.warn("Session token expired or invalid:", err);
          setAuthToken(null);
          setCurrentUser(null);
          setAuthTokenState(null);
        });
    }
  }, []);

  const login = async (
    token: string,
    user: User,
    rememberMe = true,
    options?: { navigate?: boolean }
  ) => {
    setAuthToken(token, rememberMe);
    setAuthTokenState(token);
    try {
      const profile = await fetchCurrentUserApi();
      setCurrentUser(profile);
    } catch {
      setCurrentUser({
        ...user,
        total_projects: 0,
        in_progress_projects: 0,
        completed_projects: 0
      });
    }
    // The post-wizard auth gate keeps the user inside the design flow, so it
    // asks login() not to navigate away to the workspace.
    if (options?.navigate !== false) {
      setActivePage('workspace');
    }
  };

  // The design wizard is open to everyone: guests can complete all five steps
  // and are only asked to authenticate when they create the shelter (Step 5).
  const startDesign = () => {
    setPendingDesignStart(false);
    setIsOnboardingOpen(true);
  };

  const resumeDesignAfterLogin = (): boolean => {
    if (!pendingDesignStart) return false;
    setPendingDesignStart(false);
    setIsOnboardingOpen(true);
    return true;
  };

  const cancelDesignIntent = () => setPendingDesignStart(false);

  const logout = () => {
    setAuthToken(null);
    setAuthTokenState(null);
    setCurrentUser(null);
    setPendingDesignStart(false);
    setIsOnboardingOpen(false);
    setCurrentProjectId(null);
    setActiveProjectSummary(null);
    setCurrentDesign(DEFAULT_SHELTER);
    setSimulationResult(null);
    setHasSimulated(false);
    setReviewedRooms(null);
    setLayoutPlan(null);
    setLayoutError(null);
    setAnalysisBundle(null);
    setAnalysisError(null);
    analysisContextRef.current = null;
    setActivePage('home');
  };

  const refreshProfile = async () => {
    if (!authToken) return;
    try {
      const profile = await fetchCurrentUserApi();
      setCurrentUser(profile);
    } catch (e) {
      console.warn("Failed to refresh architect profile:", e);
    }
  };

  const loadProject = async (projectId: string): Promise<ProjectDetailResponse> => {
    setIsLoading(true);
    try {
      const detail = await fetchProjectByIdApi(projectId);
      setCurrentDesign(detail.design);
      setCurrentProjectId(projectId);
      setActiveProjectSummary(detail.project);
      // Drop analysis state from the previously open project and reload saved reviewed rooms.
      setAnalysisBundle(null);
      setAnalysisError(null);
      setLayoutPlan(null);
      setLayoutError(null);
      analysisContextRef.current = null;
      setReviewedRooms(null);
      if (detail.design.floorplan_id) {
        fetchFloorplanApi(detail.design.floorplan_id)
          .then(fp => {
            if (!unmountedRef.current) {
              setReviewedRooms(fp.rooms && fp.rooms.length > 0 ? fp.rooms : null);
            }
          })
          .catch(() => {
            // Missing floor plan record simply means rooms must be re-reviewed in the wizard.
          });
      }

      if (detail.latest_thermal_simulation) {
        setThermalResult(detail.latest_thermal_simulation);
        setSimulationResult(thermalToLegacySummary(detail.latest_thermal_simulation));
        setHasSimulated(true);
      } else if (detail.latest_simulation) {
        setThermalResult(null);
        setSimulationResult(detail.latest_simulation);
        setHasSimulated(true);
      } else {
        setThermalResult(null);
        setSimulationResult(null);
        setHasSimulated(false);
      }

      setIsLoading(false);
      return detail;
    } catch (e) {
      setIsLoading(false);
      throw e;
    }
  };

  const createNewProject = async (input: CreateProjectInput): Promise<ProjectSummary> => {
    setIsLoading(true);
    try {
      const created = await createArchitectProjectApi(input);
      setCurrentProjectId(created.id);
      setActiveProjectSummary(created);
      setAnalysisBundle(null);
      setAnalysisError(null);
      setLayoutPlan(null);
      setLayoutError(null);
      setReviewedRooms(null);
      analysisContextRef.current = null;
      if (created.floorplan_id) {
        fetchFloorplanApi(created.floorplan_id)
          .then(fp => {
            if (!unmountedRef.current) {
              setReviewedRooms(fp.rooms && fp.rooms.length > 0 ? fp.rooms : null);
            }
          })
          .catch(() => {});
      }

      // Initialize currentDesign to this new project
      setCurrentDesign({
        id: created.id,
        name: created.name,
        user_id: created.user_id,
        location_id: created.location_id,
        shelter_type: created.shelter_type,
        length_m: created.length_m,
        width_m: created.width_m,
        height_m: created.height_m,
        orientation_deg: created.orientation_deg,
        wall_material_id: created.wall_material_id,
        roof_material_id: created.roof_material_id,
        insulation_id: created.insulation_id,
        window_count: created.window_count,
        window_width_m: created.window_width_m,
        window_height_m: created.window_height_m,
        glazing_id: created.glazing_id,
        advanced_settings: created.advanced_settings || DEFAULT_SHELTER.advanced_settings,
        status: created.status,
        // The project endpoint may not re-link a floor plan uploaded before
        // sign-in; keep the wizard's analyzed floor-plan id so review/analysis
        // continuity is preserved after authentication.
        floorplan_id: created.floorplan_id ?? currentDesign.floorplan_id,
        created_at: created.created_at,
        updated_at: created.updated_at
      });

      setSimulationResult(null);
      setHasSimulated(false);
      setIsLoading(false);
      await refreshProfile();
      return created;
    } catch (e) {
      setIsLoading(false);
      throw e;
    }
  };

  const saveCurrentProject = async (): Promise<ProjectSummary | null> => {
    if (!currentProjectId || !authToken) return null;
    try {
      const updated = await updateArchitectProjectApi(currentProjectId, currentDesign);
      setActiveProjectSummary(updated);
      await refreshProfile();
      return updated;
    } catch (e) {
      console.warn("Failed to persist current project to MySQL:", e);
      throw e;
    }
  };

  const updateDesign = (patch: Partial<ShelterDesign>) => {
    setCurrentDesign(prev => ({
      ...prev,
      ...patch,
      advanced_settings: {
        ...prev.advanced_settings,
        ...(patch.advanced_settings || {})
      }
    }));
  };

  const runThermalSimulation = async (options: RunThermalOptions = {}): Promise<ThermalSimulationResult> => {
    if (inFlightSimRef.current) {
      throw new Error('An Elmer FEM simulation is already running. Please wait for it to finish.');
    }

    inFlightSimRef.current = true;
    const runToken = ++activeSimRunIdRef.current;
    setIsLoading(true);
    setSimulationStatus(null);
    try {
      const activeClimate = (climates || []).find(c => c.id === currentDesign.location_id);
      const simType = options.simulationType || 'transient';
      const useBg = options.runInBackground ?? true;

      const resp = await runThermalSimulationApi({
        design: currentDesign,
        simulationType: simType,
        wallThicknessM: options.wallThicknessM,
        roofThicknessM: options.roofThicknessM,
        insulationThicknessM: options.insulationThicknessM,
        initialTempC: options.initialTempC,
        steadyStateHour: options.steadyStateHour,
        activeClimate,
        runInBackground: useBg,
      });

      let finalRes: ThermalSimulationResult;
      if ('mean_indoor_temp_c' in resp) {
        finalRes = resp;
      } else {
        const simId = resp.simulation_id;
        if (!simId) {
          throw new Error('Backend did not return a valid simulation_id.');
        }

        if (!unmountedRef.current) {
          setSimulationStatus({
            simulation_id: simId,
            shelter_id: currentDesign.id,
            simulation_type: simType,
            status: 'queued',
            progress_stage: 'Queued for Elmer FEM execution',
          });
        }

        const startedAt = Date.now();
        const MAX_POLL_MS = 180_000;
        let consecutiveErrors = 0;

        // Poll status until completed, failed, timed out, or unmounted
        while (true) {
          await new Promise(resolve => setTimeout(resolve, 450));
          if (unmountedRef.current || activeSimRunIdRef.current !== runToken) {
            throw new Error('Simulation polling cancelled.');
          }
          if (Date.now() - startedAt > MAX_POLL_MS) {
            throw new Error('Elmer FEM simulation timed out while waiting for status.');
          }

          let st: ThermalSimulationStatus;
          try {
            st = await getThermalSimulationStatusApi(simId);
            consecutiveErrors = 0;
          } catch (pollErr) {
            consecutiveErrors += 1;
            if (consecutiveErrors >= 4) {
              throw pollErr instanceof Error
                ? pollErr
                : new Error('Lost connection while polling Elmer simulation status.');
            }
            continue;
          }

          if (!unmountedRef.current && activeSimRunIdRef.current === runToken) {
            setSimulationStatus(st);
          }
          if (st.status === 'completed') {
            finalRes = await getThermalSimulationResultsApi(simId);
            break;
          }
          if (st.status === 'failed') {
            throw new Error(st.error_message || 'ElmerSolver execution failed.');
          }
        }
      }

      if (!unmountedRef.current) {
        setThermalResult(finalRes);
        setSimulationResult(thermalToLegacySummary(finalRes));
        setHasSimulated(true);
      }
      return finalRes;
    } finally {
      inFlightSimRef.current = false;
      if (!unmountedRef.current) {
        setIsLoading(false);
      }
    }
  };

  const runSimulation = async (initialTemp?: number): Promise<SimulationResult> => {
    const res = await runThermalSimulation({
      simulationType: 'transient',
      initialTempC: initialTemp,
      runInBackground: true,
    });
    return thermalToLegacySummary(res);
  };

  const runComparison = async (): Promise<ComparisonResponse> => {
    setIsLoading(true);
    try {
      const comp = await fetchRecommendationApi(currentDesign);
      setComparisonResult(comp);
      setIsLoading(false);
      return comp;
    } catch (e) {
      setIsLoading(false);
      throw e;
    }
  };

  const applyRecommendedDesign = (recDesign: ShelterDesign) => {
    setCurrentDesign({
      ...recDesign,
      id: `shelter_${Date.now()}`,
      name: `${currentDesign.name} (Optimized)`
    });
    // Swap the displayed simulation results to the recommended design's
    // verified Elmer run instead of leaving the baseline thermalResult in place.
    const recommendedElmer =
      comparisonResult?.recommended_elmer_result ?? analysisBundle?.modified.elmer_result ?? null;
    const recommendedLegacy =
      comparisonResult?.recommended_result ?? analysisBundle?.modified.legacy_result ?? null;
    setThermalResult(recommendedElmer);
    setSimulationResult(recommendedLegacy || (recommendedElmer ? thermalToLegacySummary(recommendedElmer) : null));
    setHasSimulated(Boolean(recommendedElmer || recommendedLegacy));
    setIsComparisonOpen(false);
    setActivePage('results');
  };

  // -------------------------------------------------------------------------
  // Phases 1-5: layout/sun/materials plan, full Elmer analysis, 5-page PDF
  // -------------------------------------------------------------------------
  const refreshLayoutPlan = async (options?: {
    design?: ShelterDesign;
    rooms?: FloorPlanDetectedRoom[] | null;
  }): Promise<LayoutPlan | null> => {
    const design = options?.design ?? currentDesign;
    const rooms = options?.rooms !== undefined ? options.rooms : reviewedRooms;
    const roomsForReq = rooms && rooms.length > 0 ? rooms : null;
    const requestToken = ++layoutRequestRef.current;
    setIsPlanningLayout(true);
    setLayoutError(null);
    try {
      const plan = await fetchLayoutPlanApi({
        design,
        rooms: roomsForReq,
        floorplanId: design.floorplan_id ?? null
      });
      if (!unmountedRef.current && layoutRequestRef.current === requestToken) {
        setLayoutPlan(plan);
      }
      return plan;
    } catch (e) {
      if (!unmountedRef.current && layoutRequestRef.current === requestToken) {
        setLayoutError(e instanceof Error ? e.message : 'Layout planning failed.');
      }
      return null;
    } finally {
      if (!unmountedRef.current && layoutRequestRef.current === requestToken) {
        setIsPlanningLayout(false);
      }
    }
  };

  const runFullAnalysis = async (options?: {
    design?: ShelterDesign;
    rooms?: FloorPlanDetectedRoom[] | null;
  }): Promise<FullAnalysisBundle> => {
    const design = options?.design ?? currentDesign;
    const rooms = options?.rooms !== undefined ? options.rooms : reviewedRooms;
    const roomsForReq = rooms && rooms.length > 0 ? rooms : null;
    setIsRunningAnalysis(true);
    setAnalysisError(null);
    try {
      const bundle = await runFullAnalysisApi({
        design,
        rooms: roomsForReq,
        floorplanId: design.floorplan_id ?? null
      });
      if (!unmountedRef.current) {
        setAnalysisBundle(bundle);
        analysisContextRef.current = {
          designSig: designSignature(design),
          roomsSig: roomsSignature(roomsForReq),
          analysisId: bundle.analysis_id
        };
        // Keep the layout plan panel in sync with the bundle's authoritative plan.
        setLayoutPlan({
          design_id: bundle.design.id,
          footprint: bundle.layout.footprint,
          climate_profile: bundle.climate_profile,
          sun_analysis: bundle.sun_analysis,
          material_strategy: bundle.material_strategy,
          existing_rooms: bundle.layout.existing_rooms,
          proposed_rooms: bundle.layout.proposed_rooms,
          existing_room_count: bundle.layout.existing_room_count,
          proposed_room_count: bundle.layout.proposed_room_count,
          room_guidance: bundle.layout.room_guidance,
          modifications: bundle.layout.modifications,
          modified_design: bundle.modified_design,
          climate_id: bundle.climate.id,
          climate_name: bundle.climate.name,
          climate_source: {
            data_type: bundle.climate.data_type,
            source_name: bundle.climate.source_name,
            source_reference: bundle.climate.source_reference,
            design_day: bundle.climate.design_day,
            latitude: bundle.climate.latitude,
            longitude: bundle.climate.longitude,
            altitude_m: bundle.climate.altitude_m
          },
          rooms_source: bundle.layout.existing_rooms.length > 0 ? 'reviewed_rooms' : 'none'
        });
      }
      return bundle;
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Full Elmer analysis failed.';
      if (!unmountedRef.current) {
        setAnalysisError(msg);
      }
      throw e;
    } finally {
      if (!unmountedRef.current) {
        setIsRunningAnalysis(false);
      }
    }
  };

  const generateReportPdf = async (options?: {
    design?: ShelterDesign;
    rooms?: FloorPlanDetectedRoom[] | null;
  }): Promise<{ filename: string }> => {
    const design = options?.design ?? currentDesign;
    const rooms = options?.rooms !== undefined ? options.rooms : reviewedRooms;
    const roomsForReq = rooms && rooms.length > 0 ? rooms : null;
    const dSig = designSignature(design);
    const rSig = roomsSignature(roomsForReq);
    setIsGeneratingReport(true);
    setAnalysisError(null);
    try {
      // Reuse a cached Elmer bundle only when it was produced for the exact same design + rooms.
      let analysisId: string | null = null;
      const ctx = analysisContextRef.current;
      if (ctx && ctx.designSig === dSig && ctx.roomsSig === rSig) {
        analysisId = ctx.analysisId;
      } else {
        // Run the full baseline + modified Elmer analysis so the PDF is backed by fresh solver output.
        const bundle = await runFullAnalysis({ design, rooms: roomsForReq });
        analysisId = bundle.analysis_id;
      }
      const { blob, filename } = await downloadAnalysisReportPdfApi({
        design,
        rooms: roomsForReq,
        floorplanId: design.floorplan_id ?? null,
        analysisId
      });
      triggerBlobDownload(blob, filename);
      return { filename };
    } catch (e) {
      const msg = e instanceof Error ? e.message : '6-page PDF report generation failed.';
      if (!unmountedRef.current) {
        setAnalysisError(msg);
      }
      throw e;
    } finally {
      if (!unmountedRef.current) {
        setIsGeneratingReport(false);
      }
    }
  };

  const clearAnalysis = () => {
    setAnalysisBundle(null);
    setAnalysisError(null);
    setLayoutPlan(null);
    setLayoutError(null);
    setIsPlanningLayout(false);
    layoutRequestRef.current += 1;
    analysisContextRef.current = null;
  };

  const addCustomClimate = (climate: Climate) => {
    setClimates(prev => {
      const filtered = prev.filter(c => c.id !== climate.id);
      return [...filtered, climate];
    });
  };

  const refreshMaterials = async () => {
    const m = await fetchMaterials();
    setMaterials(m);
  };

  return (
    <ShelterContext.Provider
      value={{
        currentDesign,
        setCurrentDesign,
        updateDesign,
        activePage,
        setActivePage,
        simulationResult,
        setSimulationResult,
        thermalResult,
        setThermalResult,
        elmerHealth,
        refreshElmerHealth,
        simulationStatus,
        comparisonResult,
        setComparisonResult,
        isOnboardingOpen,
        setIsOnboardingOpen,
        startDesign,
        pendingDesignStart,
        resumeDesignAfterLogin,
        cancelDesignIntent,
        isComparisonOpen,
        setIsComparisonOpen,
        isReportOpen,
        setIsReportOpen,
        climates,
        addCustomClimate,
        materials,
        refreshMaterials,
        isLoading,
        hasSimulated,
        runSimulation,
        runThermalSimulation,
        runComparison,
        applyRecommendedDesign,
        reviewedRooms,
        setReviewedRooms,
        layoutPlan,
        layoutError,
        isPlanningLayout,
        refreshLayoutPlan,
        analysisBundle,
        analysisError,
        isRunningAnalysis,
        runFullAnalysis,
        isGeneratingReport,
        generateReportPdf,
        clearAnalysis,
        currentUser,
        authToken,
        currentProjectId,
        activeProjectSummary,
        login,
        logout,
        loadProject,
        createNewProject,
        saveCurrentProject,
        refreshProfile
      }}
    >
      {children}
    </ShelterContext.Provider>
  );
};

export function useShelter() {
  const context = useContext(ShelterContext);
  if (!context) {
    throw new Error('useShelter must be used within a ShelterProvider');
  }
  return context;
}
