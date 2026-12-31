import React, { useState, useEffect, useRef } from 'react';
import { useShelter } from '../../context/ShelterContext';
import {
  CheckCircle2,
  ArrowRight,
  ArrowLeft,
  X,
  Eye,
  Sparkles,
  Search,
  Crosshair,
  ChevronRight,
  Snowflake,
  Sun,
  CloudRain,
  Thermometer,
  Info,
  Upload,
  FileText,
  Trash2,
  RefreshCw,
  AlertCircle,
  Loader2,
  Ruler,
  Check,
  Plus
} from 'lucide-react';
import { analyzeFloorPlanApi, saveFloorPlanMeasurementsApi } from '../../services/api';
import type { FloorPlanAnalysisResponse, CreateProjectInput } from '../../types';
import { FloorPlanAIPanel } from './FloorPlanAIPanel';
import { RoomReviewEditor } from './RoomReviewEditor';
import { LoginPage } from '../auth/LoginPage';

// Session-storage backup of the completed wizard payload while the guest
// authenticates. The primary copy lives in React state/context; this protects
// against an unexpected reload or remount during the auth hand-off.
const PENDING_DRAFT_STORAGE_KEY = 'aashray_pending_shelter_draft';
import {
  SEARCHABLE_CITIES,
  searchLocations,
  reverseGeocodeCoordinates,
  fetchVerifiedClimateForLocation,
  type CityLocation
} from '../../utils/locationService';

export const OnboardingWizard: React.FC = () => {
  const {
    isOnboardingOpen,
    setIsOnboardingOpen,
    currentDesign,
    updateDesign,
    setActivePage,
    climates,
    addCustomClimate,
    refreshLayoutPlan,
    reviewedRooms,
    setReviewedRooms,
    clearAnalysis,
    authToken,
    createNewProject
  } = useShelter();

  // Search & Geolocation States
  const [isSearchOpen, setIsSearchOpen] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [searchResults, setSearchResults] = useState<CityLocation[]>(() => SEARCHABLE_CITIES.slice(0, 6));
  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [isLocating, setIsLocating] = useState<boolean>(false);
  const [locationError, setLocationError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Step 4: Material Planning States
  const [selectedWallMaterials, setSelectedWallMaterials] = useState<string[]>(() => [
    currentDesign.wall_material_id || 'red_brick'
  ]);
  const [selectedRoofMaterials, setSelectedRoofMaterials] = useState<string[]>(() => [
    currentDesign.roof_material_id || 'thatch_bamboo'
  ]);
  const [customMaterials, setCustomMaterials] = useState<string[]>([]);
  const [customInput, setCustomInput] = useState<string>('');
  const [analysisResult, setAnalysisResult] = useState<{
    title: string;
    badge: string;
    description: string;
    principle?: string;
    suggestions: string[];
    recommended: Array<{ label: string; name: string; detail?: string }>;
  } | null>(null);

  const [step, setStep] = useState<number>(1);

  // Step 3 Floor Plan Upload & Dimension Extraction State
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [floorPlanAnalysis, setFloorPlanAnalysis] = useState<FloorPlanAnalysisResponse | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [isCalibrating, setIsCalibrating] = useState<boolean>(false);
  const [calibrationRefM, setCalibrationRefM] = useState<string>('');
  const [calibrationSide, setCalibrationSide] = useState<'frontage' | 'depth'>('frontage');
  const [calibrationScale, setCalibrationScale] = useState<string>('1:100');
  const [showRecalibrationForm, setShowRecalibrationForm] = useState<boolean>(false);
  const [dimensionsApplied, setDimensionsApplied] = useState<boolean>(false);
  const [showAiPreview, setShowAiPreview] = useState<boolean>(false);
  const [floorPlanAiMode, setFloorPlanAiMode] = useState<'auto' | 'cv' | 'off'>('auto');

  // Step 5 guest auth-gate + shelter creation state. Declared with the other
  // hooks (before the `if (!isOnboardingOpen) return null` early return) so the
  // hook order stays stable across open/closed renders.
  const [isAuthGateOpen, setIsAuthGateOpen] = useState<boolean>(false);
  const [isCreating, setIsCreating] = useState<boolean>(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const createInFlightRef = useRef<boolean>(false);
  const pendingDraftRef = useRef<CreateProjectInput | null>(null);

  // Handle Search Input with Debounce
  useEffect(() => {
    const timer = setTimeout(async () => {
      if (!searchQuery.trim()) {
        setSearchResults(SEARCHABLE_CITIES.slice(0, 6));
        return;
      }
      setIsSearching(true);
      try {
        const results = await searchLocations(searchQuery);
        setSearchResults(results);
      } catch {
        setSearchResults([]);
      } finally {
        setIsSearching(false);
      }
    }, 200);

    return () => clearTimeout(timer);
  }, [searchQuery]);

  // Step 2 is fixed to Community Shelter for AASHRAY.
  useEffect(() => {
    if (isOnboardingOpen && currentDesign.shelter_type !== 'Community Shelter') {
      updateDesign({ shelter_type: 'Community Shelter' });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOnboardingOpen]);

  if (!isOnboardingOpen) return null;

  const activeClimate = climates.find(c => c.id === currentDesign.location_id) || climates[0];

  // 5 Recommended Extreme Regions (Step 1)
  const recommendedRegions = [
    {
      id: 'ladakh',
      name: 'Ladakh',
      climate: 'Cold and Arid',
      desc: 'High altitude, low temperatures.',
      image: '/locations/ladakh.jpg',
      icon: Snowflake,
      iconColor: 'text-sky-500'
    },
    {
      id: 'dras',
      name: 'Dras',
      climate: 'Extreme Cold',
      desc: 'Severe winter conditions.',
      image: '/locations/dras.jpg',
      icon: Snowflake,
      iconColor: 'text-sky-500'
    },
    {
      id: 'jaisalmer',
      name: 'Jaisalmer',
      climate: 'Hot and Arid',
      desc: 'Intense heat, low rainfall.',
      image: '/locations/jaisalmer.jpg',
      icon: Sun,
      iconColor: 'text-amber-500'
    },
    {
      id: 'shillong',
      name: 'Shillong',
      climate: 'Humid and Rainy',
      desc: 'High humidity, heavy rainfall.',
      image: '/locations/shillong.jpg',
      icon: CloudRain,
      iconColor: 'text-teal-600'
    },
    {
      id: 'delhi',
      name: 'Delhi / NCR',
      climate: 'Composite Climate',
      desc: 'Hot summers, cold winters.',
      image: '/locations/delhi.jpg',
      icon: Thermometer,
      iconColor: 'text-orange-500'
    }
  ];

  // Step 4: Predefined Wall Materials (Matching Reference Screenshot)
  const wallMaterialOptions = [
    {
      id: 'red_brick',
      name: 'Local Bricks',
      image: '/materials/mat_local_bricks.png',
      desc: 'Standard clay masonry'
    },
    {
      id: 'local_stone',
      name: 'Stone',
      image: '/materials/mat_stone.png',
      desc: 'Himalayan granite/rubble'
    },
    {
      id: 'adobe_mud',
      name: 'Adobe / Mud',
      image: '/materials/mat_adobe.png',
      desc: 'High thermal mass earthen clay'
    },
    {
      id: 'cseb_blocks',
      name: 'AAC Blocks',
      image: '/materials/mat_aac.png',
      desc: 'Lightweight aerated masonry'
    },
    {
      id: 'concrete_block',
      name: 'Concrete Blocks',
      image: '/materials/mat_concrete.png',
      desc: 'Standard hollow concrete masonry'
    }
  ];

  // Step 4: Predefined Roof Materials (Matching Reference Screenshot)
  const roofMaterialOptions = [
    {
      id: 'thatch_bamboo',
      name: 'Bamboo',
      image: '/materials/mat_bamboo.png',
      desc: 'Bio-based natural frame'
    },
    {
      id: 'mud_straw_timber',
      name: 'Timber',
      image: '/materials/mat_timber.png',
      desc: 'Poplar / pine timber deck'
    },
    {
      id: 'rcc_concrete',
      name: 'RCC Slab',
      image: '/materials/mat_rcc.png',
      desc: 'Cast concrete flat deck'
    },
    {
      id: 'cgi_sheet',
      name: 'Metal Sheets',
      image: '/materials/mat_metal.png',
      desc: 'Corrugated galvanized iron'
    },
    {
      id: 'thatch_straw',
      name: 'Thatch',
      image: '/materials/mat_thatch.png',
      desc: 'Dry reed / straw grass thatch'
    }
  ];

  // Step 5 configuration
  const orientationOptions = [
    { deg: 180, label: 'South (180°)', desc: 'Optimal for cold climates (Maximum Winter Solar Trap)', badge: 'Recommended for Ladakh' },
    { deg: 90, label: 'East (90°)', desc: 'Morning sun capture, quick warming after cold nights', badge: 'Morning Sunlight' },
    { deg: 270, label: 'West (270°)', desc: 'Late afternoon solar gain (caution in hot climates)', badge: 'Evening Heat' },
    { deg: 0, label: 'North (0°)', desc: 'Minimal direct solar gain, shaded diffuse light', badge: 'Cooler Facade' }
  ];

  // Toggle Wall Material Selection
  const handleToggleWallMaterial = (materialId: string) => {
    setSelectedWallMaterials(prev => {
      let next: string[];
      if (prev.includes(materialId)) {
        if (prev.length <= 1) return prev; // Keep at least one
        next = prev.filter(id => id !== materialId);
      } else {
        next = [...prev, materialId];
      }
      // Update primary design material
      updateDesign({ wall_material_id: next[0] || materialId });
      return next;
    });
  };

  // Toggle Roof Material Selection
  const handleToggleRoofMaterial = (materialId: string) => {
    setSelectedRoofMaterials(prev => {
      let next: string[];
      if (prev.includes(materialId)) {
        if (prev.length <= 1) return prev; // Keep at least one
        next = prev.filter(id => id !== materialId);
      } else {
        next = [...prev, materialId];
      }
      // Update primary design roof
      updateDesign({ roof_material_id: next[0] || materialId });
      return next;
    });
  };

  // Add Custom Material
  const handleAddCustomMaterial = () => {
    const val = customInput.trim();
    if (!val) return;
    if (customMaterials.some(m => m.toLowerCase() === val.toLowerCase())) {
      setCustomInput('');
      return;
    }
    setCustomMaterials(prev => [...prev, val]);
    setCustomInput('');
  };

  const handleRemoveCustomMaterial = (mat: string) => {
    setCustomMaterials(prev => prev.filter(m => m !== mat));
  };

  // Analyze Materials Action — real backend climate-responsive material strategy (Phase 4)
  const handleAnalyzeMaterials = async () => {
    if (selectedWallMaterials.length === 0 && selectedRoofMaterials.length === 0 && customMaterials.length === 0) {
      alert("Please select or enter at least one material to analyze.");
      return;
    }

    setIsAnalyzing(true);
    setAnalysisResult(null);

    try {
      const plan = await refreshLayoutPlan({ rooms: reviewedRooms });
      if (!plan) {
        throw new Error('Material strategy is unavailable. Check the backend connection and climate data.');
      }
      const ms = plan.material_strategy;
      const climateLabel = plan.climate_profile?.label || ms.strategy_name || 'Climate';
      const rec = ms.recommended || {};
      const recommended = (['wall', 'roof', 'insulation', 'glazing'] as const)
        .filter(k => rec[k])
        .map(k => {
          const m = rec[k];
          const nums: string[] = [];
          if (m.thickness_m != null) nums.push(`${Math.round(Number(m.thickness_m) * 1000)} mm`);
          if (m.conductivity_w_mk != null) nums.push(`k = ${Number(m.conductivity_w_mk).toFixed(2)} W/m·K`);
          if (m.r_value_m2k_w != null) nums.push(`R = ${Number(m.r_value_m2k_w).toFixed(2)} m²K/W`);
          if (m.u_value_w_m2k != null) nums.push(`U = ${Number(m.u_value_w_m2k).toFixed(2)} W/m²K`);
          if (m.shgc != null) nums.push(`SHGC = ${Number(m.shgc).toFixed(2)}`);
          if (m.areal_heat_capacity_kj_m2k != null) {
            nums.push(`areal heat capacity = ${m.areal_heat_capacity_kj_m2k} kJ/m²K`);
          }
          return {
            label: k.charAt(0).toUpperCase() + k.slice(1),
            name: m.name || m.material_id,
            detail: nums.join(' · '),
          };
        });

      const suggestions: string[] = [...(ms.actions || [])];
      if (customMaterials.length > 0) {
        suggestions.push(
          `Custom materials noted (${customMaterials.join(', ')}): verify their thermophysical properties against the materials database before they are used in Elmer.`
        );
      }

      setAnalysisResult({
        title: `${climateLabel} — Material Strategy`,
        badge: `${ms.strategy} · α ${Number(ms.solar_absorptance).toFixed(2)} · ${Number(ms.infiltration_rate_ach).toFixed(1)} ACH`,
        description: ms.summary || '',
        principle: ms.principle,
        suggestions,
        recommended,
      });
    } catch (e) {
      console.warn('Material strategy analysis failed', e);
      setAnalysisResult(null);
      alert(e instanceof Error ? e.message : 'Material strategy analysis failed.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Select a Recommended Region (Step 1)
  const handleSelectRecommended = (regionId: string, regionName: string) => {
    updateDesign({
      location_id: regionId,
      name: `${regionName.split(' ')[0]} Shelter`
    });
    setLocationError(null);
    setStatusMessage(`Selected ${regionName}`);
    setTimeout(() => setStatusMessage(null), 3000);
  };

  // Select a Searched City / Location — fetches real meteorological data (never synthetic)
  const handleSelectCity = async (city: CityLocation) => {
    const existingRef = climates.find(c => c.id === city.id);
    if (existingRef && existingRef.verification_status !== 'unavailable') {
      updateDesign({
        location_id: existingRef.id,
        name: `${city.name} Shelter`
      });
      setIsSearchOpen(false);
      setLocationError(null);
      setStatusMessage(`Location set to ${existingRef.name} (${existingRef.source_name || 'Verified Reference'})`);
      setTimeout(() => setStatusMessage(null), 3500);
      return;
    }

    setIsLocating(true);
    setLocationError(null);
    try {
      const realClimate = await fetchVerifiedClimateForLocation(city, 'live');
      addCustomClimate(realClimate);
      updateDesign({
        location_id: realClimate.id,
        name: `${city.name} Shelter`
      });
      setIsSearchOpen(false);
      setStatusMessage(`Retrieved live meteorological data for ${city.name} (${realClimate.source_name})`);
      setTimeout(() => setStatusMessage(null), 4000);
    } catch (err: any) {
      setLocationError(
        err?.message ||
        `Weather data for ${city.name} is currently unavailable. Please upload a valid EnergyPlus .epw weather file in the Design Studio or choose a verified reference station.`
      );
    } finally {
      setIsLocating(false);
    }
  };

  // Geolocation Detection
  const handleDetectLocation = () => {
    if (!navigator.geolocation) {
      setLocationError("Geolocation is not supported by your browser. Please search for your city.");
      return;
    }

    setIsLocating(true);
    setLocationError(null);

    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        try {
          const lat = pos.coords.latitude;
          const lon = pos.coords.longitude;
          const detectedCity = await reverseGeocodeCoordinates(lat, lon);
          await handleSelectCity(detectedCity);
        } catch (e: any) {
          setLocationError(e?.message || "Could not retrieve verified weather for your GPS coordinates. Please search your city or upload an EPW file.");
        } finally {
          setIsLocating(false);
        }
      },
      (err) => {
        setIsLocating(false);
        if (err.code === 1) {
          setLocationError("Location permission was denied. You can search any city above or pick an extreme region.");
        } else {
          setLocationError("Unable to retrieve device position. Please use the search bar.");
        }
      },
      { timeout: 8000, enableHighAccuracy: true }
    );
  };

  const hasDetectedDimensions = Boolean(
    floorPlanAnalysis?.has_dimensions &&
    floorPlanAnalysis.length_m &&
    floorPlanAnalysis.width_m
  );

  const handleFinish = () => {
    setIsOnboardingOpen(false);
    setStep(1);
    // The standalone Design Studio page is gone — go straight to simulation.
    setActivePage('simulation');
  };

  // ── Step 5: authenticated shelter creation with guest auth gate ──────────
  // Guests can finish all five steps; only "Create My Shelter" requires a
  // session. The wizard stays mounted while the existing Login/Sign Up screen
  // is shown as an overlay, so every local wizard state (step, floor-plan
  // analysis, material picks, calibration, …) is preserved. The gate/creation
  // state hooks are declared with the other hooks above.

  // Build the exact payload for the authenticated shelter/project creation API
  // from the design accumulated across the five wizard steps.
  const buildProjectInput = (): CreateProjectInput => {
    const d = currentDesign;
    return {
      name: (d.name || '').trim() || 'Community Shelter',
      location_id: d.location_id,
      shelter_type: d.shelter_type || 'Community Shelter',
      length_m: Number(d.length_m),
      width_m: Number(d.width_m),
      height_m: Number(d.height_m),
      orientation_deg: Number(d.orientation_deg),
      wall_material_id: d.wall_material_id,
      roof_material_id: d.roof_material_id,
      insulation_id: d.insulation_id,
      window_count: d.window_count,
      window_width_m: d.window_width_m,
      window_height_m: d.window_height_m,
      glazing_id: d.glazing_id,
      advanced_settings: d.advanced_settings,
      floorplan_id: d.floorplan_id,
      status: 'in_progress'
    };
  };

  const stashPendingDraft = (draft: CreateProjectInput) => {
    pendingDraftRef.current = draft;
    try {
      sessionStorage.setItem(
        PENDING_DRAFT_STORAGE_KEY,
        JSON.stringify({ draft, savedAt: Date.now() })
      );
    } catch {
      // sessionStorage can be unavailable (private mode); the in-memory ref
      // and the context design still preserve the data.
    }
  };

  const readStoredDraft = (): CreateProjectInput | null => {
    try {
      const raw = sessionStorage.getItem(PENDING_DRAFT_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as { draft?: CreateProjectInput };
      return parsed?.draft ?? null;
    } catch {
      return null;
    }
  };

  const clearPendingDraft = () => {
    pendingDraftRef.current = null;
    try {
      sessionStorage.removeItem(PENDING_DRAFT_STORAGE_KEY);
    } catch {
      /* ignore */
    }
  };

  // Calls the existing authenticated POST /workspace/projects endpoint via the
  // context. The in-flight ref guarantees a single creation request even if
  // the control is activated twice (double click / StrictMode).
  const executeShelterCreation = async (draft: CreateProjectInput) => {
    if (createInFlightRef.current) return;
    createInFlightRef.current = true;
    setIsCreating(true);
    setCreateError(null);
    try {
      await createNewProject(draft);
      clearPendingDraft();
      setIsAuthGateOpen(false);
      // Preserve the original post-wizard behaviour: close the modal, reset
      // the step and enter the simulation workspace with the new shelter.
      handleFinish();
    } catch (err) {
      const e = err as { status?: number; message?: string };
      if (e?.status === 401) {
        // Expired/invalid token: retain the draft and ask for sign-in again;
        // the gate's success callback retries creation automatically.
        stashPendingDraft(draft);
        setCreateError('Your session has expired. Please sign in again to create your shelter.');
        setIsAuthGateOpen(true);
      } else {
        setCreateError(
          e?.message || 'Could not create your shelter. Please review the details and try again.'
        );
      }
    } finally {
      createInFlightRef.current = false;
      setIsCreating(false);
    }
  };

  const handleCreateMyShelter = () => {
    if (createInFlightRef.current || isCreating) return;
    setCreateError(null);
    const draft = buildProjectInput();
    if (authToken) {
      // Already authenticated — create directly, no auth screen.
      void executeShelterCreation(draft);
    } else {
      // Guest: safely store the completed wizard payload, then reveal the
      // existing Login / Sign Up screen as a gate over the mounted wizard.
      stashPendingDraft(draft);
      setIsAuthGateOpen(true);
    }
  };

  // Invoked by the reused LoginPage after a successful login or registration.
  const handleAuthGateSuccess = () => {
    const draft = pendingDraftRef.current ?? readStoredDraft() ?? buildProjectInput();
    stashPendingDraft(draft);
    // Reveal the wizard's creating state; the gate re-opens automatically if
    // the creation call reports an expired session (401).
    setIsAuthGateOpen(false);
    void executeShelterCreation(draft);
  };

  const handleAuthGateCancel = () => {
    setIsAuthGateOpen(false);
    setCreateError(null);
    // Keep the stashed draft and all wizard state so the guest can retry.
  };

  const handleNextStep = () => {
    if (step === 2) {
      updateDesign({ shelter_type: 'Community Shelter' });
    }
    if (step === 3 && hasDetectedDimensions) {
      // Make sure the model-detected dimensions are applied to the design.
      handleApplyDimensions();
    }
    setStep(s => Math.min(5, s + 1));
  };

  const handleProcessFile = async (
    file: File,
    refM?: number,
    scale?: string,
    refSide?: 'frontage' | 'depth'
  ): Promise<FloorPlanAnalysisResponse | null> => {
    const validExtensions = ['.png', '.jpg', '.jpeg', '.pdf'];
    const hasValidExt = validExtensions.some(ext => file.name.toLowerCase().endsWith(ext));
    if (!hasValidExt) {
      setAnalysisError('Unsupported file type. Please upload a PNG, JPG, JPEG, or PDF floor plan.');
      return null;
    }

    setUploadedFile(file);
    setIsAnalyzing(true);
    setAnalysisError(null);
    setShowAiPreview(false);

    try {
      const result = await analyzeFloorPlanApi(
        file,
        refM,
        undefined,
        scale,
        undefined,
        currentDesign?.id,
        floorPlanAiMode,
        refSide
      );
      setFloorPlanAnalysis(result);
      setReviewedRooms(result.rooms && result.rooms.length > 0 ? result.rooms : null);
      clearAnalysis();
      if (result.has_dimensions && result.length_m && result.width_m) {
        // Automatically populate existing Length and Width fields. An
        // auto_estimate is filled in but still needs explicit confirmation.
        updateDesign({
          length_m: result.length_m,
          width_m: result.width_m,
          floorplan_id: result.floorplan_id
        });
        setDimensionsApplied(result.dimension_source !== 'auto_estimate' && !result.needs_review);
      } else if (result.floorplan_id) {
        updateDesign({
          floorplan_id: result.floorplan_id
        });
        setDimensionsApplied(false);
      }
      return result;
    } catch (err: any) {
      console.error('Floor plan analysis error:', err);
      setAnalysisError(err.message || 'Failed to analyze floor plan. Please verify the file and try again.');
      return null;
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleProcessFile(file);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      handleProcessFile(file);
    }
  };

  const handleRemoveFile = () => {
    setUploadedFile(null);
    setFloorPlanAnalysis(null);
    setAnalysisError(null);
    setDimensionsApplied(false);
    setShowAiPreview(false);
    setShowRecalibrationForm(false);
    setCalibrationRefM('');
    setCalibrationSide('frontage');
    setReviewedRooms(null);
    clearAnalysis();
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleCalibrate = async () => {
    if (!uploadedFile) return;
    const refM = parseFloat(calibrationRefM);
    if (!Number.isFinite(refM) || refM < 1.5 || refM > 30) {
      // Reject out-of-range overrides without touching the existing calibration.
      setAnalysisError(
        'Reference measurement must be between 1.5 m and 30 m. Your previous calibration was kept unchanged.'
      );
      return;
    }
    setIsCalibrating(true);
    try {
      // Reference length applies to the side the user actually measured
      // (frontage = left-right span, depth = top-bottom span). Close the form
      // only on success so an error keeps the current calibration and inputs.
      const result = await handleProcessFile(uploadedFile, refM, undefined, calibrationSide);
      if (result) {
        setShowRecalibrationForm(false);
        setCalibrationRefM('');
      }
    } finally {
      setIsCalibrating(false);
    }
  };

  const handleCalibrateByScale = async () => {
    if (!uploadedFile) return;
    setIsCalibrating(true);
    try {
      const result = await handleProcessFile(uploadedFile, undefined, calibrationScale || undefined);
      if (result) setShowRecalibrationForm(false);
    } finally {
      setIsCalibrating(false);
    }
  };

  const handleResetToAutoDetection = async () => {
    if (!uploadedFile) return;
    setIsCalibrating(true);
    try {
      const result = await handleProcessFile(uploadedFile);
      if (result) setShowRecalibrationForm(false);
    } finally {
      setIsCalibrating(false);
    }
  };

  const handleApplyDimensions = () => {
    if (floorPlanAnalysis?.length_m && floorPlanAnalysis?.width_m) {
      updateDesign({
        length_m: floorPlanAnalysis.length_m,
        width_m: floorPlanAnalysis.width_m
      });
      setDimensionsApplied(true);
      if (floorPlanAnalysis.floorplan_id) {
        saveFloorPlanMeasurementsApi(
          floorPlanAnalysis.floorplan_id,
          floorPlanAnalysis.length_m,
          floorPlanAnalysis.width_m,
          currentDesign.height_m
        );
      }
    }
  };

  // Calibration controls shared by the "needs calibration" panel and the
  // "recalibrate / override" form shown after automatic calibration.
  const renderCalibrationForm = () => {
    if (!floorPlanAnalysis) return null;
    const horizontalSpan = Math.round(floorPlanAnalysis.horizontal_px ?? floorPlanAnalysis.pixel_length ?? 0);
    const verticalSpan = Math.round(floorPlanAnalysis.vertical_px ?? floorPlanAnalysis.pixel_width ?? 0);
    const scaleSupported = Boolean(floorPlanAnalysis.scale_ratio_supported);
    const isPdf = (uploadedFile?.name || '').toLowerCase().endsWith('.pdf');
    const isOverriding = Boolean(floorPlanAnalysis.has_dimensions);
    const isAutoEstimate = floorPlanAnalysis.dimension_source === 'auto_estimate' || Boolean(floorPlanAnalysis.needs_review);
    const canReDetect = ['reference', 'scale_ratio'].includes(floorPlanAnalysis.dimension_source || '');

    return (
      <div className="space-y-3">
        {/* 1. Known side reference measurement */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[10px] font-bold uppercase tracking-wider text-amber-900/90 flex items-center gap-1">
              <Ruler className="w-3 h-3" />
              {isAutoEstimate
                ? 'Replace auto-estimate with a known side length'
                : isOverriding
                  ? 'Override with a known side length'
                  : 'Calibrate with one known side length'}
            </span>
            <span className="text-[10px] text-amber-800/80">
              {isAutoEstimate
                ? 'Replaces the estimated dimensions'
                : isOverriding
                  ? 'Replaces the automatically detected dimensions'
                  : 'Use a side you measured on site (1.5–30 m)'}
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-end">
            <div className="sm:col-span-5">
              <label className="block text-[10px] font-bold text-amber-900/80 mb-1">
                Which side did you measure?
              </label>
              <div className="grid grid-cols-2 gap-1 bg-white rounded-lg border border-amber-300 p-1">
                <button
                  type="button"
                  onClick={() => setCalibrationSide('frontage')}
                  aria-pressed={calibrationSide === 'frontage'}
                  title="Horizontal side, left to right (maps to Length)"
                  className={`px-2 py-1 rounded-md text-[10px] font-bold transition-colors ${
                    calibrationSide === 'frontage'
                      ? 'bg-forest text-white shadow-xs'
                      : 'text-forest hover:bg-mint/40'
                  }`}
                >
                  Frontage · {horizontalSpan} px
                </button>
                <button
                  type="button"
                  onClick={() => setCalibrationSide('depth')}
                  aria-pressed={calibrationSide === 'depth'}
                  title="Vertical side, top to bottom (maps to Width)"
                  className={`px-2 py-1 rounded-md text-[10px] font-bold transition-colors ${
                    calibrationSide === 'depth'
                      ? 'bg-forest text-white shadow-xs'
                      : 'text-forest hover:bg-mint/40'
                  }`}
                >
                  Depth · {verticalSpan} px
                </button>
              </div>
            </div>
            <div className="sm:col-span-4">
              <label
                htmlFor="calibration-ref-m"
                className="block text-[10px] font-bold text-amber-900/80 mb-1"
              >
                {calibrationSide === 'frontage'
                  ? 'Known frontage left → right (m)'
                  : 'Known depth top → bottom (m)'}
              </label>
              <input
                id="calibration-ref-m"
                type="number"
                step="0.1"
                min="1.5"
                max="30"
                placeholder="e.g. 9.0 (1.5–30 m)"
                value={calibrationRefM}
                onChange={e => setCalibrationRefM(e.target.value)}
                className="w-full text-xs font-bold text-forest bg-white border border-amber-300 rounded-lg px-2.5 py-1.5 focus:ring-1 focus:ring-forest outline-none"
              />
            </div>
            <div className="sm:col-span-3">
              <button
                type="button"
                onClick={handleCalibrate}
                disabled={isCalibrating || isAnalyzing || !calibrationRefM}
                className="w-full px-3 py-1.5 rounded-lg bg-forest hover:bg-teal-dark text-white font-bold text-xs flex items-center justify-center space-x-1 shadow-xs disabled:opacity-50 transition-all"
              >
                {isCalibrating ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Ruler className="w-3.5 h-3.5" />
                )}
                <span>{isOverriding ? 'Apply Override' : 'Calibrate'}</span>
              </button>
            </div>
          </div>
          <p className="text-[10px] leading-relaxed text-amber-800/80">
            {calibrationSide === 'frontage'
              ? `Frontage = ${horizontalSpan} px across the detected outline (left → right); this becomes Length, and Width is derived in proportion.`
              : `Depth = ${verticalSpan} px across the detected outline (top → bottom); this becomes Width, and Length is derived in proportion.`}
            {' '}Allowed range: 1.5–30 m; out-of-range values are rejected and the current calibration stays unchanged.
          </p>
        </div>

        {/* 2. Drawing scale - only possible when the file has a known physical DPI */}
        {scaleSupported ? (
          <div className="space-y-1.5 pt-2 border-t border-amber-200/70">
            <label className="block text-[10px] font-bold uppercase tracking-wider text-amber-900/90">
              Or use the drawing scale{' '}
              {isPdf
                ? '(PDF rendered at 144 DPI)'
                : `(${Math.round(floorPlanAnalysis.embedded_dpi || 0)} DPI scan)`}
            </label>
            <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-end">
              <div className="sm:col-span-5">
                <select
                  value={calibrationScale}
                  onChange={e => setCalibrationScale(e.target.value)}
                  aria-label="Drawing scale"
                  className="w-full text-xs font-bold text-forest bg-white border border-amber-300 rounded-lg px-2 py-1.5 focus:ring-1 focus:ring-forest outline-none"
                >
                  <option value="1:50">1:50</option>
                  <option value="1:100">1:100</option>
                  <option value="1:200">1:200</option>
                  <option value="1:500">1:500</option>
                </select>
              </div>
              <div className="sm:col-span-4">
                <button
                  type="button"
                  onClick={handleCalibrateByScale}
                  disabled={isCalibrating || isAnalyzing}
                  className="w-full px-3 py-1.5 rounded-lg border border-forest/30 bg-white hover:bg-mint/30 text-forest font-bold text-xs flex items-center justify-center space-x-1 disabled:opacity-50 transition-colors"
                >
                  {isCalibrating ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Ruler className="w-3.5 h-3.5" />
                  )}
                  <span>Use Scale</span>
                </button>
              </div>
            </div>
          </div>
        ) : (
          <p className="text-[10px] leading-relaxed text-amber-800/80 pt-2 border-t border-amber-200/70">
            Drawing-scale mode is unavailable for this image: PNG/JPG plans only support a scale when they
            carry a print-resolution (≥ 150 DPI) tag
            {floorPlanAnalysis.embedded_dpi ? ` — this file has ${Math.round(floorPlanAnalysis.embedded_dpi)} DPI` : ' — this image has no DPI metadata'}.
            Upload a PDF or a ≥ 150-DPI scan to use 1:50 / 1:100, or enter a known side length above.
          </p>
        )}

        {isOverriding && canReDetect && (
          <div className="pt-1">
            <button
              type="button"
              onClick={handleResetToAutoDetection}
              disabled={isCalibrating || isAnalyzing}
              className="text-[10px] font-bold text-forest underline underline-offset-2 hover:text-teal-dark disabled:opacity-50"
            >
              Re-detect automatically (ignore my override)
            </button>
          </div>
        )}
      </div>
    );
  };

  const dimensionSourceLabel = (() => {
    switch (floorPlanAnalysis?.dimension_source) {
      case 'printed_labels':
        return 'Read from printed plan labels';
      case 'scale_ratio':
        return 'Derived from drawing scale';
      case 'reference':
        return 'Calibrated from your reference';
      case 'auto_estimate':
        return 'Auto-estimated from plan shape (needs review)';
      default:
        return 'Detected from plan';
    }
  })();
  const printedConflict = floorPlanAnalysis?.printed_dimensions?.conflict || null;

  return (
    <>
      {/* Post-wizard authentication gate: reuses the existing Login/Sign Up
          screen as a full-screen overlay. The wizard stays mounted underneath,
          so every entered value and local wizard state is preserved. */}
      {isAuthGateOpen && (
        <div className="fixed inset-0 z-[70] overflow-y-auto">
          <LoginPage
            embedded
            onAuthSuccess={handleAuthGateSuccess}
            onCancel={handleAuthGateCancel}
            gateError={createError}
          />
        </div>
      )}

      <div className="fixed inset-0 z-50 overflow-y-auto bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="relative bg-white w-full max-w-2xl sm:max-w-3xl rounded-3xl shadow-2xl border border-[#E0DED3] overflow-hidden animate-in fade-in zoom-in-95 duration-200">
        
        {/* ============================================================== */}
        {/* HEADER SECTION (Deep Emerald Header Matching Reference Images) */}
        {/* ============================================================== */}
        <div className="relative bg-gradient-to-r from-[#075C55] via-[#064E48] to-[#043B34] text-white px-6 sm:px-8 py-6 overflow-hidden">
          
          {/* Subtle Decorative Leaves Watermark in Background */}
          <svg
            className="absolute right-0 top-0 bottom-0 h-full w-64 text-emerald-900/40 pointer-events-none select-none"
            viewBox="0 0 200 120"
            fill="currentColor"
          >
            <path d="M140,10 C165,25 185,55 195,85 C175,75 155,50 140,10 Z" opacity="0.3" />
            <path d="M110,30 C135,40 155,70 160,100 C140,85 125,60 110,30 Z" opacity="0.4" />
            <path d="M75,60 C100,65 120,90 125,120 C105,105 90,85 75,60 Z" opacity="0.3" />
            <path d="M165,15 C180,25 195,45 200,65 C185,55 175,35 165,15 Z" opacity="0.5" />
            <path d="M130,0 C145,15 155,35 160,55 C145,45 135,25 130,0 Z" opacity="0.4" />
          </svg>

          <div className="relative z-10 flex items-start justify-between">
            <div className="flex items-start space-x-4">
              
              {/* Header Illustration Icon */}
              <div className="shrink-0 w-14 h-14 rounded-2xl bg-white/10 backdrop-blur-xs p-1 flex items-center justify-center border border-white/15 shadow-sm">
                <img
                  src={step === 4 ? '/materials/header_material_icon.png' : '/locations/header_map_pin.jpg'}
                  alt="Step icon"
                  className="w-full h-full object-contain rounded-xl"
                  onError={(e) => {
                    (e.target as HTMLElement).style.display = 'none';
                  }}
                />
              </div>

              {/* Header Title & Subtitle */}
              <div>
                <div className="flex items-center space-x-2">
                  <span className="text-xs font-semibold tracking-wide text-[#A8D5BA] uppercase">
                    Step {step} of 5 • {step === 1 ? 'Location' : step === 2 ? 'Typology' : step === 3 ? 'Dimensions' : step === 4 ? 'Material Planning' : 'Orientation'}
                  </span>
                </div>
                <h2 className="text-xl sm:text-2xl font-bold font-sans tracking-tight text-white mt-1">
                  {step === 1 && "Where is your shelter located?"}
                  {step === 2 && "What are you designing?"}
                  {step === 3 && "How big is the shelter?"}
                  {step === 4 && "What materials do you have?"}
                  {step === 5 && "How is it oriented?"}
                </h2>
                <p className="text-xs sm:text-sm text-white/80 font-normal mt-1 max-w-xl leading-relaxed">
                  {step === 1 && "Choose a location or enter your own. We'll analyze the climate and recommend an optimal design for your area."}
                  {step === 2 && "Community Shelter is the selected shelter type."}
                  {step === 3 && "Upload your floor plan — the model detects the shelter's length and width automatically."}
                  {step === 4 && "Tell us what materials are available to you. We'll analyze them and suggest additional materials for your climate."}
                  {step === 5 && "Orient the primary facade and windows to maximize passive solar gains."}
                </p>
              </div>

            </div>

            {/* Close Button */}
            <button
              onClick={() => setIsOnboardingOpen(false)}
              className="p-2 rounded-full text-white/80 hover:text-white hover:bg-white/15 transition-colors shrink-0"
              title="Close"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

        </div>

        {/* ============================================================== */}
        {/* MODAL BODY                                                     */}
        {/* ============================================================== */}
        <div className="p-5 sm:p-7 max-h-[72vh] overflow-y-auto space-y-5 bg-[#FBF8F2]">
          
          {/* Status Message or Error Alert */}
          {statusMessage && (
            <div className="bg-[#E5EFE2] border border-[#A5D6A7] text-[#075C55] px-4 py-2.5 rounded-xl text-xs font-bold flex items-center space-x-2 shadow-2xs animate-in fade-in">
              <CheckCircle2 className="w-4 h-4 text-[#075C55] shrink-0" />
              <span>{statusMessage}</span>
            </div>
          )}

          {locationError && (
            <div className="bg-rose-50 border border-rose-200 text-rose-700 px-4 py-2.5 rounded-xl text-xs font-semibold flex items-center space-x-2 animate-in fade-in">
              <AlertCircle className="w-4 h-4 text-rose-500 shrink-0" />
              <span>{locationError}</span>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* STEP 1: REDESIGNED LOCATION SELECTION                         */}
          {/* ------------------------------------------------------------ */}
          {step === 1 && (
            <div className="space-y-6">
              
              {/* TWO LARGE HORIZONTAL ACTION CARDS */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                
                {/* CARD 1: Use My Current Location */}
                <button
                  type="button"
                  onClick={handleDetectLocation}
                  disabled={isLocating}
                  className="group p-4 rounded-2xl bg-[#EAF2E8] border border-[#C8DFC3] hover:border-[#167A68] hover:bg-[#E3EFE0] transition-all duration-150 flex items-center justify-between text-left shadow-2xs hover:shadow-xs active:scale-[0.99] cursor-pointer"
                >
                  <div className="flex items-center space-x-3.5">
                    <div className="w-12 h-12 rounded-2xl bg-[#D6E8D2] flex items-center justify-center shrink-0 text-[#167A68] group-hover:scale-105 transition-transform">
                      {isLocating ? (
                        <Loader2 className="w-6 h-6 animate-spin text-[#167A68]" />
                      ) : (
                        <Crosshair className="w-6 h-6 text-[#167A68]" />
                      )}
                    </div>
                    <div>
                      <h3 className="font-bold text-[#075C55] text-sm sm:text-base">
                        {isLocating ? "Detecting location..." : "Use my current location"}
                      </h3>
                      <p className="text-xs text-gray-600 mt-0.5">
                        Detect your location automatically
                      </p>
                    </div>
                  </div>
                  <ChevronRight className="w-5 h-5 text-gray-400 group-hover:text-[#075C55] group-hover:translate-x-0.5 transition-all" />
                </button>

                {/* CARD 2: Search Any Location */}
                <button
                  type="button"
                  onClick={() => setIsSearchOpen(!isSearchOpen)}
                  className={`group p-4 rounded-2xl bg-white border ${
                    isSearchOpen ? 'border-[#167A68] ring-2 ring-[#167A68]/20' : 'border-[#E2DFD2] hover:border-[#167A68]'
                  } transition-all duration-150 flex items-center justify-between text-left shadow-2xs hover:shadow-xs active:scale-[0.99] cursor-pointer`}
                >
                  <div className="flex items-center space-x-3.5">
                    <div className="w-12 h-12 rounded-2xl bg-[#FAF6EE] border border-[#E2DFD2] flex items-center justify-center shrink-0 text-[#167A68] group-hover:scale-105 transition-transform">
                      <Search className="w-6 h-6 text-[#167A68]" />
                    </div>
                    <div>
                      <h3 className="font-bold text-[#075C55] text-sm sm:text-base">
                        Search any location
                      </h3>
                      <p className="text-xs text-gray-500 mt-0.5">
                        Enter a city, e.g. Bhopal, Indore, Pune...
                      </p>
                    </div>
                  </div>
                  <ChevronRight
                    className={`w-5 h-5 text-gray-400 group-hover:text-[#075C55] transition-transform ${
                      isSearchOpen ? 'rotate-90 text-[#075C55]' : ''
                    }`}
                  />
                </button>

              </div>

              {/* INTEGRATED SEARCH DROPDOWN / EXPANDED INPUT */}
              {isSearchOpen && (
                <div className="bg-white rounded-2xl border border-[#D5D3C5] p-4 shadow-sm space-y-3 animate-in fade-in slide-in-from-top-2 duration-150">
                  <div className="relative">
                    <Search className="absolute left-3.5 top-3.5 w-4 h-4 text-gray-400" />
                    <input
                      type="text"
                      autoFocus
                      placeholder="Type any city (e.g. Bhopal, Indore, Pune, Jaipur, Denver...)"
                      value={searchQuery}
                      onChange={e => setSearchQuery(e.target.value)}
                      className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#FAF9F5] border border-[#D5D3C5] text-sm font-semibold text-[#075C55] focus:outline-none focus:ring-2 focus:ring-[#075C55]"
                    />
                    {isSearching && (
                      <Loader2 className="absolute right-3.5 top-3.5 w-4 h-4 animate-spin text-gray-400" />
                    )}
                  </div>

                  <div className="max-h-52 overflow-y-auto divide-y divide-[#F0EDE3] border-t border-[#F0EDE3] pt-1">
                    {searchResults.length > 0 ? (
                      searchResults.map(city => (
                        <div
                          key={city.id}
                          onClick={() => handleSelectCity(city)}
                          className="py-2.5 px-3 rounded-xl hover:bg-[#EAF2E8] flex items-center justify-between cursor-pointer transition-colors"
                        >
                          <div>
                            <div className="flex items-center space-x-2">
                              <span className="font-bold text-sm text-[#075C55]">{city.name}</span>
                              <span className="text-[10px] font-semibold bg-[#E2ECE0] text-[#075C55] px-2 py-0.5 rounded-full">
                                {city.climate_category}
                              </span>
                            </div>
                            <span className="text-xs text-gray-500 block">{city.region}, {city.country}</span>
                          </div>
                          <div className="text-right text-[11px] text-gray-400 font-medium">
                            <span>{city.latitude}°N • {city.elevation_m}m</span>
                          </div>
                        </div>
                      ))
                    ) : (
                      <p className="text-xs text-gray-500 py-3 text-center">
                        No matching cities found. Try typing another city or select a recommended region below.
                      </p>
                    )}
                  </div>
                </div>
              )}

              {/* CENTERED DIVIDER */}
              <div className="relative flex items-center justify-center">
                <div className="w-full border-t border-[#E5E1D5]" />
                <span className="absolute bg-[#FBF8F2] px-4 text-xs font-semibold text-gray-500 tracking-wide select-none">
                  Or choose a recommended extreme region
                </span>
              </div>

              {/* 5 RECOMMENDED EXTREME REGION CARDS IN ONE ROW */}
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-3">
                {recommendedRegions.map(reg => {
                  const isSelected = currentDesign.location_id === reg.id;
                  const IconComponent = reg.icon;

                  return (
                    <div
                      key={reg.id}
                      onClick={() => handleSelectRecommended(reg.id, reg.name)}
                      className={`group rounded-2xl border transition-all duration-150 flex flex-col justify-between overflow-hidden cursor-pointer ${
                        isSelected
                          ? 'border-2 border-[#075C55] bg-[#EFF6EE] shadow-sm ring-1 ring-[#075C55]/20'
                          : 'border-[#E6E1D3] hover:border-[#167A68]/60 bg-[#FBF8F2] hover:shadow-xs'
                      }`}
                    >
                      {/* Top Image */}
                      <div className="h-22 w-full overflow-hidden bg-gray-200 relative">
                        <img
                          src={reg.image}
                          alt={reg.name}
                          className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                        />
                        {isSelected && (
                          <div className="absolute top-1.5 right-1.5 bg-[#075C55] text-white p-0.5 rounded-full shadow-xs">
                            <CheckCircle2 className="w-4 h-4" />
                          </div>
                        )}
                      </div>

                      {/* Card Content */}
                      <div className="p-3 flex-1 flex flex-col justify-between space-y-2">
                        <div>
                          <div className="flex items-center space-x-1.5">
                            <IconComponent className={`w-3.5 h-3.5 ${reg.iconColor} shrink-0`} />
                            <h4 className="font-bold text-sm text-[#172321]">{reg.name}</h4>
                          </div>
                          <span className="text-[11px] text-gray-600 font-semibold block mt-0.5">
                            {reg.climate}
                          </span>
                          <p className="text-[10px] text-gray-500 mt-1 line-clamp-2 leading-tight">
                            {reg.desc}
                          </p>
                        </div>

                        {/* Select Button */}
                        <button
                          type="button"
                          className={`w-full py-1.5 px-3 rounded-xl text-xs font-semibold flex items-center justify-center space-x-1 transition-all ${
                            isSelected
                              ? 'bg-[#075C55] text-white font-bold shadow-2xs'
                              : 'bg-[#F4EFE6] hover:bg-[#EAE4D8] border border-[#DDD8CB] text-gray-700'
                          }`}
                        >
                          <span>{isSelected ? 'Selected' : 'Select'}</span>
                          {isSelected ? (
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          ) : (
                            <ArrowRight className="w-3.5 h-3.5" />
                          )}
                        </button>
                      </div>

                    </div>
                  );
                })}
              </div>

              {/* INFORMATION BANNER */}
              <div className="bg-[#E4EEE1] border border-[#CDE0C8] rounded-2xl p-3.5 sm:p-4 flex items-center justify-between gap-3 shadow-2xs">
                <div className="flex items-center space-x-3">
                  <div className="w-8 h-8 rounded-full bg-[#075C55] text-white flex items-center justify-center shrink-0">
                    <Info className="w-4 h-4" />
                  </div>
                  <div>
                    <h4 className="text-xs sm:text-sm font-bold text-[#043B34]">
                      AASHRAY supports both regular and extreme climatic conditions.
                    </h4>
                    <p className="text-[11px] sm:text-xs text-[#064E48]/85 mt-0.5">
                      Get personalized shelter recommendations for any supported location.
                    </p>
                  </div>
                </div>

                <img
                  src="/locations/banner_house.jpg"
                  alt="Sustainable shelter"
                  className="h-12 sm:h-14 w-auto object-contain shrink-0 hidden sm:block rounded-lg"
                  onError={(e) => {
                    (e.target as HTMLElement).style.display = 'none';
                  }}
                />
              </div>

            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* STEP 2: SHELTER TYPE                                         */}
          {/* ------------------------------------------------------------ */}
          {step === 2 && (
            <div className="space-y-4">
              <p className="text-sm text-gray-600">
                AASHRAY designs <strong>Community Shelters</strong>. This shelter type is pre-selected for every
                project.
              </p>
              <div className="p-4 rounded-2xl border-2 border-[#075C55] bg-[#EFF6EE] shadow-xs">
                <div className="flex items-center space-x-3">
                  <span className="text-2xl">🏛️</span>
                  <div className="flex-1">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-[#075C55] text-sm">Community Shelter</span>
                      <CheckCircle2 className="w-4 h-4 text-[#075C55]" />
                    </div>
                    <p className="text-xs text-gray-500 mt-0.5">
                      Public or defensive gathering hall with moderate occupancy, built for climate-responsive thermal comfort.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STEP 3: Size & Floor Plan Upload */}
          {step === 3 && (
            <div className="space-y-6">
              <div>
                <p className="text-sm text-gray-600">
                  Upload your floor plan — the model reads the shelter's external length and width automatically. Dimensions are never typed by hand.
                </p>
              </div>

              {/* SECTION: House Plan Upload Area */}
              <div className="bg-[#FAF9F5] p-5 rounded-2xl border border-[#E5E3D8] space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center space-x-2">
                    <FileText className="w-4 h-4 text-forest" />
                    <span className="text-xs font-bold text-forest uppercase tracking-wider">
                      House Floor Plan (Automatic Dimension Detection)
                    </span>
                  </div>
                  <div className="flex items-center gap-2 flex-wrap justify-end">
                    <select
                      value={floorPlanAiMode}
                      onChange={e => setFloorPlanAiMode(e.target.value as 'auto' | 'cv' | 'off')}
                      disabled={isAnalyzing}
                      title="AI layer for floor plan detection and building understanding"
                      className="text-[10px] font-semibold text-forest bg-white border border-[#D5D3C5] rounded-lg px-2 py-1 focus:ring-1 focus:ring-forest outline-none disabled:opacity-60"
                    >
                      <option value="auto">AI: YOLO26 + Qwen2.5-VL</option>
                      <option value="cv">AI: YOLO26 only (skip Qwen)</option>
                      <option value="off">AI: Off (OpenCV only)</option>
                    </select>
                    {floorPlanAnalysis && (
                      <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full border ${
                        floorPlanAnalysis.needs_review
                          ? 'bg-amber-50 text-amber-900 border-amber-300'
                          : 'bg-mint text-forest border-[#A5D6A7]'
                      }`}>
                        {floorPlanAnalysis.needs_review
                          ? 'Auto-Estimated — Verify'
                          : floorPlanAnalysis.has_dimensions ? 'Dimensions Detected' : 'Requires Calibration'}
                      </span>
                    )}
                  </div>
                </div>

                {/* Hidden File Input */}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".png,.jpg,.jpeg,.pdf"
                  onChange={handleFileChange}
                  className="hidden"
                />

                {/* Drop Zone (when no file is uploaded) */}
                {!uploadedFile && (
                  <div
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    onClick={() => fileInputRef.current?.click()}
                    className={`border-2 border-dashed rounded-2xl p-6 text-center cursor-pointer transition-all ${
                      isDragOver
                        ? 'border-forest bg-mint/30 shadow-inner'
                        : 'border-[#C5C3B6] hover:border-forest/60 bg-white shadow-2xs'
                    }`}
                  >
                    <div className="flex flex-col items-center justify-center space-y-2">
                      <div className="w-12 h-12 rounded-full bg-mint/50 flex items-center justify-center text-forest">
                        <Upload className="w-6 h-6" />
                      </div>
                      <div>
                        <p className="text-sm font-bold text-forest">
                          Drag and drop your floor plan here
                        </p>
                        <p className="text-xs text-gray-500 mt-0.5">
                          or click to browse from your computer
                        </p>
                      </div>
                      <div className="pt-2 flex items-center justify-center space-x-2 text-[11px] text-gray-400 font-medium">
                        <span className="px-2 py-0.5 bg-[#FAF9F5] rounded border border-[#E5E3D8]">PNG</span>
                        <span className="px-2 py-0.5 bg-[#FAF9F5] rounded border border-[#E5E3D8]">JPG</span>
                        <span className="px-2 py-0.5 bg-[#FAF9F5] rounded border border-[#E5E3D8]">JPEG</span>
                        <span className="px-2 py-0.5 bg-[#FAF9F5] rounded border border-[#E5E3D8]">PDF</span>
                      </div>
                    </div>
                  </div>
                )}

                {/* File Uploaded Header & Actions */}
                {uploadedFile && (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between bg-white px-3.5 py-2.5 rounded-xl border border-[#D5D3C5]">
                      <div className="flex items-center space-x-2.5 overflow-hidden">
                        <div className="p-1.5 rounded-lg bg-mint/60 text-forest shrink-0">
                          <FileText className="w-4 h-4" />
                        </div>
                        <div className="truncate text-left">
                          <p className="text-xs font-bold text-forest truncate max-w-[200px] sm:max-w-xs">
                            {uploadedFile.name}
                          </p>
                          <p className="text-[10px] text-gray-400">
                            {(uploadedFile.size / 1024).toFixed(1)} KB • {uploadedFile.type || 'Architectural Plan'}
                          </p>
                        </div>
                      </div>

                      <div className="flex items-center space-x-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          disabled={isAnalyzing}
                          className="px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-gray-600 hover:text-forest hover:bg-[#FAF9F5] border border-[#E5E3D8] transition-colors flex items-center space-x-1"
                        >
                          <RefreshCw className="w-3 h-3" />
                          <span>Replace</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleRemoveFile}
                          disabled={isAnalyzing}
                          className="p-1.5 rounded-lg text-gray-400 hover:text-red-600 hover:bg-red-50 border border-transparent transition-colors"
                          title="Remove floor plan"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>

                    {/* Analyzing Loader State */}
                    {isAnalyzing && (
                      <div className="bg-white rounded-xl border border-[#E5E3D8] p-6 text-center space-y-2">
                        <Loader2 className="w-6 h-6 animate-spin text-forest mx-auto" />
                        <p className="text-xs font-bold text-forest">
                          Analyzing floor plan geometry, AI detections & building understanding...
                        </p>
                        <p className="text-[11px] text-gray-500">
                          OpenCV walls & scale calibration + YOLO26 object detection + Qwen2.5-VL plan reading
                          (AI understanding can take longer on CPU).
                        </p>
                      </div>
                    )}

                    {/* Error State */}
                    {analysisError && !isAnalyzing && (
                      <div className="bg-red-50 border border-red-200 text-red-800 p-3.5 rounded-xl text-xs space-y-2">
                        <div className="flex items-start space-x-2.5">
                          <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                          <div className="flex-1">
                            <p className="font-semibold">Analysis Notice</p>
                            <p className="text-[11px] mt-0.5">{analysisError}</p>
                          </div>
                        </div>
                        {uploadedFile && (
                          <div className="flex justify-end pt-1">
                            <button
                              type="button"
                              onClick={() => handleProcessFile(uploadedFile)}
                              className="px-3 py-1 bg-red-100 hover:bg-red-200 text-red-800 rounded-lg text-[11px] font-bold transition-colors"
                            >
                              Retry Analysis
                            </button>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Visual Dimension Verification Preview */}
                    {floorPlanAnalysis && !isAnalyzing && (
                      <div className="space-y-3">
                        <div className="relative bg-white rounded-xl border border-[#D5D3C5] overflow-hidden">
                          <div className="p-2 border-b border-[#EFECE0] bg-[#FAF9F5] flex items-center justify-between gap-2 text-[11px] text-gray-500 flex-wrap">
                            <span className="font-semibold text-forest">
                              {showAiPreview && floorPlanAnalysis.ai_preview_image
                                ? 'AI Detection & Understanding Preview'
                                : 'Visual Dimension Verification'}
                            </span>
                            {floorPlanAnalysis.ai_preview_image ? (
                              <div className="flex items-center gap-1 bg-white rounded-lg border border-[#E5E3D8] p-0.5">
                                <button
                                  type="button"
                                  onClick={() => setShowAiPreview(false)}
                                  className={`px-2 py-0.5 rounded-md text-[10px] font-bold flex items-center gap-1 transition-colors ${
                                    !showAiPreview ? 'bg-forest text-white' : 'text-gray-600 hover:bg-[#FAF9F5]'
                                  }`}
                                >
                                  <Ruler className="w-3 h-3" />
                                  Dimensions
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setShowAiPreview(true)}
                                  className={`px-2 py-0.5 rounded-md text-[10px] font-bold flex items-center gap-1 transition-colors ${
                                    showAiPreview ? 'bg-forest text-white' : 'text-gray-600 hover:bg-[#FAF9F5]'
                                  }`}
                                >
                                  <Eye className="w-3 h-3" />
                                  AI overlay
                                </button>
                              </div>
                            ) : (
                              <span>Detected envelope & measurement markers</span>
                            )}
                          </div>
                          <div className="p-2 flex items-center justify-center max-h-72 overflow-hidden bg-slate-50">
                            <img
                              src={
                                showAiPreview && floorPlanAnalysis.ai_preview_image
                                  ? floorPlanAnalysis.ai_preview_image
                                  : floorPlanAnalysis.preview_image || floorPlanAnalysis.raw_preview_image
                              }
                              alt={
                                showAiPreview && floorPlanAnalysis.ai_preview_image
                                  ? 'Floor plan with YOLO26 detections and Qwen2.5-VL room suggestions'
                                  : 'Floor plan with detected dimensions'
                              }
                              className="max-h-64 w-auto object-contain rounded-lg shadow-2xs"
                            />
                          </div>
                        </div>

                        {/* CASE 1: Dimensions resolved (printed labels / drawing scale / user reference) */}
                        {floorPlanAnalysis.has_dimensions ? (
                          <div className="bg-mint/40 border border-[#A5D6A7] rounded-xl p-3.5 space-y-2.5">
                            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                              <div>
                                <div className="flex items-center space-x-1.5 text-forest font-bold text-xs">
                                  <CheckCircle2 className="w-4 h-4 text-forest" />
                                  <span>
                                    {floorPlanAnalysis.dimension_source === 'printed_labels'
                                      ? 'Dimensions Read from Printed Plan Labels'
                                      : floorPlanAnalysis.dimension_source === 'scale_ratio'
                                        ? 'Dimensions Derived from Drawing Scale'
                                        : floorPlanAnalysis.dimension_source === 'reference'
                                          ? 'Dimensions Calibrated from Your Reference'
                                          : floorPlanAnalysis.dimension_source === 'auto_estimate' || floorPlanAnalysis.needs_review
                                            ? 'Dimensions Auto-Estimated — Please Verify'
                                            : 'Dimensions Detected Successfully'}
                                  </span>
                                </div>
                                <div className="text-sm font-extrabold text-forest mt-0.5">
                                  Length: {Number(floorPlanAnalysis.length_m).toFixed(2)} m &nbsp;•&nbsp; Width: {Number(floorPlanAnalysis.width_m).toFixed(2)} m
                                </div>
                              </div>

                              <div className="flex items-center gap-1.5 flex-wrap">
                                <button
                                  type="button"
                                  onClick={() => setShowRecalibrationForm(v => !v)}
                                  disabled={isAnalyzing}
                                  className="px-3 py-1.5 rounded-xl text-[11px] font-bold border border-forest/30 bg-white/80 hover:bg-white text-forest transition-colors flex items-center space-x-1 disabled:opacity-50"
                                >
                                  <Ruler className="w-3.5 h-3.5" />
                                  <span>{showRecalibrationForm ? 'Hide Override' : 'Recalibrate / Override'}</span>
                                </button>
                                <button
                                  type="button"
                                  onClick={handleApplyDimensions}
                                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all shadow-xs flex items-center space-x-1.5 ${
                                    dimensionsApplied
                                      ? 'bg-forest text-white'
                                      : 'bg-forest hover:bg-teal-dark text-white'
                                  }`}
                                >
                                  <Check className="w-3.5 h-3.5" />
                                  <span>{dimensionsApplied ? 'Applied to Model' : 'Confirm & Apply'}</span>
                                </button>
                              </div>
                            </div>

                            {floorPlanAnalysis.message && (
                              <p className="text-[11px] text-forest/90 leading-relaxed">
                                {floorPlanAnalysis.message}
                              </p>
                            )}

                            {floorPlanAnalysis.needs_review && (
                              <p className="text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5 leading-relaxed">
                                This is a labelled auto-estimate: {Number(floorPlanAnalysis.auto_estimate?.prior_area_m2 ?? 16)} m²
                                footprint prior with the drawing's aspect ratio (confidence{' '}
                                {Math.round(Number(floorPlanAnalysis.auto_estimate?.confidence ?? floorPlanAnalysis.confidence) * 100)}%).
                                Verify it against a real measurement, or use Recalibrate / Override below — lengths outside
                                1.5–30 m are rejected and the current calibration is kept.
                              </p>
                            )}

                            <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-[#A5D6A7]/50 text-[11px] text-forest/90">
                              <span className="bg-white/80 px-2 py-0.5 rounded-md font-medium border border-[#A5D6A7]">
                                Source: <strong>{dimensionSourceLabel}</strong>
                              </span>
                              {floorPlanAnalysis.detected_scale && (
                                <span className="bg-white/80 px-2 py-0.5 rounded-md font-medium border border-[#A5D6A7]">
                                  Scale: <strong>{floorPlanAnalysis.detected_scale}</strong>
                                </span>
                              )}
                              <span className="bg-white/80 px-2 py-0.5 rounded-md font-medium border border-[#A5D6A7]">
                                Confidence: <strong>{Math.round(floorPlanAnalysis.confidence * 100)}%</strong>
                              </span>
                              <span className="text-forest text-[11px] italic">
                                {dimensionsApplied
                                  ? '✓ Detected dimensions applied to the shelter model.'
                                  : 'Click Confirm to apply these detected dimensions to the shelter model.'}
                              </span>
                            </div>

                            {showRecalibrationForm && (
                              <div className="bg-white/80 border border-[#A5D6A7] rounded-lg p-3">
                                {renderCalibrationForm()}
                              </div>
                            )}
                          </div>
                        ) : (
                          /* CASE 2: Not calibrated yet (Never Guess!) */
                          <div className="bg-amber-50 border border-amber-200 text-amber-900 rounded-xl p-3.5 space-y-3">
                            <div className="flex items-start space-x-2">
                              <AlertCircle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                              <div className="text-xs">
                                <p className="font-bold text-amber-900">
                                  {printedConflict
                                    ? 'Printed Dimensions Could Not Be Verified'
                                    : 'Rooms Located — Manual Calibration Recommended'}
                                </p>
                                <p className="text-amber-800 text-[11px] mt-0.5 leading-relaxed">
                                  {printedConflict
                                    ? `${printedConflict}. Enter one known side length below to calibrate, or upload again to use the labelled auto-estimate.`
                                    : 'AASHRAY has located the rooms and walls, but a 2D floor-plan image alone cannot reveal real-world meters. Enter one known side length you measured on site (1.5–30 m), or use the drawing scale when available.'}
                                </p>
                              </div>
                            </div>

                            {renderCalibrationForm()}
                          </div>
                        )}

                        <FloorPlanAIPanel
                          ai={floorPlanAnalysis.ai}
                          rooms={floorPlanAnalysis.rooms}
                        />

                        {floorPlanAnalysis.floorplan_id && (
                          <RoomReviewEditor
                            floorplanId={floorPlanAnalysis.floorplan_id}
                            rooms={reviewedRooms ?? floorPlanAnalysis.rooms ?? []}
                            lengthM={currentDesign.length_m}
                            widthM={currentDesign.width_m}
                            calibrated={Boolean(floorPlanAnalysis.has_dimensions)}
                            aspectRatio={
                              floorPlanAnalysis.has_dimensions &&
                              floorPlanAnalysis.length_m &&
                              floorPlanAnalysis.width_m
                                ? floorPlanAnalysis.width_m / floorPlanAnalysis.length_m
                                : floorPlanAnalysis.horizontal_px && floorPlanAnalysis.vertical_px
                                  ? floorPlanAnalysis.vertical_px / floorPlanAnalysis.horizontal_px
                                  : undefined
                            }
                            onSaved={savedRooms => setReviewedRooms(savedRooms)}
                          />
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* SECTION: Architectural Envelope Dimensions (Model-Detected, Read-Only) */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-forest uppercase tracking-wider">
                    Shelter Dimensions (Length, Width & Height)
                  </span>
                  <span className="text-[11px] text-gray-500">
                    Set automatically from the floor-plan detection model
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-4">
                  <div className="bg-[#FAF9F5] p-4 rounded-2xl border border-[#E5E3D8]">
                    <span className="block text-xs font-bold text-forest uppercase tracking-wider mb-1">
                      Length (m)
                    </span>
                    <div
                      aria-readonly="true"
                      className="w-full text-2xl font-bold text-forest bg-white/70 border border-[#E5E3D8] rounded-xl px-3 py-2 text-center"
                    >
                      {hasDetectedDimensions
                        ? Number(floorPlanAnalysis?.length_m).toFixed(2)
                        : '—'}
                    </div>
                    <span className="text-[11px] text-gray-400 text-center block mt-1">
                      Detected frontage
                    </span>
                  </div>

                  <div className="bg-[#FAF9F5] p-4 rounded-2xl border border-[#E5E3D8]">
                    <span className="block text-xs font-bold text-forest uppercase tracking-wider mb-1">
                      Width (m)
                    </span>
                    <div
                      aria-readonly="true"
                      className="w-full text-2xl font-bold text-forest bg-white/70 border border-[#E5E3D8] rounded-xl px-3 py-2 text-center"
                    >
                      {hasDetectedDimensions
                        ? Number(floorPlanAnalysis?.width_m).toFixed(2)
                        : '—'}
                    </div>
                    <span className="text-[11px] text-gray-400 text-center block mt-1">
                      Detected depth
                    </span>
                  </div>

                  <div className="bg-[#FAF9F5] p-4 rounded-2xl border border-[#E5E3D8]">
                    <span className="block text-xs font-bold text-forest uppercase tracking-wider mb-1">
                      Height (m)
                    </span>
                    <div
                      aria-readonly="true"
                      className="w-full text-2xl font-bold text-forest bg-white/70 border border-[#E5E3D8] rounded-xl px-3 py-2 text-center"
                    >
                      {Number(currentDesign.height_m).toFixed(1)}
                    </div>
                    <span className="text-[11px] text-gray-400 text-center block mt-1">
                      Standard ceiling height
                    </span>
                  </div>
                </div>

                {!hasDetectedDimensions && (
                  <p className="text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded-xl px-3 py-2">
                    Length and width stay blank until the floor-plan model detects them (or you
                    calibrate one known side above). They cannot be typed manually.
                  </p>
                )}

                {hasDetectedDimensions && (
                  <div className="bg-soft-blue/40 border border-[#BBDDFF] rounded-2xl p-4 flex items-center justify-between text-xs text-[#1E3A8A]">
                    <span>Total Floor Area: <strong>{(Number(floorPlanAnalysis?.length_m) * Number(floorPlanAnalysis?.width_m)).toFixed(1)} m²</strong></span>
                    <span>Enclosed Volume: <strong>{(Number(floorPlanAnalysis?.length_m) * Number(floorPlanAnalysis?.width_m) * currentDesign.height_m).toFixed(1)} m³</strong></span>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* STEP 4: REDESIGNED MATERIAL PLANNING (Reference Image Match) */}
          {/* ------------------------------------------------------------ */}
          {step === 4 && (
            <div className="space-y-6">
              
              {/* TWO EQUAL MATERIAL COLUMNS WITH SUBTLE VERTICAL DIVIDER */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 relative">
                
                {/* Vertical Divider (Desktop) */}
                <div className="hidden md:block absolute top-2 bottom-2 left-1/2 -translate-x-1/2 w-[1px] bg-[#E5DCCE]" />

                {/* LEFT COLUMN: Wall Materials */}
                <div className="space-y-4 md:pr-4">
                  <div className="flex items-center space-x-2.5">
                    <img
                      src="/materials/icon_wall_materials.png"
                      alt="Wall materials"
                      className="w-8 h-7 object-contain shrink-0"
                      onError={(e) => {
                        (e.target as HTMLElement).style.display = 'none';
                      }}
                    />
                    <div>
                      <h3 className="text-base font-bold text-[#075C55] tracking-tight">
                        Wall Materials
                      </h3>
                      <p className="text-xs text-gray-500">
                        Select available wall materials:
                      </p>
                    </div>
                  </div>

                  {/* 5 Wall Material Cards in a 2-Column Grid */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {wallMaterialOptions.map(mat => {
                      const isSelected = selectedWallMaterials.includes(mat.id);

                      return (
                        <button
                          key={mat.id}
                          type="button"
                          onClick={() => handleToggleWallMaterial(mat.id)}
                          className={`p-3 rounded-2xl border text-left transition-all duration-150 flex items-center justify-between shadow-2xs hover:shadow-xs active:scale-[0.98] cursor-pointer ${
                            isSelected
                              ? 'bg-[#EAF2E8] border-2 border-[#075C55] text-[#075C55]'
                              : 'bg-[#FDFBF7] border-[#E5DCCE] hover:border-[#075C55]/50 text-[#172321]'
                          }`}
                        >
                          <div className="flex items-center space-x-2.5 min-w-0">
                            <img
                              src={mat.image}
                              alt={mat.name}
                              className="w-8 h-6 object-contain shrink-0"
                            />
                            <span className="font-bold text-xs sm:text-sm truncate">
                              {mat.name}
                            </span>
                          </div>

                          {isSelected ? (
                            <div className="w-5 h-5 rounded-full bg-[#075C55] text-white flex items-center justify-center shrink-0 ml-1">
                              <CheckCircle2 className="w-4 h-4" />
                            </div>
                          ) : (
                            <div className="w-5 h-5 rounded-full border border-gray-300 shrink-0 ml-1" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* RIGHT COLUMN: Roof Materials */}
                <div className="space-y-4 md:pl-4">
                  <div className="flex items-center space-x-2.5">
                    <img
                      src="/materials/icon_roof_materials.png"
                      alt="Roof materials"
                      className="w-8 h-7 object-contain shrink-0"
                      onError={(e) => {
                        (e.target as HTMLElement).style.display = 'none';
                      }}
                    />
                    <div>
                      <h3 className="text-base font-bold text-[#075C55] tracking-tight">
                        Roof Materials
                      </h3>
                      <p className="text-xs text-gray-500">
                        Select available roof materials:
                      </p>
                    </div>
                  </div>

                  {/* 5 Roof Material Cards in a 2-Column Grid */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {roofMaterialOptions.map(mat => {
                      const isSelected = selectedRoofMaterials.includes(mat.id);

                      return (
                        <button
                          key={mat.id}
                          type="button"
                          onClick={() => handleToggleRoofMaterial(mat.id)}
                          className={`p-3 rounded-2xl border text-left transition-all duration-150 flex items-center justify-between shadow-2xs hover:shadow-xs active:scale-[0.98] cursor-pointer ${
                            isSelected
                              ? 'bg-[#EAF2E8] border-2 border-[#075C55] text-[#075C55]'
                              : 'bg-[#FDFBF7] border-[#E5DCCE] hover:border-[#075C55]/50 text-[#172321]'
                          }`}
                        >
                          <div className="flex items-center space-x-2.5 min-w-0">
                            <img
                              src={mat.image}
                              alt={mat.name}
                              className="w-8 h-6 object-contain shrink-0"
                            />
                            <span className="font-bold text-xs sm:text-sm truncate">
                              {mat.name}
                            </span>
                          </div>

                          {isSelected ? (
                            <div className="w-5 h-5 rounded-full bg-[#075C55] text-white flex items-center justify-center shrink-0 ml-1">
                              <CheckCircle2 className="w-4 h-4" />
                            </div>
                          ) : (
                            <div className="w-5 h-5 rounded-full border border-gray-300 shrink-0 ml-1" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

              </div>

              {/* CUSTOM MATERIAL INPUT (Horizontal Pale-Green Bar Matching Reference) */}
              <div className="bg-[#E5EFE2] border border-[#CDE0C8] rounded-2xl p-3 sm:p-4 space-y-2.5 shadow-2xs">
                <div className="flex flex-col sm:flex-row sm:items-center gap-3">
                  <div className="flex items-center space-x-2 shrink-0">
                    <div className="w-6 h-6 rounded-full bg-[#075C55] text-white flex items-center justify-center shrink-0">
                      <Plus className="w-4 h-4" />
                    </div>
                    <span className="font-bold text-xs sm:text-sm text-[#075C55]">
                      Any other materials you have?
                    </span>
                  </div>

                  <div className="flex items-center space-x-2 flex-1">
                    <input
                      type="text"
                      placeholder="e.g. Lime, Tiles, etc."
                      value={customInput}
                      onChange={e => setCustomInput(e.target.value)}
                      onKeyDown={e => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleAddCustomMaterial();
                        }
                      }}
                      className="bg-white rounded-xl border border-[#C5D9BF] px-3.5 py-2 text-xs sm:text-sm text-gray-700 outline-none focus:ring-2 focus:ring-[#075C55] placeholder:text-gray-400 flex-1 shadow-2xs"
                    />
                    <button
                      type="button"
                      onClick={handleAddCustomMaterial}
                      className="px-4 py-2 bg-[#075C55] hover:bg-[#05463E] text-white text-xs font-bold rounded-xl transition-all shadow-xs shrink-0"
                    >
                      Add
                    </button>
                  </div>
                </div>

                {/* Custom Material Pill Tags */}
                {customMaterials.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-[#D5E3D2]">
                    <span className="text-[11px] font-semibold text-[#075C55]">Custom additions:</span>
                    {customMaterials.map(mat => (
                      <span
                        key={mat}
                        className="bg-white border border-[#BBD4B7] text-[#075C55] text-xs font-semibold px-2.5 py-1 rounded-full flex items-center space-x-1.5 shadow-2xs"
                      >
                        <span>{mat}</span>
                        <button
                          type="button"
                          onClick={() => handleRemoveCustomMaterial(mat)}
                          className="hover:text-rose-600 transition-colors"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* ANALYZE MY MATERIALS BUTTON (Prominent Centered Button) */}
              <div className="flex flex-col items-center justify-center pt-1">
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={handleAnalyzeMaterials}
                  className="bg-[#075C55] hover:bg-[#05463E] text-white font-bold text-sm sm:text-base px-8 py-3 rounded-2xl shadow-md hover:shadow-lg transition-all active:scale-95 flex items-center justify-center space-x-2.5 group cursor-pointer"
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin text-white" />
                      <span>Analyzing Climate Compatibility...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 text-solar" />
                      <span>✦ Analyze My Materials</span>
                      <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                    </>
                  )}
                </button>
              </div>

              {/* LIVE ANALYSIS RESULTS FEEDBACK CARD */}
              {analysisResult && (
                <div className="bg-[#EFF6EE] border-2 border-[#075C55] rounded-2xl p-4 space-y-3 shadow-sm animate-in fade-in slide-in-from-top-2 duration-200">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center space-x-2">
                      <Sparkles className="w-5 h-5 text-[#075C55]" />
                      <h4 className="font-bold text-sm text-[#075C55]">
                        {analysisResult.title}
                      </h4>
                    </div>
                    <span className="text-[11px] font-bold bg-[#075C55] text-white px-3 py-1 rounded-full shadow-2xs">
                      {analysisResult.badge}
                    </span>
                  </div>

                  <p className="text-xs text-gray-600">
                    {analysisResult.description}
                  </p>

                  {analysisResult.recommended.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                      {analysisResult.recommended.map(item => (
                        <div key={item.label} className="bg-white/80 rounded-xl border border-[#C5D9BF] px-3 py-2">
                          <span className="block text-[10px] font-bold uppercase tracking-wider text-gray-400">
                            {item.label}
                          </span>
                          <span className="block text-xs font-bold text-[#075C55] leading-snug">{item.name}</span>
                          {item.detail && (
                            <span className="block text-[10px] text-gray-500 mt-0.5">{item.detail}</span>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="space-y-1.5 pt-1">
                    {analysisResult.suggestions.map((sug, idx) => (
                      <div key={idx} className="flex items-start space-x-2 text-xs text-[#064E48]">
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#167A68] shrink-0 mt-0.5" />
                        <span>{sug}</span>
                      </div>
                    ))}
                  </div>

                  {analysisResult.principle && (
                    <p className="text-[11px] text-gray-500 pt-1 border-t border-[#CDE0C8]">
                      {analysisResult.principle}
                    </p>
                  )}

                  <div className="pt-2 flex justify-end">
                    <button
                      type="button"
                      onClick={() => setStep(5)}
                      className="px-5 py-2 bg-[#075C55] hover:bg-[#05463E] text-white text-xs font-bold rounded-xl shadow-xs transition-all active:scale-95 flex items-center space-x-1.5"
                    >
                      <span>Proceed to Orientation</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              )}

            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* STEP 5: ORIENTATION                                          */}
          {/* ------------------------------------------------------------ */}
          {step === 5 && (
            <div className="space-y-6">
              <p className="text-sm text-gray-600">
                Which direction will the main openings (doors & windows) face?
              </p>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {orientationOptions.map(o => {
                  const isSelected = currentDesign.orientation_deg === o.deg;
                  return (
                    <div
                      key={o.deg}
                      onClick={() => updateDesign({ orientation_deg: o.deg })}
                      className={`p-4 rounded-2xl border-2 cursor-pointer transition-all ${
                        isSelected
                          ? 'border-[#075C55] bg-[#EFF6EE] shadow-xs'
                          : 'border-[#E5E3D8] hover:border-[#075C55]/40 bg-white'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-[#075C55] text-sm">{o.label}</span>
                        {isSelected && <CheckCircle2 className="w-4 h-4 text-[#075C55]" />}
                      </div>
                      <p className="text-xs text-gray-500 mt-1">{o.desc}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

        </div>

        {/* Creation / authentication error (keeps the wizard and its data intact) */}
        {createError && !isAuthGateOpen && (
          <div
            role="alert"
            className="mx-5 sm:mx-7 mb-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs font-semibold text-red-700 flex items-start gap-2"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span className="flex-1">{createError}</span>
            <button
              type="button"
              onClick={() => setCreateError(null)}
              className="text-red-400 hover:text-red-600 transition-colors shrink-0"
              aria-label="Dismiss error"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* ============================================================== */}
        {/* MODAL FOOTER                                                   */}
        {/* ============================================================== */}
        <div className="bg-[#FAF6EF] px-6 py-4 border-t border-[#E8E3D5] flex items-center justify-between">
          
          {step > 1 ? (
            <button
              onClick={() => setStep(step - 1)}
              className="flex items-center space-x-1.5 px-4 py-2 rounded-xl text-gray-600 hover:text-[#075C55] hover:bg-white text-sm font-semibold transition-colors"
            >
              <ArrowLeft className="w-4 h-4" />
              <span>Back</span>
            </button>
          ) : (
            <div className="text-xs text-gray-500 font-medium flex items-center space-x-1.5">
              {currentDesign.location_id ? (
                <span className="text-[#075C55] font-semibold flex items-center space-x-1">
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#167A68]" />
                  <span>Selected: {activeClimate?.name.split(' (')[0] || currentDesign.name}</span>
                </span>
              ) : (
                <span>Please select or search a location to continue</span>
              )}
            </div>
          )}

          {step < 5 ? (
            <button
              disabled={step === 1 && !currentDesign.location_id}
              onClick={handleNextStep}
              className={`flex items-center space-x-2 px-7 py-2.5 rounded-2xl font-bold text-sm shadow-md transition-all ${
                step === 1 && !currentDesign.location_id
                  ? 'bg-gray-300 text-gray-500 cursor-not-allowed opacity-60'
                  : 'bg-[#075C55] hover:bg-[#05463E] text-white active:scale-95'
              }`}
            >
              <span>Next Step</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          ) : (
            <button
              id="create-my-shelter-btn"
              type="button"
              onClick={handleCreateMyShelter}
              disabled={isCreating || isAuthGateOpen}
              aria-busy={isCreating}
              className="flex items-center space-x-2 px-7 py-2.5 rounded-2xl bg-[#075C55] hover:bg-[#05463E] text-white font-bold text-sm shadow-lg hover:shadow-xl transition-all active:scale-95 disabled:opacity-70 disabled:cursor-not-allowed disabled:active:scale-100"
            >
              {isCreating ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Creating Shelter…</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4 text-solar" />
                  <span>Create My Shelter</span>
                </>
              )}
            </button>
          )}

        </div>

      </div>
      </div>
    </>
  );
};
