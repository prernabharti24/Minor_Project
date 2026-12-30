import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Cpu,
  Download,
  FileText,
  Flame,
  GitCompare,
  Play,
  ShieldCheck,
  Sparkles,
  Sun,
  Thermometer,
} from 'lucide-react';
import { useShelter } from '../../context/ShelterContext';
import {
  fetchTemperatureGraphApi,
  getThermalSimulationDownloadUrl,
} from '../../services/api';
import type { ElmerHourlyPoint, HourlyPoint } from '../../types';
import { LayoutPlanPanel } from './LayoutPlanPanel';
import { VerificationPanel } from './VerificationPanel';
import { HybridOptimizerPanel } from './HybridOptimizerPanel';

type HourlyPointLike = ElmerHourlyPoint | HourlyPoint;

export const ResultsPage: React.FC = () => {
  const {
    thermalResult,
    simulationResult,
    setActivePage,
    setIsComparisonOpen,
    setIsReportOpen,
    isLoading,
  } = useShelter();

  const [graphUrl, setGraphUrl] = useState<string | null>(null);
  const [graphError, setGraphError] = useState<string | null>(null);

  const hourlySource = useMemo(
    () =>
      thermalResult?.hourly_data && thermalResult.hourly_data.length > 0
        ? thermalResult.hourly_data
        : simulationResult?.hourly_data || [],
    [thermalResult?.hourly_data, simulationResult?.hourly_data]
  );

  const hourlyValidationError = useMemo(() => {
    if (!hourlySource || hourlySource.length === 0) {
      return 'Simulation hourly temperature series is unavailable.';
    }
    const hasInvalidValues = hourlySource.some(p => {
      const tIn = (p as any).indoor_temp_c ?? (p as any).indoor_temp;
      const tOut = (p as any).outdoor_temp_c ?? (p as any).outdoor_temp;
      return typeof tIn !== 'number' || !Number.isFinite(tIn) || typeof tOut !== 'number' || !Number.isFinite(tOut);
    });
    return hasInvalidValues
      ? 'Simulation hourly temperature series contains missing or invalid values.'
      : null;
  }, [hourlySource]);

  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;

    if (hourlyValidationError) {
      return;
    }

    fetchTemperatureGraphApi(hourlySource)
      .then(url => {
        if (!active) {
          URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        setGraphError(null);
        setGraphUrl(url);
      })
      .catch(err => {
        if (active) {
          setGraphUrl(null);
          setGraphError(err instanceof Error ? err.message : 'Unable to render temperature chart.');
        }
      });

    return () => {
      active = false;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [hourlySource, hourlyValidationError]);

  if (!thermalResult && !simulationResult) {
    return (
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-12 text-center shadow-xs space-y-4">
        <div className="w-14 h-14 bg-forest/10 text-forest rounded-2xl flex items-center justify-center mx-auto">
          <Cpu className="w-7 h-7" />
        </div>
        <h2 className="text-xl font-bold text-forest">No Elmer FEM Simulation Results Yet</h2>
        <p className="text-sm text-gray-600 max-w-md mx-auto">
          Configure your shelter materials, climate boundary conditions, and solver parameters to execute a finite-element thermal analysis in ElmerSolver.
        </p>
        <button
          onClick={() => setActivePage('simulation')}
          className="px-6 py-3 rounded-2xl bg-forest hover:bg-teal-dark text-white font-bold text-sm inline-flex items-center space-x-2 cursor-pointer"
        >
          <Play className="w-4 h-4 fill-current" />
          <span>Go to Elmer Simulation Runner</span>
        </button>
      </div>
    );
  }

  const handleCompare = () => {
    // ComparisonModal runs the baseline vs climate-optimized Elmer verification when opened.
    setIsComparisonOpen(true);
  };

  const simId = thermalResult?.simulation_id;
  const indoorChartSeries = hourlySource
    .map(p => (p as any).indoor_temp_c ?? (p as any).indoor_temp)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const meanIndoor: number | null =
    indoorChartSeries.length > 0 && indoorChartSeries.length === hourlySource.length
      ? indoorChartSeries.reduce((acc, v) => acc + v, 0) / indoorChartSeries.length
      : typeof thermalResult?.mean_indoor_temp_c === 'number' && Number.isFinite(thermalResult.mean_indoor_temp_c)
      ? thermalResult.mean_indoor_temp_c
      : typeof simulationResult?.mean_indoor_temp === 'number' && Number.isFinite(simulationResult.mean_indoor_temp)
      ? simulationResult.mean_indoor_temp
      : null;

  const isSteadyState = thermalResult?.simulation_type === 'steady_state';
  const coldestPoint = thermalResult?.critical_points?.coldest_indoor;
  const indoorOf = (p: HourlyPointLike | undefined): number | null => {
    if (!p) return null;
    const v = (p as any).indoor_temp_c ?? (p as any).indoor_temp;
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  };
  const outdoorOf = (p: HourlyPointLike | undefined): number | null => {
    if (!p) return null;
    const v = (p as any).outdoor_temp_c ?? (p as any).outdoor_temp;
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
  };

  let snapshotPoint: HourlyPointLike | undefined;
  if (isSteadyState) {
    snapshotPoint = hourlySource.length === 1 ? hourlySource[0] : undefined;
  } else if (coldestPoint?.time_label) {
    snapshotPoint = hourlySource.find(p => p.time_label === coldestPoint.time_label);
  }
  if (!snapshotPoint && !isSteadyState) {
    snapshotPoint = hourlySource.reduce<HourlyPointLike | undefined>((best, p) => {
      const t = indoorOf(p);
      if (t === null) return best;
      const b = indoorOf(best);
      return b === null || t < b ? p : best;
    }, undefined);
  }
  const snapshotTimeText =
    snapshotPoint?.time_label ?? (isSteadyState ? '—' : coldestPoint?.time_label ?? '—');
  const snapshotLabel = isSteadyState && snapshotPoint
    ? `Snapshot @ ${snapshotPoint.time_label}`
    : `Coldest Indoor Hour${snapshotPoint ? ` @ ${snapshotPoint.time_label}` : ''}`;

  const tempAtCritical: number | null =
    indoorOf(snapshotPoint) ??
    (!isSteadyState && typeof coldestPoint?.value_c === 'number' && Number.isFinite(coldestPoint.value_c)
      ? coldestPoint.value_c
      : !isSteadyState && typeof thermalResult?.indoor_temp_at_2am_c === 'number' && Number.isFinite(thermalResult.indoor_temp_at_2am_c)
      ? thermalResult.indoor_temp_at_2am_c
      : !isSteadyState && typeof simulationResult?.temp_at_2am === 'number' && Number.isFinite(simulationResult.temp_at_2am)
      ? simulationResult.temp_at_2am
      : null);
  const outAtCritical: number | null =
    outdoorOf(snapshotPoint) ??
    (!isSteadyState && typeof thermalResult?.outdoor_temp_at_2am_c === 'number' && Number.isFinite(thermalResult.outdoor_temp_at_2am_c)
      ? thermalResult.outdoor_temp_at_2am_c
      : !isSteadyState && typeof simulationResult?.outdoor_temp_at_2am === 'number' && Number.isFinite(simulationResult.outdoor_temp_at_2am)
      ? simulationResult.outdoor_temp_at_2am
      : null);

  const peakLossKw: number | null =
    typeof thermalResult?.peak_heat_loss_kw === 'number' && Number.isFinite(thermalResult.peak_heat_loss_kw)
      ? thermalResult.peak_heat_loss_kw
      : typeof simulationResult?.peak_heat_loss_kw === 'number' && Number.isFinite(simulationResult.peak_heat_loss_kw)
      ? simulationResult.peak_heat_loss_kw
      : null;
  const totalLossKwh: number | null =
    typeof thermalResult?.total_heat_loss_kwh === 'number' && Number.isFinite(thermalResult.total_heat_loss_kwh)
      ? thermalResult.total_heat_loss_kwh
      : typeof simulationResult?.total_heat_loss_kwh === 'number' && Number.isFinite(simulationResult.total_heat_loss_kwh)
      ? simulationResult.total_heat_loss_kwh
      : null;
  const totalSolarKwh: number | null =
    typeof thermalResult?.total_solar_gain_kwh === 'number' && Number.isFinite(thermalResult.total_solar_gain_kwh)
      ? thermalResult.total_solar_gain_kwh
      : typeof simulationResult?.total_solar_gain_kwh === 'number' && Number.isFinite(simulationResult.total_solar_gain_kwh)
      ? simulationResult.total_solar_gain_kwh
      : null;

  const verdict = thermalResult?.comfort_verdict ?? simulationResult?.comfort_verdict ?? '';
  const suggestions = thermalResult?.design_suggestions ?? simulationResult?.design_suggestions ?? [];

  const nodalRange = thermalResult?.nodal_temperature_range_c;
  const nodalMin: number | null =
    nodalRange && typeof nodalRange.min_c === 'number' && Number.isFinite(nodalRange.min_c)
      ? nodalRange.min_c
      : null;
  const nodalMax: number | null =
    nodalRange && typeof nodalRange.max_c === 'number' && Number.isFinite(nodalRange.max_c)
      ? nodalRange.max_c
      : null;
  const nodalTimeLabel: string | null =
    (typeof nodalRange?.time_label === 'string' && nodalRange.time_label.trim()) ||
    (typeof thermalResult?.timestep_metadata?.nodal_snapshot_time_label === 'string' &&
      thermalResult.timestep_metadata.nodal_snapshot_time_label.trim()) ||
    null;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      {/* Header & Action Controls */}
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-900 text-[11px] font-bold flex items-center space-x-1">
              <Cpu className="w-3.5 h-3.5" />
              <span>{thermalResult?.engine_used || 'Elmer FEM HeatSolve'}</span>
            </span>
            {thermalResult?.simulation_type && (
              <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] text-forest text-[11px] font-bold uppercase">
                {thermalResult.simulation_type === 'steady_state' ? 'Steady-State FEM' : 'Transient 24h FEM'}
              </span>
            )}
            <span className="px-2.5 py-1 rounded-full bg-amber-50 border border-amber-200 text-earth text-[11px] font-bold">
              {verdict}
            </span>
          </div>
          <h1 className="text-2xl font-bold text-forest mt-2">
            Thermal Analysis: {thermalResult?.shelter_name || simulationResult?.design_name}
          </h1>
          {thermalResult?.solver_metadata && (
            <p className="text-xs text-gray-600 mt-1 font-mono">
              Mesh: {thermalResult.solver_metadata.mesh_nodes.toLocaleString()} nodes,{' '}
              {thermalResult.solver_metadata.mesh_elements.toLocaleString()} elements • Solved in{' '}
              {thermalResult.solver_metadata.execution_time_sec}s
              {thermalResult.solver_metadata.solver_version
                ? ` • ${thermalResult.solver_metadata.solver_version}`
                : ''}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={() => setActivePage('simulation')}
            className="px-4 py-2 rounded-xl border border-[#D5D3C5] bg-[#FAF8F2] hover:bg-white text-xs font-bold text-forest flex items-center space-x-1.5 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            <span>Configure / Re-run</span>
          </button>
          <button
            onClick={handleCompare}
            disabled={isLoading}
            className="px-4 py-2 rounded-xl bg-earth/10 border border-earth/30 hover:bg-earth/20 text-xs font-bold text-earth flex items-center space-x-1.5 cursor-pointer"
          >
            <GitCompare className="w-3.5 h-3.5" />
            <span>Compare Envelope</span>
          </button>
          <button
            onClick={() => setIsReportOpen(true)}
            className="px-4 py-2 rounded-xl bg-forest hover:bg-teal-dark text-white text-xs font-bold flex items-center space-x-1.5 cursor-pointer shadow-xs"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Engineering Report</span>
          </button>
        </div>
      </div>

      {/* KPI Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-2xl border border-[#E2DFD2] p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-bold text-gray-500">
            <span>Mean Indoor Temperature</span>
            <Thermometer className="w-4 h-4 text-forest" />
          </div>
          <div className="text-2xl font-bold text-forest mt-2">
            {meanIndoor !== null ? `${meanIndoor.toFixed(2)}°C` : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 mt-1">
            {nodalMin !== null && nodalMax !== null
              ? `Mesh nodal range${nodalTimeLabel ? ` (@ ${nodalTimeLabel})` : ''}: ${nodalMin.toFixed(1)}°C to ${nodalMax.toFixed(1)}°C`
              : 'Mesh nodal range: Unavailable'}
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-[#E2DFD2] p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-bold text-gray-500">
            <span>{snapshotLabel}</span>
            <Activity className="w-4 h-4 text-sky-700" />
          </div>
          <div className="text-2xl font-bold text-sky-900 mt-2">
            {tempAtCritical !== null ? `${tempAtCritical.toFixed(2)}°C` : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 mt-1">
            {tempAtCritical !== null && outAtCritical !== null
              ? `Outdoor @ ${snapshotTimeText}: ${outAtCritical.toFixed(1)}°C (ΔT ${(tempAtCritical - outAtCritical).toFixed(1)} K)`
              : `Outdoor @ ${snapshotTimeText}: Unavailable`}
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-[#E2DFD2] p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-bold text-gray-500">
            <span>Envelope Heat Loss</span>
            <Flame className="w-4 h-4 text-earth" />
          </div>
          <div className="text-2xl font-bold text-earth mt-2">
            {peakLossKw !== null ? `${peakLossKw.toFixed(2)} kW` : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 mt-1">
            {totalLossKwh !== null
              ? totalLossKwh > 0
                ? `24h total loss: ${totalLossKwh.toFixed(2)} kWh`
                : 'Net heat gain across envelope'
              : 'Heat loss data unavailable'}
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-[#E2DFD2] p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-bold text-gray-500">
            <span>Passive Solar &amp; Storage</span>
            <Sun className="w-4 h-4 text-amber-600" />
          </div>
          <div className="text-2xl font-bold text-forest mt-2">
            {totalSolarKwh !== null ? `${totalSolarKwh.toFixed(2)} kWh` : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 mt-1">
            {thermalResult
              ? `Damping: ${thermalResult.thermal_damping_ratio.toFixed(2)} • Lag: ${thermalResult.thermal_lag_hours.toFixed(1)}h`
              : 'Glazing passive gain'}
          </div>
        </div>
      </div>

      {/* Elmer Artifacts & Weather Provenance */}
      {simId && (
        <div className="bg-[#FAF8F2] rounded-2xl border border-[#E2DFD2] p-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="text-xs text-gray-700">
            <span className="font-bold text-forest">ElmerSolver Case Artifacts:</span>{' '}
            Download raw FEM mesh results, VTU field data, solver input file, and log for job{' '}
            <span className="font-mono font-semibold">{simId}</span>.
            {thermalResult?.weather_provenance?.source_type && (
              <span className="ml-2 text-gray-500">
                (Weather: {String(thermalResult.weather_provenance.source_type)})
              </span>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            {(['vtu', 'scalars', 'sif', 'log', 'json'] as const).map(art => (
              <a
                key={art}
                href={getThermalSimulationDownloadUrl(simId, art)}
                target="_blank"
                rel="noreferrer"
                title={art === 'sif' ? 'Download shelter.sif' : art === 'scalars' ? 'Download scalars.dat' : undefined}
                className="px-2.5 py-1 rounded-lg bg-white border border-[#D5D3C5] hover:border-forest text-[11px] font-bold text-forest inline-flex items-center space-x-1"
              >
                <Download className="w-3 h-3" />
                <span className="uppercase">{art}</span>
              </a>
            ))}
          </div>
        </div>
      )}

      {/* Hourly Profile Graph */}
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-forest">
              {thermalResult?.simulation_type === 'steady_state'
                ? 'Hourly Boundary Profile & Equilibrium Evaluation'
                : '24-Hour Transient Indoor vs. Outdoor Thermal Profile'}
            </h2>
            <p className="text-xs text-gray-500">
              Computed from ElmerSolver boundary probes across indoor air volume, walls, and roof.
            </p>
          </div>
          {thermalResult && (
            <div className="text-xs text-gray-600 font-semibold">
              Area-Avg Flux — Wall: {thermalResult.mean_wall_heat_flux_w_m2.toFixed(1)} W/m² • Roof:{' '}
              {thermalResult.mean_roof_heat_flux_w_m2.toFixed(1)} W/m²
            </div>
          )}
        </div>

        {!hourlyValidationError && graphUrl ? (
          <img
            src={graphUrl}
            alt="Elmer FEM 24-Hour Indoor and Outdoor Temperature Chart"
            className="w-full h-auto rounded-2xl border border-[#E8E6DB]"
          />
        ) : hourlyValidationError || graphError ? (
          <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900">
            Chart unavailable: {hourlyValidationError || graphError}
          </div>
        ) : (
          <div className="p-8 text-center text-xs text-gray-500 bg-[#FAF8F2] rounded-2xl">
            Rendering Matplotlib thermal profile from Elmer output...
          </div>
        )}
      </div>

      {/* Surface-Wise Thermal Performance Table */}
      {thermalResult && (
        <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-forest">Surface-Wise Heat Transfer Breakdown</h2>
              <p className="text-xs text-gray-500">
                Area-averaged normal flux and surface-integrated transfer Q = ∫(q·n) dA from Elmer FluxSolver (+ loss, − gain); 1D steady-state U-value shown for reference.
              </p>
            </div>
          </div>

          {thermalResult.surface_performance.length > 0 ? (
            <div className="space-y-5">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[#E2DFD2] text-gray-500 uppercase text-[10px]">
                      <th className="py-2.5 pr-4">Surface</th>
                      <th className="py-2.5 px-3">Area (m²)</th>
                      <th className="py-2.5 px-3">Thickness (m)</th>
                      <th className="py-2.5 px-3">U-Value (W/m²K)</th>
                      <th className="py-2.5 px-3">Ext Temp (°C)</th>
                      <th className="py-2.5 px-3">Int Temp (°C)</th>
                      <th className="py-2.5 px-3">Flux (W/m²)</th>
                      <th className="py-2.5 px-3">Transfer (W)</th>
                      <th className="py-2.5 px-3">Direction</th>
                      <th className="py-2.5 pl-3">Transfer Share</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0EFE6]">
                    {thermalResult.surface_performance.map(surf => {
                      const isInward = surf.heat_transfer_direction === 'inward_gain' || surf.heat_transfer_w < 0;
                      return (
                        <tr key={surf.surface_id} className="hover:bg-[#FAF8F2]">
                          <td className="py-2.5 pr-4 font-bold text-forest">{surf.name}</td>
                          <td className="py-2.5 px-3">{surf.area_m2.toFixed(1)}</td>
                          <td className="py-2.5 px-3">{surf.thickness_m.toFixed(3)}</td>
                          <td className="py-2.5 px-3" title="Post-processed 1D steady-state reference U-value">{surf.u_value_w_m2k.toFixed(2)}</td>
                          <td className="py-2.5 px-3 font-mono">{surf.mean_exterior_temp_c.toFixed(2)}°C</td>
                          <td className="py-2.5 px-3 font-mono">{surf.mean_interior_temp_c.toFixed(2)}°C</td>
                          <td className="py-2.5 px-3 font-mono">{surf.heat_flux_w_m2.toFixed(2)}</td>
                          <td className="py-2.5 px-3 font-mono">{surf.heat_transfer_w.toFixed(1)}</td>
                          <td className="py-2.5 px-3">
                            <span
                              className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                                isInward
                                  ? 'bg-orange-50 border border-orange-200 text-orange-800'
                                  : 'bg-sky-50 border border-sky-200 text-sky-800'
                              }`}
                            >
                              {isInward ? '← Inward Gain' : 'Outward Loss →'}
                            </span>
                          </td>
                          <td className="py-2.5 pl-3 font-bold text-earth">{surf.heat_loss_percent.toFixed(1)}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Heat Flux & Directional Heat-Flow Visualization from Elmer FluxSolver */}
              <div className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-bold text-forest uppercase tracking-wider">
                      Directional Heat Flux &amp; Facade Heat Exchange (Elmer FluxSolver VTU)
                    </h3>
                    <p className="text-[11px] text-gray-500">
                      Directly integrated from solved 3D flux vectors q = −k∇T across each boundary element (single-zone air cavity).
                    </p>
                  </div>
                  <div className="flex items-center space-x-3 text-[10px] font-bold">
                    <span className="text-orange-700">● Negative (−): Inward Heat Gain</span>
                    <span className="text-sky-700">● Positive (+): Outward Heat Loss</span>
                  </div>
                </div>

                {(() => {
                  const flowItems =
                    thermalResult.directional_heat_flows && thermalResult.directional_heat_flows.length > 0
                      ? thermalResult.directional_heat_flows
                      : thermalResult.surface_performance.map(s => ({
                          element_id: s.surface_id,
                          label: s.name,
                          area_m2: s.area_m2,
                          mean_exterior_temp_c: s.mean_exterior_temp_c,
                          heat_flux_w_m2: s.heat_flux_w_m2,
                          heat_transfer_w: s.heat_transfer_w,
                          heat_transfer_direction: s.heat_transfer_direction || (s.heat_transfer_w < 0 ? 'inward_gain' : 'outward_loss'),
                        }));
                  const maxAbsFlux = Math.max(1.0, ...flowItems.map(f => Math.abs(f.heat_flux_w_m2)));
                  return (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                      {flowItems.map(item => {
                        const isInward = item.heat_transfer_direction === 'inward_gain' || item.heat_flux_w_m2 < 0;
                        const pctWidth = Math.min(100, Math.max(4, (Math.abs(item.heat_flux_w_m2) / maxAbsFlux) * 100));
                        return (
                          <div key={item.element_id} className="bg-white rounded-xl border border-[#E2DFD2] p-2.5 space-y-1.5">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-bold text-forest">{item.label}</span>
                              <span className={`font-mono font-bold ${isInward ? 'text-orange-700' : 'text-sky-800'}`}>
                                {item.heat_flux_w_m2 > 0 ? '+' : ''}
                                {item.heat_flux_w_m2.toFixed(1)} W/m² ({item.heat_transfer_w > 0 ? '+' : ''}
                                {item.heat_transfer_w.toFixed(0)} W)
                              </span>
                            </div>
                            <div className="h-2 w-full rounded-full bg-[#F1EFE6] overflow-hidden">
                              <div
                                className={`h-full rounded-full ${isInward ? 'bg-orange-500' : 'bg-sky-600'}`}
                                style={{ width: `${pctWidth}%` }}
                              />
                            </div>
                            <div className="flex justify-between text-[10px] text-gray-500">
                              <span>Ext Surface: {item.mean_exterior_temp_c.toFixed(1)}°C • {item.area_m2.toFixed(1)} m²</span>
                              <span>{isInward ? 'Heat Entering' : 'Heat Leaving'}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  );
                })()}
              </div>
            </div>
          ) : (
            <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900">
              Surface-wise heat transfer breakdown is unavailable for this simulation.
            </div>
          )}
        </div>
      )}

      {/* Material-Wise Thermal Performance Table */}
      {thermalResult && thermalResult.material_performance.length > 0 && (
        <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
          <div className="flex items-center space-x-2">
            <ShieldCheck className="w-4 h-4 text-forest" />
            <h2 className="text-base font-bold text-forest">Material-Wise Thermophysical Contribution</h2>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#E2DFD2] text-gray-500 uppercase text-[10px]">
                  <th className="py-2.5 pr-4">Component</th>
                  <th className="py-2.5 px-3">Material</th>
                  <th className="py-2.5 px-3">Thickness (m)</th>
                  <th className="py-2.5 px-3">k (W/m·K)</th>
                  <th className="py-2.5 px-3">ρ (kg/m³)</th>
                  <th className="py-2.5 px-3">Cₚ (J/kg·K)</th>
                  <th className="py-2.5 px-3">R (m²K/W)</th>
                  <th className="py-2.5 pl-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EFE6]">
                {thermalResult.material_performance.map(mat => (
                  <tr key={`${mat.component}-${mat.material_id}`} className="hover:bg-[#FAF8F2]">
                    <td className="py-2.5 pr-4 font-bold text-forest capitalize">{mat.component}</td>
                    <td className="py-2.5 px-3 font-semibold">{mat.material_name}</td>
                    <td className="py-2.5 px-3">{mat.thickness_m.toFixed(3)}</td>
                    <td className="py-2.5 px-3 font-mono">{mat.conductivity_w_mk.toFixed(3)}</td>
                    <td className="py-2.5 px-3 font-mono">{mat.density_kg_m3.toFixed(0)}</td>
                    <td className="py-2.5 px-3 font-mono">{mat.specific_heat_j_kgk.toFixed(0)}</td>
                    <td className="py-2.5 px-3 font-mono font-bold text-forest">
                      {mat.thermal_resistance_m2k_w.toFixed(3)}
                    </td>
                    <td className="py-2.5 pl-3">
                      <span className="px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 text-[10px] font-bold">
                        {mat.verification_status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Design Suggestions */}
      {suggestions.length > 0 && (
        <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-3">
          <div className="flex items-center space-x-2 text-forest font-bold text-base">
            <Sparkles className="w-4 h-4 text-earth" />
            <h2>Elmer FEM Engineering Recommendations</h2>
          </div>
          <ul className="space-y-2 text-xs text-gray-700 list-disc pl-5">
            {suggestions.map((s, idx) => (
              <li key={idx}>{s}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Pages 2-4: sun orientation, ideal room placement, climate-responsive materials */}
      <LayoutPlanPanel />

      {/* Page 5: baseline vs modified Elmer verification & 5-page PDF dossier */}
      <VerificationPanel />

      {/* Phase 6: XGBoost screening + Elmer verification of the winning envelope (screening-only estimates) */}
      <HybridOptimizerPanel />
    </div>
  );
};
