import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Info,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Thermometer,
} from 'lucide-react';
import { useShelter } from '../../context/ShelterContext';
import {
  fetchHybridOptimizationStatusApi,
  runHybridOptimizationApi,
} from '../../services/api';
import type {
  HybridOptimizationResponse,
  HybridOptimizationStatus,
  OptimizationCandidate,
} from '../../types';
import { currentDesignSignature } from './VerificationPanel';

const TARGET_LABELS: Record<string, string> = {
  min_indoor_temp_c: 'Coldest indoor temp',
  max_indoor_temp_c: 'Warmest indoor temp',
  mean_indoor_temp_c: 'Mean indoor temp',
  total_heat_loss_kwh: '24 h outward heat loss',
  thermal_damping_ratio: 'Diurnal damping ratio',
  comfortable_percent: 'Comfort-band hours (18-27°C)',
};

const TARGET_UNITS: Record<string, string> = {
  min_indoor_temp_c: '°C',
  max_indoor_temp_c: '°C',
  mean_indoor_temp_c: '°C',
  total_heat_loss_kwh: 'kWh',
  thermal_damping_ratio: '',
  comfortable_percent: '%',
};

function fmt(value: number | null | undefined, digits = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

function fmtSigned(value: number | null | undefined, digits = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

const KIND_STYLE: Record<string, string> = {
  baseline: 'bg-slate-100 text-slate-700 border-slate-200',
  recommended: 'bg-emerald-100 text-emerald-800 border-emerald-200',
  alternative: 'bg-[#F1EFE6] text-forest border-[#DDD9C8]',
};

function kindLabel(kind: string): string {
  if (kind === 'baseline') return 'Current design';
  if (kind === 'recommended') return 'Climate recommended';
  return 'Alternative';
}

function estimateValue(est: object | null | undefined, key: string): number | null {
  if (!est) return null;
  const value = (est as Record<string, unknown>)[key];
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return value;
}

export const HybridOptimizerPanel: React.FC = () => {
  const { currentDesign, reviewedRooms } = useShelter();

  const [status, setStatus] = useState<HybridOptimizationStatus | null>(null);
  const [isLoadingStatus, setIsLoadingStatus] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [result, setResult] = useState<HybridOptimizationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState<boolean>(false);

  const loadStatus = async () => {
    setIsLoadingStatus(true);
    setStatusError(null);
    try {
      const s = await fetchHybridOptimizationStatusApi();
      setStatus(s);
    } catch (err) {
      setStatus(null);
      setStatusError(err instanceof Error ? err.message : 'Could not load surrogate status.');
    } finally {
      setIsLoadingStatus(false);
    }
  };

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const s = await fetchHybridOptimizationStatusApi();
        if (mounted) {
          setStatus(s);
          setStatusError(null);
        }
      } catch (err) {
        if (mounted) {
          setStatus(null);
          setStatusError(err instanceof Error ? err.message : 'Could not load surrogate status.');
        }
      } finally {
        if (mounted) setIsLoadingStatus(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  const handleRun = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const rooms = reviewedRooms && reviewedRooms.length > 0 ? reviewedRooms : null;
      const res = await runHybridOptimizationApi({
        design: currentDesign,
        rooms,
        floorplanId: currentDesign.floorplan_id ?? null,
        topN: 8,
        verify: true,
      });
      setResult(res);
    } catch (err: any) {
      const code = err?.code ? `[${err.code}] ` : '';
      setError(`${code}${err instanceof Error ? err.message : 'Hybrid optimization failed.'}`);
    } finally {
      setIsRunning(false);
    }
  };

  const available = !!status?.available;
  const stale =
    !!result &&
    result.design != null &&
    currentDesignSignature(result.design) !== currentDesignSignature(currentDesign);

  const verification = result?.verification ?? null;
  const winner = result?.shortlist?.[0] ?? null;
  const cvOverall = status?.metrics?.cv_overall;
  const topFeatures = (status?.top_features || []).slice(0, 6);

  const shortlistRows: OptimizationCandidate[] = result ? [...result.shortlist] : [];
  const baseline = result?.baseline ?? null;
  const baselineInShortlist =
    !!baseline && shortlistRows.some(c => c.candidate_id === baseline.candidate_id);

  return (
    <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-5">
      <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-3">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-base font-bold text-forest flex items-center space-x-2">
              <Sparkles className="w-4 h-4 text-forest" />
              <span>Phase 6 · XGBoost Hybrid Envelope Optimizer</span>
            </h2>
            <span className="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase bg-amber-100 text-amber-900 border border-amber-200">
              Surrogate screening only
            </span>
          </div>
          <p className="text-xs text-gray-600 max-w-4xl leading-relaxed">
            The trained XGBoost surrogate screens a pool of valid envelope candidates (same footprint and window
            geometry) in milliseconds using the current climate and materials. The highest-ranked candidate is then
            re-simulated as a full 3D transient <strong>Elmer FEM</strong> run (3 spin-up days + 24 h reporting day).
            Only Elmer results are authoritative; surrogate estimates appear here for screening transparency and are
            never written into the 6-page PDF report.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={loadStatus}
            disabled={isLoadingStatus || isRunning}
            className="px-3 py-2 rounded-xl bg-[#FAF8F2] hover:bg-white border border-[#D5D3C5] text-forest text-xs font-bold flex items-center space-x-1.5 disabled:opacity-50 cursor-pointer"
            title="Refresh surrogate model status"
          >
            {isLoadingStatus ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
            <span>Status</span>
          </button>
          <button
            type="button"
            onClick={handleRun}
            disabled={!available || isRunning || isLoadingStatus}
            className="px-4 py-2 rounded-xl bg-forest hover:bg-teal-dark text-white text-xs font-bold flex items-center space-x-1.5 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
            title={
              available
                ? 'Screen candidates with XGBoost and verify the winner in Elmer FEM'
                : 'Trained surrogate artefacts are not installed yet'
            }
          >
            {isRunning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isRunning ? 'Screening + Elmer verification…' : 'Run Hybrid Optimization'}</span>
          </button>
        </div>
      </div>

      {/* Surrogate availability / provenance */}
      {isLoadingStatus && (
        <div className="rounded-xl border border-[#DDD9C8] bg-[#FAF8F2] px-3.5 py-2.5 text-xs text-gray-600 flex items-center space-x-2">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          <span>Checking XGBoost surrogate artefacts…</span>
        </div>
      )}

      {!isLoadingStatus && statusError && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 flex items-start space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <div className="space-y-0.5">
            <p className="font-bold">Could not read surrogate status from the backend.</p>
            <p>{statusError}</p>
          </div>
        </div>
      )}

      {!isLoadingStatus && !statusError && status && !status.available && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-3 text-xs text-amber-900 flex items-start space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold">Hybrid optimizer is unavailable in this backend runtime.</p>
            <p>{status.reason || 'Trained XGBoost artefacts or the xgboost package are missing.'}</p>
            <p className="text-[11px] text-amber-800">
              The core Elmer workflow and 6-page PDF report still work normally. To enable Phase 6, install
              <code className="mx-1 px-1 py-0.5 rounded bg-white/70 border border-amber-200">xgboost&gt;=2.0.0</code>
              and run
              <code className="mx-1 px-1 py-0.5 rounded bg-white/70 border border-amber-200">
                python backend/training/train_surrogate_xgboost.py --generate --samples 120 --workers 4
              </code>
              (or rebuild the backend image after artefacts exist).
            </p>
          </div>
        </div>
      )}

      {!isLoadingStatus && !statusError && status && status.available && (
        <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-1 rounded-full bg-emerald-600 text-white text-[11px] font-bold flex items-center space-x-1">
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>Trained surrogate installed</span>
            </span>
            <span className="text-[11px] font-bold text-forest">{status.model_name}</span>
            <span className="text-[11px] text-gray-600 font-mono">{status.model_version}</span>
            <span className="text-[11px] text-gray-500">
              XGBoost {status.xgboost_version || 'n/a'} · {status.n_samples} real Elmer samples · {status.n_features} features
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-[11px]">
            <div className="rounded-xl bg-white border border-[#DDE9DA] px-3 py-2">
              <div className="text-gray-500">Trained at</div>
              <div className="font-bold text-forest">{status.trained_at || 'n/a'}</div>
            </div>
            <div className="rounded-xl bg-white border border-[#DDE9DA] px-3 py-2">
              <div className="text-gray-500">Label source</div>
              <div className="font-bold text-forest">Real Elmer FEM transient runs</div>
            </div>
            <div className="rounded-xl bg-white border border-[#DDE9DA] px-3 py-2">
              <div className="text-gray-500">5-fold CV mean R²</div>
              <div className="font-bold text-forest">{fmt(cvOverall?.mean_r2, 3)}</div>
            </div>
            <div className="rounded-xl bg-white border border-[#DDE9DA] px-3 py-2">
              <div className="text-gray-500">CV mean error (% of range)</div>
              <div className="font-bold text-forest">{fmt(cvOverall?.mean_mae_pct_of_range, 1)}%</div>
            </div>
          </div>
          {topFeatures.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-gray-600">
              <span className="font-bold text-forest uppercase tracking-wide">Top surrogate features:</span>
              {topFeatures.map(f => (
                <span key={f.feature} className="px-2 py-0.5 rounded-full bg-white border border-[#DDE9DA] font-mono">
                  {f.feature} · {(f.gain_share * 100).toFixed(1)}%
                </span>
              ))}
            </div>
          )}
          <p className="text-[11px] text-gray-600 flex items-start space-x-1.5">
            <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-forest" />
            <span>{status.disclaimer}</span>
          </p>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 font-semibold flex items-start space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {isRunning && (
        <div className="rounded-xl border border-[#C5D9BF] bg-[#EFF6EE] px-3.5 py-3 text-xs text-[#075C55] flex items-start space-x-2">
          <Loader2 className="w-4 h-4 shrink-0 mt-0.5 animate-spin" />
          <span>
            XGBoost is screening the candidate pool, then ElmerSolver will verify the winning envelope with a full
            transient 3D run (3 spin-up days + 24 h reporting day). This typically takes under a minute on CPU.
          </span>
        </div>
      )}

      {stale && result && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 font-semibold">
          The shelter design changed since optimization run {result.optimization_id}. Re-run the hybrid optimizer to
          screen candidates for the current design.
        </div>
      )}

      {!result && !isRunning && (
        <div className="rounded-2xl border border-dashed border-[#D5D3C5] bg-[#FAF8F2] p-5 text-xs text-gray-600 space-y-2">
          <p className="font-bold text-forest">No hybrid optimization run yet for this session.</p>
          <p>
            Click <strong>Run Hybrid Optimization</strong> to screen the envelope candidates for climate{' '}
            <span className="font-bold text-forest">{currentDesign.location_id}</span> and the current design
            (footprint {fmt(currentDesign.length_m, 1)} m × {fmt(currentDesign.width_m, 1)} m × {fmt(currentDesign.height_m, 1)} m).
            The result below shows the surrogate-ranked shortlist and the Elmer-verified winner.
          </p>
        </div>
      )}

      {result && (
        <div className="space-y-5">
          {/* Run summary */}
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] border border-[#DDD9C8] font-bold text-forest flex items-center space-x-1">
              <Cpu className="w-3.5 h-3.5" />
              <span>{result.climate_name || result.climate_id || 'Climate'}</span>
            </span>
            <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] border border-[#DDD9C8] font-bold text-forest">
              {result.climate_profile?.label || result.climate_profile?.climate_class}
            </span>
            <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] border border-[#DDD9C8] text-gray-700">
              {result.screened_candidates} candidates screened in {fmt(result.screening_elapsed_ms, 1)} ms
            </span>
            <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] border border-[#DDD9C8] text-gray-700 font-mono">
              {result.optimization_id} · {result.generated_at}
            </span>
            {result.surrogate?.trained_at && (
              <span className="text-gray-500">
                Surrogate {result.surrogate.model_version} ({result.surrogate.n_samples} real Elmer samples)
              </span>
            )}
          </div>

          {/* Elmer-verified winner */}
          {verification && (
            <div className="rounded-2xl border border-emerald-300 bg-emerald-50 p-4 space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-2">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="px-2.5 py-1 rounded-full bg-emerald-600 text-white text-[11px] font-bold flex items-center space-x-1">
                      <ShieldCheck className="w-3.5 h-3.5" />
                      <span>{verification.verified_by_elmer ? 'Winner verified by Elmer FEM' : 'Elmer verification incomplete'}</span>
                    </span>
                    <span className="text-[11px] font-bold text-gray-600">
                      Simulation {verification.simulation_id} · {fmt(verification.elapsed_sec, 1)} s
                    </span>
                  </div>
                  <p className="text-sm font-bold text-forest">{result.selected_title}</p>
                  {winner && winner.changes.length > 0 && (
                    <ul className="text-[11px] text-gray-700 space-y-0.5 list-disc pl-4">
                      {winner.changes.map((c, i) => (
                        <li key={i}>{c}</li>
                      ))}
                    </ul>
                  )}
                </div>
                <div className="text-[11px] text-gray-600 lg:text-right shrink-0 space-y-0.5">
                  <div className="font-bold text-forest">Authoritative result</div>
                  <div>{verification.engine}</div>
                  <div>
                    {verification.solver_metadata?.solver_version || 'Elmer'} ·{' '}
                    {verification.solver_metadata?.mesh_nodes ?? '—'} nodes /{' '}
                    {verification.solver_metadata?.mesh_elements ?? '—'} elements
                  </div>
                  <div className="font-semibold text-forest">{verification.metrics.comfort_verdict}</div>
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-2.5 text-xs">
                {(
                  [
                    ['Coldest indoor', verification.metrics.min_indoor_temp_c, '°C'],
                    ['Warmest indoor', verification.metrics.max_indoor_temp_c, '°C'],
                    ['Mean indoor', verification.metrics.mean_indoor_temp_c, '°C'],
                    ['24 h heat loss', verification.metrics.total_heat_loss_kwh, 'kWh'],
                    ['Comfort-band hours', verification.metrics.comfortable_percent, '%'],
                    ['Diurnal damping', verification.metrics.thermal_damping_ratio, ''],
                    ['Peak heat loss', verification.metrics.peak_heat_loss_kw, 'kW'],
                    ['Solar gain (total)', verification.metrics.total_solar_gain_kwh, 'kWh'],
                    ['Thermal lag', verification.metrics.thermal_lag_hours, 'h'],
                    ['Elmer elapsed', verification.elapsed_sec, 's'],
                  ] as Array<[string, number, string]>
                ).map(([label, value, unit]) => (
                  <div key={label} className="rounded-xl bg-white border border-[#CFE3CC] px-3 py-2.5">
                    <div className="text-[10px] uppercase tracking-wide text-gray-500 font-bold">{label}</div>
                    <div className="text-base font-bold text-forest font-mono mt-0.5">
                      {fmt(value, label === 'Diurnal damping' ? 3 : 2)}
                      {unit && <span className="text-[11px] font-normal text-gray-500 ml-1">{unit}</span>}
                    </div>
                    <div className="text-[10px] text-gray-400">Elmer FEM verified</div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                <div className="rounded-xl bg-white border border-[#CFE3CC] p-3 space-y-1.5">
                  <div className="text-[11px] font-bold text-forest flex items-center space-x-1.5">
                    <Layers className="w-3.5 h-3.5" />
                    <span>Verified winner envelope</span>
                  </div>
                  <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                    <div><dt className="text-gray-500 inline">Wall: </dt><dd className="inline font-semibold text-forest">{verification.verified_design_summary.wall.name}</dd></div>
                    <div><dt className="text-gray-500 inline">Roof: </dt><dd className="inline font-semibold text-forest">{verification.verified_design_summary.roof.name}</dd></div>
                    <div><dt className="text-gray-500 inline">Insulation: </dt><dd className="inline font-semibold text-forest">{verification.verified_design_summary.insulation.name}</dd></div>
                    <div><dt className="text-gray-500 inline">Glazing: </dt><dd className="inline font-semibold text-forest">{verification.verified_design_summary.glazing.name}</dd></div>
                    <div><dt className="text-gray-500 inline">Orientation: </dt><dd className="inline font-semibold text-forest">{fmt(verification.verified_design_summary.orientation_deg, 0)}° {verification.verified_design_summary.orientation_cardinal}</dd></div>
                    <div><dt className="text-gray-500 inline">Infiltration: </dt><dd className="inline font-semibold text-forest">{fmt(verification.verified_design_summary.infiltration_rate_ach, 2)} ACH</dd></div>
                    <div><dt className="text-gray-500 inline">Solar absorptance: </dt><dd className="inline font-semibold text-forest">{verification.verified_design_summary.solar_absorptance == null ? 'material default' : fmt(verification.verified_design_summary.solar_absorptance, 2)} ({verification.verified_design_summary.solar_absorptance_mode})</dd></div>
                    <div><dt className="text-gray-500 inline">Footprint: </dt><dd className="inline font-semibold text-forest">{fmt(verification.verified_design_summary.length_m, 1)} × {fmt(verification.verified_design_summary.width_m, 1)} × {fmt(verification.verified_design_summary.height_m, 1)} m</dd></div>
                  </dl>
                </div>

                <div className="rounded-xl bg-white border border-[#CFE3CC] p-3 space-y-2">
                  <div className="text-[11px] font-bold text-forest flex items-center space-x-1.5">
                    <Thermometer className="w-3.5 h-3.5" />
                    <span>Surrogate vs Elmer for the winner (screening residual)</span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px]">
                      <thead>
                        <tr className="text-left text-gray-500 border-b border-[#ECEBE0]">
                          <th className="py-1 pr-2 font-bold">Target</th>
                          <th className="py-1 px-2 font-bold">XGBoost estimate</th>
                          <th className="py-1 px-2 font-bold">Elmer verified</th>
                          <th className="py-1 pl-2 font-bold">Residual</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#F0EFE6]">
                        {Object.keys(TARGET_LABELS).map(key => {
                          const est = winner ? estimateValue(winner.surrogate_estimate, key) : null;
                          const actual =
                            key === 'comfortable_percent'
                              ? verification.metrics.comfortable_percent
                              : (verification.metrics as any)[key];
                          const residual = (verification.surrogate_residuals as any)?.[key];
                          const unit = TARGET_UNITS[key] === '%' ? '%' : ` ${TARGET_UNITS[key]}`.trimEnd();
                          return (
                            <tr key={key}>
                              <td className="py-1 pr-2 text-gray-700">{TARGET_LABELS[key]}</td>
                              <td className="py-1 px-2 font-mono text-amber-800">{fmt(est, key === 'thermal_damping_ratio' ? 3 : 2)}{unit}</td>
                              <td className="py-1 px-2 font-mono font-bold text-forest">{fmt(actual, key === 'thermal_damping_ratio' ? 3 : 2)}{unit}</td>
                              <td className="py-1 pl-2 font-mono text-gray-600">{fmtSigned(residual, key === 'thermal_damping_ratio' ? 3 : 2)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  <p className="text-[10px] text-gray-500">{verification.surrogate_residual_note}</p>
                </div>
              </div>
            </div>
          )}

          {/* Objective weights */}
          <div className="rounded-2xl border border-[#E2DFD2] bg-[#FAF8F2] p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold text-forest">{result.objective.label}</div>
              <div className="text-[10px] text-gray-500">{result.objective.normalisation}</div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.keys(result.objective.weights).map(key => (
                <span key={key} className="px-2 py-1 rounded-lg bg-white border border-[#E2DFD2] text-[10px] text-gray-700">
                  <span className="font-bold text-forest">{result.objective.labels[key] || key}</span>
                  <span className="mx-1 text-gray-400">·</span>
                  weight {(result.objective.weights[key] * 100).toFixed(0)}%
                  <span className="mx-1 text-gray-400">·</span>
                  {result.objective.directions[key] === 'higher' ? 'higher is better' : 'lower is better'}
                </span>
              ))}
            </div>
          </div>

          {/* Shortlist */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-forest">Candidate shortlist (top {result.shortlist_size} of {result.screened_candidates})</h3>
                <p className="text-[11px] text-gray-500">
                  Ranked by the climate-specific weighted screening score. Values in this table are{' '}
                  <strong>XGBoost surrogate estimates — screening only, not report data</strong>.
                </p>
              </div>
              {winner && (
                <span className="px-2 py-1 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-200 text-[10px] font-bold">
                  Winner sent to Elmer: {winner.candidate_id}
                </span>
              )}
            </div>
            <div className="overflow-x-auto rounded-2xl border border-[#E2DFD2]">
              <table className="w-full text-[11px]">
                <thead className="bg-[#FAF8F2] text-gray-600">
                  <tr className="text-left">
                    <th className="py-2 px-3 font-bold">#</th>
                    <th className="py-2 px-3 font-bold">Candidate</th>
                    <th className="py-2 px-3 font-bold">Score</th>
                    <th className="py-2 px-3 font-bold">Min °C*</th>
                    <th className="py-2 px-3 font-bold">Max °C*</th>
                    <th className="py-2 px-3 font-bold">Mean °C*</th>
                    <th className="py-2 px-3 font-bold">Heat loss kWh*</th>
                    <th className="py-2 px-3 font-bold">Damping*</th>
                    <th className="py-2 px-3 font-bold">Comfort %*</th>
                    <th className="py-2 px-3 font-bold">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F0EFE6]">
                  {shortlistRows.map(c => (
                    <tr
                      key={c.candidate_id}
                      className={c.selected_for_elmer_verification ? 'bg-emerald-50/70' : 'hover:bg-[#FAF8F2]'}
                    >
                      <td className="py-2 px-3 font-mono font-bold text-forest">{c.rank}</td>
                      <td className="py-2 px-3 min-w-[260px]">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-bold text-forest">{c.title}</span>
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${KIND_STYLE[c.kind] || KIND_STYLE.alternative}`}>
                            {kindLabel(c.kind)}
                          </span>
                        </div>
                        {c.changes.length > 0 && (
                          <div className="text-[10px] text-gray-500 mt-0.5 line-clamp-2" title={c.changes.join(' | ')}>
                            {c.changes.slice(0, 2).join(' · ')}
                            {c.changes.length > 2 ? ` · +${c.changes.length - 2} more` : ''}
                          </div>
                        )}
                      </td>
                      <td className="py-2 px-3 font-mono font-bold text-forest">{fmt(c.score, 4)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.min_indoor_temp_c, 2)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.max_indoor_temp_c, 2)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.mean_indoor_temp_c, 2)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.total_heat_loss_kwh, 2)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.thermal_damping_ratio, 3)}</td>
                      <td className="py-2 px-3 font-mono text-amber-800">{fmt(c.surrogate_estimate.comfortable_percent, 1)}</td>
                      <td className="py-2 px-3">
                        {c.selected_for_elmer_verification ? (
                          <span className="px-2 py-0.5 rounded-full bg-emerald-600 text-white text-[10px] font-bold whitespace-nowrap">
                            Elmer verified
                          </span>
                        ) : (
                          <span className="px-2 py-0.5 rounded-full bg-[#F1EFE6] text-gray-600 text-[10px] font-bold whitespace-nowrap">
                            Screened only
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[10px] text-gray-500">
              *Surrogate estimate (screening-only; not an Elmer result and never written into the 6-page PDF report).
              Same outer footprint and window geometry are preserved for every candidate.
            </p>
            {baseline && !baselineInShortlist && (
              <div className="rounded-xl border border-[#DDD9C8] bg-[#FAF8F2] px-3.5 py-2.5 text-[11px] text-gray-700 flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="font-bold text-forest">Current design ranked #{baseline.rank} of {result.screened_candidates}:</span>
                <span className="font-mono">score {fmt(baseline.score, 4)}</span>
                <span className="font-mono text-amber-800">min {fmt(baseline.surrogate_estimate.min_indoor_temp_c, 2)}°C*</span>
                <span className="font-mono text-amber-800">max {fmt(baseline.surrogate_estimate.max_indoor_temp_c, 2)}°C*</span>
                <span className="font-mono text-amber-800">mean {fmt(baseline.surrogate_estimate.mean_indoor_temp_c, 2)}°C*</span>
                <span className="font-mono text-amber-800">loss {fmt(baseline.surrogate_estimate.total_heat_loss_kwh, 2)} kWh*</span>
                <span className="font-mono text-amber-800">comfort {fmt(baseline.surrogate_estimate.comfortable_percent, 1)}%*</span>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-[#DDD9C8] bg-[#FAF8F2] px-3.5 py-2.5 text-[11px] text-gray-600 flex items-start space-x-2">
            <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-forest" />
            <div className="space-y-0.5">
              <p className="font-bold text-forest">Reporting policy</p>
              <p>{result.report_policy}</p>
              <p>{result.surrogate.disclaimer}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
