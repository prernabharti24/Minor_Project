import React from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  Play,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { useShelter } from '../../context/ShelterContext';
import type { ShelterDesign } from '../../types';

export function currentDesignSignature(d: ShelterDesign): string {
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

const VERDICT_STYLE: Record<string, { box: string; badge: string; label: string }> = {
  verified: {
    box: 'border-emerald-300 bg-emerald-50',
    badge: 'bg-emerald-600 text-white',
    label: 'Verified by Elmer FEM',
  },
  verified_with_notes: {
    box: 'border-amber-300 bg-amber-50',
    badge: 'bg-amber-500 text-white',
    label: 'Verified with notes',
  },
  requires_review: {
    box: 'border-red-300 bg-red-50',
    badge: 'bg-red-600 text-white',
    label: 'Requires review',
  },
};

export const VerificationPanel: React.FC = () => {
  const {
    currentDesign,
    analysisBundle,
    analysisError,
    isRunningAnalysis,
    runFullAnalysis,
    isGeneratingReport,
    generateReportPdf,
  } = useShelter();

  const handleRun = async () => {
    try {
      await runFullAnalysis();
    } catch {
      // analysisError already carries the message
    }
  };

  const handlePdf = async () => {
    try {
      await generateReportPdf();
    } catch {
      // analysisError already carries the message
    }
  };

  const stale =
    !!analysisBundle &&
    analysisBundle.design != null &&
    currentDesignSignature(analysisBundle.design) !== currentDesignSignature(currentDesign);

  const verdictStyle = analysisBundle
    ? VERDICT_STYLE[analysisBundle.verification.overall] || VERDICT_STYLE.requires_review
    : VERDICT_STYLE.verified;

  return (
    <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-5">
      <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-forest flex items-center space-x-2">
            <ShieldCheck className="w-4 h-4 text-forest" />
            <span>Before / After Verification — Baseline vs Climate-Optimized Design</span>
          </h2>
          <p className="text-xs text-gray-500 mt-1 max-w-3xl">
            Runs the baseline shelter and the AASHRAY climate-optimized variant (Phase 4 materials + orientation,
            same outer footprint) through transient 3D Elmer FEM, then checks the modified run against explicit
            performance criteria. Both results are genuine solver output — no surrogate numbers are substituted.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleRun}
            disabled={isRunningAnalysis || isGeneratingReport}
            className="px-4 py-2 rounded-xl bg-forest hover:bg-teal-dark text-white text-xs font-bold flex items-center space-x-1.5 disabled:opacity-50 cursor-pointer"
          >
            {isRunningAnalysis ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isRunningAnalysis ? 'Running baseline + modified Elmer…' : analysisBundle ? 'Re-run Full Verification' : 'Run Full Elmer Verification'}</span>
          </button>
          <button
            type="button"
            onClick={handlePdf}
            disabled={isGeneratingReport || isRunningAnalysis}
            className="px-4 py-2 rounded-xl bg-[#FAF8F2] hover:bg-white border border-[#D5D3C5] text-forest text-xs font-bold flex items-center space-x-1.5 disabled:opacity-50 cursor-pointer"
          >
            {isGeneratingReport ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            <span>{isGeneratingReport ? 'Generating 6-page PDF…' : 'Download 6-Page PDF'}</span>
          </button>
        </div>
      </div>

      {analysisError && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 font-semibold flex items-start space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{analysisError}</span>
        </div>
      )}

      {isRunningAnalysis && (
        <div className="rounded-xl border border-[#C5D9BF] bg-[#EFF6EE] px-3.5 py-3 text-xs text-[#075C55] flex items-start space-x-2">
          <Loader2 className="w-4 h-4 shrink-0 mt-0.5 animate-spin" />
          <span>
            ElmerSolver is solving two transient cases (3 spin-up days + 24 h reporting window each). This runs on the
            backend thread pool and typically takes one to a few minutes on CPU. You can keep this page open.
          </span>
        </div>
      )}

      {!analysisBundle && !isRunningAnalysis && (
        <div className="rounded-2xl border border-dashed border-[#D5D3C5] bg-[#FAF8F2] p-5 text-xs text-gray-600 space-y-2">
          <p className="font-bold text-forest">No full-analysis bundle yet for this session.</p>
          <p>
            Click <strong>Run Full Elmer Verification</strong> to solve the baseline and modified designs and populate the
            verification checks below. The 6-page PDF dossier (thermal calculation · sun &amp; room zoning · existing vs
            modified plan · climate-responsive materials · before/after verification · clickable 2D heat-flow map)
            can be downloaded in one step.
          </p>
        </div>
      )}

      {analysisBundle && (
        <>
          {stale && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 font-semibold">
              The design has changed since this bundle was solved (analysis {analysisBundle.analysis_id}). Re-run to verify
              the current configuration.
            </div>
          )}

          <div className={`rounded-2xl border p-4 space-y-2 ${verdictStyle.box}`}>
            <div className="flex flex-wrap items-center gap-2">
              <span className={`px-2.5 py-1 rounded-full text-[11px] font-bold ${verdictStyle.badge}`}>
                {verdictStyle.label}
              </span>
              <span className="text-[11px] font-bold text-gray-600">
                {analysisBundle.verification.passed_count}/{analysisBundle.verification.total_checks} checks passed
              </span>
              <span className="text-[11px] text-gray-500 font-mono">
                analysis {analysisBundle.analysis_id} · {analysisBundle.generated_at}
              </span>
            </div>
            <p className="text-xs text-gray-700 font-medium">{analysisBundle.verification.verdict}</p>
          </div>

          {/* Verification checks */}
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#E2DFD2] text-gray-500 uppercase text-[10px]">
                  <th className="py-2 pr-3">Check</th>
                  <th className="py-2 pr-3">Target</th>
                  <th className="py-2 pr-3">Baseline</th>
                  <th className="py-2 pr-3">Modified</th>
                  <th className="py-2 pr-3">Delta</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EFE6]">
                {analysisBundle.verification.checks.map((c, idx) => (
                  <tr key={idx} className="align-top">
                    <td className="py-2.5 pr-3 font-bold text-forest">
                      {c.check}
                      {c.note && <div className="text-[10px] text-gray-500 font-normal mt-0.5">{c.note}</div>}
                    </td>
                    <td className="py-2.5 pr-3 text-gray-600 max-w-xs">{c.target}</td>
                    <td className="py-2.5 pr-3 font-mono text-gray-700 whitespace-nowrap">
                      {String(c.before)}{c.unit ? ` ${c.unit}` : ''}
                    </td>
                    <td className="py-2.5 pr-3 font-mono font-bold text-forest whitespace-nowrap">
                      {String(c.after)}{c.unit ? ` ${c.unit}` : ''}
                    </td>
                    <td className="py-2.5 pr-3 font-mono whitespace-nowrap">
                      {c.delta === null || c.delta === undefined
                        ? '—'
                        : `${Number(c.delta) > 0 ? '+' : ''}${Number(c.delta).toFixed(2)}${c.unit ? ` ${c.unit}` : ''}`}
                    </td>
                    <td className="py-2.5 whitespace-nowrap">
                      {c.passed ? (
                        <span className="inline-flex items-center space-x-1 text-emerald-700 font-bold">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          <span>Pass</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center space-x-1 text-red-700 font-bold">
                          <XCircle className="w-3.5 h-3.5" />
                          <span>Review</span>
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Comfort hours before / after */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {(
              [
                { label: 'Baseline comfort', data: analysisBundle.verification.comfort_before },
                { label: 'Modified comfort', data: analysisBundle.verification.comfort_after },
              ] as const
            ).map(item => (
              <div key={item.label} className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-4">
                <div className="text-[11px] font-bold uppercase tracking-wider text-gray-400">{item.label}</div>
                <div className="text-xl font-bold text-forest mt-1">{Number(item.data.comfortable_percent).toFixed(1)}%</div>
                <div className="text-[11px] text-gray-600 mt-0.5">
                  {item.data.comfortable_hours} h comfortable · {item.data.below_comfort_hours} h below 18 °C ·{' '}
                  {item.data.above_comfort_hours} h above 27 °C (out of {item.data.total_hours} h)
                </div>
              </div>
            ))}
          </div>

          {/* Comparison metrics */}
          {analysisBundle.comparison.metrics.length > 0 && (
            <div className="space-y-2.5">
              <h3 className="text-xs font-bold text-forest uppercase tracking-wider">
                Calculated Thermal Improvements (Baseline → Modified)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {analysisBundle.comparison.metrics.map((m, idx) => (
                  <div key={idx} className="p-4 rounded-2xl bg-white border border-[#E2DFD2] shadow-2xs flex items-start justify-between gap-3">
                    <div>
                      <span className="text-xs text-gray-500 font-bold block">{m.metric}</span>
                      <div className="flex items-baseline flex-wrap gap-x-2 mt-0.5">
                        <span className="text-gray-400 line-through text-xs">
                          {m.current_value} {m.unit}
                        </span>
                        <span className="text-forest font-extrabold text-lg">
                          → {m.recommended_value} {m.unit}
                        </span>
                      </div>
                      <span className="text-[10px] text-gray-500 block mt-0.5 leading-relaxed">{m.explanation}</span>
                    </div>
                    <div
                      className={`px-3 py-1.5 rounded-xl font-extrabold text-xs shrink-0 ${
                        m.is_better ? 'bg-mint text-forest' : 'bg-gray-100 text-gray-600'
                      }`}
                    >
                      {m.difference > 0 ? '+' : ''}
                      {m.difference} {m.unit}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Engine details */}
          <div className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-4 text-[11px] text-gray-600 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span className="flex items-start space-x-2">
              <Cpu className="w-4 h-4 text-forest shrink-0 mt-0.5" />
              <span>
                <strong className="text-forest">{analysisBundle.engine.name}</strong>
                {analysisBundle.engine.solver_version ? ` · ${analysisBundle.engine.solver_version}` : ''} ·{' '}
                {Number(analysisBundle.engine.mesh_nodes).toLocaleString()} nodes /{' '}
                {Number(analysisBundle.engine.mesh_elements).toLocaleString()} elements
                {analysisBundle.engine.spin_up_days != null ? ` · ${analysisBundle.engine.spin_up_days} spin-up days` : ''}
              </span>
            </span>
            <span className="font-mono text-gray-500 shrink-0">
              baseline {analysisBundle.baseline.elmer_result.simulation_id} · modified {analysisBundle.modified.elmer_result.simulation_id}
            </span>
          </div>
        </>
      )}
    </div>
  );
};
