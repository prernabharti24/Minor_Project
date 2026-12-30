import React, { useEffect, useRef } from 'react';
import { useShelter } from '../../context/ShelterContext';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Download,
  Loader2,
  Play,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react';
import { currentDesignSignature } from '../results/VerificationPanel';

export const ComparisonModal: React.FC = () => {
  const {
    isComparisonOpen,
    setIsComparisonOpen,
    analysisBundle,
    analysisError,
    isRunningAnalysis,
    runFullAnalysis,
    isGeneratingReport,
    generateReportPdf,
    applyRecommendedDesign,
    currentDesign,
    materials,
  } = useShelter();

  const freshBundle =
    !!analysisBundle && currentDesignSignature(analysisBundle.design) === currentDesignSignature(currentDesign);
  const autoStartedRef = useRef(false);

  // When the modal is opened without a fresh verification bundle, run the baseline +
  // climate-optimized Elmer analysis automatically (once per open).
  useEffect(() => {
    if (!isComparisonOpen) {
      autoStartedRef.current = false;
      return;
    }
    if (freshBundle || isRunningAnalysis || autoStartedRef.current) return;
    autoStartedRef.current = true;
    runFullAnalysis().catch(() => {
      // analysisError carries the failure details for the UI.
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isComparisonOpen, freshBundle]);

  if (!isComparisonOpen) return null;

  const getWallName = (id: string) => materials.wall_materials.find(m => m.id === id)?.name || id;
  const getRoofName = (id: string) => materials.roof_materials.find(m => m.id === id)?.name || id;
  const getInsulName = (id: string) => materials.insulation_materials.find(m => m.id === id)?.name || id;
  const getGlazingName = (id: string) => materials.glazing_types.find(g => g.id === id)?.name || id;

  const bundle = freshBundle ? analysisBundle : null;

  const handleGeneratePdf = async () => {
    try {
      await generateReportPdf();
    } catch {
      // analysisError carries the failure details for the UI.
    }
  };

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="relative bg-white w-full max-w-4xl rounded-3xl shadow-2xl border border-[#E0DED3] overflow-hidden animate-in fade-in zoom-in-95 duration-200">
        {/* Header */}
        <div className="bg-forest px-6 py-5 text-white flex items-center justify-between">
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs uppercase font-bold tracking-widest text-solar">Before / After Verification</span>
              <span className="text-white/40">•</span>
              <span className="text-xs text-white/80 font-medium">Genuine Elmer FEM comparison</span>
            </div>
            <h2 className="text-2xl font-bold font-sans mt-0.5">Can we improve this shelter?</h2>
          </div>
          <button
            type="button"
            onClick={() => setIsComparisonOpen(false)}
            aria-label="Close comparison"
            className="p-1.5 rounded-full text-white/70 hover:text-white hover:bg-white/10 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="p-6 sm:p-8 max-h-[75vh] overflow-y-auto space-y-7">
          {!bundle && (
            <div className="rounded-2xl border border-[#C5D9BF] bg-[#EFF6EE] p-5 space-y-3">
              <div className="flex items-start space-x-3 text-[#075C55]">
                {isRunningAnalysis ? (
                  <Loader2 className="w-5 h-5 shrink-0 mt-0.5 animate-spin" />
                ) : (
                  <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                )}
                <div className="text-xs space-y-1.5">
                  <p className="font-bold text-sm">
                    {isRunningAnalysis
                      ? 'Running baseline and climate-optimized Elmer FEM simulations…'
                      : analysisError
                      ? 'Full Elmer verification could not be completed'
                      : 'No verification bundle yet'}
                  </p>
                  <p className="text-gray-600 leading-relaxed">
                    {isRunningAnalysis
                      ? 'ElmerSolver is solving two transient cases (3 spin-up days + 24 h reporting window each) on the backend. Results and the verification checks will appear here automatically.'
                      : analysisError ||
                        'Run the full analysis to compare the baseline shelter with the AASHRAY climate-optimized design.'}
                  </p>
                </div>
              </div>
              {!isRunningAnalysis && (
                <button
                  type="button"
                  onClick={() => runFullAnalysis().catch(() => {})}
                  className="px-4 py-2 rounded-xl bg-forest hover:bg-teal-dark text-white text-xs font-bold inline-flex items-center space-x-1.5"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>Run Full Elmer Verification</span>
                </button>
              )}
            </div>
          )}

          {bundle && (
            <>
              {/* Side-by-side design specifications */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* Baseline */}
                <div className="bg-[#FAF9F5] p-5 rounded-2xl border border-[#E2DFD2] space-y-3">
                  <div className="flex items-center justify-between border-b border-[#E8E6DB] pb-2">
                    <span className="text-xs uppercase font-bold text-gray-500 tracking-wider">Baseline Model</span>
                    <span className="text-xs font-bold text-forest bg-white px-2.5 py-0.5 rounded-full border border-[#D5D3C5]">
                      Current
                    </span>
                  </div>
                  <h3 className="font-bold text-forest text-base">{bundle.design.name}</h3>
                  <div className="space-y-1.5 text-xs text-gray-700">
                    <p><strong>Wall:</strong> {getWallName(bundle.design.wall_material_id)}</p>
                    <p><strong>Roof:</strong> {getRoofName(bundle.design.roof_material_id)}</p>
                    <p><strong>Insulation:</strong> {getInsulName(bundle.design.insulation_id)}</p>
                    <p><strong>Glazing:</strong> {getGlazingName(bundle.design.glazing_id)}</p>
                    <p><strong>Orientation:</strong> {bundle.design.orientation_deg}°</p>
                  </div>
                  <div className="mt-3 pt-3 border-t border-[#E8E6DB] bg-white p-3 rounded-xl space-y-1.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-gray-500">Coldest indoor temp:</span>
                      <span className="font-extrabold text-forest text-base">{bundle.baseline.elmer_result.min_indoor_temp_c.toFixed(2)}°C</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-gray-500">Warmest indoor temp:</span>
                      <span className="font-bold text-forest">{bundle.baseline.elmer_result.max_indoor_temp_c.toFixed(2)}°C</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-gray-500">Comfortable hours (18–27 °C):</span>
                      <span className="font-bold text-forest">
                        {Number(bundle.verification.comfort_before.comfortable_percent).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>

                {/* Modified */}
                <div className="bg-mint/40 p-5 rounded-2xl border-2 border-[#A5D6A7] space-y-3 relative shadow-xs">
                  <div className="flex items-center justify-between border-b border-[#C8E6C9] pb-2">
                    <span className="text-xs uppercase font-bold text-forest tracking-wider">AASHRAY Climate-Optimized</span>
                    <span className="text-xs font-bold text-white bg-forest px-2.5 py-0.5 rounded-full flex items-center space-x-1">
                      <Sparkles className="w-3 h-3 text-solar" />
                      <span>Verified Option</span>
                    </span>
                  </div>
                  <h3 className="font-bold text-forest text-base">{bundle.modified_design.name}</h3>
                  <div className="space-y-1.5 text-xs text-forest">
                    <p><strong>Wall:</strong> {getWallName(bundle.modified_design.wall_material_id)}</p>
                    <p><strong>Roof:</strong> {getRoofName(bundle.modified_design.roof_material_id)}</p>
                    <p><strong>Insulation:</strong> {getInsulName(bundle.modified_design.insulation_id)}</p>
                    <p><strong>Glazing:</strong> {getGlazingName(bundle.modified_design.glazing_id)}</p>
                    <p><strong>Orientation:</strong> {bundle.modified_design.orientation_deg}° ({bundle.sun_analysis.recommended_cardinal})</p>
                  </div>
                  <div className="mt-3 pt-3 border-t border-[#C8E6C9] bg-white p-3 rounded-xl space-y-1.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-forest font-semibold">Coldest indoor temp:</span>
                      <span className="font-extrabold text-leaf text-base">{bundle.modified.elmer_result.min_indoor_temp_c.toFixed(2)}°C</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-forest font-semibold">Warmest indoor temp:</span>
                      <span className="font-bold text-forest">{bundle.modified.elmer_result.max_indoor_temp_c.toFixed(2)}°C</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-forest font-semibold">Comfortable hours (18–27 °C):</span>
                      <span className="font-bold text-forest">
                        {Number(bundle.verification.comfort_after.comfortable_percent).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Verification checks */}
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-xs font-bold text-forest uppercase tracking-wider">
                    Before / After Verification Checks
                  </h4>
                  <span className="text-[11px] font-bold text-gray-600">
                    {bundle.verification.passed_count}/{bundle.verification.total_checks} checks passed · analysis{' '}
                    <span className="font-mono">{bundle.analysis_id}</span>
                  </span>
                </div>
                <p className="text-xs text-gray-600">{bundle.verification.verdict}</p>
                <div className="rounded-2xl border border-[#E2DFD2] overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="bg-[#FAF9F5] text-gray-500 uppercase text-[10px]">
                        <th className="p-2.5">Check</th>
                        <th className="p-2.5">Baseline</th>
                        <th className="p-2.5">Modified</th>
                        <th className="p-2.5">Delta</th>
                        <th className="p-2.5">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F0EFE6]">
                      {bundle.verification.checks.map((c, idx) => (
                        <tr key={idx}>
                          <td className="p-2.5 font-bold text-forest">{c.check}</td>
                          <td className="p-2.5 font-mono text-gray-700">{String(c.before)}{c.unit ? ` ${c.unit}` : ''}</td>
                          <td className="p-2.5 font-mono font-bold text-forest">{String(c.after)}{c.unit ? ` ${c.unit}` : ''}</td>
                          <td className="p-2.5 font-mono">
                            {c.delta === null || c.delta === undefined
                              ? '—'
                              : `${Number(c.delta) > 0 ? '+' : ''}${Number(c.delta).toFixed(2)}${c.unit ? ` ${c.unit}` : ''}`}
                          </td>
                          <td className="p-2.5">
                            {c.passed ? (
                              <span className="inline-flex items-center space-x-1 text-emerald-700 font-bold">
                                <CheckCircle2 className="w-3.5 h-3.5" /> <span>Pass</span>
                              </span>
                            ) : (
                              <span className="inline-flex items-center space-x-1 text-red-700 font-bold">
                                <XCircle className="w-3.5 h-3.5" /> <span>Review</span>
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Calculated performance metric deltas */}
              <div className="space-y-3">
                <h4 className="text-xs font-bold text-forest uppercase tracking-wider">
                  Exact Calculated Thermal Changes
                </h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {bundle.comparison.metrics.map((m, idx) => (
                    <div key={idx} className="p-4 rounded-2xl bg-white border border-[#E2DFD2] shadow-2xs flex items-center justify-between gap-3">
                      <div>
                        <span className="text-xs text-gray-500 font-bold block">{m.metric}</span>
                        <div className="flex items-baseline space-x-2 mt-0.5">
                          <span className="text-gray-400 line-through text-xs">{m.current_value} {m.unit}</span>
                          <span className="text-forest font-extrabold text-lg">→ {m.recommended_value} {m.unit}</span>
                        </div>
                        <span className="text-[10px] text-gray-400 block mt-0.5">{m.explanation}</span>
                      </div>
                      <div
                        className={`px-3 py-1.5 rounded-xl font-extrabold text-xs shrink-0 ${
                          m.is_better ? 'bg-mint text-forest' : 'bg-gray-100 text-gray-600'
                        }`}
                      >
                        {m.difference > 0 ? '+' : ''}{m.difference} {m.unit}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Architectural physics rationale */}
              <div className="bg-[#FAF9F5] p-5 rounded-2xl border border-[#E5E3D8] space-y-3">
                <div className="flex items-center space-x-2">
                  <Sparkles className="w-4 h-4 text-earth" />
                  <h4 className="text-xs font-bold text-forest uppercase tracking-wider">
                    Why this design works (Architectural Physics Rationale)
                  </h4>
                </div>
                <div className="space-y-2">
                  {bundle.comparison.architectural_reasoning.map((reason, i) => (
                    <div key={i} className="flex items-start space-x-2.5 text-xs text-gray-700">
                      <CheckCircle2 className="w-4 h-4 text-leaf shrink-0 mt-0.5" />
                      <span className="font-medium">{reason}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="text-[11px] text-gray-500">
                Engine: <strong className="text-forest">{bundle.engine.name}</strong>
                {bundle.engine.solver_version ? ` · ${bundle.engine.solver_version}` : ''} ·{' '}
                {Number(bundle.engine.mesh_nodes).toLocaleString()} nodes · {Number(bundle.engine.mesh_elements).toLocaleString()} elements
              </div>

              {analysisError && (
                <div className="rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 font-semibold flex items-start space-x-2">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{analysisError}</span>
                </div>
              )}
            </>
          )}
        </div>

        {/* Footer actions */}
        <div className="bg-[#FAF9F5] px-6 py-4 border-t border-[#E5E3D8] flex flex-col sm:flex-row items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => setIsComparisonOpen(false)}
            className="px-4 py-2 rounded-xl text-gray-600 hover:text-forest text-xs font-bold"
          >
            Close Comparison
          </button>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleGeneratePdf}
              disabled={!bundle || isGeneratingReport || isRunningAnalysis}
              className="flex items-center space-x-1.5 px-4 py-2.5 rounded-xl bg-white hover:bg-mint text-forest border border-[#D5D3C5] font-bold text-xs disabled:opacity-50"
            >
              {isGeneratingReport ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
              <span>{isGeneratingReport ? 'Generating PDF…' : 'Download 6-Page PDF'}</span>
            </button>
            <button
              type="button"
              onClick={() => bundle && applyRecommendedDesign(bundle.modified_design)}
              disabled={!bundle}
              className="flex items-center space-x-2 px-6 py-2.5 rounded-xl bg-forest hover:bg-teal-dark text-white font-bold text-xs shadow-md transition-all active:scale-95 disabled:opacity-50"
            >
              <Sparkles className="w-4 h-4 text-solar" />
              <span>Apply Verified Design to Workspace</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
