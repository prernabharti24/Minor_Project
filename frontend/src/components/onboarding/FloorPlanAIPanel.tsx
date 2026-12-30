import React from 'react';
import { AlertTriangle, Brain, Info, Layers, Scan } from 'lucide-react';
import type { FloorPlanAIBundle, FloorPlanDetectedRoom } from '../../types';

interface FloorPlanAIPanelProps {
  ai?: FloorPlanAIBundle | null;
  rooms?: FloorPlanDetectedRoom[];
}

const ROLE_LABELS: Record<string, string> = {
  living: 'Living',
  bedroom: 'Bedroom',
  kitchen: 'Kitchen',
  bathroom: 'Bathroom',
  store: 'Store / Buffer',
  other: 'Other',
};

const ROLE_CHIP: Record<string, string> = {
  living: 'bg-forest/10 text-forest border-forest/30',
  bedroom: 'bg-sky-50 text-sky-800 border-sky-200',
  kitchen: 'bg-orange-50 text-orange-800 border-orange-200',
  bathroom: 'bg-cyan-50 text-cyan-800 border-cyan-200',
  store: 'bg-stone-100 text-stone-700 border-stone-300',
  other: 'bg-gray-100 text-gray-600 border-gray-300',
};

export const FloorPlanAIPanel: React.FC<FloorPlanAIPanelProps> = ({ ai, rooms = [] }) => {
  if (!ai) return null;

  const yolo = ai.yolo26;
  const qwen = ai.qwen_vl;
  const understanding = ai.understanding || qwen?.understanding || null;
  const source = ai.understanding_source || 'unavailable';
  const sourceLabel =
    source === 'qwen2.5-vl'
      ? 'Qwen2.5-VL'
      : source === 'cv_fallback'
        ? 'Deterministic CV fallback'
        : source === 'disabled'
          ? 'AI disabled'
          : source;
  const qwenBackendLabel =
    qwen?.provider === 'llamacpp_gguf'
      ? 'local llama.cpp GGUF'
      : qwen?.provider === 'openai_compatible'
        ? 'OpenAI-compatible server'
        : qwen?.provider === 'transformers_local'
          ? 'local Transformers'
          : '';

  const yoloCounts = Object.entries(yolo?.counts || {});
  const vlmRooms = understanding?.rooms || [];
  const hintedRooms = rooms.filter((r) => r.vlm_role_hint || r.vlm_name_hint);
  const yoloBadge = !yolo || yolo.skipped
    ? 'skipped'
    : !yolo.available
      ? 'unavailable'
      : yolo.domain_trained
        ? 'floorplan-tuned'
        : 'generic COCO weights';

  return (
    <div className="bg-white rounded-xl border border-[#D5D3C5] overflow-hidden">
      <div className="px-3.5 py-2.5 bg-[#FAF9F5] border-b border-[#EFECE0] flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center space-x-2">
          <Brain className="w-4 h-4 text-forest" />
          <span className="text-xs font-bold text-forest">AI Building Understanding</span>
          <span className="text-[10px] text-gray-500 hidden sm:inline">
            OpenCV geometry stays authoritative
          </span>
        </div>
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
            yolo?.available && !yolo.skipped
              ? 'bg-mint/50 text-forest border-[#A5D6A7]'
              : 'bg-gray-100 text-gray-500 border-gray-300'
          }`}>
            YOLO26: {yoloBadge}
          </span>
          <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
            qwen?.available
              ? 'bg-mint/50 text-forest border-[#A5D6A7]'
              : 'bg-amber-50 text-amber-800 border-amber-200'
          }`}>
            Qwen2.5-VL: {qwen?.available ? 'active' : (qwen?.status || 'unavailable')}
          </span>
        </div>
      </div>

      <div className="p-3.5 space-y-3 text-xs">
        {understanding?.summary ? (
          <p className="text-gray-700 leading-relaxed">{understanding.summary}</p>
        ) : (
          <p className="text-gray-500 italic">
            No building understanding was produced. The deterministic OpenCV dimensions, envelope and
            room segmentation above remain fully usable.
          </p>
        )}

        {understanding && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
              <div className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">Building type</div>
              <div className="text-[11px] font-bold text-forest mt-0.5 leading-snug">
                {understanding.building_type || 'Unspecified'}
              </div>
            </div>
            <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
              <div className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">Storeys</div>
              <div className="text-[11px] font-bold text-forest mt-0.5">{understanding.storeys ?? 1}</div>
            </div>
            <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
              <div className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">Source</div>
              <div className="text-[11px] font-bold text-forest mt-0.5 leading-snug">{sourceLabel}</div>
              {qwenBackendLabel && source === 'qwen2.5-vl' && (
                <div className="text-[10px] text-gray-500 leading-snug">{qwenBackendLabel}</div>
              )}
            </div>
            <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
              <div className="text-[10px] uppercase tracking-wider text-gray-400 font-bold">AI confidence</div>
              <div className="text-[11px] font-bold text-forest mt-0.5">
                {typeof understanding.confidence === 'number'
                  ? `${Math.round(understanding.confidence * 100)}%`
                  : '—'}
              </div>
            </div>
          </div>
        )}

        {vlmRooms.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[10px] font-bold uppercase tracking-wider text-gray-500 flex items-center gap-1">
              <Layers className="w-3.5 h-3.5 text-forest" />
              Rooms read from the plan (non-binding suggestions)
            </div>
            <div className="flex flex-wrap gap-1.5">
              {vlmRooms.map((room, idx) => (
                <span
                  key={`${room.name}-${idx}`}
                  title={room.evidence || undefined}
                  className={`px-2 py-1 rounded-lg border text-[11px] font-semibold ${
                    ROLE_CHIP[room.role] || ROLE_CHIP.other
                  }`}
                >
                  {room.name}
                  <span className="ml-1 opacity-70 font-medium">
                    · {ROLE_LABELS[room.role] || room.role}
                  </span>
                </span>
              ))}
            </div>
          </div>
        )}

        {hintedRooms.length > 0 && (
          <div className="bg-mint/25 border border-[#A5D6A7] rounded-lg px-3 py-2 text-[11px] text-forest">
            <span className="font-bold">Room role hints for review: </span>
            {hintedRooms
              .map((r) => `${r.name || r.id || 'Room'} → ${ROLE_LABELS[r.vlm_role_hint || ''] || r.vlm_role_hint}`)
              .join(' · ')}
            <span className="text-forest/70"> — override these during architect review.</span>
          </div>
        )}

        {understanding && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px]">
            {understanding.windows && (understanding.windows.count > 0 || understanding.windows.facade_notes) && (
              <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
                <span className="font-bold text-forest">Windows: </span>
                <span className="text-gray-700">
                  {understanding.windows.count ?? 0}
                  {understanding.windows.facade_notes ? ` — ${understanding.windows.facade_notes}` : ''}
                </span>
              </div>
            )}
            {understanding.entrances && understanding.entrances.length > 0 && (
              <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
                <span className="font-bold text-forest">Entrances: </span>
                <span className="text-gray-700">
                  {understanding.entrances.map((e) => `${e.location}${e.facing && e.facing !== 'unknown' ? ` (${e.facing})` : ''}`).join('; ')}
                </span>
              </div>
            )}
            {understanding.orientation_notes && (
              <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2 sm:col-span-2">
                <span className="font-bold text-forest">Orientation notes: </span>
                <span className="text-gray-700">{understanding.orientation_notes}</span>
              </div>
            )}
            {understanding.features && understanding.features.length > 0 && (
              <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2 sm:col-span-2">
                <span className="font-bold text-forest">Features: </span>
                <span className="text-gray-700">{understanding.features.join(' · ')}</span>
              </div>
            )}
            {understanding.text_found && understanding.text_found.length > 0 && (
              <div className="bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2 sm:col-span-2">
                <span className="font-bold text-forest">Text read from drawing: </span>
                <span className="text-gray-700">{understanding.text_found.join(' · ')}</span>
              </div>
            )}
            {understanding.uncertainties && understanding.uncertainties.length > 0 && (
              <div className="bg-amber-50 border border-amber-200 rounded-lg p-2 sm:col-span-2 text-amber-900">
                <div className="flex items-start gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-bold">Uncertainties: </span>
                    {understanding.uncertainties.join(' · ')}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* YOLO26 detection summary */}
        <div className="border-t border-[#EFECE0] pt-2.5 flex items-start gap-2 text-[11px]">
          <Scan className="w-3.5 h-3.5 text-forest shrink-0 mt-0.5" />
          <div className="flex-1 text-gray-600">
            <span className="font-bold text-forest">YOLO26 detection: </span>
            {yolo?.available && !yolo.skipped ? (
              <>
                {yolo.detections?.length || 0} object(s) detected
                {yoloCounts.length > 0 && (
                  <span>
                    {' '}({yoloCounts.map(([k, v]) => `${k}: ${v}`).join(', ')})
                  </span>
                )}
                {typeof yolo.elapsed_ms === 'number' && <span> · {yolo.elapsed_ms} ms</span>}
                {yolo.domain_trained === false && (
                  <div className="text-[10px] text-amber-800 mt-0.5">
                    Using generic COCO weights (no architectural classes). Add a fine-tuned checkpoint at{' '}
                    <code className="font-mono">backend/models/floorplan_yolo26.pt</code> (classes: wall, door,
                    window, room, dimension, stair) for floor-plan object detection.
                  </div>
                )}
              </>
            ) : (
              <span>
                unavailable{yolo?.error ? ` (${yolo.error})` : ''}. OpenCV structural detection stays active.
              </span>
            )}
          </div>
        </div>

        {!qwen?.available && ai.mode !== 'off' && (
          <div className="flex items-start gap-1.5 text-[10px] text-gray-500 bg-[#FAF9F5] border border-[#E5E3D8] rounded-lg p-2">
            <Info className="w-3.5 h-3.5 text-gray-400 shrink-0 mt-0.5" />
            <span>
              {qwen?.status === 'cv_only'
                ? 'Qwen2.5-VL skipped for this run (CV-only mode).'
                : `Qwen2.5-VL not active${qwen?.error ? `: ${qwen.error}` : ''}. Falling back to deterministic CV building understanding.`}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
