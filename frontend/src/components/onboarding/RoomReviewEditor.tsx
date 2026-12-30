import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  Plus,
  RotateCcw,
  Save,
  Trash2,
} from 'lucide-react';
import { saveFloorplanRoomsApi } from '../../services/api';
import type { FloorPlanDetectedRoom } from '../../types';

const ROLE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'living', label: 'Living' },
  { value: 'bedroom', label: 'Bedroom' },
  { value: 'kitchen', label: 'Kitchen' },
  { value: 'bathroom', label: 'Bathroom' },
  { value: 'store', label: 'Store / Buffer' },
  { value: 'other', label: 'Other' },
];

const ROLE_PREVIEW: Record<string, { box: string; chip: string }> = {
  living: { box: 'bg-forest/20 border-forest text-forest', chip: 'bg-forest/10 text-forest border-forest/30' },
  bedroom: { box: 'bg-sky-100 border-sky-500 text-sky-900', chip: 'bg-sky-50 text-sky-800 border-sky-200' },
  kitchen: { box: 'bg-orange-100 border-orange-500 text-orange-900', chip: 'bg-orange-50 text-orange-800 border-orange-200' },
  bathroom: { box: 'bg-cyan-100 border-cyan-500 text-cyan-900', chip: 'bg-cyan-50 text-cyan-800 border-cyan-200' },
  store: { box: 'bg-stone-100 border-stone-400 text-stone-700', chip: 'bg-stone-100 text-stone-700 border-stone-300' },
  other: { box: 'bg-gray-100 border-gray-400 text-gray-700', chip: 'bg-gray-100 text-gray-600 border-gray-300' },
};

interface DraftRoom {
  uid: string;
  id: string;
  name: string;
  role: string;
  /** Percent of plan length (x / w) and width (y / h), 0-100. */
  x: number;
  y: number;
  w: number;
  h: number;
  provenance: {
    vlm_role_hint?: string;
    vlm_name_hint?: string;
    vlm_iou?: number;
    role_auto_assigned?: boolean;
    role_source?: string;
    label_text?: string;
  };
}

interface RoomReviewEditorProps {
  floorplanId: string;
  rooms: FloorPlanDetectedRoom[];
  lengthM: number;
  widthM: number;
  /** False until the plan has real-world dimensions (rooms then show % only). */
  calibrated?: boolean;
  /** Optional plan aspect (width / length) used for the preview proportions. */
  aspectRatio?: number;
  onSaved: (rooms: FloorPlanDetectedRoom[]) => void;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const round1 = (v: number) => Math.round(v * 10) / 10;
const round4 = (v: number) => Math.round(v * 10000) / 10000;
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const labelForRole = (role: string) => ROLE_OPTIONS.find(r => r.value === role)?.label ?? 'Room';

function toDraft(room: FloorPlanDetectedRoom, idx: number, lengthM: number, widthM: number): DraftRoom {
  let xPct = 0;
  let yPct = 0;
  let wPct = 100;
  let hPct = 100;

  const xn = room.x_norm;
  const yn = room.y_norm;
  const wn = room.w_norm;
  const hn = room.h_norm;
  const xm = room.x_m;
  const ym = room.y_m;
  const wm = room.w_m;
  const hm = room.h_m;
  const poly = (room as any).polygon_norm as unknown;

  if (finite(xn) && finite(yn) && finite(wn) && finite(hn)) {
    xPct = xn * 100;
    yPct = yn * 100;
    wPct = wn * 100;
    hPct = hn * 100;
  } else if (finite(xm) && finite(ym) && finite(wm) && finite(hm) && lengthM > 0 && widthM > 0) {
    xPct = (xm / lengthM) * 100;
    yPct = (ym / widthM) * 100;
    wPct = (wm / lengthM) * 100;
    hPct = (hm / widthM) * 100;
  } else if (Array.isArray(poly) && poly.length >= 3) {
    const xs = poly.map(p => Number((p as any[])[0]) * 100).filter(Number.isFinite);
    const ys = poly.map(p => Number((p as any[])[1]) * 100).filter(Number.isFinite);
    if (xs.length && ys.length) {
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      xPct = minX;
      yPct = minY;
      wPct = maxX - minX;
      hPct = maxY - minY;
    }
  }

  const x = round1(clamp(xPct, 0, 100));
  const y = round1(clamp(yPct, 0, 100));
  const w = round1(clamp(wPct, 1, 100 - x));
  const h = round1(clamp(hPct, 1, 100 - y));
  const role = ROLE_OPTIONS.some(r => r.value === room.role) ? (room.role as string) : 'store';

  return {
    uid: room.id || `room_${idx + 1}`,
    id: room.id || `room_${idx + 1}`,
    name: room.name || labelForRole(role),
    role,
    x,
    y,
    w,
    h,
    provenance: {
      ...(room.vlm_role_hint ? { vlm_role_hint: room.vlm_role_hint } : {}),
      ...(room.vlm_name_hint ? { vlm_name_hint: room.vlm_name_hint } : {}),
      ...(typeof room.vlm_iou === 'number' ? { vlm_iou: room.vlm_iou } : {}),
      ...(typeof room.role_auto_assigned === 'boolean' ? { role_auto_assigned: room.role_auto_assigned } : {}),
      ...(room.role_source ? { role_source: room.role_source } : {}),
      ...(room.label_text ? { label_text: room.label_text } : {}),
    },
  };
}

const draftSignature = (rooms: DraftRoom[]) =>
  JSON.stringify(rooms.map(r => [r.id, r.name.trim(), r.role, r.x, r.y, r.w, r.h]));

export const RoomReviewEditor: React.FC<RoomReviewEditorProps> = ({
  floorplanId,
  rooms,
  lengthM,
  widthM,
  calibrated = true,
  aspectRatio,
  onSaved,
}) => {
  const buildDraft = (source: FloorPlanDetectedRoom[]) => source.map((r, i) => toDraft(r, i, lengthM, widthM));
  const [draft, setDraft] = useState<DraftRoom[]>(() => buildDraft(rooms));
  const [savedSig, setSavedSig] = useState<string>(() => draftSignature(buildDraft(rooms)));
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [savedAt, setSavedAt] = useState<string | null>(null);
  const draftRef = useRef<DraftRoom[]>(draft);
  draftRef.current = draft;

  // Reset the editor whenever the backend rooms / footprint changes.
  // If the incoming rooms normalise to exactly what is already displayed (e.g. the
  // parent echoing the saved metric rooms back), keep the draft and the saved banner.
  useEffect(() => {
    const next = rooms.map((r, i) => toDraft(r, i, lengthM, widthM));
    const nextSig = draftSignature(next);
    if (draftSignature(draftRef.current) === nextSig) return;
    setDraft(next);
    setSavedSig(nextSig);
    setSavedAt(null);
    setError(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rooms, lengthM, widthM]);

  const dirty = useMemo(() => draftSignature(draft) !== savedSig, [draft, savedSig]);

  const patchRoom = (uid: string, patch: Partial<DraftRoom>) => {
    setSavedAt(null);
    setDraft(prev => prev.map(r => (r.uid === uid ? { ...r, ...patch } : r)));
  };

  const patchGeometry = (uid: string, key: 'x' | 'y' | 'w' | 'h', raw: string) => {
    const parsed = parseFloat(raw);
    if (!Number.isFinite(parsed)) return;
    setDraft(prev =>
      prev.map(r => {
        if (r.uid !== uid) return r;
        const next = { ...r };
        if (key === 'x') {
          next.x = round1(clamp(parsed, 0, 99));
          next.w = round1(clamp(next.w, 1, 100 - next.x));
        } else if (key === 'y') {
          next.y = round1(clamp(parsed, 0, 99));
          next.h = round1(clamp(next.h, 1, 100 - next.y));
        } else if (key === 'w') {
          next.w = round1(clamp(parsed, 1, 100 - r.x));
        } else {
          next.h = round1(clamp(parsed, 1, 100 - r.y));
        }
        return next;
      })
    );
    setSavedAt(null);
  };

  const handleAddRoom = () => {
    setDraft(prev => {
      // Stagger new rooms on a coarse grid so they are visible until the user adjusts them.
      const slot = prev.length % 9;
      const w = 20;
      const h = 20;
      const x = 4 + (slot % 3) * 26;
      const y = 4 + Math.floor(slot / 3) * 26;
      const uid = `room_new_${Date.now()}`;
      return [
        ...prev,
        {
          uid,
          id: uid,
          name: `Room ${prev.length + 1}`,
          role: 'store',
          x,
          y,
          w,
          h,
          provenance: {},
        },
      ];
    });
    setSavedAt(null);
  };

  const handleRemoveRoom = (uid: string) => {
    setDraft(prev => prev.filter(r => r.uid !== uid));
    setSavedAt(null);
  };

  const handleReset = () => {
    const next = rooms.map((r, i) => toDraft(r, i, lengthM, widthM));
    setDraft(next);
    setSavedSig(draftSignature(next));
    setError(null);
    setSavedAt(null);
  };

  const handleSave = async () => {
    if (!calibrated) {
      setError('This plan is not calibrated yet. Enter one known side length (or a valid drawing scale) above to save rooms in metres.');
      return;
    }
    if (draft.length === 0) {
      setError('Keep at least one room. Use "Reset" to restore the detected layout.');
      return;
    }
    const bad = draft.find(r => !Number.isFinite(r.x) || !Number.isFinite(r.y) || !Number.isFinite(r.w) || !Number.isFinite(r.h));
    if (bad) {
      setError('Every room needs numeric X, Y, Width and Height percentages.');
      return;
    }
    setIsSaving(true);
    setError(null);
    setSavedAt(null);
    try {
      const payload: FloorPlanDetectedRoom[] = draft.map(r => ({
        id: r.id,
        role: r.role,
        name: r.name.trim() || labelForRole(r.role),
        source: 'reviewed',
        x_norm: round4(r.x / 100),
        y_norm: round4(r.y / 100),
        w_norm: round4(r.w / 100),
        h_norm: round4(r.h / 100),
        ...r.provenance,
      }));
      const resp = await saveFloorplanRoomsApi(floorplanId, payload, lengthM, widthM);
      const savedRooms = resp.rooms || [];
      // Re-seed from the metric rooms returned by the backend.
      const next = savedRooms.map((r, i) => toDraft(r, i, lengthM, widthM));
      setDraft(next);
      setSavedSig(draftSignature(next));
      setSavedAt(new Date().toLocaleTimeString());
      onSaved(savedRooms);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save reviewed rooms.');
    } finally {
      setIsSaving(false);
    }
  };

  const totalAreaPct = draft.reduce((acc, r) => acc + (r.w * r.h) / 100, 0);
  const planAspect =
    finite(aspectRatio) && (aspectRatio as number) > 0
      ? (aspectRatio as number)
      : widthM > 0 && lengthM > 0
        ? widthM / lengthM
        : 0;
  const planPad = planAspect > 0 ? clamp(planAspect * 100, 35, 70) : 50;

  return (
    <div className="bg-white rounded-2xl border border-[#D5E3D2] p-4 sm:p-5 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-forest flex items-center space-x-1.5">
            <span>Room Review</span>
            <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-[#EAF2E8] text-[#075C55] border border-[#C5D9BF]">
              Phase 1 · Architect Gate
            </span>
          </h3>
          <p className="text-[11px] text-gray-600 mt-1 leading-relaxed">
            Confirm or correct the auto-detected room names, roles and positions before solar zoning and
            Elmer analysis use them. Room names printed on the plan are read automatically (still flagged for
            your review); all positions are editable and saved as metres once the plan is calibrated.
          </p>
        </div>
        <div className="flex items-center flex-wrap gap-1.5 shrink-0">
          <button
            type="button"
            onClick={handleAddRoom}
            className="px-2.5 py-1.5 rounded-lg border border-[#C5D9BF] bg-white hover:bg-[#EFF6EE] text-[11px] font-bold text-forest flex items-center space-x-1"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add Room</span>
          </button>
          <button
            type="button"
            onClick={handleReset}
            disabled={!dirty || isSaving}
            className="px-2.5 py-1.5 rounded-lg border border-[#D5D3C5] bg-white hover:bg-[#FAF8F2] text-[11px] font-bold text-gray-600 flex items-center space-x-1 disabled:opacity-40"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={isSaving || !dirty || !calibrated}
            title={calibrated ? 'Save reviewed rooms' : 'Calibrate the plan first to save rooms in metres'}
            className="px-3 py-1.5 rounded-lg bg-[#075C55] hover:bg-[#05463E] text-white text-[11px] font-bold flex items-center space-x-1 disabled:opacity-40"
          >
            {isSaving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            <span>{isSaving ? 'Saving…' : 'Save Reviewed Rooms'}</span>
          </button>
        </div>
      </div>

      {/* Mini plan preview */}
      {draft.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-gray-500">
            <span>
              {calibrated
                ? `Plan preview — ${lengthM.toFixed(1)} m × ${widthM.toFixed(1)} m`
                : 'Plan preview — rooms located (proportions only, not yet calibrated)'}
            </span>
            <span>
              Rooms cover {totalAreaPct.toFixed(0)}% of footprint
              {totalAreaPct > 105 && (
                <span className="text-amber-700 font-semibold"> · rooms overlap</span>
              )}
            </span>
          </div>
          <div
            className="relative w-full rounded-xl border border-[#D5D3C5] bg-[#FAF8F2] overflow-hidden"
            style={{ paddingBottom: `${planPad}%` }}
          >
            {draft.map(r => {
              const style = ROLE_PREVIEW[r.role] || ROLE_PREVIEW.other;
              return (
                <div
                  key={r.uid}
                  className={`absolute rounded-md border-2 flex items-start justify-center overflow-hidden ${style.box}`}
                  style={{ left: `${r.x}%`, top: `${r.y}%`, width: `${r.w}%`, height: `${r.h}%` }}
                  title={
                    calibrated
                      ? `${r.name} (${labelForRole(r.role)}) — ${((r.w / 100) * lengthM).toFixed(1)} × ${((r.h / 100) * widthM).toFixed(1)} m`
                      : `${r.name} (${labelForRole(r.role)}) — ${r.w.toFixed(0)}% × ${r.h.toFixed(0)}%`
                  }
                >
                  <span className="px-1 pt-0.5 text-[10px] font-bold truncate max-w-full">
                    {r.name || labelForRole(r.role)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Room list */}
      {draft.length === 0 ? (
        <div className="rounded-xl border border-dashed border-[#D5D3C5] bg-[#FAF8F2] p-4 text-center text-xs text-gray-500">
          No rooms in the review list. Use <strong>Reset</strong> to restore the detected rooms, or add rooms manually.
        </div>
      ) : (
        <div className="space-y-2">
          {draft.map((r, idx) => {
            const chip = (ROLE_PREVIEW[r.role] || ROLE_PREVIEW.other).chip;
            return (
              <div key={r.uid} className="rounded-xl border border-[#E5E3D8] bg-[#FAF9F5] p-3 space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[11px] font-bold text-gray-400 w-5">#{idx + 1}</span>
                  <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${chip}`}>
                    {labelForRole(r.role)}
                  </span>
                  {r.provenance.role_source === 'ocr_label' && (
                    <span
                      className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 border border-amber-200"
                      title={`Read from printed label${r.provenance.label_text ? `: "${r.provenance.label_text}"` : ''} — verify before use`}
                    >
                      Label from plan
                    </span>
                  )}
                  <input
                    type="text"
                    value={r.name}
                    onChange={e => patchRoom(r.uid, { name: e.target.value })}
                    placeholder="Room name"
                    aria-label={`Room ${idx + 1} name`}
                    className="flex-1 min-w-[140px] bg-white border border-[#D5D3C5] rounded-lg px-2.5 py-1.5 text-xs font-semibold text-forest outline-none focus:ring-2 focus:ring-forest/40"
                  />
                  <select
                    value={r.role}
                    onChange={e => patchRoom(r.uid, { role: e.target.value })}
                    aria-label={`Room ${idx + 1} role`}
                    className="bg-white border border-[#D5D3C5] rounded-lg px-2 py-1.5 text-xs font-semibold text-forest outline-none focus:ring-2 focus:ring-forest/40"
                  >
                    {ROLE_OPTIONS.map(opt => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => handleRemoveRoom(r.uid)}
                    aria-label={`Remove room ${idx + 1}`}
                    title="Remove room"
                    className="p-1.5 rounded-lg text-gray-400 hover:text-red-600 hover:bg-red-50 transition-colors"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-4 gap-2">
                  {(
                    [
                      { key: 'x', label: 'X %', value: r.x },
                      { key: 'y', label: 'Y %', value: r.y },
                      { key: 'w', label: 'Width %', value: r.w },
                      { key: 'h', label: 'Depth %', value: r.h },
                    ] as const
                  ).map(field => (
                    <label key={field.key} className="block">
                      <span className="block text-[10px] font-bold uppercase tracking-wider text-gray-400 mb-0.5">
                        {field.label}
                      </span>
                      <input
                        type="number"
                        min={field.key === 'w' || field.key === 'h' ? 1 : 0}
                        max={100}
                        step={0.1}
                        value={field.value}
                        onChange={e => patchGeometry(r.uid, field.key, e.target.value)}
                        aria-label={`Room ${idx + 1} ${field.label}`}
                        className="w-full bg-white border border-[#D5D3C5] rounded-lg px-2 py-1 text-xs font-mono text-forest outline-none focus:ring-2 focus:ring-forest/40"
                      />
                    </label>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-gray-500">
                  {calibrated ? (
                    <>
                      <span>
                        Size{' '}
                        <strong className="text-forest">
                          {((r.w / 100) * lengthM).toFixed(1)} × {((r.h / 100) * widthM).toFixed(1)} m
                        </strong>
                      </span>
                      <span>
                        Area ≈{' '}
                        <strong className="text-forest">
                          {((lengthM * widthM * r.w * r.h) / 10000).toFixed(1)} m²
                        </strong>
                      </span>
                    </>
                  ) : (
                    <span>
                      Share of footprint{' '}
                      <strong className="text-forest">{((r.w * r.h) / 100).toFixed(1)}%</strong> — not shown in
                      metres until the plan is calibrated
                    </span>
                  )}
                  {r.provenance.vlm_role_hint && (
                    <span>
                      VLM hint: <strong className="text-gray-600">{r.provenance.vlm_role_hint}</strong>
                      {typeof r.provenance.vlm_iou === 'number'
                        ? ` (IoU ${r.provenance.vlm_iou.toFixed(2)})`
                        : ''}
                    </span>
                  )}
                  {r.provenance.vlm_name_hint && !r.provenance.vlm_role_hint && (
                    <span>VLM name hint: {r.provenance.vlm_name_hint}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-800 font-semibold flex items-start space-x-1.5">
          <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}
      {savedAt && !dirty && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-[11px] text-emerald-800 font-semibold flex items-center space-x-1.5">
          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
          <span>Reviewed rooms saved at {savedAt} — solar zoning, material strategy and Elmer analysis now use this layout.</span>
        </div>
      )}
      {dirty && (
        <p className="text-[11px] text-amber-700 font-semibold">
          Unsaved changes — click “Save Reviewed Rooms” to apply them to the floor plan.
        </p>
      )}
    </div>
  );
};
