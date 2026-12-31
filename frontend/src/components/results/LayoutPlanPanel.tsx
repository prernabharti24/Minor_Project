import React, { useEffect, useMemo } from 'react';
import {
  AlertCircle,
  Building2,
  Compass,
  Layers,
  RefreshCw,
  ShieldCheck,
  Sun,
  Thermometer,
} from 'lucide-react';
import { useShelter } from '../../context/ShelterContext';
import type { FloorPlanDetectedRoom, MaterialSummary } from '../../types';

const SIDE_LABELS: Record<string, string> = {
  front: 'Front facade',
  back: 'Rear facade',
  left: 'Left facade',
  right: 'Right facade',
};

const COMPASS_ORDER = ['N', 'E', 'S', 'W'];

export function cardinalFromDeg(deg: number): string {
  const d = ((deg % 360) + 360) % 360;
  if (d >= 315 || d < 45) return 'N';
  if (d < 135) return 'E';
  if (d < 225) return 'S';
  return 'W';
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

interface RectPct {
  left: number;
  top: number;
  width: number;
  height: number;
}

export function roomRectPct(room: FloorPlanDetectedRoom, lengthM: number, widthM: number): RectPct | null {
  const L = lengthM > 0 ? lengthM : 1;
  const W = widthM > 0 ? widthM : 1;
  if (
    typeof room.x_m === 'number' && typeof room.y_m === 'number' &&
    typeof room.w_m === 'number' && typeof room.h_m === 'number' &&
    Number.isFinite(room.x_m) && Number.isFinite(room.y_m) && Number.isFinite(room.w_m) && Number.isFinite(room.h_m)
  ) {
    return {
      left: clamp((room.x_m / L) * 100, 0, 100),
      top: clamp((room.y_m / W) * 100, 0, 100),
      width: clamp((room.w_m / L) * 100, 0.5, 100),
      height: clamp((room.h_m / W) * 100, 0.5, 100),
    };
  }
  if (
    typeof room.x_norm === 'number' && typeof room.y_norm === 'number' &&
    typeof room.w_norm === 'number' && typeof room.h_norm === 'number' &&
    Number.isFinite(room.x_norm) && Number.isFinite(room.y_norm) && Number.isFinite(room.w_norm) && Number.isFinite(room.h_norm)
  ) {
    return {
      left: clamp(room.x_norm * 100, 0, 100),
      top: clamp(room.y_norm * 100, 0, 100),
      width: clamp(room.w_norm * 100, 0.5, 100),
      height: clamp(room.h_norm * 100, 0.5, 100),
    };
  }
  return null;
}

function zoneClass(room: FloorPlanDetectedRoom): string {
  const zone = room.zone || (room.role === 'living' || room.role === 'bedroom' ? 'primary_habitable' : 'buffer_service');
  if (zone === 'primary_habitable') return 'bg-[#CFE8D0] border-forest text-forest';
  return 'bg-[#FBE7C6] border-earth text-earth';
}

function roomMix(rooms: FloorPlanDetectedRoom[], zone: 'primary_habitable' | 'buffer_service'): string {
  const counts = new Map<string, number>();
  for (const room of rooms) {
    const roomZone = room.zone || (room.role === 'living' || room.role === 'bedroom' ? 'primary_habitable' : 'buffer_service');
    if (roomZone !== zone) continue;
    const name = (room.name || room.role || 'Room').trim() || 'Room';
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  const parts = Array.from(counts.entries()).map(([name, count]) => (count > 1 ? `${name} ×${count}` : name));
  if (parts.length === 0) return zone === 'primary_habitable' ? 'Habitable rooms' : 'Service rooms';
  return parts.join(', ');
}

const PlanPreview: React.FC<{
  rooms: FloorPlanDetectedRoom[];
  lengthM: number;
  widthM: number;
  emptyNote: string;
}> = ({ rooms, lengthM, widthM, emptyNote }) => {
  const pad = clamp((widthM / Math.max(lengthM, 0.1)) * 100, 35, 70);
  const rects = rooms
    .map(room => ({ room, rect: roomRectPct(room, lengthM, widthM) }))
    .filter((r): r is { room: FloorPlanDetectedRoom; rect: RectPct } => r.rect !== null);

  return (
    <div
      className="relative w-full rounded-xl border border-[#D5D3C5] bg-[#FAF8F2] overflow-hidden"
      style={{ paddingBottom: `${pad}%` }}
    >
      {rects.length === 0 && (
        <div className="absolute inset-0 flex items-center justify-center text-[11px] text-gray-500 px-4 text-center">
          {emptyNote}
        </div>
      )}
      {rects.map(({ room, rect }, idx) => (
        <div
          key={room.id || `${room.name}-${idx}`}
          className={`absolute rounded-md border-2 flex flex-col items-center justify-center overflow-hidden px-1 text-center ${zoneClass(room)}`}
          style={{ left: `${rect.left}%`, top: `${rect.top}%`, width: `${rect.width}%`, height: `${rect.height}%` }}
          title={`${room.name || room.role}${room.area_m2 != null ? ` — ${room.area_m2} m²` : ''}${room.zone_note ? ` (${room.zone_note})` : ''}`}
        >
          <span
            className="font-bold leading-[1.05] max-w-full break-words px-0.5"
            style={{ fontSize: rect.width < 16 ? 7 : rect.width < 26 ? 8 : 10 }}
          >
            {room.name || room.role}
          </span>
          {room.area_m2 != null && rect.height >= 9 && (
            <span
              className="opacity-75 font-semibold leading-none"
              style={{ fontSize: rect.width < 20 ? 7 : 9 }}
            >
              {room.area_m2} m²
            </span>
          )}
        </div>
      ))}
    </div>
  );
};

function materialFacts(m?: MaterialSummary): string {
  if (!m) return '';
  const parts: string[] = [];
  if (m.thickness_m != null) parts.push(`${Math.round(Number(m.thickness_m) * 1000)} mm`);
  if (m.conductivity_w_mk != null) parts.push(`k ${Number(m.conductivity_w_mk).toFixed(2)} W/m·K`);
  if (m.r_value_m2k_w != null) parts.push(`R ${Number(m.r_value_m2k_w).toFixed(2)} m²K/W`);
  if (m.u_value_w_m2k != null) parts.push(`U ${Number(m.u_value_w_m2k).toFixed(2)} W/m²K`);
  if (m.shgc != null) parts.push(`SHGC ${Number(m.shgc).toFixed(2)}`);
  if (m.areal_heat_capacity_kj_m2k != null) parts.push(`${m.areal_heat_capacity_kj_m2k} kJ/m²K`);
  if (m.solar_absorptance != null) parts.push(`α ${Number(m.solar_absorptance).toFixed(2)}`);
  if (m.thermal_absorptance != null) parts.push(`ε ${Number(m.thermal_absorptance).toFixed(2)}`);
  return parts.join(' · ');
}

const fmtHour = (h?: number) => {
  if (typeof h !== 'number' || !Number.isFinite(h)) return '—';
  const totalMin = Math.round(h * 60);
  const hh = Math.floor(totalMin / 60) % 24;
  const mm = totalMin % 60;
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
};

export const LayoutPlanPanel: React.FC = () => {
  const {
    currentDesign,
    reviewedRooms,
    layoutPlan,
    layoutError,
    isPlanningLayout,
    refreshLayoutPlan,
  } = useShelter();

  const autoSignature = useMemo(
    () =>
      JSON.stringify([
        currentDesign.location_id,
        currentDesign.shelter_type,
        currentDesign.length_m,
        currentDesign.width_m,
        currentDesign.height_m,
        currentDesign.orientation_deg,
        currentDesign.wall_material_id,
        currentDesign.roof_material_id,
        currentDesign.insulation_id,
        currentDesign.window_count,
        currentDesign.window_width_m,
        currentDesign.window_height_m,
        currentDesign.glazing_id,
        reviewedRooms?.map(r => [
          r.id ?? '',
          r.role ?? '',
          r.name ?? '',
          r.x_m ?? r.x_norm ?? '',
          r.y_m ?? r.y_norm ?? '',
          r.w_m ?? r.w_norm ?? '',
          r.h_m ?? r.h_norm ?? '',
        ]) ?? null,
      ]),
    [currentDesign, reviewedRooms]
  );

  useEffect(() => {
    refreshLayoutPlan();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoSignature]);

  if (!layoutPlan && isPlanningLayout) {
    return (
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-8 shadow-xs text-center text-xs text-gray-500">
        Loading climate, sun orientation and material plan from the backend…
      </div>
    );
  }

  if (!layoutPlan) {
    return (
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-base font-bold text-forest flex items-center space-x-2">
            <Compass className="w-4 h-4 text-earth" />
            <span>Sun Orientation, Zoning &amp; Materials Plan</span>
          </h2>
          <button
            type="button"
            onClick={() => refreshLayoutPlan()}
            className="px-3 py-1.5 rounded-lg bg-forest hover:bg-teal-dark text-white text-xs font-bold flex items-center space-x-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Retry</span>
          </button>
        </div>
        {layoutError ? (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900 flex items-start space-x-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{layoutError}</span>
          </div>
        ) : (
          <p className="text-xs text-gray-500">No layout plan loaded yet.</p>
        )}
      </div>
    );
  }

  const plan = layoutPlan;
  const sun = plan.sun_analysis;
  const profile = plan.climate_profile;
  const ms = plan.material_strategy;
  const footprint = plan.footprint;
  const L = footprint.length_m;
  const W = footprint.width_m;

  const sideEntries = Object.entries(sun.facade_sides || {});
  const maxExposure = Math.max(0.001, ...sideEntries.map(([, s]) => Number(s.exposure) || 0));
  const compassMax = Math.max(0.001, ...COMPASS_ORDER.map(c => Number(sun.compass_exposure?.[c]) || 0));

  const currentAz = Number(currentDesign.orientation_deg) || 0;
  const currentCardinal = cardinalFromDeg(currentAz);
  const recommendedAz = Number(sun.recommended_orientation_deg);
  const recommendedCardinal = sun.recommended_cardinal || cardinalFromDeg(recommendedAz);
  const orientationAligned = Math.abs(((currentAz - recommendedAz + 540) % 360) - 180) < 22.5;

  const materialKeys: Array<{ key: 'wall' | 'roof' | 'insulation' | 'glazing'; label: string }> = [
    { key: 'wall', label: 'Walls' },
    { key: 'roof', label: 'Roof' },
    { key: 'insulation', label: 'Insulation' },
    { key: 'glazing', label: 'Glazing' },
  ];

  return (
    <div className="space-y-6">
      {/* Header + climate profile */}
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-bold text-forest flex items-center space-x-2">
                <Compass className="w-4 h-4 text-earth" />
                <span>Sun Orientation, Ideal Room Placement &amp; Climate-Responsive Materials</span>
              </h2>
              <span className="px-2.5 py-1 rounded-full bg-[#EAF2E8] border border-[#C5D9BF] text-[#075C55] text-[11px] font-bold">
                {profile.label}
              </span>
              <span className="px-2.5 py-1 rounded-full bg-[#F1EFE6] text-forest text-[11px] font-bold">
                Strategy: {ms.strategy.replace(/_/g, ' ')}
              </span>
            </div>
            <p className="text-xs text-gray-500 mt-1">
              Outer footprint held constant at {L.toFixed(1)} m × {W.toFixed(1)} m ({Number(footprint.area_m2).toFixed(1)} m²).
              {plan.rooms_source === 'reviewed_rooms'
                ? ' Using your reviewed room layout.'
                : ' No reviewed rooms supplied — existing plan is treated as one open envelope.'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => refreshLayoutPlan()}
            disabled={isPlanningLayout}
            className="px-3 py-1.5 rounded-lg border border-[#D5D3C5] bg-[#FAF8F2] hover:bg-white text-[11px] font-bold text-forest flex items-center space-x-1.5 disabled:opacity-50 shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isPlanningLayout ? 'animate-spin' : ''}`} />
            <span>{isPlanningLayout ? 'Refreshing…' : 'Refresh Plan'}</span>
          </button>
        </div>

        {layoutError && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-900">
            Refresh failed — showing the last successful plan. {layoutError}
          </div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-center">
          {[
            { label: 'Mean Outdoor', value: `${Number(profile.mean_outdoor_c).toFixed(1)}°C`, icon: Thermometer },
            { label: 'Min / Max', value: `${Number(profile.min_outdoor_c).toFixed(1)} / ${Number(profile.max_outdoor_c).toFixed(1)}°C`, icon: Thermometer },
            { label: 'Diurnal Swing', value: `${Number(profile.diurnal_swing_c).toFixed(1)} K`, icon: Sun },
            { label: 'Heating Deg-h', value: `${Number(profile.heating_degree_hours_c).toFixed(0)} °C·h`, icon: Thermometer },
            { label: 'Cooling Deg-h', value: `${Number(profile.cooling_degree_hours_c).toFixed(0)} °C·h`, icon: Sun },
            { label: 'Daylight', value: `${Number(sun.daylight_hours).toFixed(1)} h`, icon: Sun },
          ].map(item => (
            <div key={item.label} className="rounded-xl bg-[#FAF8F2] border border-[#E8E6DB] px-2 py-2.5">
              <item.icon className="w-3.5 h-3.5 mx-auto text-earth" />
              <div className="text-[10px] font-bold uppercase tracking-wider text-gray-400 mt-1">{item.label}</div>
              <div className="text-xs font-bold text-forest">{item.value}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Sun study + orientation recommendation */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-forest flex items-center space-x-2">
              <Sun className="w-4 h-4 text-amber-600" />
              <span>Solar Geometry (NOAA) &amp; Orientation</span>
            </h3>
            <span className="text-[10px] text-gray-400 font-semibold">Day {sun.day_of_year} · Lat {Number(sun.latitude).toFixed(2)}°</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
            {[
              { label: 'Sunrise', value: fmtHour(sun.sunrise_hour) },
              { label: 'Solar Noon', value: fmtHour(sun.solar_noon_hour) },
              { label: 'Sunset', value: fmtHour(sun.sunset_hour) },
              { label: 'Peak Altitude', value: `${Number(sun.peak_altitude_deg).toFixed(1)}°` },
            ].map(item => (
              <div key={item.label} className="rounded-xl bg-[#FAF8F2] border border-[#E8E6DB] py-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-gray-400">{item.label}</div>
                <div className="text-sm font-bold text-forest font-mono">{item.value}</div>
              </div>
            ))}
          </div>

          <div className={`rounded-2xl border p-4 ${orientationAligned ? 'border-emerald-300 bg-emerald-50' : 'border-amber-300 bg-amber-50'}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold text-forest">
                Current main facade: {currentAz.toFixed(0)}° ({currentCardinal})
              </div>
              <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${orientationAligned ? 'bg-emerald-200 text-emerald-900' : 'bg-amber-200 text-amber-900'}`}>
                {orientationAligned ? 'Aligned with recommendation' : 'Rotation recommended'}
              </span>
            </div>
            <div className="text-xs text-gray-700 mt-1.5">
              Recommended: <strong>{recommendedAz.toFixed(0)}° ({recommendedCardinal})</strong> — main openings face the{' '}
              <strong>{sun.preferred_side}</strong> band; the <strong>{sun.buffer_side}</strong> side buffers the climate.
            </div>
            <p className="text-[11px] text-gray-600 mt-1.5 leading-relaxed">{sun.recommendation_reason}</p>
            <p className="text-[11px] text-gray-600 mt-1">{sun.window_advice}</p>
          </div>

          <div className="space-y-2">
            <div className="text-[11px] font-bold uppercase tracking-wider text-gray-400">Facade exposure (integrated cos incidence)</div>
            {sideEntries.map(([side, info]) => {
              const pct = clamp((Number(info.exposure) / maxExposure) * 100, 4, 100);
              const isPreferred = side === sun.preferred_side;
              const isBuffer = side === sun.buffer_side;
              return (
                <div key={side} className="flex items-center gap-2 text-[11px]">
                  <span className="w-24 font-semibold text-gray-600 shrink-0">
                    {SIDE_LABELS[side] || side}{' '}
                    <span className="text-gray-400">({info.cardinal} {Number(info.azimuth_deg).toFixed(0)}°)</span>
                  </span>
                  <div className="flex-1 h-2 rounded-full bg-[#F1EFE6] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${isPreferred ? 'bg-forest' : isBuffer ? 'bg-amber-400' : 'bg-sky-400'}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono font-bold text-forest">{Number(info.exposure).toFixed(2)}</span>
                  {isPreferred && <span className="text-[9px] font-bold text-forest bg-[#EAF2E8] px-1.5 py-0.5 rounded">preferred</span>}
                  {isBuffer && <span className="text-[9px] font-bold text-amber-800 bg-amber-100 px-1.5 py-0.5 rounded">buffer</span>}
                </div>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="font-bold uppercase tracking-wider text-gray-400">Compass exposure:</span>
            {COMPASS_ORDER.map(c => (
              <span key={c} className="inline-flex items-center space-x-1.5 rounded-lg bg-[#FAF8F2] border border-[#E8E6DB] px-2 py-1">
                <span className="font-bold text-forest">{c}</span>
                <span className="inline-block h-1.5 rounded-full bg-sky-500" style={{ width: `${clamp((Number(sun.compass_exposure?.[c]) / compassMax) * 36, 3, 36)}px` }} />
                <span className="font-mono text-gray-600">{Number(sun.compass_exposure?.[c] ?? 0).toFixed(2)}</span>
              </span>
            ))}
            <span className="text-gray-500">
              Best sun: <strong className="text-forest">{sun.best_cardinal}</strong> · Least sun: <strong className="text-forest">{sun.least_cardinal}</strong>
            </span>
          </div>
        </div>

        {/* Existing vs proposed rooms */}
        <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-forest flex items-center space-x-2">
              <Building2 className="w-4 h-4 text-forest" />
              <span>Existing vs Ideal Room Placement</span>
            </h3>
            <span className="text-[10px] text-gray-400 font-semibold">
              {plan.existing_room_count} existing → {plan.proposed_room_count} proposed
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-bold text-forest">Existing plan (reviewed)</span>
                <span className="text-gray-400">{plan.existing_rooms.length} room{plan.existing_rooms.length === 1 ? '' : 's'}</span>
              </div>
              <PlanPreview
                rooms={plan.existing_rooms}
                lengthM={L}
                widthM={W}
                emptyNote="Single-zone envelope — no rooms supplied from the floor plan upload."
              />
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-bold text-forest">Proposed solar zoning (same footprint)</span>
                <span className="text-gray-400">{plan.proposed_rooms.length} rooms</span>
              </div>
              <PlanPreview rooms={plan.proposed_rooms} lengthM={L} widthM={W} emptyNote="No proposal available." />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[10px] text-gray-600">
            <span className="inline-flex items-center space-x-1.5">
              <span className="inline-block w-3 h-3 rounded-sm bg-[#CFE8D0] border border-forest" />
              Primary habitable band ({roomMix(plan.proposed_rooms, 'primary_habitable')}) — favourable solar side: {sun.preferred_side}
            </span>
            <span className="inline-flex items-center space-x-1.5">
              <span className="inline-block w-3 h-3 rounded-sm bg-[#FBE7C6] border border-earth" />
              Buffer / service band ({roomMix(plan.proposed_rooms, 'buffer_service')}) — opposite side: {sun.buffer_side}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[#E2DFD2] text-gray-400 uppercase text-[10px]">
                  <th className="py-1.5 pr-3">Proposed room</th>
                  <th className="py-1.5 pr-3">Zone</th>
                  <th className="py-1.5">Placement guidance</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EFE6]">
                {plan.proposed_rooms.map(r => (
                  <tr key={r.id || r.name}>
                    <td className="py-1.5 pr-3 font-bold text-forest whitespace-nowrap">
                      {r.name} <span className="text-gray-400 font-normal">({r.area_m2} m²)</span>
                    </td>
                    <td className="py-1.5 pr-3 whitespace-nowrap">
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${zoneClass(r)}`}>
                        {r.zone === 'primary_habitable' ? 'Primary' : 'Buffer'}
                      </span>
                    </td>
                    <td className="py-1.5 text-gray-600">{r.guidance || r.zone_note || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {plan.proposed_rooms.some(r => r.material_rationale) && (
            <div className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-3.5 space-y-1.5">
              <div className="text-[11px] font-bold uppercase tracking-wider text-forest">
                Room-by-room material &amp; thermal rationale
              </div>
              <p className="text-[10px] text-gray-500">
                One envelope build-up is used for all rooms in the single-zone Elmer model; each note explains how it
                behaves on that room's facade and sun exposure.
              </p>
              <div className="space-y-1.5">
                {plan.proposed_rooms.map(r => r.material_rationale ? (
                  <div key={r.id || r.name} className="text-[11px] text-gray-700 leading-relaxed">
                    <span className="font-bold text-forest">{r.name}: </span>
                    {r.material_rationale}
                  </div>
                ) : null)}
              </div>
            </div>
          )}

          {plan.modifications.length > 0 && (
            <div className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-3.5 space-y-1.5">
              <div className="text-[11px] font-bold uppercase tracking-wider text-forest">Plan modifications vs existing</div>
              <ul className="space-y-1 text-[11px] text-gray-700">
                {plan.modifications.map((mod, i) => (
                  <li key={i} className="flex items-start space-x-2">
                    <Layers className="w-3.5 h-3.5 text-earth shrink-0 mt-0.5" />
                    <span>{mod}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Material strategy */}
      <div className="bg-white rounded-3xl border border-[#E2DFD2] p-6 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-forest flex items-center space-x-2">
              <ShieldCheck className="w-4 h-4 text-forest" />
              <span>Climate-Responsive Material Strategy — {plan.climate_profile.label}</span>
            </h3>
            <p className="text-xs text-gray-600 mt-1 leading-relaxed max-w-4xl">{ms.summary}</p>
          </div>
          <div className="text-[11px] text-gray-600 shrink-0 space-y-0.5 sm:text-right">
            <div>Solar absorptance α = <strong className="text-forest">{Number(ms.solar_absorptance).toFixed(2)}</strong></div>
            <div>Infiltration target = <strong className="text-forest">{Number(ms.infiltration_rate_ach).toFixed(1)} ACH</strong></div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#E2DFD2] text-gray-400 uppercase text-[10px]">
                <th className="py-2 pr-3">Assembly</th>
                <th className="py-2 pr-3">Current selection</th>
                <th className="py-2">Recommended (used in modified Elmer model)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0EFE6]">
              {materialKeys.map(({ key, label }) => {
                const cur = ms.existing?.[key];
                const rec = ms.recommended?.[key];
                const basis = ms.selection_basis?.layers?.[key];
                return (
                  <tr key={key}>
                    <td className="py-2 pr-3 font-bold text-forest whitespace-nowrap">{label}</td>
                    <td className="py-2 pr-3 align-top">
                      <div className="font-semibold text-gray-700">{cur?.name || '—'}</div>
                      <div className="text-[10px] text-gray-500">{materialFacts(cur)}</div>
                    </td>
                    <td className="py-2 align-top">
                      <div className="font-bold text-forest">
                        {rec?.name || '—'}
                        {basis?.kept_existing && (
                          <span className="ml-1.5 px-1.5 py-0.5 rounded-full bg-[#EAF2E8] border border-[#C5D9BF] text-[9px] font-bold text-[#075C55]">
                            kept your choice
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-gray-500">{materialFacts(rec)}</div>
                      {basis?.selected_score != null && (
                        <div className="text-[10px] text-gray-400">
                          property score {Number(basis.selected_score).toFixed(2)}
                          {basis.best_id && basis.kept_existing ? ` (best ${Number(basis.best_score ?? 0).toFixed(2)})` : ''}
                          {basis.candidates_evaluated != null ? ` · ${basis.candidates_evaluated} verified candidates scored` : ''}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-2xl bg-[#EFF6EE] border border-[#CDE0C8] p-4 space-y-1.5">
            <div className="text-[11px] font-bold uppercase tracking-wider text-[#075C55]">Recommended actions</div>
            <ul className="space-y-1.5 text-[11px] text-[#064E48]">
              {ms.actions.map((action, i) => (
                <li key={i} className="flex items-start space-x-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#167A68] mt-1.5 shrink-0" />
                  <span>{action}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="rounded-2xl bg-[#FAF8F2] border border-[#E8E6DB] p-4 space-y-2 text-[11px] text-gray-700">
            <div className="text-[11px] font-bold uppercase tracking-wider text-forest">Design principle</div>
            <p className="leading-relaxed">{ms.principle}</p>
            {ms.finish_note && (
              <p>
                <strong className="text-forest">Finish:</strong> {ms.finish_note}
              </p>
            )}
            {ms.orientation?.reason && (
              <p>
                <strong className="text-forest">Orientation:</strong> {Number(ms.orientation.recommended_deg).toFixed(0)}° ({ms.orientation.recommended_cardinal}) — {ms.orientation.reason}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
