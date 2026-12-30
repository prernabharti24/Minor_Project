"""Solar geometry helpers shared by the Elmer pipeline and the design report.

Uses the NOAA Solar Calculator equations (Spencer 1971 Fourier series for
declination and equation of time).  All return values are local *standard*
clock hours.  The project currently targets Indian locations, so the default
timezone offset is IST (+05:30) unless a climate dictionary provides
``timezone_offset_hours``.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, Optional, Tuple


DEFAULT_TZ_OFFSET_HOURS = 5.5  # IST — all built-in AASHRAY climates are in India


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def solar_declination_and_eqtime(day_of_year: int) -> Tuple[float, float]:
    """Return (declination_rad, equation_of_time_minutes) for a day of year."""
    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )
    return decl, eqtime


def solar_position(
    latitude_deg: float,
    longitude_deg: float,
    day_of_year: int,
    hour_local: float,
    tz_offset_hours: float = DEFAULT_TZ_OFFSET_HOURS,
) -> Dict[str, float]:
    """Return sun altitude/azimuth (degrees) at local clock hour."""
    decl, eqtime = solar_declination_and_eqtime(day_of_year)
    lat = math.radians(_clamp(latitude_deg, -89.5, 89.5))
    time_offset = eqtime + 4.0 * longitude_deg - 60.0 * tz_offset_hours
    true_solar_minutes = hour_local * 60.0 + time_offset
    hour_angle_deg = true_solar_minutes / 4.0 - 180.0
    ha = math.radians(hour_angle_deg)

    sin_alt = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    altitude_deg = math.degrees(math.asin(_clamp(sin_alt, -1.0, 1.0)))

    cos_az_num = math.sin(ha)
    cos_az_den = math.cos(ha) * math.sin(lat) - math.tan(decl) * math.cos(lat)
    azimuth_deg = (math.degrees(math.atan2(cos_az_num, cos_az_den)) + 180.0) % 360.0
    return {
        "altitude_deg": round(altitude_deg, 3),
        "azimuth_deg": round(azimuth_deg, 3),
        "day_of_year": int(day_of_year),
    }


def sunrise_sunset_hours(
    latitude_deg: float,
    longitude_deg: float,
    day_of_year: int,
    tz_offset_hours: float = DEFAULT_TZ_OFFSET_HOURS,
) -> Dict[str, float]:
    """Return local-clock sunrise and sunset hours (fractional hours).

    Polar day/night are handled by clamping the hour angle term; the returned
    values then represent midnight / 24 h respectively.
    """
    decl, eqtime = solar_declination_and_eqtime(day_of_year)
    lat = math.radians(_clamp(latitude_deg, -89.5, 89.5))
    cos_ha = math.cos(math.radians(90.833)) / (math.cos(lat) * math.cos(decl)) - math.tan(lat) * math.tan(decl)
    if cos_ha <= -1.0:
        return {"sunrise_hour": 0.0, "sunset_hour": 24.0, "daylight_hours": 24.0}
    if cos_ha >= 1.0:
        return {"sunrise_hour": 12.0, "sunset_hour": 12.0, "daylight_hours": 0.0}
    ha_deg = math.degrees(math.acos(cos_ha))
    solar_noon_min = 720.0 - 4.0 * longitude_deg - eqtime + 60.0 * tz_offset_hours
    sunrise_min = solar_noon_min - 4.0 * ha_deg
    sunset_min = solar_noon_min + 4.0 * ha_deg
    return {
        "sunrise_hour": round((sunrise_min / 60.0) % 24.0, 3),
        "sunset_hour": round((sunset_min / 60.0) % 24.0, 3),
        "daylight_hours": round((2.0 * 4.0 * ha_deg) / 60.0, 3),
    }


_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def climate_day_of_year(climate: Dict[str, Any], day_of_year: Optional[int] = None) -> int:
    """Resolve the representative day-of-year for a climate record.

    Uses an explicit override, then a month name embedded in the climate's
    ``design_day`` label (e.g. "Winter Peak (January TMY Design Day)"), and
    finally today's date.  A mid-month day (15th) is used for month labels.
    """
    if day_of_year is not None:
        return int(day_of_year)
    label = str(climate.get("design_day") or "").lower()
    for name, month in _MONTH_NAMES.items():
        if name in label:
            try:
                return int(date(date.today().year, month, 15).timetuple().tm_yday)
            except ValueError:
                break
    return int(date.today().timetuple().tm_yday)


def climate_sun_times(climate: Dict[str, Any], day_of_year: Optional[int] = None) -> Dict[str, Any]:
    """Compute solar metadata for an AASHRAY climate dictionary."""
    doy = climate_day_of_year(climate, day_of_year)
    lat = float(climate.get("latitude", 28.6))
    lon = float(climate.get("longitude", 77.2))
    tz = float(climate.get("timezone_offset_hours", DEFAULT_TZ_OFFSET_HOURS))
    times = sunrise_sunset_hours(lat, lon, doy, tz)
    return {
        "latitude": lat,
        "longitude": lon,
        "timezone_offset_hours": tz,
        "day_of_year": doy,
        "sunrise_hour": times["sunrise_hour"],
        "sunset_hour": times["sunset_hour"],
        "daylight_hours": times["daylight_hours"],
        "method": "NOAA solar calculator approximation (Spencer series)",
    }


def facade_solar_exposure(
    climate: Dict[str, Any],
    orientation_deg: float,
    day_of_year: Optional[int] = None,
) -> Dict[str, float]:
    """Integrate cos(incidence) for the four mesh facades when the sun is up.

    Facades follow the Elmer mesh convention: front = design orientation,
    back = front + 180, left = front - 90, right = front + 90.
    """
    today = date.today()
    doy = climate_day_of_year(climate, day_of_year)
    lat = float(climate.get("latitude", 28.6))
    lon = float(climate.get("longitude", 77.2))
    tz = float(climate.get("timezone_offset_hours", DEFAULT_TZ_OFFSET_HOURS))
    front = orientation_deg % 360.0
    az_map = {
        "front": front,
        "back": (front + 180.0) % 360.0,
        "left": (front - 90.0) % 360.0,
        "right": (front + 90.0) % 360.0,
    }
    exposure = {k: 0.0 for k in az_map}
    for minute in range(0, 24 * 60, 10):
        hour_float = minute / 60.0
        pos = solar_position(lat, lon, doy, hour_float, tz)
        alt = pos["altitude_deg"]
        if alt <= 0.0:
            continue
        alt_rad = math.radians(alt)
        az_rad = math.radians(pos["azimuth_deg"])
        for key, az_deg in az_map.items():
            wall_rad = math.radians(az_deg)
            # cos(angle of incidence) on a vertical surface = cos(alt) * cos(az - wall_az)
            cos_inc = math.cos(alt_rad) * math.cos(az_rad - wall_rad)
            exposure[key] += max(0.0, cos_inc) * (10.0 / 60.0)
    return {k: round(v, 3) for k, v in exposure.items()}
