"""
src/ingest/fetcher.py
---------------------
Async fetcher for real-time solar wind and geomagnetic index data.

Data sources
------------
- NOAA DSCOVR real-time solar wind (primary, ~15 min latency)
  https://services.swpc.noaa.gov/products/solar-wind/

- NOAA Planetary K-index
  https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json

Polling interval: 60 seconds (configurable).

Dependencies
------------
- aiohttp  (async HTTP)
- src.ingest.cache.DataCache
- src.ingest.params.SolarWindParams, derive_dynamic_pressure
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

try:
    import aiohttp
    _AIOHTTP_AVAILABLE = True
except ImportError:
    _AIOHTTP_AVAILABLE = False

from src.ingest.cache import DataCache
from src.ingest.params import SolarWindParams, derive_dynamic_pressure

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NOAA DSCOVR endpoint URLs
# ---------------------------------------------------------------------------
_DSCOVR_MAG_URL = (
    "https://services.swpc.noaa.gov/products/solar-wind/mag-7-day.json"
)
_DSCOVR_PLASMA_URL = (
    "https://services.swpc.noaa.gov/products/solar-wind/plasma-7-day.json"
)
_KP_URL = (
    "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
)

# Staleness threshold for cached data (seconds)
_STALE_SOLAR_WIND_S = 300   # 5 minutes
_STALE_KP_S = 3 * 3600      # 3 hours


# ---------------------------------------------------------------------------
# Low-level fetch helpers
# ---------------------------------------------------------------------------

async def _fetch_json(url: str, timeout_s: float = 30.0) -> Any:
    """Fetch a JSON resource asynchronously.  Returns parsed object."""
    if not _AIOHTTP_AVAILABLE:
        raise RuntimeError(
            "aiohttp is required for async fetching. "
            "Install it with: pip install aiohttp"
        )
    async with aiohttp.ClientSession() as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)


# ---------------------------------------------------------------------------
# Public fetch functions
# ---------------------------------------------------------------------------

async def fetch_dscovr_solar_wind(
    cache: Optional[DataCache] = None,
) -> dict[str, Any]:
    """
    Fetch the latest DSCOVR solar wind magnetic field and plasma data.

    Returns a dict with keys:
        Bx, By, Bz   (nT, GSM)
        speed        (km/s)
        density      (cm^-3)
        temperature  (K)
        timestamp    (ISO 8601 string)

    If *cache* is provided, results are stored under key ``"dscovr_sw"``.
    If the fetch fails and a cached value exists, the cached value is returned
    with a staleness warning.

    Parameters
    ----------
    cache : DataCache, optional

    Returns
    -------
    dict
    """
    cache_key = "dscovr_sw"

    try:
        mag_data = await _fetch_json(_DSCOVR_MAG_URL)
        plasma_data = await _fetch_json(_DSCOVR_PLASMA_URL)

        # NOAA JSON format: first row is header, subsequent rows are data.
        # Most recent observation is the last row.
        if len(mag_data) < 2 or len(plasma_data) < 2:
            raise ValueError("Unexpected DSCOVR JSON format")

        mag_headers = mag_data[0]
        mag_latest = mag_data[-1]
        plasma_headers = plasma_data[0]
        plasma_latest = plasma_data[-1]

        mag = dict(zip(mag_headers, mag_latest))
        plasma = dict(zip(plasma_headers, plasma_latest))

        result: dict[str, Any] = {
            "timestamp": mag.get("time_tag", ""),
            "Bx": float(mag.get("bx_gsm", 0.0)),
            "By": float(mag.get("by_gsm", 0.0)),
            "Bz": float(mag.get("bz_gsm", 0.0)),
            "speed": float(plasma.get("speed", 0.0)),
            "density": float(plasma.get("density", 0.0)),
            "temperature": float(plasma.get("temperature", 0.0)),
        }

        if cache is not None:
            cache.set(cache_key, result)

        return result

    except Exception as exc:
        logger.warning("DSCOVR fetch failed: %s", exc)
        if cache is not None:
            cached, stale = cache.get_with_staleness(cache_key, _STALE_SOLAR_WIND_S)
            if cached is not None:
                logger.warning(
                    "Using cached DSCOVR data (stale=%s)", stale
                )
                return cached
        raise


async def fetch_kp_index(
    cache: Optional[DataCache] = None,
) -> dict[str, Any]:
    """
    Fetch the latest NOAA planetary K-index.

    Returns a dict with keys:
        kp        (float, 0–9)
        timestamp (ISO 8601 string)

    Parameters
    ----------
    cache : DataCache, optional

    Returns
    -------
    dict
    """
    cache_key = "kp_index"

    try:
        data = await _fetch_json(_KP_URL)
        if len(data) < 2:
            raise ValueError("Unexpected Kp JSON format")

        headers = data[0]
        latest = data[-1]
        row = dict(zip(headers, latest))

        result: dict[str, Any] = {
            "timestamp": row.get("time_tag", ""),
            "kp": float(row.get("kp", 0.0)),
        }

        if cache is not None:
            cache.set(cache_key, result)

        return result

    except Exception as exc:
        logger.warning("Kp fetch failed: %s", exc)
        if cache is not None:
            cached, stale = cache.get_with_staleness(cache_key, _STALE_KP_S)
            if cached is not None:
                logger.warning("Using cached Kp data (stale=%s)", stale)
                return cached
        raise


async def build_solar_wind_params(
    cache: Optional[DataCache] = None,
    tilt_rad: Optional[float] = None,
    dst: float = 0.0,
) -> SolarWindParams:
    """
    Fetch real-time data and assemble a :class:`~src.ingest.params.SolarWindParams`.

    Parameters
    ----------
    cache : DataCache, optional
    tilt_rad : float, optional
        Dipole tilt angle (radians).  If None, left unset.
    dst : float
        Dst index (nT).  Provided externally (Kyoto WDC not yet implemented).

    Returns
    -------
    SolarWindParams
    """
    sw = await fetch_dscovr_solar_wind(cache=cache)

    density = sw.get("density", 5.0)
    speed = sw.get("speed", 400.0)
    Pdyn = derive_dynamic_pressure(n_cm3=density, v_kms=speed)

    return SolarWindParams(
        Pdyn=Pdyn,
        By_imf=sw.get("By", 0.0),
        Bz_imf=sw.get("Bz", 0.0),
        Dst=dst,
        Vsw=speed,
        tilt_rad=tilt_rad,
    )
