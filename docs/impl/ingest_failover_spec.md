# Ingestion Failover and Parameter Contract (Spec)

> **Stale note:** This document was provided with a “stale and warn” marker. Treat as design guidance; verify against current implementation.

## Scenario A: NOAA IMF endpoint unreachable
- If cached IMF → use cached values with staleness flags.
- If no cached IMF → use defaults (e.g., $B_y=B_z=0$ nT) with strong warning.

## Scenario B: Kyoto Dst unreachable
- Use cached Dst if available.
- If no cached Dst, optionally use OMNI Dst (if configured and available) for historical mode; otherwise default to 0 nT with warning.

## Scenario C: All endpoints down at startup
- Load cache from disk.
- If cache exists → serve LKG with staleness flags.
- If cache missing → serve defaults and mark system “degraded.”

---

## Data flow diagram

### ASCII data flow diagram

```
                           ┌──────────────────────────────┐
                           │   Scheduler / Polling Loop   │
                           │   (e.g., every 60 seconds)   │
                           └───────────────┬──────────────┘
                                           │
                                           ▼
        ┌───────────────────┐   async   ┌───────────────────┐
        │ NOAA DSCOVR Plasma │──────────▶│ HTTP Fetch + Parse │
        │ JSON endpoint      │           │ (schema normalize) │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
        ┌───────────────────┐   async              │
        │ NOAA DSCOVR Mag    │──────────▶┌─────────▼─────────┐
        │ JSON endpoint      │           │ HTTP Fetch + Parse │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
        ┌───────────────────┐   async              │
        │ Kyoto WDC Dst      │──────────▶┌─────────▼─────────┐
        │ (realtime/hist)    │           │ HTTP Fetch + Parse │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ Parameter Derive   │
                                         │ - Pdyn from n,V    │
                                         │ - IMF frame->GSM   │
                                         │ - Dst align hourly │
                                         │ - staleness flags  │
                                         └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ SolarWindParams    │
                                         │ (canonical packet) │
                                         └─────────┬─────────┘
                                                   │ write-through
                                                   ▼
                                         ┌───────────────────┐
                                         │ JSON File Cache    │
                                         │ + TTL/staleness    │
                                         └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ API / Compute      │
                                         │ - /api/params      │
                                         │ - GPU field eval   │
                                         │ - WebSocket stream │
                                         └───────────────────┘
```

---

## API contract: `SolarWindParams` dataclass fields and units

This section defines the public parameter contract that downstream modules
(Tsyganenko evaluators, tracer, server endpoints) should rely on.

### Field list (canonical)

| Field | Type | Units | Meaning / notes |
|---|---|---:|---|
| `time_utc` | datetime | – | Timestamp representing the parameter packet time |
| `pdyn_npa` | float | nPa | Solar wind dynamic pressure |
| `imf_by_gsm_nt` | float | nT | IMF $B_y$ in GSM |
| `imf_bz_gsm_nt` | float | nT | IMF $B_z$ in GSM |
| `imf_bx_gsm_nt` | float \| None | nT | Optional IMF $B_x$ in GSM |
| `sw_speed_kms` | float | km/s | Solar wind speed magnitude |
| `sw_density_cm3` | float | cm$^{-3}$ | Proton number density |
| `dst_nt` | float | nT | Dst index (hourly) |
| `dipole_tilt_rad` | float \| None | rad | Dipole tilt angle |
| `frame` | str | – | Coordinate frame label for IMF components |
| `sources` | dict[str,str] | – | Per-field provenance |
| `field_times_utc` | dict[str,datetime] | – | Per-field measurement timestamps |
| `staleness_s` | dict[str,float] | s | Per-field staleness |
| `stale` | bool | – | Overall stale indicator |
| `warnings` | list[str] | – | Human-readable warnings |

### Required vs optional fields

For T96-like evaluation, the minimal required set is:
- `pdyn_npa`, `imf_by_gsm_nt`, `imf_bz_gsm_nt`, `dst_nt`.

If any of these are missing, the pipeline must either:
- fill from cache/defaults with warnings, or
- refuse to produce a “valid” packet (depending on server policy).

---

## Validation (patterns)

This document does not assert repository-specific commands; map these patterns
to actual entry points under `src/ingest/`.

- `python -m src.ingest.fetcher --once --print-json`
- `pytest -q`

---

## Bibliography

- Hapgood, M. A. (1992). Space physics coordinate transformations: A user guide.
- Kyoto WDC. Dst index data and documentation.
- NOAA SWPC. DSCOVR real-time solar wind products (JSON).
- Russell, C. T. (1971). Geophysical coordinate transformations.
- Shue, J.-H., et al. (1998). Magnetopause location under extreme solar wind conditions.
- Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.
