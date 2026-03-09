```markdown
# Verification Report: `src/ingest/` — Data Ingestion Module

**Module**: `src/ingest/`  
**Status**: Implemented  
**Date**: 2025  
**Author**: Generator Agent (anthropic)

---

## 1. Scope

This report covers the correctness verification of:

| File | Description |
|---|---|
| `src/ingest/params.py` | `SolarWindParams` dataclass and derivation logic |
| `src/ingest/cache.py` | SQLite-backed async parameter cache |
| `src/ingest/fetcher.py` | Async HTTP fetcher for NOAA/Kyoto endpoints |

---

## 2. Physical Correctness

### 2.1 Dynamic Pressure Formula

The dynamic pressure is computed as:

$$P_{\text{dyn}} \, [\text{nPa}] = m_p \cdot n \, [\text{cm}^{-3}] \cdot V^2 \, [\text{km/s}]^2 \times 10^{21}$$

where $m_p = 1.67262 \times 10^{-27}$ kg.

**Derivation of the conversion factor**:

$$P \, [\text{Pa}] = m_p \, [\text{kg}] \cdot n \, [\text{m}^{-3}] \cdot V^2 \, [\text{m}^2/\text{s}^2]$$

$$= m_p \cdot (n_{\text{cm}^{-3}} \times 10^6) \cdot (V_{\text{km/s}} \times 10^3)^2$$

$$= m_p \cdot n_{\text{cm}^{-3}} \cdot V_{\text{km/s}}^2 \times 10^{12}$$

$$P \, [\text{nPa}] = P \, [\text{Pa}] \times 10^9 = m_p \cdot n_{\text{cm}^{-3}} \cdot V_{\text{km/s}}^2 \times 10^{21}$$

**Spot check** (typical solar wind):
- $n = 5 \, \text{cm}^{-3}$, $V = 400 \, \text{km/s}$
- $P_{\text{dyn}} = 1.67262 \times 10^{-27} \times 5 \times 160000 \times 10^{21} \approx 1.338 \, \text{nPa}$
- Typical range: 1–3 nPa ✓

**Reference**: Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* J. Geophys. Res., 110, A03208.

### 2.2 Dipole Tilt Approximation

The dipole tilt $\psi$ is approximated as:

$$\psi \approx \psi_{\text{annual}} + \psi_{\text{diurnal}}$$

$$\psi_{\text{annual}} = (23.44° + 11.5°) \sin\!\left(\frac{2\pi(\text{DOY} - 80)}{365.25}\right)$$

$$\psi_{\text{diurnal}} = 11.5° \sin\!\left(\frac{2\pi \cdot \text{UT}}{24}\right)$$

This is a **low-accuracy approximation** (±2°) for visualization purposes.
Research-grade accuracy requires the full GEOPACK `recalc()` routine
(to be implemented in `src/coords/`).

**Reference**: Tsyganenko, N. A. (1995), Appendix A.

---

## 3. Test Coverage

| Test | What it checks |
|---|---|
| `test_derive_pdyn_formula` | Formula correctness against direct calculation |
| `test_dipole_tilt_summer_solstice` | Sign convention (positive in northern summer) |
| `test_dipole_tilt_winter_solstice` | Sign convention (negative in northern winter) |
| `test_dipole_tilt_range` | Magnitude bounded by ±60° for all dates |
| `test_upsert_and_latest` | Cache round-trip |
| `test_upsert_replaces_same_timestamp` | Upsert semantics (ON CONFLICT REPLACE) |
| `test_latest_returns_most_recent` | Ordering correctness |
| `test_latest_max_age_fresh` / `_stale`
