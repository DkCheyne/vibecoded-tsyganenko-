# Architecture Documentation

This directory contains Architecture Decision Records (ADRs) and high-level architecture notes for the Tsyganenko magnetosphere visualizer.

## System Layers

The system is organized into four layers, each with a clear separation of concerns:

### 1. Field Model Layer (`src/tsyganenko/`, `src/igrf/`, `src/coords/`)

Implements the physical field models:
- **IGRF internal field** (`src/igrf/`): spherical harmonic expansion of Earth's core field (Alken et al., 2021). Evaluated via the `geopack` Python package which wraps IGRF-13 Fortran code.
- **T96 external field** (`src/tsyganenko/t96_external.py`): empirical external field (ring current, tail current, magnetopause shielding) driven by solar wind parameters ($P_{\mathrm{dyn}}$, $B_y^{\mathrm{IMF}}$, $B_z^{\mathrm{IMF}}$, Dst). Implemented via the `geopack` package (Tsyganenko, 1995).
- **Coordinate transforms** (`src/coords/`): GSM ↔ GEO ↔ GSE transforms using GEOPACK rotation matrices parameterized by UT date/time (Hapgood, 1992).

### 2. Tracer Layer (`src/tracer/`, `src/server/gpu_tracer.py`)

Integrates field lines as solutions to $d\mathbf{r}/ds = \hat{\mathbf{B}}(\mathbf{r})$:
- **CPU adaptive RK45** (`src/tracer/tracer.py`): Dormand-Prince adaptive integrator with scientific-quality tolerances. Used as the primary path when the GPU tracer is unavailable.
- **GPU batch tracer** (`src/server/gpu_tracer.py`): PyTorch/ROCm batch RK4 fixed-step integrator. Evaluates the full IGRF+T96 field on a 3D grid via multiprocessing (one subprocess per geopack state), uploads the grid to the GPU, and traces all field lines in parallel. Target hardware: AMD RX 9070 XT (ROCm 7.2).

### 3. API Layer (`src/server/app.py`)

FastAPI server on port 8000:
- `GET /api/trace` / `POST /api/trace` — trace field lines, return JSON with point arrays.
- `GET /api/params` — fetch real-time solar wind data from NOAA DSCOVR.
- `GET /api/params/defaults` — return quiet/storm/extreme-storm parameter presets.
- `GET /api/status` — server health, model availability, GPU info.
- `WS /ws/stream` — WebSocket endpoint (JSON, not binary; future binary protocol planned).
- `GET /` — serve the compiled frontend SPA from `src/web/dist/`.

### 4. Frontend Layer (`src/web/`)

TypeScript single-page application built with Vite and Three.js:
- **Scene** (`main.ts`): Earth sphere, GSM axes, star field, OrbitControls.
- **Field lines** (`fieldlines.ts`): `FieldLineManager` with three color modes (topology, L-shell, field-strength).
- **Controls** (`controls.ts`): parameter sliders, seed presets, camera presets, overlay toggles, animation, real-time data.
- **Overlays** (`overlays.ts`): magnetopause (Shue 1998), bow shock, current sheet, solar wind particles, equatorial plane heatmap, polar cap boundaries, Dst timeline.
- **Export** (`export-mp4.ts`): client-side MP4 export via WebCodecs/H.264.

## Architecture Decision Records

- [ADR 0001: Project scaffold and configuration](adr/0001-project-scaffold.md) — Python `src/` layout, Vite frontend, GPU-optional dependencies, and implementation update notes (geopack T96, PyTorch GPU tracer, JSON REST transport, port 8000).

## Key Design Principles

1. **Graceful degradation.** The tracer pipeline has three fallback levels: GPU T96 grid → CPU adaptive RK45 → CPU stub RK4. The field model also degrades: real T96 (geopack) → IGRF only → parametric dipole.
2. **GSM as the scene coordinate system.** All positions are in Geocentric Solar Magnetospheric (GSM) coordinates with distances in Earth radii ($R_E$). Earth is rendered as a unit sphere ($r=1$).
3. **Physics-first documentation.** Every parameter, equation, and field model feature is documented with citations. See `docs/theory/` for the underlying physics.
