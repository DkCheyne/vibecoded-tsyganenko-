# Project Specification: GPU-Accelerated Tsyganenko Magnetosphere Simulation

> **Status**: Substantially implemented (v0.1.0). The backend, frontend, field model integration, and test suite are all working. See Section 13.2 for the current run command.
>
> _Original draft: v1.0. Some planned components (TS04 GPU, binary WebSocket, LaTeX report) remain future work. The WebSocket endpoint exists but the deployed system uses JSON REST. GPU tracer is implemented via PyTorch/ROCm._
>
> **Scope**: Full-stack scientific simulation — real-time data ingestion, GPU compute, 3D web visualization, and research-grade documentation.
> **Target agent router tasks**: `doc_spec`, `implement_code`, `gpu_kernels`, `viz`, `verification`, `architecture`, `research`

---

## 1. Mission Statement

Build a real-time, GPU-accelerated implementation of the Tsyganenko empirical magnetospheric magnetic field models (T89, T96, TS04) that:

1. Ingests live solar wind and geomagnetic index data from public feeds.
2. Evaluates the full external + internal (IGRF) magnetic field on the GPU.
3. Traces thousands of magnetic field lines in parallel on the GPU.
4. Renders interactive 3D streamline visualizations in a browser via a localhost web application using GPU-accelerated web graphics (WebGPU / Three.js).
5. Produces research-grade documentation — white papers, LaTeX PDFs, and hosted web pages — with citations, mathematical derivations, and verification against known benchmarks.

---

## 2. Background and Physics

### 2.1 Tsyganenko Models

The Tsyganenko empirical magnetospheric field models decompose the Earth's external magnetic field into modular current systems fit to large spacecraft magnetometer datasets:

| Current System | Description |
|---|---|
| **Ring current** | Symmetric and partial, driven by Dst / SYM-H |
| **Tail current** | Cross-tail sheet current with warping and twisting |
| **Magnetopause (Chapman-Ferraro)** | Shielding currents confining the field |
| **Region 1 / Region 2 FAC** | Field-aligned Birkeland currents (TS04+) |
| **Interconnection field** | IMF penetration component |

The total field at any point $\mathbf{r}$ in GSM coordinates is:

$$\mathbf{B}(\mathbf{r}) = \mathbf{B}_{\text{IGRF}}(\mathbf{r}) + \sum_i c_i \, \mathbf{B}_i^{\text{ext}}(\mathbf{r}; \, P_{\text{dyn}}, B_y^{\text{IMF}}, B_z^{\text{IMF}}, \text{Dst}, \ldots)$$

where $c_i$ are model-version-dependent amplitude coefficients.

**Key references**:
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planet. Space Sci., 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* J. Geophys. Res., 100(A4), 5599–5612.
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* J. Geophys. Res., 110, A03208.

### 2.2 IGRF Internal Field

The International Geomagnetic Reference Field provides the core dipole and multipole expansion for the internal field up to degree/order 13. Coefficients are published by IAGA in 5-year epochs.

**Reference**: Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.

### 2.3 Field Line Tracing

Field lines are integral curves of $\mathbf{B}$:

$$\frac{d\mathbf{r}}{ds} = \frac{\mathbf{B}(\mathbf{r})}{|\mathbf{B}(\mathbf{r})|}$$

integrated via adaptive Runge-Kutta (RK45) with step-size control. Each trace is independent, making this embarrassingly parallel and ideal for GPU execution. Termination conditions: intersection with Earth's surface ($r = 1\,R_E$) or escape beyond a boundary ($r > r_{\max}$).

### 2.4 Coordinate Systems

All model computations use **Geocentric Solar Magnetospheric (GSM)** coordinates. Transformations between GSM, GSE, GEO, and SM frames are required. The GEOPACK library provides canonical rotation matrices parameterized by UT date/time.

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     Browser Client                       │
│  ┌────────────────────────────────────────────────────┐  │
│  │  WebGPU / Three.js  3D Renderer                    │  │
│  │  • Streamline geometry (GPU instanced tubes/lines) │  │
│  │  • Earth sphere with day/night texture              │  │
│  │  • Magnetopause / bow shock surfaces                │  │
│  │  • Interactive orbit camera, parameter controls     │  │
│  └────────────────────────────────────────────────────┘  │
│  ↕  WebSocket (binary packed float32 arrays)             │
├──────────────────────────────────────────────────────────┤
│                   Python Backend Server                   │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Data Ingest│  │ GPU Compute  │  │ REST / WS API    │  │
│  │ Service    │  │ Engine       │  │ (FastAPI)        │  │
│  │            │  │              │  │                  │  │
│  │ • OMNI     │→ │ • IGRF eval  │→ │ • /api/trace     │  │
│  │ • DSCOVR   │  │ • T96/TS04   │  │ • /api/params    │  │
│  │ • Dst/SYM-H│  │ • RK45 trace │  │ • /ws/stream     │  │
│  │ • Kp       │  │ • Coord xform│  │ • /api/status    │  │
│  └───────────┘  └──────────────┘  └──────────────────┘  │
│         ↕               ↕                                │
│    Cache (SQLite     PyTorch / ROCm                      │
│    or Redis)         GPU Memory                          │
└──────────────────────────────────────────────────────────┘
```

### 3.1 Component Summary

| Component | Location | Language | Agent Task |
|---|---|---|---|
| Data Ingestion Service | `src/ingest/` | Python | `implement_code` |
| Coordinate Transforms | `src/coords/` | Python + PyTorch | `gpu_kernels` |
| IGRF Module | `src/igrf/` | Python + PyTorch | `implement_code` |
| Tsyganenko Field Models | `src/tsyganenko/` | Python + PyTorch | `gpu_kernels` |
| Field Line Tracer | `src/tracer/` | Python + PyTorch | `gpu_kernels` |
| API Server | `src/server/` | Python (FastAPI) | `implement_code` |
| Web Frontend | `src/web/` | TypeScript / WGSL | `viz` |
| Documentation | `docs/` | Markdown / LaTeX | `doc_spec`, `research` |
| Tests & Benchmarks | `tests/`, `bench/` | Python | `verification` |

---

## 4. Data Ingestion

### 4.1 Required Input Parameters

The Tsyganenko models require the following solar wind and geomagnetic parameters:

| Parameter | Symbol | Source | Cadence |
|---|---|---|---|
| Solar wind dynamic pressure | $P_{\text{dyn}}$ (nPa) | OMNI / DSCOVR | 1 min |
| IMF $B_y$ (GSM) | $B_y$ (nT) | OMNI / DSCOVR | 1 min |
| IMF $B_z$ (GSM) | $B_z$ (nT) | OMNI / DSCOVR | 1 min |
| Dst index | Dst (nT) | WDC Kyoto / OMNI | 1 hr |
| SYM-H index | SYM-H (nT) | WDC Kyoto | 1 min |
| Dipole tilt angle | $\psi$ (rad) | Computed from UT | continuous |
| Solar wind velocity | $V_{sw}$ (km/s) | OMNI / DSCOVR | 1 min |

### 4.2 Data Sources and Endpoints

| Source | URL Pattern | Format | Latency |
|---|---|---|---|
| **NASA OMNI (1-min HRO)** | `https://omniweb.gsfc.nasa.gov/` | ASCII / CDF | ~2 hr |
| **NOAA DSCOVR Real-Time** | `https://services.swpc.noaa.gov/products/solar-wind/` | JSON | ~15 min |
| **NOAA Planetary K-index** | `https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json` | JSON | 3 hr |
| **Kyoto WDC Dst** | `https://wdc.kugi.kyoto-u.ac.jp/dst_realtime/` | HTML/ASCII | 1 hr |
| **CDAWeb (historical)** | `https://cdaweb.gsfc.nasa.gov/` | CDF | archive |

### 4.3 Ingestion Architecture

- **Primary real-time feed**: NOAA DSCOVR JSON endpoints (lowest latency for solar wind).
- **Gap-fill / historical**: NASA OMNI HRO via CDAWeb.
- **Polling interval**: 60 seconds for real-time feeds.
- **Local cache**: SQLite database with schema `(timestamp, param_name, value, source, quality_flag)`.
- **Fallback strategy**: If real-time feed is unavailable, use last-known-good values with a staleness warning propagated to the UI.
- **Parameter derivation**: $P_{\text{dyn}} = m_p \, n \, V_{sw}^2 \times 1.6726 \times 10^{-6}$ (nPa) when only $n$ and $V_{sw}$ are available.

### 4.4 Deliverables

| File | Description |
|---|---|
| `src/ingest/fetcher.py` | Async fetcher for all data sources |
| `src/ingest/cache.py` | SQLite cache with upsert and staleness queries |
| `src/ingest/params.py` | Canonical `SolarWindParams` dataclass and derivation logic |
| `tests/test_ingest.py` | Unit tests with mocked HTTP responses |

---

## 5. GPU Compute Engine

### 5.1 Technology Stack

> **Target hardware**: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2 Ubuntu 24.04.
> A reference GPU-IGRF implementation exists at `~/code/Special_Projects/GPU_IGRF/`.
> See `GPU_IGRF/AGENTS.md` for proven patterns and WSL/ROCm setup recipes.

| Layer | Choice | Rationale |
|---|---|---|
| Primary GPU framework | **PyTorch** (ROCm) | `torch.cuda` API works on both AMD (ROCm/HIP) and NVIDIA (CUDA). Tensor ops for parallel computation. |
| Optional NVIDIA-only path | **CuPy** (xp dispatch) | NumPy-compatible GPU arrays via the `xp` pattern. NVIDIA-only; skipped on AMD. |
| Fallback CPU path | **NumPy / SciPy** | Always available; functional parity, slower |
| Backend selection | **backend.py** (see GPU_IGRF) | Module-level `set_backend('numpy' | 'cupy' | 'torch')` with graceful fallback |

### 5.2 IGRF GPU Evaluation

Evaluate the spherical harmonic expansion on the GPU for an array of input positions using PyTorch tensors. The reference implementation is in `GPU_IGRF/src/gpu_igrf/core.py`.

**CPU→GPU→CPU pipeline** (Pattern 2 from GPU_IGRF):

```python
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Legendre recurrence computed on CPU (sequential dependency between degrees)
P, dP = compute_legendre_cpu(theta)  # NumPy

# Transfer to GPU for the parallel field summation
P_gpu = torch.tensor(P, dtype=torch.float64, device=device)
g_gpu = torch.tensor(g_interp, dtype=torch.float64, device=device)

# Parallel element-wise + reduction on GPU
Br_gpu = (P_gpu * g_gpu).sum(dim=-1)

# Transfer back
Br = Br_gpu.cpu().numpy()
```

Each input position computes $\mathbf{B}_{\text{IGRF}}$ via associated Legendre recursion (CPU) + coefficient multiplication (GPU).

### 5.3 Tsyganenko External Field Evaluation

PyTorch tensor implementations per current system, combinable:

```python
def t96_field_gpu(positions: torch.Tensor, params: TParams, device) -> torch.Tensor:
    B_ring = t96_ring_current(positions, params)
    B_tail = t96_tail_current(positions, params)
    B_mp   = t96_magnetopause(positions, params)
    return B_ring + B_tail + B_mp
```

A host-side dispatcher sums contributions:

```python
B_total = B_igrf + B_ring + B_tail + B_mp + B_intercon
```

### 5.4 Field Line Tracer

```python
def trace_fieldlines_gpu(
    seeds: torch.Tensor,       # [N_lines, 3] seed points
    field_fn,                  # callable returning B at positions
    ds_init: float = 0.1,     # initial step size (Re)
    r_min: float = 1.0,       # inner boundary
    r_max: float = 30.0,      # outer boundary
    max_steps: int = 5000,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    ...
```

Each field line is traced independently (embarrassingly parallel). For PyTorch, a batched RK45 operates on all lines simultaneously — each step evaluates B at all active line tips in a single tensor operation, then advances. The adaptive stepper uses local truncation error estimation to maintain accuracy $\sim 10^{-4}\,R_E$ per step.

### 5.5 Seed Point Generation

Field line seeds are generated on a configurable grid:

- **Dipole footpoints**: Uniform latitude grid on Earth's surface at fixed longitudes.
- **Equatorial plane**: Radial grid in the GSM equatorial plane from $3\,R_E$ to $15\,R_E$.
- **Custom**: User-specified seed arrays via the API.
- Default: ~2000 seed points yielding ~2000 field lines at interactive rates on mid-range GPUs.

### 5.6 Performance Targets

| Metric | Target | Notes |
|---|---|---|
| Field evaluation (single point) | < 1 μs | Per-thread on modern GPU |
| Full field line trace (1 line, 5000 steps) | < 0.5 ms | Single thread |
| 2048 field lines, full trace | < 50 ms | Full GPU occupancy |
| End-to-end frame (ingest → trace → serialize) | < 200 ms | 5 FPS update to browser |

### 5.7 Deliverables

| File | Description |
|---|---|
| `src/igrf/coefficients.py` | IGRF-13 coefficient loader |
| `src/igrf/igrf_gpu.py` | PyTorch GPU IGRF field evaluation |
| `src/igrf/igrf.py` | Python interface (dispatches to CPU or GPU) |
| `src/tsyganenko/t96.py` | T96 model Python interface |
| `src/tsyganenko/t96_gpu.py` | T96 PyTorch GPU evaluation |
| `src/tsyganenko/ts04.py` | TS04 model Python interface |
| `src/tsyganenko/ts04_gpu.py` | TS04 PyTorch GPU evaluation |
| `src/tsyganenko/params.py` | `TParams` struct and coefficient tables |
| `src/tracer/tracer_gpu.py` | PyTorch batched RK45 field line tracer |
| `src/tracer/tracer.py` | Python wrapper with seed generation |
| `src/coords/transforms.py` | GSM/GSE/GEO/SM coordinate transforms |
| `src/coords/transforms_gpu.py` | PyTorch GPU-accelerated coordinate rotation |
| `tests/test_igrf.py` | IGRF output vs published test values |
| `tests/test_t96.py` | T96 output vs Fortran reference (geopack) |
| `tests/test_tracer.py` | Trace closure tests, dipole analytical checks |
| `bench/bench_trace.py` | GPU vs CPU throughput benchmarks |

---

## 6. API Server

### 6.1 Framework

**FastAPI** with WebSocket support. Serves both the REST API and the static frontend.

### 6.2 Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/status` | System status: GPU info, data freshness, last compute time |
| `GET` | `/api/params` | Current solar wind parameters and source metadata |
| `POST` | `/api/params` | Override parameters manually (for historical / what-if runs) |
| `POST` | `/api/trace` | Trigger a trace with given params; returns streamline data as binary float32 |
| `GET` | `/api/seeds` | Current seed point configuration |
| `POST` | `/api/seeds` | Update seed configuration |
| `WS` | `/ws/stream` | Persistent WebSocket streaming updated streamline geometry on each recompute |
| `GET` | `/` | Serve the frontend SPA |
| `GET` | `/docs/` | Serve generated documentation pages |

### 6.3 Data Serialization

Streamline data is serialized as packed binary for minimal WebSocket overhead:

```
Header (16 bytes):
  uint32  n_lines
  uint32  max_steps
  float32 timestamp
  uint32  reserved

Per line (4 + n*12 bytes):
  uint32  n_points
  float32 x0, y0, z0, x1, y1, z1, ...
```

Estimated payload for 2048 lines × 2000 avg steps: ~47 MB uncompressed. Apply LZ4 frame compression for WebSocket transport (typical 3–5× reduction).

### 6.4 Deliverables

| File | Description |
|---|---|
| `src/server/app.py` | FastAPI application with all endpoints |
| `src/server/compute.py` | Orchestrates GPU compute pipeline per request |
| `src/server/ws_manager.py` | WebSocket connection manager and binary packer |
| `src/server/schemas.py` | Pydantic models for request/response validation |
| `tests/test_api.py` | API integration tests |

---

## 7. Web Frontend and Visualization

### 7.1 Technology Choice

**WebGPU** via **Three.js** (r160+) with the WebGPU renderer for GPU-accelerated 3D rendering directly in the browser. This avoids PyVista's desktop-only limitation and enables zero-install access.

Fallback: WebGL2 renderer for browsers without WebGPU support.

### 7.2 Visual Elements

| Element | Geometry | Rendering Technique |
|---|---|---|
| **Magnetic field lines** | Tube geometry or GL_LINES from traced vertices | GPU instanced mesh or line segments with width; color-mapped by $|\mathbf{B}|$ |
| **Earth** | UV sphere, radius $1\,R_E$ at origin | Textured (Blue Marble day/night), oriented by dipole tilt |
| **Magnetopause** | Shue et al. (1998) parametric surface | Semi-transparent mesh, dynamically sized by $P_{\text{dyn}}$ and $B_z$ |
| **Bow shock** | Fairfield (1971) or Jelínek et al. (2012) model surface | Wireframe or translucent shell |
| **Equatorial plane** | Grid disc at $z = 0$ GSM | Faint grid with axis labels |
| **Coordinate axes** | Arrows at origin | $X_{\text{GSM}}$, $Y_{\text{GSM}}$, $Z_{\text{GSM}}$ labeled |
| **Color bar** | HUD overlay | Maps field magnitude to color scale |

### 7.3 Interaction

- **Orbit camera**: Click-drag rotation, scroll zoom, right-drag pan.
- **Parameter panel**: Sidebar with real-time solar wind readouts and override sliders ($P_{\text{dyn}}$, $B_y$, $B_z$, Dst).
- **Time control**: Play/pause real-time updates; time slider for historical replay (when cached data is available).
- **Seed controls**: Adjust latitude/longitude resolution, toggle equatorial seeds.
- **Layer toggles**: Show/hide field lines, magnetopause, bow shock, equatorial plane.
- **Export**: Screenshot (PNG), field line data (CSV / VTK), current parameters (JSON).

### 7.4 Deliverables

> **Implementation status.** The files below reflect the system as built. Some planned files were consolidated or replaced; the actual source tree is listed here.

| File | Status | Description |
|---|---|---|
| `src/web/index.html` | Built | Entry point, sidebar layout, all controls |
| `src/web/src/main.ts` | Built | Scene bootstrap: Three.js, Earth, axes, star field, OrbitControls, render loop |
| `src/web/src/fieldlines.ts` | Built | Field line rendering: topology/L-shell/field-strength color modes, `FieldLineManager` |
| `src/web/src/controls.ts` | Built | All UI wiring: sliders, seed presets, camera presets, overlays, animation, real-time data |
| `src/web/src/overlays.ts` | Built | All overlay layers: magnetopause, bow shock, current sheet, solar wind, equatorial plane, polar caps, Dst timeline |
| `src/web/src/export-mp4.ts` | Built | Client-side MP4 export (WebCodecs/H.264 + mp4-muxer) |
| `src/web/src/mock-backend.ts` | Built | Development mock backend for local testing without Python server |
| `src/web/package.json` | Built | Dependencies (three, vite, typescript, mp4-muxer) |
| `src/web/tsconfig.json` | Built | TypeScript configuration |
| `src/web/vite.config.ts` | Built | Vite build configuration |
| `src/web/src/renderer.ts` | Not built | Planned WebGPU/WebGL renderer — consolidated into main.ts |
| `src/web/src/streamlines.ts` | Not built | Planned binary streamline builder — superseded by fieldlines.ts (JSON) |
| `src/web/src/earth.ts` | Not built | Planned separate Earth module — consolidated into main.ts |
| `src/web/src/boundaries.ts` | Not built | Planned separate boundaries module — consolidated into overlays.ts |
| `src/web/src/ui/panel.ts` | Not built | Planned UI panel module — consolidated into controls.ts |
| `src/web/src/ui/colorbar.ts` | Not built | Planned color bar — not yet implemented |
| `src/web/src/ws-client.ts` | Not built | Planned binary WebSocket client — system uses fetch JSON REST |
| `src/web/src/shaders/` | Not built | Planned WGSL shaders — system uses Three.js WebGL renderer |

---

## 8. Documentation System

### 8.1 Philosophy

All documentation is **research-grade**: mathematically rigorous, properly cited, and structured like scientific publications. Documentation is a first-class deliverable, not an afterthought.

### 8.2 Document Types

#### 8.2.1 Theory White Papers (Markdown + MathJax)

Hosted as web pages served by the application under `/docs/`.

| Document | Path | Content |
|---|---|---|
| Tsyganenko Model Theory | `docs/theory/tsyganenko_models.md` | Mathematical formulation of T89/T96/TS04; current system decomposition; coordinate systems; shielding field technique |
| IGRF Implementation | `docs/theory/igrf.md` | Spherical harmonic expansion; associated Legendre recursion on GPU; numerical stability |
| Field Line Tracing | `docs/theory/field_line_tracing.md` | RK45 adaptive integration; error control; termination criteria; GPU parallelization strategy |
| Coordinate Transforms | `docs/theory/coordinates.md` | GSM, GSE, GEO, SM definitions; rotation matrices; time-dependent dipole tilt |
| Magnetopause & Bow Shock | `docs/theory/boundaries.md` | Shue (1998) magnetopause; Fairfield bow shock; parameterization by solar wind |

#### 8.2.2 Implementation White Papers

| Document | Path | Content |
|---|---|---|
| GPU Architecture | `docs/impl/gpu_architecture.md` | PyTorch tensor pipeline; CPU→GPU→CPU pattern; backend abstraction; ROCm/AMD notes |
| Data Pipeline | `docs/impl/data_pipeline.md` | Ingestion sources; caching strategy; parameter derivation; failover |
| Visualization Pipeline | `docs/impl/visualization.md` | WebGPU rendering pipeline; binary protocol; geometry generation |
| Performance Analysis | `docs/impl/performance.md` | Benchmarks; scaling analysis; bottleneck identification; optimization history |

#### 8.2.3 LaTeX Technical Report

A compiled PDF combining all white papers into a single cohesive document:

| File | Description |
|---|---|
| `docs/latex/main.tex` | Master document with all chapters |
| `docs/latex/chapters/` | Individual chapter `.tex` files |
| `docs/latex/figures/` | Generated figures and diagrams |
| `docs/latex/references.bib` | BibTeX bibliography |
| `docs/latex/Makefile` | Build via `latexmk` or `pdflatex` |

The LaTeX report shall include:
- Abstract and introduction
- Complete mathematical formulation
- Implementation details with algorithm pseudocode
- Verification results with figures
- Performance benchmarks with tables and plots
- Complete bibliography

#### 8.2.4 Verification Reports

Each module produces a verification document:

| Document | Path | Content |
|---|---|---|
| IGRF Verification | `docs/verification/igrf_verification.md` | Comparison against IAGA test values; max absolute error tables |
| T96 Verification | `docs/verification/t96_verification.md` | Comparison against Fortran geopack output for standard test cases |
| TS04 Verification | `docs/verification/ts04_verification.md` | Same methodology for TS04 |
| Tracer Verification | `docs/verification/tracer_verification.md` | Dipole analytical solution comparison; conservation of flux tube volume; trace reversal consistency |
| Coordinate Verification | `docs/verification/coords_verification.md` | Round-trip transform accuracy; comparison with GEOPACK routines |

### 8.3 Citation Requirements

- Every factual claim about physical models, data sources, or algorithms must cite a source.
- Use standard academic citation format (Author, Year) in Markdown; `\cite{}` in LaTeX.
- Maintain a central bibliography in `docs/references.md` (for web) and `docs/latex/references.bib` (for LaTeX).
- Minimum citation pool: Tsyganenko (1989, 1995, 2005), Shue et al. (1998), Alken et al. (2021), Fairfield (1971), Mead & Fairfield (1975).

### 8.4 Self-Verification via Unit Tests

Every verification document links to runnable test commands:

```bash
# IGRF verification
pytest tests/test_igrf.py -v --tb=short

# T96 reference comparison
pytest tests/test_t96.py -v --tb=short

# Full trace regression
pytest tests/test_tracer.py -v --tb=short

# All verification
pytest tests/ -v --tb=short -m verification
```

Test outputs (error tables, comparison plots) are captured as artifacts in `docs/verification/artifacts/` and referenced by the verification documents.

---

## 9. Testing and Verification Strategy

### 9.1 Test Categories

| Category | Marker | Scope |
|---|---|---|
| **Unit** | `@pytest.mark.unit` | Individual functions, pure logic |
| **GPU** | `@pytest.mark.gpu` | Requires GPU device (AMD ROCm or NVIDIA CUDA via PyTorch); tensor computation correctness |
| **Integration** | `@pytest.mark.integration` | Multi-component (ingest → compute → serialize) |
| **Verification** | `@pytest.mark.verification` | Physics correctness against reference implementations |
| **Benchmark** | `@pytest.mark.benchmark` | Performance regression tracking |

### 9.2 Acceptance Tolerances

| Test | Tolerance | Reference |
|---|---|---|
| IGRF vs IAGA test values | $< 1$ nT absolute error | IAGA published test vectors |
| T96 vs Fortran geopack | $< 0.1$ nT per component | geopack-2008 Fortran output |
| Dipole trace closure (latitude round-trip) | $< 0.01°$ | Analytical dipole field line equation |
| Coordinate transform round-trip | $< 10^{-10}$ relative error | Identity after forward + inverse |
| GPU vs CPU numerical parity | $< 10^{-4}$ relative error | CPU reference path |

### 9.3 Continuous Verification

Tests are designed so the agent router's `verification` task can invoke them after any code change:

```bash
python tools/agent_router/router.py \
  --task verification \
  --request "Verify IGRF module after kernel update" \
  --write \
  --run-test-cmd "pytest tests/test_igrf.py -v"
```

---

## 10. Directory Structure

```
tsyganenko/
├── AGENT.md                          # Agent contract and conventions
├── project_spec.md                   # This file
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Build configuration
├── .env                              # API keys (gitignored)
├── .gitignore
│
├── src/
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── fetcher.py                # Async HTTP fetchers for all data sources
│   │   ├── cache.py                  # SQLite time-series cache
│   │   └── params.py                 # SolarWindParams dataclass
│   │
│   ├── coords/
│   │   ├── __init__.py
│   │   ├── transforms.py             # GSM/GSE/GEO/SM coordinate transforms (CPU NumPy)
│   │   └── transforms_gpu.py         # PyTorch GPU-accelerated rotation
│   │
│   ├── igrf/
│   │   ├── __init__.py
│   │   ├── coefficients.py           # IGRF-14 Gauss coefficient loader
│   │   ├── igrf.py                   # Python interface (dispatches CPU/GPU)
│   │   └── igrf_gpu.py               # PyTorch GPU spherical harmonic evaluation
│   │
│   ├── tsyganenko/
│   │   ├── __init__.py
│   │   ├── params.py                 # TParams struct, coefficient tables
│   │   ├── t96.py                    # T96 CPU reference implementation
│   │   ├── t96_gpu.py                # T96 PyTorch GPU evaluation
│   │   ├── ts04.py                   # TS04 CPU reference implementation
│   │   └── ts04_gpu.py               # TS04 PyTorch GPU evaluation
│   │
│   ├── backend.py                    # Backend selection: numpy / cupy / torch (see GPU_IGRF)
│   │
│   ├── tracer/
│   │   ├── __init__.py
│   │   ├── tracer.py                 # CPU tracer, seed generation
│   │   └── tracer_gpu.py             # PyTorch batched RK45 field line tracer
│   │
│   ├── server/
│   │   ├── __init__.py
│   │   ├── app.py                    # FastAPI application
│   │   ├── compute.py                # GPU compute orchestrator
│   │   ├── ws_manager.py             # WebSocket manager, binary packer
│   │   └── schemas.py                # Pydantic request/response models
│   │
│   └── web/
│       ├── index.html                # Entry point, full sidebar/controls layout
│       ├── package.json              # npm deps: three, vite, typescript, mp4-muxer
│       ├── package-lock.json
│       ├── tsconfig.json
│       ├── vite.config.ts
│       ├── dist/                     # Vite build output (gitignored)
│       └── src/
│           ├── main.ts               # Scene bootstrap, Earth, axes, star field, render loop
│           ├── fieldlines.ts         # Field line rendering, 3 color modes, FieldLineManager
│           ├── controls.ts           # All UI wiring: sliders, presets, animation, real-time
│           ├── overlays.ts           # 7 overlay layers (magnetopause, bow shock, etc.)
│           ├── export-mp4.ts         # Client-side MP4 export (WebCodecs/H.264)
│           └── mock-backend.ts       # Dev mock backend (no Python server needed)
│
├── tests/
│   ├── conftest.py                   # Shared fixtures, GPU skip markers
│   ├── test_server.py                # Server integration tests (REST endpoints)
│   ├── test_visualization_physics.py # 35 physics tests (magnetopause, bow shock, coloring, seeds)
│   ├── test_tsyganenko.py            # T96/geopack integration (requires PyTorch + geopack)
│   ├── test_ingest.py                # (planned)
│   ├── test_igrf.py                  # (planned)
│   ├── test_t96.py                   # (planned)
│   ├── test_tracer.py                # (planned)
│   └── test_coords.py                # (planned)
│
├── bench/
│   ├── bench_trace.py                # Throughput benchmarks
│   └── bench_field_eval.py           # Per-point evaluation benchmarks
│
├── docs/
│   ├── references.md                 # Central bibliography
│   ├── theory/
│   │   ├── tsyganenko_models.md
│   │   ├── igrf.md
│   │   ├── field_line_tracing.md
│   │   ├── coordinates.md
│   │   └── boundaries.md
│   ├── impl/
│   │   ├── gpu_architecture.md
│   │   ├── data_pipeline.md
│   │   ├── visualization.md
│   │   └── performance.md
│   ├── verification/
│   │   ├── igrf_verification.md
│   │   ├── t96_verification.md
│   │   ├── ts04_verification.md
│   │   ├── tracer_verification.md
│   │   ├── coords_verification.md
│   │   └── artifacts/               # Generated plots, error tables
│   └── latex/
│       ├── main.tex
│       ├── Makefile
│       ├── references.bib
│       ├── chapters/
│       └── figures/
│
├── tools/
│   └── agent_router/                # Existing agent router infrastructure
│       ├── config.json
│       ├── router.py
│       ├── doc_spec.md
│       ├── implement_code.md
│       ├── verification.md
│       ├── prompts/
│       └── pipelines/
│
└── artifacts/
    └── agent/                        # Router output artifacts
```

---

## 11. Dependency Manifest

### 11.1 Python (`requirements.txt`)

```
torch>=2.0              # PyTorch with ROCm (AMD) or CUDA (NVIDIA)
numpy>=1.26
scipy>=1.12
fastapi>=0.110
uvicorn[standard]>=0.27
websockets>=12.0
httpx>=0.27
pydantic>=2.6
aiosqlite>=0.20
cdflib>=1.2
pytest>=8.0
pytest-asyncio>=0.23
```

### 11.2 Frontend (`src/web/package.json`)

```
three: ^0.163
@types/three: ^0.163
typescript: ^5.4
vite: ^5.2
lil-gui: ^0.19
```

### 11.3 Documentation

```
texlive (pdflatex, bibtex, latexmk)
```

---

## 12. Agent Task Routing Map

This table maps each work package to the agent router task type, defining how the multi-agent system partitions work:

| Phase | Work Package | Router Task | Provider |
|---|---|---|---|
| 1 | Project scaffolding, `AGENT.md`, dependency files | `architecture` | openai |
| 2 | IGRF coefficient loader and CPU reference | `implement_code` | anthropic |
| 3 | IGRF GPU kernel | `gpu_kernels` | anthropic |
| 4 | IGRF verification tests and doc | `verification` | openai |
| 5 | Coordinate transform module | `implement_code` | anthropic |
| 6 | T96 model — CPU reference implementation | `implement_code` | anthropic |
| 7 | T96 GPU (PyTorch) | `gpu_kernels` | anthropic |
| 8 | T96 verification tests and doc | `verification` | openai |
| 9 | TS04 model and kernels | `gpu_kernels` | anthropic |
| 10 | TS04 verification | `verification` | openai |
| 11 | Field line tracer kernel | `gpu_kernels` | anthropic |
| 12 | Tracer verification (dipole analytical) | `verification` | openai |
| 13 | Data ingestion service | `implement_code` | anthropic |
| 14 | FastAPI server and WebSocket | `implement_code` | anthropic |
| 15 | WebGPU frontend — scene, Earth, camera | `viz` | anthropic |
| 16 | WebGPU frontend — streamline rendering | `viz` | anthropic |
| 17 | WebGPU frontend — UI panel, controls | `viz` | anthropic |
| 18 | Integration testing | `verification` | openai |
| 19 | Theory white papers | `doc_spec` | openai |
| 20 | Implementation white papers | `doc_spec` | openai |
| 21 | LaTeX technical report | `doc_spec` | openai |
| 22 | Performance benchmarks and analysis | `verification` | openai |
| 23 | Final verification sweep | `verification` | openai |

### 12.1 Dependency Graph (Critical Path)

```
Phase 1 (scaffold)
  ├─→ Phase 2 (IGRF CPU) ─→ Phase 3 (IGRF GPU) ─→ Phase 4 (IGRF verify)
  ├─→ Phase 5 (coords)
  │     └─→ Phase 6 (T96 CPU) ─→ Phase 7 (T96 GPU) ─→ Phase 8 (T96 verify)
  │           └─→ Phase 9 (TS04) ─→ Phase 10 (TS04 verify)
  ├─→ Phase 13 (ingest)
  │
  Phases 4,5,7 complete:
  └─→ Phase 11 (tracer GPU) ─→ Phase 12 (tracer verify)
        └─→ Phase 14 (server)
              ├─→ Phases 15-17 (frontend) ─→ Phase 18 (integration)
              └─→ Phase 22 (benchmarks)
  
  Phases 4,8,10,12 complete:
  └─→ Phases 19-21 (documentation)
  
  All complete:
  └─→ Phase 23 (final verification)
```

Phases that share no dependencies may be executed in parallel by the agent system.

---

## 13. Configuration and Runtime

### 13.1 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | No | GPU device selection (works on AMD ROCm too) |
| `OPENAI_API_KEY` | For agent router | OpenAI API key |
| `ANTHROPIC_API_KEY` | For agent router | Anthropic API key |
| `TSYG_DATA_DIR` | No | Override data cache directory (default: `./data/cache`) |
| `TSYG_HOST` | No | Server bind address (default: `127.0.0.1`) |
| `TSYG_PORT` | No | Server port (default: `8080`) |

### 13.2 Running the System

```bash
# Activate the virtual environment
source .venv/bin/activate

# Install Python dependencies (first time only)
pip install -r requirements.txt

# Install and build the frontend (first time, or after source changes)
cd src/web && npm install && npm run build && cd ../..

# Start the server (serves API + built frontend at /)
uvicorn src.server.app:app --host 0.0.0.0 --port 8000

# Open in browser
# → http://localhost:8000
```

> **Port note.** The server runs on port **8000**, not 8080. The `TSYG_PORT` environment variable in Section 13.1 is a planned configuration option; the current implementation uses uvicorn's `--port` flag directly.

> **Frontend rebuild.** After editing any TypeScript source in `src/web/src/`, run `cd src/web && npm run build`. The Vite build hashes the asset filenames; a server restart is required after rebuilding so FastAPI serves the new hashed filenames.

### 13.3 Running Tests

```bash
# All tests
pytest tests/ -v

# GPU tests only
pytest tests/ -v -m gpu

# Verification suite only
pytest tests/ -v -m verification

# Benchmarks
pytest bench/ -v --benchmark-enable
```

---

## 14. Success Criteria

The project is complete when all of the following hold:

1. **Real-time data flows**: The system ingests live DSCOVR/OMNI data and updates model parameters within 2 minutes of publication.
2. **GPU compute works**: Field line traces for 2048 seed points complete in under 200 ms on an AMD GPU (RX 9070 XT via ROCm) or NVIDIA GPU.
3. **Browser visualization runs**: A user can open `localhost:8080` and see rotating 3D field lines updated in near-real-time.
4. **Streamlines are physically correct**: Verification tests pass against Fortran geopack reference within stated tolerances.
5. **CPU fallback works**: The system runs (slower) on machines without a GPU.
6. **Documentation is complete**: All white papers, verification reports, and the LaTeX technical report are generated and internally consistent.
7. **Tests pass**: `pytest tests/ -v` exits with code 0 and all verification markers pass.
8. **The LaTeX PDF compiles**: `make -C docs/latex` produces a valid PDF.
