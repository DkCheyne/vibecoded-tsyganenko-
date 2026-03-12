# Visualization and Streaming Implementation White Paper (FastAPI + WebGPU/Three.js)

**Scope.** This implementation white paper specifies the end-to-end visualization subsystem for the GPU-accelerated Tsyganenko magnetospheric field simulation: a **FastAPI** backend that traces field lines and streams geometry over a **WebSocket** to a browser frontend implemented with **Three.js** and **WebGPU** (with a WebGL2 fallback). The document is written for graduate-level space physics researchers and engineers who need to understand (i) how field-line traces become renderable geometry, (ii) how data are serialized and transported efficiently, and (iii) how interactive parameter changes trigger re-tracing while maintaining real-time performance.

**Repository context.** High-level system goals and the overall stack are defined in [`project_spec.md`](../../project_spec.md). The physics and numerics that generate the polyline traces are defined in the theory white papers [Field Line Tracing](../theory/field_line_tracing.md) and [Tsyganenko Models](../theory/tsyganenko_models.md), with internal-field context in [IGRF Theory](../theory/igrf.md). A corresponding verification report is expected at [Visualization Verification](../verification/visualization_verification.md) (forthcoming). Implementation details for the tracer and server endpoints are expected at [Tracer Implementation](./tracer.md) (forthcoming) and [Server Implementation](./server.md) (forthcoming).

**Coordinate and unit policy.** Unless explicitly stated, all positions are in **GSM** coordinates (Russell, 1971; Hapgood, 1992), distances are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in UI tables). The visualization uses GSM as the primary 3D scene frame; any GEO↔GSM transforms occur upstream in the physics engine (Hapgood, 1992).

**Assumptions (explicit).**
1. The backend produces field-line traces as ordered point sequences $\{\mathbf{r}_k\}_{k=0}^{N-1}$ in GSM with $\mathbf{r}_k$ in $R_E$ (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005; Russell, 1971).
2. The backend can also provide per-vertex magnetic field magnitude $B_k=\|\mathbf{B}(\mathbf{r}_k)\|$ in nT, where $\mathbf{B}$ is the total field used for tracing (Alken et al., 2021; Tsyganenko, 1995).
3. The frontend renders polylines as either (i) GPU line segments (fast path) or (ii) tube meshes (quality path) using Three.js; the tube path is optional and may be disabled for very large line counts.
4. This document specifies a **binary protocol** for WebSocket transfer. If the repository currently uses JSON, adopting the binary protocol requires coordinated changes in `src/server/` and `src/web/` (outside the scope of this doc-only task). The protocol is still specified here to serve as the implementation contract.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates (Russell, 1971; Hapgood, 1992) |
| $r$ | $R_E$ | Radial distance, $r=\|\mathbf{r}\|$ |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field at $\mathbf{r}$ (Alken et al., 2021; Tsyganenko, 1995) |
| $B$ | nT | Field magnitude, $B=\|\mathbf{B}\|$ |
| $\{\mathbf{r}_k\}$ | $R_E$ | Polyline vertices of a traced field line, ordered by arc-length-like parameter (Dormand & Prince, 1980; Tsyganenko, 2002) |
| $N_\ell$ | – | Number of vertices in field line $\ell$ |
| $L$ | – | Number of field lines in a batch |
| $\Delta \mathbf{r}_k$ | $R_E$ | Segment vector $\Delta \mathbf{r}_k=\mathbf{r}_{k+1}-\mathbf{r}_k$ |
| $s$ | $R_E$ | Field-line parameter used by the tracer (see [Field Line Tracing](../theory/field_line_tracing.md)) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure (Tsyganenko, 1995) |
| $B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}$ | nT | IMF components in GSM (Tsyganenko, 1995) |
| $\mathrm{Dst}$ | nT | Dst index (ring current proxy) (Tsyganenko, 1995) |
| $\psi$ | rad | Dipole tilt angle used by external models and transforms (Russell, 1971; Hapgood, 1992) |
| $\mathcal{V}$ | – | Vertex buffer payload (packed float32 arrays) |
| $\mathcal{I}$ | – | Index buffer payload (packed uint32 arrays) |
| $f_{\mathrm{target}}$ | Hz | Target render frame rate (frontend) |
| $T_{\mathrm{trace}}$ | s | Backend tracing time per update |
| $T_{\mathrm{tx}}$ | s | WebSocket transfer time per update |
| $T_{\mathrm{gpu}}$ | s | Frontend GPU upload + draw time per update |

### 1.2 Governing field-line equation (for context)

The tracer computes field lines as integral curves of the unit field direction:
$$
\frac{d\mathbf{r}}{ds}=\hat{\mathbf{B}}(\mathbf{r})=\frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}.
\tag{1}
$$
**Source:** Tsyganenko (2002), field-line tracing usage; Dormand & Prince (1980), ODE integration framework.  
Equation (1) is implemented in the tracer subsystem; this visualization document treats $\{\mathbf{r}_k\}$ as an input product of that computation (see [Field Line Tracing](../theory/field_line_tracing.md)).

---

## 2. Architecture: FastAPI backend + Three.js frontend

### 2.1 Implemented transport: JSON REST

> **Implementation note.** The deployed system uses a **JSON REST** transport rather than the binary WebSocket protocol specified in Sections 4–5 of this document. The frontend calls `GET /api/trace` (or `POST /api/trace`) with solar wind parameters as query/body fields; the backend returns a JSON object containing the full array of field line point sequences and metadata. This is simpler to develop, debug, and test than binary WebSocket streaming, and the payload sizes are manageable for interactive use (typically 200–800 KB for 48 lines with the real T96 model).
>
> The WebSocket endpoint `/ws/stream` is also implemented and accepts the same JSON parameters, returning the same JSON response format. It provides a persistent connection with keepalive pings and is used in the mock-backend (`src/web/src/mock-backend.ts`) for development. The binary protocol described in Sections 4–5 remains the target architecture for high-throughput streaming and is specified here as the implementation contract for future work.

### 2.2 Motivation: why WebSocket streaming is the target architecture

Interactive magnetospheric visualization requires frequent updates of geometry as parameters change (e.g., $P_{\mathrm{dyn}}$, IMF, Dst). A REST polling model forces the client to request updates at a fixed cadence and encourages verbose JSON payloads. A WebSocket stream supports:
- low-latency push of new trace batches,
- binary payloads (compact, zero-copy into typed arrays),
- backpressure and flow control (drop/skip intermediate frames if the client is behind),
- a single long-lived connection that can carry both control messages and geometry.

This architecture aligns with the project’s real-time goals in [`project_spec.md`](../../project_spec.md) and the need to trace many independent field lines in parallel (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

### 2.3 Component diagram and responsibilities

**Backend (Python / FastAPI, `src/server/app.py`).**
- Runs on port 8000, serving both the REST API and the built frontend.
- Accepts parameters $\mathbf{p}=(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi,\ldots)$ per request (Tsyganenko, 1995; Hapgood, 1992).
- Generates seed points via seven named presets (Section 14).
- Traces field lines using the tracer engine (see [Field Line Tracing](../theory/field_line_tracing.md)).
- Returns JSON with field line point arrays and topology metadata.
- Optionally streams JSON over `/ws/stream` (WebSocket endpoint).

**Frontend (TypeScript / Three.js, built with Vite to `src/web/dist/`).**
- Single-page application served as static files from the FastAPI server at `GET /`.
- Sends `GET /api/trace` requests (fetch API) with parameter form data.
- Parses JSON response; updates `FieldLineManager` with new geometry.
- Renders field lines as `THREE.Line` objects using `BufferGeometry`.
- Provides UI controls (sliders, dropdowns, toggles) that trigger new trace requests.

### 2.4 Dataflow and timing model

Let an "update" be one complete batch of $L$ field lines. The end-to-end latency is approximately:
$$
T_{\mathrm{update}} \approx T_{\mathrm{trace}} + T_{\mathrm{pack}} + T_{\mathrm{tx}} + T_{\mathrm{parse}} + T_{\mathrm{gpu}}.
\tag{2}
$$
**Source:** General pipeline decomposition; the need for interactive tracing is motivated by Tsyganenko (1995) parameter dependence and the real-time visualization goal in `project_spec.md`.

With the deployed JSON REST path: $T_{\mathrm{trace}} \approx 135\,\mathrm{ms}$ (48 lines, CPU RK45 + geopack), $T_{\mathrm{tx}} \approx 1$–$5\,\mathrm{ms}$ (localhost), and $T_{\mathrm{parse}} \approx 5$–$10\,\mathrm{ms}$ (JSON parse + Three.js buffer upload). GPU tracer reduces $T_{\mathrm{trace}}$ to approximately 5 ms on cache hit.

### 2.5 Control-plane vs data-plane messages

We separate messages into:
- **Control-plane**: small JSON or compact binary messages for parameter updates, UI state, and acknowledgments.
- **Data-plane**: large binary messages containing geometry and per-vertex attributes.

This separation allows the frontend to send frequent small updates (slider drags) without blocking on large geometry transfers.

---

## 3. Geometry pipeline: field line traces → line segments → GPU vertex buffers

### 3.1 Polyline representation of a field line

A traced field line $\ell$ is represented as an ordered vertex list:
$$
\mathcal{P}_\ell = \left\{\mathbf{r}_{\ell,0},\mathbf{r}_{\ell,1},\ldots,\mathbf{r}_{\ell,N_\ell-1}\right\},
\tag{3}
$$
where $\mathbf{r}_{\ell,k}\in\mathbb{R}^3$ is in GSM and $R_E$.  
**Source:** Field-line tracing output implied by Eq. (1) and standard practice in Tsyganenko-class visualization (Tsyganenko, 2002); numerical integration framework (Dormand & Prince, 1980).

Optionally, we attach per-vertex scalar attributes:
$$
\mathcal{A}_\ell = \left\{B_{\ell,0},B_{\ell,1},\ldots,B_{\ell,N_\ell-1}\right\},
\tag{4}
$$
where $B_{\ell,k}=\|\mathbf{B}(\mathbf{r}_{\ell,k})\|$ in nT.  
**Source:** $\mathbf{B}$ definition from IGRF and Tsyganenko models (Alken et al., 2021; Tsyganenko, 1995).

### 3.2 Segment expansion for GPU line rendering

Most GPU line renderers consume either:
1. a vertex buffer with adjacency (line strip), or
2. an explicit list of segments (pairs of vertices).

For portability across WebGPU and WebGL2, we define a segment list:
$$
\mathcal{S}_\ell = \left\{(\mathbf{r}_{\ell,0},\mathbf{r}_{\ell,1}),(\mathbf{r}_{\ell,1},\mathbf{r}_{\ell,2}),\ldots,(\mathbf{r}_{\ell,N_\ell-2},\mathbf{r}_{\ell,N_\ell-1})\right\}.
\tag{5}
$$
**Source:** Standard polyline-to-segment conversion; geometry is derived from Eq. (3).

If we pack all lines into one global vertex array $\mathbf{V}$, we also pack an index array $\mathbf{I}$ such that each segment is two indices into $\mathbf{V}$. Let $M=\sum_{\ell=0}^{L-1} N_\ell$ be the total number of vertices. Then:
- $\mathbf{V}\in\mathbb{R}^{M\times 3}$ stores positions,
- $\mathbf{C}\in\mathbb{R}^{M\times 1}$ stores scalar attributes (e.g., $B$),
- $\mathbf{I}\in\mathbb{N}^{2\sum_\ell (N_\ell-1)}$ stores segment indices.

This “indexed segments” representation is efficient for GPU upload and avoids duplicating vertices.

### 3.3 Tube geometry option (quality path)

For publication-quality visuals, thin GPU lines can be insufficient (aliasing, inconsistent thickness). A tube representation extrudes a circular cross-section along the polyline. Conceptually, for each polyline vertex we define a local orthonormal frame $(\hat{\mathbf{t}},\hat{\mathbf{n}},\hat{\mathbf{b}})$ where:
- $\hat{\mathbf{t}}$ is the tangent direction,
- $\hat{\mathbf{n}}$ and $\hat{\mathbf{b}}$ span the normal plane.

A discrete tangent estimate at vertex $k$ can be:
$$
\hat{\mathbf{t}}_k = \frac{\mathbf{r}_{k+1}-\mathbf{r}_{k-1}}{\|\mathbf{r}_{k+1}-\mathbf{r}_{k-1}\|},
\quad 1\le k\le N_\ell-2,
\tag{6}
$$
with one-sided differences at endpoints.  
**Source:** Standard polyline differential geometry; the polyline itself is produced by integrating Eq. (1) (Tsyganenko, 2002; Dormand & Prince, 1980).

A tube vertex at angular sample $\theta_j$ (not to be confused with spherical colatitude) and radius $a_{\mathrm{tube}}$ is:
$$
\mathbf{q}_{k,j} = \mathbf{r}_k + a_{\mathrm{tube}}\left(\cos\theta_j\,\hat{\mathbf{n}}_k + \sin\theta_j\,\hat{\mathbf{b}}_k\right).
\tag{7}
$$
**Source:** Standard tube extrusion; used here as a rendering technique.

**Implementation note.** Three.js provides `TubeGeometry` and `CatmullRomCurve3`, but these can be CPU-expensive for thousands of lines. For interactive performance, the default path should be segment lines; tubes can be enabled for smaller $L$ or for static snapshots.

### 3.4 Coordinate scaling and scene units

We render in “scene units” equal to $R_E$ to preserve interpretability: Earth is a sphere of radius $1$ in scene units. This makes it straightforward to overlay magnetopause surfaces parameterized in $R_E$ (Shue et al., 1998) and to interpret distances in the UI.

---

## 4. Binary protocol: serialization of trace data for WebSocket transfer

### 4.1 Design goals

The binary protocol must:
- minimize overhead (avoid JSON for large arrays),
- be endian-stable (explicit little-endian),
- support variable-length lines ($N_\ell$ varies),
- allow partial updates (e.g., only recolor without re-uploading positions),
- be forward-compatible (versioned header).

### 4.2 Message framing

Each WebSocket **binary** message contains exactly one “trace batch” (one update). The message is a concatenation of:
1. fixed-size header,
2. per-line metadata table,
3. packed vertex attribute arrays,
4. packed index array (optional, depending on draw mode).

We define the header as a struct of 32-bit fields (little-endian):

| Offset (bytes) | Type | Name | Meaning |
|---:|---|---|---|
| 0 | `u32` | `magic` | ASCII `"TSYG"` packed as 0x47595354 (little-endian) |
| 4 | `u16` | `version` | Protocol version (start at 1) |
| 6 | `u16` | `flags` | Bitfield: attributes present, index mode, etc. |
| 8 | `u32` | `L` | Number of field lines in batch |
| 12 | `u32` | `M` | Total number of vertices across all lines |
| 16 | `u32` | `E` | Total number of segments (edges) across all lines |
| 20 | `f32` | `time_unix_s` | Unix time (seconds) of parameter state |
| 24 | `f32` | `Pdyn` | $P_{\mathrm{dyn}}$ in nPa (Tsyganenko, 1995) |
| 28 | `f32` | `ByIMF` | $B_y^{\mathrm{IMF}}$ in nT (Tsyganenko, 1995) |
| 32 | `f32` | `BzIMF` | $B_z^{\mathrm{IMF}}$ in nT (Tsyganenko, 1995) |
| 36 | `f32` | `Dst` | Dst in nT (Tsyganenko, 1995) |
| 40 | `f32` | `psi` | Dipole tilt $\psi$ in rad (Hapgood, 1992; Russell, 1971) |
| 44 | `u32` | `reserved` | Reserved for alignment/future |

Total header size: 48 bytes.

**Why include parameters in the header?** It allows the frontend to label the scene with the exact state used to generate the geometry and to detect out-of-order updates (e.g., if the user scrubs quickly and the backend finishes older traces later).

### 4.3 Per-line metadata table

Immediately after the header, we store an array of $L$ records:

| Field | Type | Meaning |
|---|---|---|
| `vertex_offset` | `u32` | Starting index into the global vertex arrays |
| `vertex_count` | `u32` | $N_\ell$ |
| `class` | `u16` | Topology class: 0 unknown, 1 closed, 2 open-north, 3 open-south |
| `reserved` | `u16` | Alignment/future |

Record size: 12 bytes. Table size: $12L$ bytes.

**Topology classification.** A line is “closed” if both ends terminate at the inner boundary (nominally $r=1\,R_E$) and “open” if one end escapes beyond an outer boundary or intersects a magnetopause boundary (depending on tracer termination logic). This classification is a tracer concern; the visualization uses it for styling (Section 7). The physical meaning of open/closed connectivity is standard in magnetospheric topology discussions (Tsyganenko, 2002), and the boundary surfaces are often parameterized using Shue et al. (1998).

### 4.4 Vertex attribute arrays

After the metadata table, we store packed arrays in a fixed order determined by `flags`.

**Required: positions.**
- `positions_xyz`: `f32[3*M]` storing $(x,y,z)$ in $R_E$ in GSM.

**Optional: scalar attributes.**
- `Bmag`: `f32[M]` storing $B$ in nT.
- `s`: `f32[M]` storing cumulative arc-length-like parameter (if the tracer provides it).
- `line_id`: `u32[M]` storing the line index $\ell$ per vertex (useful for picking).

We use `float32` for transport and rendering even if the backend computes in `float64`. This is an engineering trade: the visualization is qualitative/interactive, and `float32` is sufficient for positions in the range $\sim 0$–$50\,R_E$ with sub-km resolution not required. The scientific computation remains `float64` upstream (as required by repository policy in `AGENT.md`).

### 4.5 Index array (segments)

If the frontend draws indexed segments, we include:
- `indices_ij`: `u32[2*E]` where each pair $(i,j)$ defines a segment between vertices `i` and `j`.

For a polyline line strip, indices can be generated on the client from `vertex_offset` and `vertex_count`. However, sending indices allows:
- skipping degenerate segments (e.g., if the tracer inserts separators),
- supporting discontinuities within a single “line” record,
- future support for multi-primitive batches.

**Recommended default.** Do **not** send indices for the simplest case; generate them client-side to reduce bandwidth. Send indices only when needed (flag-controlled).

### 4.6 Parsing algorithm (frontend)

Given an `ArrayBuffer` from the WebSocket:
1. Read header via `DataView` (little-endian).
2. Validate `magic` and `version`.
3. Read metadata table into a `Uint32Array`/`Uint16Array` view.
4. Create typed array views for positions and attributes without copying.
5. If indices are present, create a `Uint32Array` view for them.
6. Update GPU buffers.

This “view-based parsing” is the primary reason for a binary protocol: it avoids per-vertex object allocation and reduces GC pressure.

---

## 5. Rendering: Three.js scene setup, camera, lighting, tube geometry

### 5.1 Scene graph overview

A minimal scene contains:
- `EarthMesh`: sphere of radius $1\,R_E$ with a day/night texture (optional).
- `AxesHelper`: GSM axes for orientation (optional in production).
- `FieldLinesGroup`: a group containing line objects (segments or tubes).
- `MagnetopauseMesh`: optional surface mesh (e.g., Shue et al., 1998) for context.
- `Lights`: ambient + directional.

### 5.2 Camera model and controls

We use a perspective camera with orbit controls:
- camera position in GSM scene units ($R_E$),
- target at Earth center,
- near plane $\sim 0.1$ and far plane $\sim 200$ (scene units).

Orbit controls allow researchers to inspect topology (dayside compression, tail stretching) that depends on $P_{\mathrm{dyn}}$ and IMF (Tsyganenko, 1995; Shue et al., 1998).

### 5.3 Lighting and material choices

For line segments:
- Use an unlit line material (color encodes physics; lighting is not meaningful for lines).
For tubes:
- Use a standard material with modest roughness/metalness so lighting reveals 3D shape without overpowering color mapping.

Earth and magnetopause surfaces can use lit materials to provide depth cues.

### 5.4 Tube geometry implementation notes (Three.js)

If tube rendering is enabled:
- Convert each polyline to a `Curve3` (e.g., `CatmullRomCurve3`).
- Create `TubeGeometry(curve, tubularSegments, radius, radialSegments, closed=false)`.

**Performance caveat.** `TubeGeometry` is CPU-generated and scales poorly with $L$ and $N_\ell$. For interactive scrubbing, prefer line segments; for static snapshots, tubes are acceptable.

---

## 6. Interactivity: parameter sliders (Pdyn, IMF, Dst), real-time re-tracing

### 6.1 Parameter set and physical meaning

The UI exposes at minimum:
- $P_{\mathrm{dyn}}$ (nPa): compresses/expands the magnetosphere (Tsyganenko, 1995; Shue et al., 1998).
- $B_y^{\mathrm{IMF}}$, $B_z^{\mathrm{IMF}}$ (nT): controls asymmetries and coupling (Tsyganenko, 1995).
- Dst (nT): ring current intensity proxy (Tsyganenko, 1995).
Optionally:
- time (UTC): affects $\psi$ and coordinate transforms (Hapgood, 1992; Russell, 1971) and IGRF epoch interpolation (Alken et al., 2021).

### 6.2 Control message format (recommended)

For control-plane messages, JSON is acceptable because payloads are small and human-readable. Example:
```json
{
  "type": "set_params",
  "params": {
    "Pdyn": 2.0,
    "ByIMF": 3.0,
    "BzIMF": -5.0,
    "Dst": -50.0,
    "time": "2026-03-09T00:00:00Z"
  },
  "trace": {
    "seed_set": "default",
    "max_steps": 4000,
    "r_max": 30.0
  }
}
```

### 6.3 Debounce, coalescing, and out-of-order handling

Slider drags can generate dozens of updates per second. The backend should:
- **debounce**: wait a short interval (e.g., 50–100 ms) after the last change before tracing,
- **coalesce**: if a trace is in progress and new params arrive, mark the in-progress result as stale,
- **sequence**: include a monotonically increasing `seq` in both control and data messages so the frontend can discard out-of-order geometry.

This is essential because $T_{\mathrm{trace}}$ can exceed the UI event rate.

### 6.4 Real-time re-tracing strategy

We recommend two modes:
1. **Preview mode** (interactive): fewer seeds, fewer steps, line segments only.
2. **Quality mode** (analysis): more seeds, tighter tolerances, optional tubes.

This mirrors the numerical reality that tracing accuracy and topology can depend on step control (Dormand & Prince, 1980) and on the field model parameterization (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The preview mode is for exploration; quality mode is for figures and quantitative inspection.

---

## 7. Color mapping: field magnitude to color, open vs closed field lines

### 7.1 Field magnitude mapping

Given per-vertex $B$ in nT, we map to a normalized scalar $u\in[0,1]$ for colormaps. Because $B$ spans orders of magnitude (strong near Earth, weak in tail), a logarithmic mapping is often more informative:
$$
u = \mathrm{clamp}\left(\frac{\log(B)-\log(B_{\min})}{\log(B_{\max})-\log(B_{\min})},\,0,\,1\right),
\tag{8}
$$
where $B_{\min}$ and $B_{\max}$ are chosen from the current batch (or fixed UI settings).  
**Source:** $B$ definition from field models (Alken et al., 2021; Tsyganenko, 1995). The log scaling is a visualization convention motivated by dynamic range; it is not a physics law.

**Implementation note.** Avoid guessing global constants for $B_{\min},B_{\max}$. Provide UI controls or compute robust percentiles (e.g., 5th/95th) from the batch to reduce sensitivity to outliers.

### 7.2 Open vs closed styling

**Topology mode is the default coloring mode.** Lines are colored by open/closed classification as determined by each trace endpoint's radial distance:
- **Closed** (both footpoints at $r < 1.5\,R_E$): blue (hex `0x4488ff`), opacity 0.65.
- **Open** (one or both endpoints at large $r$): red (hex `0xff4444`), opacity 0.55.

**Implementation:** `src/web/src/fieldlines.ts` — `COLOR_CLOSED`, `COLOR_OPEN` constants and `buildLine()` function in the `topology` branch. The `colorMode` state variable defaults to `'topology'` at creation.

This is a visualization of connectivity, which is a primary scientific output of field-line tracing (Tsyganenko, 2002). If magnetopause intersection is used as an “open” criterion, the magnetopause surface should be consistent with the model context (often Shue et al., 1998 paired with Tsyganenko models).

### 7.3 Colormap choice and perceptual constraints

For research use:
- prefer perceptually uniform colormaps (e.g., Viridis-like) for scalar $B$,
- avoid rainbow maps that introduce false gradients.

If the repository standardizes colormaps elsewhere, this document defers to that standard (no new constants are introduced here).

---

## 8. Performance: WebGPU vs WebGL2 fallback, target frame rate

### 8.1 Performance targets

We define two distinct performance targets:
1. **Render loop**: maintain $f_{\mathrm{target}}\approx 60\ \mathrm{Hz}$ for camera motion and UI responsiveness.
2. **Trace update loop**: maintain 2–10 Hz geometry updates depending on seed count and GPU availability.

The render loop should be decoupled from trace updates: the scene continues to render the last received geometry while a new trace batch is being computed/transferred.

### 8.2 WebGPU advantages and fallback strategy

**WebGPU path.**
- Efficient buffer updates (`GPUBuffer` mapped writes).
- Better control over pipeline state and instancing.
- Potential future compute shaders for client-side postprocessing (e.g., smoothing, recoloring).

**WebGL2 fallback.**
- Use `BufferGeometry` with `Float32BufferAttribute`.
- Use `LineSegments` or `Line2` (from Three.js examples) for thicker lines.
- Expect higher CPU overhead and potentially lower throughput for large dynamic updates.

The frontend should detect WebGPU availability and select the best renderer at runtime.

### 8.3 Bandwidth and buffer sizing

Let $M$ be total vertices. Positions alone cost:
- $3M$ float32 values $\Rightarrow 12M$ bytes.

If we include $B$:
- $M$ float32 values $\Rightarrow 4M$ bytes.

Thus the payload size (positions + $B$) is approximately:
$$
S_{\mathrm{payload}} \approx 16M\ \text{bytes} + S_{\mathrm{meta}} + S_{\mathrm{indices}}.
\tag{9}
$$
**Source:** Byte accounting for float32 arrays; $B$ definition from field models (Alken et al., 2021; Tsyganenko, 1995).

For interactive use, controlling $M$ is critical. Strategies:
- reduce $L$ (fewer lines),
- reduce $N_\ell$ (fewer steps / resampling),
- send only positions during scrubbing and request $B$ only on demand.

### 8.4 Resampling and level-of-detail (LOD)

A tracer may output non-uniform step spacing due to adaptive RK45 (Dormand & Prince, 1980). For rendering, we may resample to a roughly uniform spacing $\Delta s$ to:
- reduce vertex count in smooth regions,
- maintain consistent visual density.

However, resampling must preserve topology and avoid introducing artifacts near cusps or near the inner boundary. If resampling is implemented, it should be documented and validated against the raw trace (see Section 9).

---

## 9. Validation

### 9.1 What “correctness” means for visualization

Visualization correctness is not only “no crashes.” It includes:
1. **Geometric integrity**: the polyline displayed matches the backend trace points (within float32 transport error).
2. **Attribute integrity**: per-vertex $B$ values map correctly to colors (no endianness or stride bugs).
3. **Topology integrity**: open/closed classification is consistent with tracer termination conditions.
4. **Temporal integrity**: parameter state displayed matches the geometry (no out-of-order updates).

### 9.2 Reproducible checks (manual + automated)

Because this task is documentation-only, we specify checks that should be implemented in the forthcoming verification report [Visualization Verification](../verification/visualization_verification.md) (forthcoming):

**Binary protocol round-trip test.**
- Construct a small synthetic batch with known vertices and attributes.
- Serialize to the binary format.
- Parse in a minimal JS test harness (or Node) and assert equality of arrays.

**Endianness test.**
- Include a known float32 sentinel (e.g., 1.0) and verify it parses correctly.

**Out-of-order update test.**
- Send two batches with `seq=1` and `seq=0` and verify the frontend discards the older one.

**Visual sanity checks.**
- With $P_{\mathrm{dyn}}$ increased, magnetopause should compress (if magnetopause surface is shown) consistent with Shue et al. (1998).
- With strongly southward $B_z^{\mathrm{IMF}}<0$, topology should show more open field lines on the dayside in typical Tsyganenko model behavior (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). This is qualitative and must not be treated as a quantitative validation of reconnection physics.

---

## 10. Limitations and failure modes

1. **Float32 transport precision.** Positions and attributes are transported as float32; this can introduce small discrepancies relative to float64 backend values. This is acceptable for visualization but not for high-precision analysis.
2. **Tube geometry scalability.** CPU-generated tubes do not scale to thousands of lines; use segment rendering for interactive work.
3. **Topology classification depends on termination logic.** “Open vs closed” is only as meaningful as the tracer’s boundary definitions (inner radius, outer radius, magnetopause intersection). These definitions must be consistent with the physics docs (Tsyganenko, 2002; Shue et al., 1998).
4. **Coordinate-frame confusion.** The scene is GSM; any mixing of GEO/SM/GSE without explicit transforms will produce misleading visuals (Russell, 1971; Hapgood, 1992). The UI should label the frame.

---

## 11. Overlay Visualization Layers

The frontend provides seven overlay layers that can be individually toggled via pill-shaped toggle buttons in the sidebar. Each layer updates dynamically as solar wind parameters change (via sliders or real-time data). All overlays are rendered in GSM coordinates with distances in $R_E$.

### 11.1 Magnetopause surface (Shue et al., 1998)

The magnetopause is rendered as a translucent parametric shell using the Shue et al. (1998) model:
$$
r(\theta) = r_0 \left(\frac{2}{1+\cos\theta}\right)^{\alpha},
\tag{10}
$$
where the subsolar standoff distance $r_0$ and flaring parameter $\alpha$ depend on $P_{\mathrm{dyn}}$ and $B_z^{\mathrm{IMF}}$:
$$
r_0 = \left(10.22 + 1.29\tanh\bigl(0.184(B_z + 8.14)\bigr)\right)\,P_{\mathrm{dyn}}^{-1/6.6},
\tag{11}
$$
$$
\alpha = (0.58 - 0.007\,B_z)(1 + 0.024\ln P_{\mathrm{dyn}}).
\tag{12}
$$
**Source:** Shue et al. (1998), Eqs. 10–12. The surface is tessellated with $40\times 40$ segments and rendered with a wireframe overlay.

**Implementation:** `src/web/src/overlays.ts` — `createMagnetopause()`. Updates on every parameter change or trace result.

### 11.2 Bow shock surface

The bow shock is rendered as a translucent shell at approximately $1.28\times r_0$ standoff distance (Jerab et al., 2005 simplified), using the same parametric form as Eq. (10) with $\alpha=0.81$ and a proportionally larger $r_0$.

**Implementation:** `src/web/src/overlays.ts` — `createBowShock()`.

### 11.3 Tail current sheet

A flat colored plane in the $z=0$ plane extending tailward ($x<0$) and across the dawn-dusk direction ($|y|\leq 20\,R_E$). Vertex colors encode current density, which depends on $B_z^{\mathrm{IMF}}$ and Dst:
- Color intensity scales with $\max(0,-B_z/20) + \max(0,-\mathrm{Dst}/200)$.
- Spatial profile: peaks mid-tail, falls off toward flanks with a Gaussian envelope.
- Color ramp: blue (weak) → purple → red (strong current).

**Implementation:** `src/web/src/overlays.ts` — `createCurrentSheet()`. Off by default.

### 11.4 Solar wind particle stream

An animated particle system of 800 points flowing from the sunward ($+x$) direction toward the tail. Provides a visual indicator of solar wind flow direction and speed.

- Particle speed scales as $P_{\mathrm{dyn}}^{1/4}$ (higher pressure → faster flow).
- Includes a large yellow "Sun" sphere at $x=45\,R_E$ and a directional arrow.
- Particles respawn at the sunward boundary when they exit the tail.

**Implementation:** `src/web/src/overlays.ts` — `createSolarWind()`. Animated in the render loop via `animate(dt)`. Off by default.

### 11.5 Equatorial magnetic field heatmap

A disc at $z=0$ (radius $20\,R_E$) with vertex colors encoding magnetic field intensity $|\mathbf{B}|$ in the equatorial plane. The field model includes:
- Dipole field: $|\mathbf{B}|\propto 1/r^3$.
- Dst ring current depression: Gaussian centered at $r\approx 4.5\,R_E$.
- Dayside compression: enhanced $|\mathbf{B}|$ on the sunward side near the magnetopause.

Color ramp uses a 5-stop gradient: dark blue → cyan → green → yellow → red on a $\log_{10}$ scale.

**Implementation:** `src/web/src/overlays.ts` — `createEquatorialPlane()`. Off by default.

### 11.6 Polar cap boundaries

Two rings on Earth's surface (radius $1.01\,R_E$) marking the last-closed-field-line boundary:
- **North:** green ring and translucent disc.
- **South:** orange ring and translucent disc.

The polar cap colatitude is estimated from:
$$
\theta_{\mathrm{pc}} = \arcsin\sqrt{R_E / r_{\mathrm{mp}}},
\tag{13}
$$
where $r_{\mathrm{mp}}$ is the magnetopause standoff distance from Eq. (11). This is the dipole approximation of the open/closed boundary (Tsyganenko, 2002).

**Implementation:** `src/web/src/overlays.ts` — `createPolarCaps()`. Off by default.

### 11.7 Dst timeline overlay

A 2D canvas overlay at the bottom of the viewport that shows a time-series plot of Dst values during animation playback. Features:
- Horizontal axis: animation time range.
- Vertical axis: Dst (nT) with auto-scaled range.
- Zero-line reference.
- Yellow vertical marker and dot tracking the current frame.
- Filled area under the curve.

Visible only during animation playback when toggled on.

**Implementation:** `src/web/src/overlays.ts` — `createDstTimeline()`.

---

## 12. Field line coloring modes

Three coloring modes are available via a dropdown selector in the sidebar. The active mode is stored in the `FieldLineManager` and applied on the next `update()` call or immediately via `setColorMode()`, which triggers a geometry rebuild without a new network request.

### 12.1 Topology mode (default)

Lines are colored by open/closed classification derived from tracer endpoint radii:
- **Closed** (both footpoints at $r < 1.5\,R_E$): blue (hex `0x4488ff`), opacity 0.65.
- **Open** (one or both endpoints at large $r$): red (hex `0xff4444`), opacity 0.55.

All lines within a single draw call share one `LineBasicMaterial`; the color is uniform per line object. This mode has the lowest GPU overhead: one material per line, no per-vertex attribute buffers.

**Implementation:** `src/web/src/fieldlines.ts` — `COLOR_CLOSED`, `COLOR_OPEN`, `buildLine()` `topology` branch.

### 12.2 L-shell mode

Lines are colored by their equatorial crossing distance (L-shell value), estimated as the maximum radial distance $r$ among all vertices that share the minimum $|z|$ along the field line — a two-accumulator algorithm that correctly handles both dipole-crossing closed lines and open lines that never reach $|z|<0.5\,R_E$. The L-value is mapped to a perceptually smooth gradient using HSL interpolation across five breakpoints:

| L range | Color |
|---|---|
| 1–5 $R_E$ (inner magnetosphere) | Deep blue → cyan |
| 5–10 $R_E$ (mid magnetosphere) | Green → yellow |
| 10–19+ $R_E$ (outer / open) | Orange → red |

Opacity is 0.7 across all L-shell lines. The mapping function uses a normalized parameter $t = \mathrm{clamp}((L-1)/18,\,0,\,1)$ mapped through five HSL breakpoints.

**Implementation:** `src/web/src/fieldlines.ts` — `computeL()`, `lshellColor()`, and `buildLine()` `lshell` branch.

### 12.3 Field-strength mode

Lines are colored per-vertex by radial distance $r$ ($R_E$), used as a proxy for magnetic field magnitude ($B \propto 1/r^3$ for a dipole). This produces the classic "hot" palette seen in published Tsyganenko cross-sections: bright white/yellow near Earth where $B$ is strongest, transitioning through orange → red → purple → blue at large $r$ where $B$ is weak.

Color ramp breakpoints (normalized parameter $t = \mathrm{clamp}((r-1)/30,\,0,\,1)$):

| $r$ range ($R_E$) | Color |
|---|---|
| 1.0–4.6 (approx; $t < 0.12$) | White → bright yellow |
| 4.6–9.4 (approx; $0.12 \le t < 0.30$) | Yellow → orange |
| 9.4–16.6 (approx; $0.30 \le t < 0.52$) | Orange → deep red |
| 16.6–22.6 (approx; $0.52 \le t < 0.72$) | Red → deep purple |
| 22.6–31.0 (approx; $0.72 \le t \le 1.0$) | Purple → blue → light cyan |

Per-vertex colors are stored as a `Float32Array` RGB attribute (`'color'` attribute on the `BufferGeometry`) so each line segment interpolates smoothly. The material uses `vertexColors: true` and opacity 0.92.

**Implementation:** `src/web/src/fieldlines.ts` — `fieldStrengthColor()` and `buildLine()` `fieldstrength` branch with `vertexColors: true`.

---

## 13. Real-time data integration

### 13.1 NOAA DSCOVR feed

The backend provides a `GET /api/params` endpoint that fetches current solar wind conditions from NOAA's DSCOVR real-time JSON feeds:

- **Plasma data:** `https://services.swpc.noaa.gov/products/solar-wind/plasma-2-hour.json` — provides density ($n$, cm$^{-3}$) and speed ($v$, km/s). Dynamic pressure is derived as $P_{\mathrm{dyn}} = 1.6726\times 10^{-6}\,n\,v^2$ (nPa).
- **Magnetic field data:** `https://services.swpc.noaa.gov/products/solar-wind/mag-2-hour.json` — provides $B_y^{\mathrm{GSM}}$ and $B_z^{\mathrm{GSM}}$ (nT).
- **Dst estimate:** Approximated from $B_z$ as $\mathrm{Dst}\approx 7\,B_z$ (clamped to $\leq 0$). This is a rough proxy; real-time Dst is not readily available as a JSON feed from NOAA.

The endpoint returns the latest valid data point from the 2-hour window, with a 5-second timeout. Falls back to quiet-time defaults if the fetch fails.

**Implementation:** `src/server/app.py` — `get_realtime_params()`.

### 13.2 Frontend integration

The "Use Real-Time Data" checkbox in the sidebar:
1. Fetches `/api/params` and populates all sliders.
2. Disables manual slider input.
3. Triggers an automatic field line trace.
4. Polls every 60 seconds for updated conditions.

Unchecking re-enables manual controls.

---

## 14. 3D seed distribution

Seven named presets are available. All seeds are placed at $r = 1.05\,R_E$ (just above the inner boundary) except the equatorial preset, which seeds directly in the GSM equatorial plane. Seeds are placed in geodetic (magnetic latitude, longitude) coordinates, then converted to Cartesian GSM. When more seeds are generated than `n_lines`, a fixed-seed random subsample is drawn (no randomness between calls for the same `n_lines`).

**Implementation:** `src/server/app.py` — `_make_fallback_seeds(n_lines, preset)`.

### 14.1 Classic preset (default)

Full 3D coverage across all local times and latitude bands. Three latitude groups:
- **Inner closed** (L~2–3): latitudes 36°–55°, dense longitude sampling (~12 meridians).
- **Main closed** (L~3–10): latitudes 55°–70°, dense longitude sampling (~12 meridians).
- **Outer / polar cap** (L~10–30): latitudes 70°–80°, sparser longitude sampling (~6 meridians).

Both hemispheres are seeded at each (lat, lon). This preset produces the most complete picture of the magnetosphere: dayside compression, tail stretching, dawn-dusk asymmetry from $B_y^{\mathrm{IMF}}$, and polar cap geometry.

**Best use:** General-purpose 3D visualization of the full magnetosphere.
**Camera:** Default perspective view (~30° above the equatorial plane, sunward-tilted).

### 14.2 Meridional preset

Classic noon-midnight meridional cross-section ($Y \approx 0$, i.e. longitudes 0° noon and 180° midnight). Three latitude sub-bands:
- Inner closed (L~2–4): 36°–60°.
- Outer closed (L~4–15): 60°–75°.
- Polar cap / open: 75°–82°.

Both hemispheres seeded. Produces the classical 2D Tsyganenko profile showing compressed dayside versus extended tail lobes, and the open/closed boundary transition.

**Best use:** Comparing with published 2D Tsyganenko cross-section figures; studying noon-midnight asymmetry.
**Camera:** Default side-on perspective.

### 14.3 Cusp preset

Dayside high-latitude seeds emphasizing the polar cusp and open/closed field line boundary. Latitude range 72°–85°, longitude range −60° to +60° (pre-noon through post-noon), multiple meridians. Both hemispheres.

The cusp is the funnel-shaped region where solar wind plasma can access Earth's magnetosphere along field lines that transition from closed to open. The shape and latitude of the cusp shifts with $P_{\mathrm{dyn}}$ and $B_z^{\mathrm{IMF}}$ (Tsyganenko, 1995; Tsyganenko, 2002).

**Best use:** Studying polar cusp geometry, open/closed boundary location, and response to southward IMF.
**Camera:** High-latitude polar view.

### 14.4 Tail preset

Nightside and high-latitude seeds for magnetotail lobe and plasma-sheet structure. Latitude range 62°–83°, longitudes 120°–240° (dusk flank through dawn flank across midnight). Two latitude sub-bands:
- Outer closed → tail lobe: 62°–75°.
- Open polar cap: 75°–83°.

Both hemispheres. These field lines trace into the deep tail and show whether the plasma sheet is thick (quiet) or thin (storm / substorm), and the degree of tail stretching driven by negative $B_z^{\mathrm{IMF}}$ and large $|$Dst$|$.

**Best use:** Studying magnetotail topology, lobe field lines, and cross-tail current sheet influence.
**Camera:** Default perspective or tail-looking view.

### 14.5 Equatorial preset

Seeds distributed in the GSM equatorial plane ($z \approx 0.01\,R_E$) at radii 2–18 $R_E$, sampled at multiple azimuthal angles. Three radial sub-bands:
- Inner ($L \approx 2$–5): $r = 2$–5 $R_E$.
- Outer radiation belts ($L \approx 5$–10): $r = 5$–10 $R_E$.
- Outer magnetosphere: $r = 10$–18 $R_E$.

Each seed traces a field line that passes through the equatorial plane at that point, producing the classical equatorial cross-section showing dawn-dusk asymmetry and the compressed dayside.

**Best use:** XY plane (equatorial) cross-section view; studying azimuthal asymmetries in the ring current and outer magnetosphere.
**Camera auto-preset:** Top-down view — camera at $[0, 0, 28]\,R_E$, looking $-Z$.

### 14.6 XZ-plane preset

Dense noon-midnight meridional section. Identical in angular coverage to the meridional preset but with more latitude points and both subsets (noon and midnight). Latitude range 30°–83° covering inner closed through polar cap. Seeds at $r = 1.05\,R_E$.

**Best use:** High-resolution view of the noon-midnight (XZ) cross-section; comparison with classic textbook magnetosphere profiles.
**Camera auto-preset:** Dusk side-on view — camera at $[0, 28, 0]\,R_E$, looking $-Y$, which places the XZ plane in the center of the frame.

### 14.7 YZ-plane preset

Dawn-dusk cross-section, the plane normal to the solar wind flow direction. Seeds at longitudes 90° (dusk, $+Y$) and 270° (dawn, $-Y$), same latitude range as xz_plane (30°–83°). Both hemispheres.

This plane cuts perpendicular to the Sun-Earth line and shows the full dawn-dusk extent of the magnetosphere: the lobes, plasma sheet, and dawn-dusk asymmetry introduced by $B_y^{\mathrm{IMF}}$.

**Best use:** Studying the YZ (dawn-dusk) cross-section; $B_y^{\mathrm{IMF}}$-driven asymmetry; tail lobe geometry.
**Camera auto-preset:** Sunward view — camera at $[28, 0, 0]\,R_E$, looking $-X$, which places the YZ plane in the center of the frame (normal to the solar wind direction).

---

## 15. Time animation and frame caching

### 15.1 Animation workflow

The animation system operates in two phases:

1. **Render phase:** The frontend fetches trace data from the backend for each time step in the specified range. Each frame is stored in a client-side cache (`frameCache` array) along with its parameters and display string.
2. **Playback phase:** Cached frames are replayed at a configurable speed (0.25x–5x) without any network requests. Each frame updates the 3D scene, all overlay layers, the summary panel, and the Dst timeline marker.

The "Replay" button replays the cache instantly. The "Stop" button pauses at the current frame.

### 15.2 Preset time ranges

Three preset buttons set common ranges:
- **Last 24 hours** (hourly resolution at 24 steps)
- **Last 7 days** (sub-daily at 24–48 steps)
- **Last 30 days** (daily at 30–60 steps)

---

## 16. MP4 video export

### 16.1 Architecture

The export pipeline uses the WebCodecs API (`VideoEncoder`) and the `mp4-muxer` library to produce an H.264-encoded MP4 file entirely client-side:

1. For each cached frame, the frame is rendered to the Three.js canvas.
2. A `VideoFrame` is created from the canvas via `createImageBitmap()`.
3. The frame is encoded to H.264 with `VideoEncoder` (codec `avc1.640028`, 5 Mbps bitrate).
4. Encoded chunks are muxed into an MP4 container by `mp4-muxer`.
5. The final MP4 blob is offered as a browser download.

### 16.2 Requirements and limitations

- **Browser support:** Chrome/Edge 94+ (WebCodecs API). Not available in Firefox or Safari as of 2026.
- **Resolution:** Matches the canvas resolution at export time. Dimensions are clamped to even values (H.264 requirement).
- **Framerate:** 15 fps default. Keyframes every 2 seconds.
- **Availability:** The "Export MP4" button is enabled only after animation frames have been rendered and cached.

**Implementation:** `src/web/src/export-mp4.ts`.

---

## 17. Future work: stereoscopic VR

A VR mode (WebXR) can provide depth perception for complex 3D topology (cusp, tail lobes). Engineering considerations:
- maintain 72–90 Hz in-headset render rate,
- reduce geometry complexity (LOD) and prefer line segments,
- use foveated rendering if available.

The scientific value is primarily qualitative exploration; quantitative analysis still relies on exported traces.

---

## Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (IGRF definition and coefficients)
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26. (RK45 method used by tracer)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717. (Time-dependent coordinate transforms)
- Jerab, M., et al. (2005). *Bow shock position: Observations and models.* Advances in Space Research, 35(3), 569–574. (Bow shock standoff parameterization)
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (GSM definition and conventions)
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Magnetopause surface parameterization, Eqs. 10–12)
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (Tail warping context)
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (T96 model parameter dependence)
- Tsyganenko, N. A. (2002). *A model of the near magnetosphere with a dawn-dusk asymmetry.* Journal of Geophysical Research, 107(A8). (Topology classification and field-line tracing)
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (Storm-time dynamics context)

---

## Related Documents

**References (cross-links used in this document):**
- [Project Specification](../../project_spec.md)
- [Field Line Tracing (Theory)](../theory/field_line_tracing.md)
- [Tsyganenko Models (Theory)](../theory/tsyganenko_models.md)
- [IGRF Theory](../theory/igrf.md)
- [Visualization Verification](../verification/visualization_verification.md) (forthcoming)
- [Tracer Implementation](./tracer.md) (forthcoming)
- [Server Implementation](./server.md) (forthcoming)

**Frontend source files documented in this white paper (all built, located in `src/web/src/`):**
- `src/web/src/main.ts` — Scene bootstrap: Three.js scene, Earth (blue sphere + wireframe + atmosphere), GSM axis arrows (+X Sun, +Y Dusk, +Z North), star field, OrbitControls, render loop
- `src/web/src/fieldlines.ts` — Field line rendering and all three color modes (topology, lshell, fieldstrength); `FieldLineManager` factory; `computeStats()`
- `src/web/src/controls.ts` — UI wiring: parameter sliders (Pdyn, Dst, IMF Bz, By, n_lines), seed preset buttons with auto-camera, color mode dropdown, overlay toggles, datetime picker, real-time data checkbox, animation loop, frame cache
- `src/web/src/overlays.ts` — All seven overlay layers: magnetopause (Shue 1998), bow shock, tail current sheet, solar wind particle stream, equatorial plane heatmap, polar cap boundaries, Dst timeline canvas overlay
- `src/web/src/export-mp4.ts` — Client-side MP4 export pipeline using WebCodecs/H.264 and mp4-muxer
- `src/web/src/mock-backend.ts` — Development mock backend (WebSocket server stub for local testing without a Python backend)
- `src/web/index.html` — Layout, toggle buttons, sliders, animation controls, seed preset buttons, camera preset buttons

**Backend endpoints documented in this white paper:**
- `GET /api/params` — Real-time NOAA DSCOVR solar wind data
- `GET /api/trace` — Field line tracing with overlay-relevant response fields
- `POST /api/trace` — Same, via POST
- `GET /api/params/defaults` — Quiet/storm parameter presets

**Documents that depend on this one (expected):**
- `docs/verification/visualization_verification.md` (forthcoming)
- `docs/impl/server.md` (forthcoming)
- `docs/impl/tracer.md` (forthcoming)
