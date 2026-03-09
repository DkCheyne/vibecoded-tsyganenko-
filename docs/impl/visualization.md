# Visualization Implementation White Paper: Real-Time GPU Field-Line Rendering (FastAPI + WebSocket + WebGPU/Three.js)

**Scope.** This document specifies the implementation architecture and dataflow for browser-based 3D visualization of a GPU-accelerated Tsyganenko-class magnetospheric field simulation. The visualization stack is designed for interactive exploration by graduate-level space physics researchers: parameter sweeps over solar-wind driving and geomagnetic indices, rapid re-tracing of field lines, and faithful rendering of topology (open vs. closed) in **GSM** coordinates.

**Coordinate and unit policy.** Unless explicitly stated, all vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in UI tables). This policy matches the physics modules documented in `docs/theory/` and is critical for consistent interpretation of the rendered geometry.

**Relationship to theory documents.**
- Field-line ODE and RK45 tracing theory: see `docs/theory/field_line_tracing.md` (Dormand & Prince, 1980; Tsyganenko, 2002 usage context).
- External field model context (T96/TS04 family): see `docs/theory/tsyganenko_models.md` (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
- Internal field (IGRF) context: see `docs/theory/igrf.md` (Alken et al., 2021).
- Magnetopause shape used for context surfaces: Shue et al. (1998).

**Assumptions (explicit).**
1. The backend exposes a FastAPI WebSocket endpoint that streams field-line trace results as binary messages (project_spec.md §3; FastAPI is named in repository layout). This document specifies the protocol; the exact endpoint path is implementation-defined in `src/server/`.
2. The frontend is implemented in TypeScript using Three.js, with WebGPU preferred and WebGL2 as fallback (project_spec.md §3).
3. Field-line traces are computed in GSM and returned as polyline samples $\mathbf{r}_k=(x_k,y_k,z_k)$ in $R_E$ with optional per-vertex metadata (e.g., $|\mathbf{B}|$ in nT). The tracer theory is defined in `docs/theory/field_line_tracing.md`.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates (Russell, 1971; Hapgood, 1992) |
| $r$ | $R_E$ | Radial distance, $r=\|\mathbf{r}\|$ |
| $\mathbf{B}(\mathbf{r})$ | nT | Magnetic field vector at $\mathbf{r}$ (IGRF + Tsyganenko external) (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) |
| $B$ | nT | Field magnitude, $B=\|\mathbf{B}\|$ |
| $s$ | $R_E$ | Field-line parameter (arc-length-like) used in tracing (Tsyganenko, 2002 usage; Dormand & Prince, 1980 method) |
| $\mathbf{r}(s)$ | $R_E$ | Field line curve parameterized by $s$ |
| $N_\ell$ | – | Number of vertices in field line $\ell$ |
| $\ell$ | – | Field line index, $\ell=0,\dots,L-1$ |
| $L$ | – | Number of field lines in a frame/update |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure input (Tsyganenko, 1995; Shue et al., 1998) |
| $B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}$ | nT | IMF components in GSM (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) |
| $\mathrm{Dst}$ | nT | Dst index (ring-current proxy) (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) |
| $\psi$ | rad | Dipole tilt angle (Russell, 1971; Hapgood, 1992) |
| $\theta$ | rad | Solar zenith angle used in magnetopause models (Shue et al., 1998) |
| $R_{\mathrm{mp}}(\theta)$ | $R_E$ | Magnetopause radius vs. $\theta$ (Shue et al., 1998) |
| $\mathrm{FPS}$ | Hz | Render frame rate (frontend) |
| $\Delta t_{\mathrm{trace}}$ | s | Backend trace compute time per update |
| $\Delta t_{\mathrm{net}}$ | s | Network transfer time per update (localhost typical) |
| $\Delta t_{\mathrm{upload}}$ | s | GPU buffer upload time per update (frontend) |

### 1.2 Coordinate-frame note (GSM primary)

The visualization uses GSM as the world coordinate frame because Tsyganenko external models are formulated in GSM and because the dipole tilt and solar-wind-aligned geometry are naturally expressed in GSM (Russell, 1971; Hapgood, 1992; Tsyganenko, 1995). Any transforms (e.g., GEO→GSM for IGRF evaluation) occur in the backend compute pipeline; the frontend treats incoming vertices as already in GSM.

---

## 2. Architecture: FastAPI backend + WebGPU/Three.js frontend via WebSocket

### 2.1 Motivation for a streaming architecture

Interactive magnetospheric visualization is dominated by two costs:

1. **Tracing cost**: evaluating $\mathbf{B}(\mathbf{r})$ and integrating the field-line ODE
   $$\frac{d\mathbf{r}}{ds}=\frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|} \tag{1}$$
   (Tsyganenko, 2002 usage; Dormand & Prince, 1980 method; see `docs/theory/field_line_tracing.md`).
2. **Geometry transport and rendering cost**: moving polyline samples to the browser and drawing them at interactive rates.

A WebSocket-based streaming design minimizes latency and avoids HTTP request overhead for frequent updates. It also supports progressive refinement (send coarse traces first, then refined) and continuous parameter changes (sliders) without reloading the page.

### 2.2 Component diagram and responsibilities

The visualization system is split into two processes:

**Backend (Python, FastAPI):**
- Maintains the current simulation parameter state $(P_{\mathrm{dyn}}, B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}, \mathrm{Dst}, \psi, \ldots)$ (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
- Generates seed points (configurable) and traces field lines using the tracer described in `docs/theory/field_line_tracing.md`.
- Serializes trace results into a compact binary message and streams it over WebSocket.

**Frontend (TypeScript, Three.js):**
- Establishes a WebSocket connection to the backend.
- Parses binary messages into typed arrays.
- Updates GPU vertex buffers (WebGPU preferred; WebGL2 fallback).
- Renders field lines as tubes or thick lines, plus context geometry (Earth sphere, axes, optional magnetopause surface).
- Provides UI controls (sliders) that send parameter updates back to the backend.

### 2.3 WebSocket message flow

We define two message directions:

1. **Client → Server (control messages)**: small JSON or binary control packets that set parameters and request re-tracing.
2. **Server → Client (trace frames)**: binary packets containing geometry and per-vertex attributes.

The control path is intentionally small and human-readable (JSON) to simplify debugging. The data path is binary to reduce overhead and garbage creation in the browser.

**Implementation note.** FastAPI supports WebSocket endpoints and binary frames; Three.js can consume typed arrays efficiently. This matches the repository’s stated architecture (project_spec.md §3).

---

## 3. Geometry pipeline: field line traces → line segments → GPU vertex buffers

### 3.1 From continuous field lines to sampled polylines

A field line is a continuous curve $\mathbf{r}(s)$ defined by Eq. (1). The tracer produces a discrete sequence of vertices
$$
\mathbf{r}_{\ell,k} = (x_{\ell,k}, y_{\ell,k}, z_{\ell,k}), \qquad k=0,\dots,N_\ell-1,
\tag{2}
$$
where $\ell$ indexes the field line and $N_\ell$ is the number of samples along that line.  
**Source:** Discretization of ODE solutions is standard in RK methods (Dormand & Prince, 1980); field-line usage in Tsyganenko-class modeling (Tsyganenko, 2002).

The polyline is rendered as connected segments between consecutive vertices:
$$
\text{segment}_{\ell,k} = \left[\mathbf{r}_{\ell,k}, \mathbf{r}_{\ell,k+1}\right], \qquad k=0,\dots,N_\ell-2.
\tag{3}
$$
**Source:** Standard polyline representation in computer graphics; the sampling originates from the RK integration output (Dormand & Prince, 1980).

### 3.2 Per-vertex attributes for scientific visualization

To support physically meaningful coloring and classification, the backend may attach per-vertex attributes:

- Field magnitude:
  $$B_{\ell,k}=\|\mathbf{B}(\mathbf{r}_{\ell,k})\| \tag{4}$$
  **Source:** Definition of magnitude; $\mathbf{B}$ from IGRF + Tsyganenko external (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

- Connectivity classification (per line): open vs. closed, based on termination conditions (see `docs/theory/field_line_tracing.md` for termination logic). We encode a line flag $c_\ell\in\{0,1\}$ where $c_\ell=1$ denotes closed.  
  **Source:** Field-line connectivity is a standard diagnostic in magnetospheric modeling (Tsyganenko, 2002 usage context).

- Optional: hemisphere footpoint latitude/longitude in GSM or mapped to GEO/SM (requires coordinate transforms; Hapgood, 1992). This document focuses on rendering, not mapping.

### 3.3 GPU buffer layout: packed vertex streams

For efficient upload and rendering, we pack all lines into a single contiguous vertex buffer with an index/offset table.

Define the concatenated vertex array:
$$
\mathbf{R} = \left[\mathbf{r}_{0,0},\dots,\mathbf{r}_{0,N_0-1},\mathbf{r}_{1,0},\dots,\mathbf{r}_{L-1,N_{L-1}-1}\right],
\tag{5}
$$
with total vertex count
$$
N_{\mathrm{tot}}=\sum_{\ell=0}^{L-1} N_\ell.
\tag{6}
$$
**Source:** Standard batching strategy in real-time rendering; the polyline vertices originate from the tracer discretization (Dormand & Prince, 1980).

We also define a line-offset table:
$$
o_0=0,\qquad o_{\ell+1}=o_\ell+N_\ell,
\tag{7}
$$
so that vertices for line $\ell$ occupy indices $[o_\ell, o_\ell+N_\ell-1]$.  
**Source:** Standard prefix-sum indexing for variable-length primitives.

**Implementation note (Three.js).** Three.js `BufferGeometry` expects attribute arrays (e.g., `position`, `color`) and optionally an index buffer. For polylines, we can either:
- Expand into a segment list (duplicating vertices) and render with `LineSegments`, or
- Use a specialized thick-line implementation (e.g., `Line2` in Three.js examples) that supports per-vertex attributes, or
- Build tube meshes (Section 5) which require per-segment frames.

This document specifies a backend-neutral packed representation; the frontend chooses the rendering primitive.

---

## 4. Binary protocol: serialization of trace data for WebSocket transfer

### 4.1 Design goals and constraints

The binary protocol must satisfy:

1. **Low overhead**: avoid JSON for large arrays.
2. **Self-describing**: include enough metadata to parse without out-of-band schema.
3. **Versioned**: allow evolution without breaking clients.
4. **Endianness defined**: browsers use little-endian typed arrays; we standardize on little-endian.
5. **Alignment-friendly**: use 4-byte alignment for `float32` and `uint32`.

**Assumption (explicit).** The frontend uses `Float32Array` for GPU upload. The backend may compute in `float64` (project policy) but downcasts to `float32` for transport. This is a visualization choice; scientific computations remain `float64` in the backend (Alken et al., 2021 for IGRF accuracy expectations; Tsyganenko models are empirical but still benefit from double precision in compute).

### 4.2 Message types

We define a minimal set of message types:

- `TRACE_FRAME` (server → client): geometry + attributes for a full update.
- `PARAM_SET` (client → server): set parameters and request a new trace.
- `PING/PONG` (optional): latency measurement.

This document fully specifies `TRACE_FRAME` because it dominates performance.

### 4.3 TRACE_FRAME binary layout (version 1)

All integer fields are unsigned little-endian.

**Header (fixed size):**

| Offset (bytes) | Type | Name | Definition |
|---:|---|---|---|
| 0 | `uint32` | `magic` | ASCII `"TSYG"` packed as 0x47595354 (little-endian) |
| 4 | `uint16` | `version` | Protocol version = 1 |
| 6 | `uint16` | `msg_type` | `TRACE_FRAME` = 1 |
| 8 | `uint32` | `frame_id` | Monotonic frame counter |
| 12 | `uint32` | `flags` | Bitfield (see below) |
| 16 | `uint32` | `L` | Number of field lines |
| 20 | `uint32` | `N_tot` | Total number of vertices across all lines |
| 24 | `uint32` | `offsets_bytes` | Byte length of offsets block |
| 28 | `uint32` | `positions_bytes` | Byte length of positions block |
| 32 | `uint32` | `bmag_bytes` | Byte length of $B$ magnitude block (0 if absent) |
| 36 | `uint32` | `line_flags_bytes` | Byte length of per-line flags block (0 if absent) |
| 40 | `float32` | `time_utc_s` | Optional: seconds since Unix epoch (float32 for compactness) |
| 44 | `float32` | `Pdyn` | $P_{\mathrm{dyn}}$ in nPa (Tsyganenko, 1995 input) |
| 48 | `float32` | `ByIMF` | $B_y^{\mathrm{IMF}}$ in nT (Tsyganenko, 1995 input) |
| 52 | `float32` | `BzIMF` | $B_z^{\mathrm{IMF}}$ in nT (Tsyganenko, 1995 input) |
| 56 | `float32` | `Dst` | Dst in nT (Tsyganenko, 1995 input) |
| 60 | `float32` | `psi` | Dipole tilt $\psi$ in rad (Russell, 1971; Hapgood, 1992) |
| 64 | — | `payload` | Blocks concatenated in the order below |

Header size is 64 bytes.  
**Source:** Protocol design is an implementation artifact; physical parameter meanings are from Tsyganenko (1995) and coordinate conventions from Russell (1971) and Hapgood (1992).

**Flags bitfield (`flags`):**
- bit 0: `HAS_BMAG` (1 if $B_{\ell,k}$ block present)
- bit 1: `HAS_LINE_FLAGS` (1 if per-line connectivity flags present)
- bit 2: `POSITIONS_FLOAT32` (1 if positions are float32; required in v1)
- bit 3: `COORD_GSM` (1 if coordinates are GSM; required in this project)

### 4.4 Payload blocks

Payload is a concatenation of blocks, each 4-byte aligned:

1. **Offsets block**: `uint32` array of length `L+1` containing $o_\ell$ from Eq. (7). Total bytes = `4*(L+1)`.  
   **Source:** Prefix-sum indexing (Eq. (7)).

2. **Positions block**: `float32` array of length `3*N_tot` containing $(x,y,z)$ for each vertex in the concatenated order of Eq. (5). Total bytes = `12*N_tot`.  
   **Source:** Vertex packing (Eq. (5)).

3. **B-magnitude block (optional)**: `float32` array of length `N_tot` containing $B_{\ell,k}$ from Eq. (4). Total bytes = `4*N_tot`.  
   **Source:** Field magnitude definition (Eq. (4)); field model sources (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

4. **Line flags block (optional)**: `uint8` array of length `L` containing per-line classification (e.g., 0=open, 1=closed). Total bytes = `L` (then padded to 4-byte alignment).  
   **Source:** Connectivity classification is a tracer diagnostic (Tsyganenko, 2002 usage context).

### 4.5 Parsing algorithm (frontend)

Given an `ArrayBuffer` from the WebSocket:

1. Read the first 64 bytes via `DataView`.
2. Validate `magic`, `version`, `msg_type`.
3. Read `L`, `N_tot`, and block sizes.
4. Compute block offsets:
   $$p_0=64,\quad p_1=p_0+\texttt{offsets\_bytes},\quad p_2=p_1+\texttt{positions\_bytes},\dots \tag{8}$$
   **Source:** Standard byte-offset parsing; block sizes defined above.

5. Create typed array views without copying:
   - `offsets = new Uint32Array(buf, p0, L+1)`
   - `positions = new Float32Array(buf, p1, 3*N_tot)`
   - `bmag = new Float32Array(buf, p2, N_tot)` if present
   - `lineFlags = new Uint8Array(buf, p3, L)` if present

**Implementation note.** Zero-copy views are essential to avoid GC pressure at high update rates.

---

## 5. Rendering: Three.js scene setup, camera, lighting, tube geometry for field lines

### 5.1 Scene graph overview

The Three.js scene contains:

1. **Earth**: a sphere of radius $1\,R_E$ centered at the origin.
2. **Axes**: optional GSM axes for orientation.
3. **Field lines**: dynamic geometry updated per trace frame.
4. **Context surfaces** (optional): magnetopause surface from Shue et al. (1998) and/or bow shock (if implemented elsewhere).

The Earth sphere is not merely decorative: it provides a visual reference for termination at $r=1\,R_E$ (the inner boundary used in tracing; see `docs/theory/field_line_tracing.md`).

### 5.2 Camera model and controls

We use a perspective camera with orbit controls:

- Camera position $\mathbf{c}$ in GSM coordinates.
- Look-at target at the origin.
- Near/far planes chosen to include the tail region (e.g., $r_{\max}\sim 30\,R_E$ in tracing; project_spec.md suggests similar bounds).

**Implementation note.** Orbit controls should preserve a right-handed coordinate system consistent with GSM (Russell, 1971; Hapgood, 1992). The UI should label axes explicitly to avoid confusion between GSM and GSE.

### 5.3 Lighting

Lighting is chosen for depth cues without distorting scientific color mapping:

- Ambient light for baseline visibility.
- Directional light aligned approximately with +$x$ (Sun direction in GSM) to mimic dayside illumination (Russell, 1971 definition of GSM +$x$).
- Optional: a subtle rim light to separate tubes from background.

**Limitation.** Lighting affects perceived color; therefore, when using color to encode $B$ magnitude, we prefer unlit materials (`MeshBasicMaterial`) or carefully controlled lighting with physically-based materials disabled. This is a visualization tradeoff, not a physics statement.

### 5.4 Field line rendering options

We support two primary rendering modes:

#### 5.4.1 Polyline rendering (fast, thin)

Render as `LineSegments` or thick-line helper. This is the fastest and simplest, but line width support varies across platforms in WebGL. WebGPU improves this but still depends on implementation.

#### 5.4.2 Tube rendering (scientific clarity, higher cost)

Render each field line as a tube mesh. Conceptually, a tube is a surface swept around the polyline centerline. For a centerline $\mathbf{r}(s)$, a tube of radius $a$ is parameterized by
$$
\mathbf{x}(s,\varphi)=\mathbf{r}(s)+a\left[\mathbf{n}(s)\cos\varphi+\mathbf{b}(s)\sin\varphi\right],\qquad \varphi\in[0,2\pi),
\tag{9}
$$
where $\mathbf{n}(s)$ and $\mathbf{b}(s)$ are normal and binormal vectors from a moving frame along the curve.  
**Source:** Tube geometry is standard differential geometry; in practice Three.js implements this via `TubeGeometry` using a Frenet frame construction (implementation detail). The centerline itself originates from field-line tracing (Dormand & Prince, 1980; Tsyganenko, 2002 usage).

**Important limitation.** Frenet frames can twist unpredictably when curvature is small. For magnetospheric field lines that can be nearly straight in the tail, this can cause visual twisting artifacts. A parallel-transport frame is more stable, but Three.js defaults may vary by version. This is a rendering limitation, not a physics limitation.

### 5.5 Mapping $R_E$ to scene units

We set 1 scene unit = $1\,R_E$. This preserves interpretability: a sphere of radius 1 is Earth, and distances in the UI correspond directly to $R_E$.

**Implementation note.** If the frontend uses scaling (e.g., to fit in clip space), it must be uniform and documented; non-uniform scaling would distort topology.

---

## 6. Interactivity: parameter sliders (Pdyn, IMF, Dst), real-time re-tracing

### 6.1 Parameter set and physical meaning

The interactive controls expose a subset of the model drivers:

- $P_{\mathrm{dyn}}$ (nPa): controls magnetopause compression and current strengths (Tsyganenko, 1995; Shue et al., 1998).
- $B_y^{\mathrm{IMF}}$ (nT) and $B_z^{\mathrm{IMF}}$ (nT): control IMF-related terms and topology changes (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
- $\mathrm{Dst}$ (nT): controls ring-current intensity (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

We also display (even if not directly controlled) the dipole tilt $\psi$ (rad) because it strongly affects cusp geometry and tail warping (Russell, 1971; Hapgood, 1992; Tsyganenko, 1995).

### 6.2 Control message semantics

A `PARAM_SET` message contains:
- parameter values,
- a `trace_request_id` to correlate responses,
- optional seed configuration (density, region).

**Assumption (explicit).** Control messages are JSON for simplicity. This is acceptable because they are small and infrequent compared to geometry frames.

### 6.3 Debouncing and rate limiting

Continuous sliders can generate dozens of events per second. To avoid saturating the backend:

- Debounce slider events to a target control rate (e.g., 10–20 Hz).
- Cancel in-flight trace jobs when a newer request arrives (latest-wins policy).
- Optionally send a coarse trace quickly, then refine (multi-resolution).

**Implementation note.** Latest-wins is appropriate for interactive exploration; for reproducible analysis, the UI should also support discrete “Run” actions that produce archived frames.

### 6.4 Real-time re-tracing and topology changes

Changing $B_z^{\mathrm{IMF}}$ can change open/closed topology in empirical models (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The visualization must therefore:

1. Recompute connectivity classification $c_\ell$ after each trace.
2. Update color mapping to reflect open vs. closed (Section 7).
3. Avoid temporal aliasing: if topology flips rapidly during slider motion, the UI should show the current parameter values embedded in the frame header (Section 4.3) to prevent misinterpretation.

---

## 7. Color mapping: field magnitude to color, open vs closed field lines

### 7.1 Field magnitude as a scalar field on the polyline

Given per-vertex $B_{\ell,k}$ from Eq. (4), we define a normalized scalar for colormap lookup. Because $B$ spans orders of magnitude between near-Earth and tail regions, a logarithmic mapping is often more informative:

$$
u_{\ell,k}=\frac{\log(B_{\ell,k})-\log(B_{\min})}{\log(B_{\max})-\log(B_{\min})},
\qquad u_{\ell,k}\in[0,1],
\tag{10}
$$
where $B_{\min}$ and $B_{\max}$ are chosen per-frame or from a fixed physically motivated range.  
**Source:** Log scaling is a standard visualization technique for wide dynamic range; $B$ definition from Eq. (4) (Alken et al., 2021; Tsyganenko, 1995).

**Important limitation.** Choosing $B_{\min},B_{\max}$ affects interpretability. Per-frame autoscaling improves contrast but breaks comparability across frames; fixed scaling preserves comparability but may saturate. The UI should expose the choice.

### 7.2 Open vs. closed classification

A field line is classified as **closed** if both integration directions terminate at the inner boundary $r=1\,R_E$ (Earth intersection), and **open** if one direction escapes beyond an outer boundary or intersects a model boundary (see termination logic in `docs/theory/field_line_tracing.md`). This is a computational diagnostic used widely in magnetospheric topology studies (Tsyganenko, 2002 usage context).

We encode classification as a per-line flag $c_\ell$ and apply it in rendering:

- Closed lines: use colormap based on $u_{\ell,k}$.
- Open lines: either
  - use a distinct hue family (e.g., cyan→white) while still encoding $B$, or
  - render with dashed style or reduced opacity.

**Implementation note.** If tubes are used, per-vertex color requires a `BufferAttribute` for color and a material that supports vertex colors. For performance, we prefer a single draw call with vertex colors rather than per-line materials.

### 7.3 Colormap choice and perceptual constraints

For scientific use, colormaps should be perceptually uniform and colorblind-friendly. This document does not mandate a specific colormap file, but the implementation should avoid rainbow maps that introduce false gradients.

**Limitation.** Lighting can distort perceived color (Section 5.3). If color encodes $B$, prefer unlit materials or bake shading into geometry thickness rather than color.

---

## 8. Performance: WebGPU vs WebGL2 fallback, target frame rate

### 8.1 Performance budget and bottlenecks

End-to-end latency per update is approximately:
$$
\Delta t_{\mathrm{total}} \approx \Delta t_{\mathrm{trace}} + \Delta t_{\mathrm{serialize}} + \Delta t_{\mathrm{net}} + \Delta t_{\mathrm{upload}} + \Delta t_{\mathrm{render}}.
\tag{11}
$$
**Source:** Standard pipeline decomposition; tracing cost is governed by RK45 evaluation (Dormand & Prince, 1980) and field evaluation (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

The visualization target is:
- **Render loop**: $\mathrm{FPS}\ge 60$ for camera motion with static geometry.
- **Trace update rate**: 2–10 Hz depending on number of lines and GPU availability (project_spec.md performance targets suggest similar magnitudes).

These are separate: rendering can remain smooth while traces update asynchronously.

### 8.2 WebGPU path (preferred)

WebGPU provides:
- More predictable buffer updates.
- Better support for modern GPU features.
- Potential for custom shaders (e.g., screen-space thick lines) without relying on platform-dependent line width.

**Implementation note.** Three.js WebGPU renderer is evolving; the code should detect availability and fall back gracefully.

### 8.3 WebGL2 fallback

WebGL2 is widely supported and sufficient for:
- `BufferGeometry` updates with `DynamicDrawUsage`.
- Rendering line segments or tube meshes.

However:
- Wide lines are not reliably supported across platforms.
- Large dynamic meshes can cause CPU overhead if geometry is rebuilt each frame.

Therefore, in WebGL2 fallback we prefer:
- Batched `LineSegments` for many lines, or
- A moderate number of tube meshes with instancing if available.

### 8.4 Minimizing allocations and uploads

Key strategies:

1. **Reuse typed arrays**: allocate buffers for a maximum expected `N_tot` and reuse.
2. **Partial updates**: if only colors change (e.g., toggling open/closed style), update color attribute only.
3. **Chunking**: if `N_tot` is very large, split into chunks to avoid exceeding GPU buffer limits.

**Assumption (explicit).** The backend can cap `N_tot` by limiting steps per line or number of seeds. This is consistent with interactive visualization goals and does not replace offline high-resolution tracing.

### 8.5 Validation of performance claims

Performance must be measured, not assumed. The repository should include benchmarks (project_spec.md mentions `bench/`). For visualization, measure:

- `Δt_trace` on backend for a fixed seed set.
- WebSocket throughput (bytes/s) for typical `N_tot`.
- Frontend frame time and buffer upload time.

---

## 9. Future work: stereoscopic VR and time animation

### 9.1 Stereoscopic VR (WebXR)

A natural extension is immersive exploration of 3D topology using WebXR:

- Render the same GSM scene with stereo cameras.
- Use controller rays to select field lines and query metadata (e.g., footpoints, $B$).
- Maintain unit scaling: 1 scene unit = $1\,R_E$; provide a scale factor for comfortable VR viewing while preserving relative geometry.

**Limitation.** VR introduces strict frame-time constraints (typically 72–90 Hz). This requires decoupling trace updates from rendering and possibly reducing geometry complexity (prefer polylines over tubes).

### 9.2 Time animation and data-driven playback

For research use, time-dependent sequences are essential:

- Stream a time series of parameter sets (from OMNI/DSCOVR ingestion; project_spec.md §4).
- For each time step $t_i$, trace and render field lines, producing an animation.

We define a discrete time index $i$ and parameter vector $\mathbf{p}(t_i)$:
$$
\mathbf{p}(t_i)=\left(P_{\mathrm{dyn}}(t_i), B_y^{\mathrm{IMF}}(t_i), B_z^{\mathrm{IMF}}(t_i), \mathrm{Dst}(t_i), \psi(t_i)\right).
\tag{12}
$$
**Source:** Parameter set is standard for Tsyganenko-class driving (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) and coordinate tilt definition (Russell, 1971; Hapgood, 1992).

The animation system should support:
- Fixed cadence playback (e.g., 1 min steps).
- Scrubbing with a timeline.
- Caching of trace frames to avoid recomputation when scrubbing.

**Limitation.** Empirical models are quasi-static mappings; time animation is a sequence of static equilibria, not a self-consistent dynamical evolution (Tsyganenko, 2002 usage context). The UI must communicate this to avoid misinterpretation.

---

## 10. Limitations and scientific cautions

1. **Model validity domain.** Tsyganenko models are empirical fits with stated validity ranges in the original publications and Fortran distributions (Tsyganenko, 1989; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). Visualization outside those ranges may be misleading even if it renders smoothly.
2. **Precision tradeoff.** Transport uses `float32` for performance; this can introduce small geometric errors in far-tail regions. Scientific analysis should use backend `float64` outputs, not the rendered mesh.
3. **Connectivity classification sensitivity.** Open/closed classification depends on termination radii and boundary conditions (see `docs/theory/field_line_tracing.md`). Small numerical differences can flip classification near separatrices.
4. **Perceptual bias.** Tube thickness and lighting can bias interpretation of field strength. If $B$ is encoded by color, avoid also encoding it by thickness unless explicitly stated.

---

## 11. Validation

This document specifies implementation behavior; validation consists of verifying that the visualization faithfully represents backend outputs and that the protocol is parsed correctly.

### 11.1 Protocol validation (binary parsing)

1. Create a backend test mode that emits a deterministic `TRACE_FRAME` with:
   - $L=1$ line,
   - $N_0=2$ vertices at known positions (e.g., $(1,0,0)$ and $(2,0,0)$ in $R_E$),
   - optional $B$ magnitudes.
2. In the frontend, parse the frame and assert:
   - header fields match,
   - offsets are `[0,2]`,
   - positions array length is 6 and values match exactly (float32),
   - geometry renders a segment of length $1\,R_E$ along +$x$.

**Note.** This is a software validation, not a physics validation.

### 11.2 Rendering validation (coordinate sanity)

Render GSM axes and verify:
- +$x$ points sunward (Russell, 1971; Hapgood, 1992),
- Earth sphere is centered at origin with radius $1\,R_E$,
- A known dipole-like field line (if using a dipole test mode) is symmetric about the $x$–$z$ plane as expected for $B_y^{\mathrm{IMF}}=0$ (qualitative check; dipole physics is standard and consistent with IGRF low-degree behavior, Alken et al., 2021).

### 11.3 End-to-end validation (parameter echo)

For each received `TRACE_FRAME`, display the embedded parameters $(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi)$ from the header and confirm they match the UI slider state. This prevents mislabeling frames when updates are asynchronous.

---

## 12. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26.
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700.
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208.
