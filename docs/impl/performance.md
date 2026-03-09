# Performance Implementation White Paper: Benchmarking and Scaling for GPU-Accelerated Tsyganenko Field Evaluation and Field-Line Tracing

**Scope.** This document specifies a research-grade benchmarking methodology and performance model for the repository’s GPU-accelerated magnetospheric magnetic field simulation based on Tsyganenko-class external fields (Tsyganenko, 1989; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) combined with an internal IGRF field (Alken et al., 2021). The focus is implementation performance: what is timed, expected bottlenecks, scaling laws, CPU↔GPU crossover, GPU memory budget, and an optimization roadmap.

**Audience.** Graduate-level space physics researchers and engineers who need to (i) reproduce performance numbers, (ii) understand scaling with workload size and model complexity, and (iii) interpret bottlenecks in the context of magnetospheric field evaluation and field-line tracing.

**Coordinate and unit policy.** All physics computations are assumed to use **GSM** coordinates (Russell, 1971; Hapgood, 1992) unless explicitly stated. Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in tables). These conventions match the theory documents in `docs/theory/` (see `docs/theory/igrf.md`, `docs/theory/tsyganenko_models.md`, and `docs/theory/field_line_tracing.md`).

**Assumptions (explicit).**
1. The GPU backend is PyTorch with ROCm/CUDA support, using `float64` tensors for scientific accuracy (repository policy; see `AGENT.md`).
2. Field-line tracing uses an adaptive RK45 method (Dormand & Prince, 1980) integrating the unit-field direction $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ as described in `docs/theory/field_line_tracing.md`.
3. External field evaluation uses a Tsyganenko model variant (e.g., T96 or TS04) implemented as a sum of current-system modules (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The exact module count affects constant factors but not the scaling exponents derived below.
4. The internal field uses IGRF spherical harmonics truncated at degree/order $N$ (Alken et al., 2021). The order $N$ is a tunable parameter in scaling analysis.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}$ | $R_E$ | Position in GSM Cartesian coordinates |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field at $\mathbf{r}$ (internal + external) |
| $\mathbf{B}_{\mathrm{int}}$ | nT | Internal field (IGRF; Alken et al., 2021) |
| $\mathbf{B}_{\mathrm{ext}}$ | nT | External field (Tsyganenko family; Tsyganenko, 1989; 1995; 2005) |
| $N$ | – | IGRF spherical harmonic truncation degree/order (Alken et al., 2021) |
| $N_{\mathrm{lines}}$ | – | Number of field lines traced in a batch |
| $N_{\mathrm{steps}}$ | – | Number of accepted integration steps per line (adaptive; varies per line) |
| $N_{\mathrm{eval}}$ | – | Number of field evaluations per accepted step (RK stages) |
| $N_{\mathrm{pts}}$ | – | Total number of field evaluation points in a benchmark batch |
| $t_{\mathrm{field}}$ | s | Wall time for field evaluation kernel(s) |
| $t_{\mathrm{trace}}$ | s | Wall time for tracing kernel(s) (including field evals) |
| $t_{\mathrm{H2D}}$ | s | Host-to-device transfer time |
| $t_{\mathrm{D2H}}$ | s | Device-to-host transfer time |
| $t_{\mathrm{ser}}$ | s | Serialization/packing time for API/WebSocket output |
| $M_{\mathrm{VRAM}}$ | bytes | GPU memory footprint for a workload |
| $\mathrm{dtype}$ | – | Floating-point type (here typically `float64`) |

### 1.2 Governing equations (for performance context)

Field-line tracing integrates the unit-field direction (see `docs/theory/field_line_tracing.md`):
$$
\frac{d\mathbf{r}}{ds} = \hat{\mathbf{B}}(\mathbf{r}) = \frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}.
\tag{1}
$$
**Source:** Tsyganenko (2002), field-line usage in magnetospheric modeling; Dormand & Prince (1980), ODE integration framework (applied to Eq. (1)). (See also `docs/theory/field_line_tracing.md`, Eq. (1).)

The total field is the sum of internal and external contributions:
$$
\mathbf{B}(\mathbf{r}) = \mathbf{B}_{\mathrm{int}}(\mathbf{r}) + \mathbf{B}_{\mathrm{ext}}(\mathbf{r}; \mathbf{p}),
\tag{2}
$$
where $\mathbf{p}$ denotes solar-wind and geomagnetic driving parameters (e.g., $P_{\mathrm{dyn}}$, IMF $B_y$, $B_z$, Dst, tilt $\psi$).  
**Source:** Tsyganenko (1995), model decomposition; Tsyganenko & Sitnov (2005), storm-time parameterization; Alken et al. (2021), IGRF internal field definition. (See also `docs/theory/tsyganenko_models.md`.)

The IGRF internal field is derived from a spherical harmonic potential truncated at degree $N$ (Alken et al., 2021):
$$
V(r,\theta,\phi,t)
=
a \sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[
g_n^m(t)\cos(m\phi) + h_n^m(t)\sin(m\phi)
\right]
\,
\bar P_n^m(\cos\theta),
\tag{3}
$$
with $\mathbf{B}_{\mathrm{int}}=-\nabla V$.  
**Source:** Alken et al. (2021), IGRF definition; Winch et al. (2005), spherical harmonic geomagnetic field formulation. (See also `docs/theory/igrf.md`, Eq. (2).)

Equations (1)–(3) are included here because they determine the computational structure: repeated evaluation of $\mathbf{B}(\mathbf{r})$ at many points, and repeated evaluation inside an adaptive integrator.

---

## 2. Benchmark methodology

### 2.1 What is timed (timing scopes)

We define three benchmark scopes, each reporting wall-clock time and (when available) GPU kernel time.

**Scope A — Field evaluation throughput.** Time the evaluation of $\mathbf{B}(\mathbf{r})$ for a batch of $N_{\mathrm{pts}}$ points:
- Inputs: positions $\mathbf{r}_i$ in GSM, and fixed driving parameters $\mathbf{p}$.
- Output: $\mathbf{B}(\mathbf{r}_i)$ in nT.
- Timed region: from immediately before dispatching the compute (including any required device transfers for inputs) to immediately after outputs are available on the host (or on device, depending on the benchmark variant).

This scope isolates the cost implied by Eq. (2) and, for IGRF, the truncated sum in Eq. (3) (Alken et al., 2021).

**Scope B — Tracing throughput.** Time the tracing of $N_{\mathrm{lines}}$ field lines from seed points:
- Inputs: seed positions $\mathbf{r}_{0,k}$, termination radii $r_{\min}$ and $r_{\max}$, and integrator tolerances.
- Output: polyline points per line (variable length) and termination metadata.
- Timed region: from immediately before the first integration step to after the final polyline arrays are produced.

This scope measures the repeated application of Eq. (1) via RK45 stages (Dormand & Prince, 1980; see `docs/theory/field_line_tracing.md`).

**Scope C — End-to-end frame time.** Time a full “frame” as used by the server:
- Parameter ingest/update (if applicable),
- Field-line tracing,
- Packing/serialization for WebSocket streaming,
- Any device↔host transfers required by the API boundary.

This scope is the relevant metric for interactive visualization.

### 2.2 Timing definitions and synchronization

GPU workloads are asynchronous with respect to the host. Therefore, any wall-clock timing must include explicit synchronization to avoid under-reporting.

Let $t_0$ be the host time immediately before dispatch and $t_1$ be the host time after synchronization. The measured wall time is:
$$
t_{\mathrm{wall}} = t_1 - t_0.
\tag{4}
$$
**Source:** This is a standard definition of wall-clock timing; the need for synchronization follows from GPU execution semantics in PyTorch/ROCm/CUDA (implementation detail, not a physics source). For physics context, see the repeated evaluation structure implied by Eq. (1) (Dormand & Prince, 1980) and Eq. (2) (Tsyganenko, 1995; Alken et al., 2021).

**Implementation note.** In PyTorch, correct timing typically requires `torch.cuda.synchronize()` (or the ROCm equivalent exposed through the same API) immediately before reading $t_1$. This document does not prescribe a specific API call beyond that general requirement because the exact benchmark harness lives in `bench/`.

### 2.3 Warm-up, run counts, and statistics

GPU kernels often incur one-time overheads (JIT compilation, kernel caching, memory allocator initialization). Benchmarks must separate warm-up from measurement.

We define:
- $N_{\mathrm{warm}}$: number of warm-up runs (not recorded),
- $N_{\mathrm{runs}}$: number of measured runs.

For each measured run $i$, record $t_i$. Report:
- median $\tilde t$,
- mean $\bar t$,
- standard deviation $\sigma_t$,
- optionally the 5th/95th percentiles.

The mean and standard deviation are:
$$
\bar t = \frac{1}{N_{\mathrm{runs}}}\sum_{i=1}^{N_{\mathrm{runs}}} t_i,
\qquad
\sigma_t = \sqrt{\frac{1}{N_{\mathrm{runs}}-1}\sum_{i=1}^{N_{\mathrm{runs}}}(t_i-\bar t)^2}.
\tag{5}
$$
**Source:** Standard statistical definitions; included to ensure reproducible reporting. The need for repeated runs is motivated by variability in GPU scheduling and host OS jitter.

**Recommended defaults.**
- $N_{\mathrm{warm}}=10$ for GPU benchmarks, $N_{\mathrm{warm}}=3$ for CPU.
- $N_{\mathrm{runs}}=30$ for stable medians.

### 2.4 Fixed inputs and reproducibility controls

To ensure comparability across commits and machines:
1. Fix the driving parameters $\mathbf{p}$ (e.g., representative $P_{\mathrm{dyn}}$, IMF, Dst, tilt) for a benchmark suite. These parameters are part of the Tsyganenko model definition (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
2. Fix the seed distribution for tracing benchmarks (e.g., a deterministic grid in GSM).
3. Fix tolerances $(\mathrm{atol},\mathrm{rtol})$ and termination radii $(r_{\min},r_{\max})$ as in the tracer theory (Dormand & Prince, 1980; see `docs/theory/field_line_tracing.md`).
4. Record software versions (PyTorch, ROCm/CUDA, Python) and GPU model.

---

## 3. Expected bottlenecks

### 3.1 Field evaluation per point

The dominant cost in both Scope A and Scope B is evaluating $\mathbf{B}(\mathbf{r})$ at many points (Eq. (2)). For tracing, each accepted step requires multiple field evaluations due to RK stages (Dormand & Prince, 1980).

We model the per-point field evaluation cost as:
$$
t_{\mathrm{pt}} \approx t_{\mathrm{int}}(N) + t_{\mathrm{ext}} + t_{\mathrm{misc}},
\tag{6}
$$
where:
- $t_{\mathrm{int}}(N)$ is the internal-field cost (IGRF) as a function of truncation degree $N$ (Alken et al., 2021),
- $t_{\mathrm{ext}}$ is the external-field cost (Tsyganenko model; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005),
- $t_{\mathrm{misc}}$ includes coordinate transforms and normalization $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ (Eq. (1)).

**IGRF-specific note.** The IGRF evaluation involves associated Legendre functions and a double sum over $(n,m)$ (Eq. (3)). Even if some recurrences are computed on CPU (as suggested in `AGENT.md`), the overall arithmetic count scales with the number of coefficients, which is $O(N^2)$ (Alken et al., 2021; see also `docs/theory/igrf.md`).

### 3.2 Trace integration steps and adaptivity

For RK45 tracing, each accepted step uses $N_{\mathrm{eval}}$ field evaluations, where $N_{\mathrm{eval}}$ equals the number of RK stages (Dormand & Prince, 1980). The total number of accepted steps $N_{\mathrm{steps}}$ depends on:
- local curvature of field lines (strong gradients near Earth, current sheets),
- tolerance settings,
- termination conditions.

Thus, the trace time per line is approximately:
$$
t_{\mathrm{line}} \approx N_{\mathrm{steps}}\;N_{\mathrm{eval}}\;t_{\mathrm{pt}} + t_{\mathrm{ctrl}},
\tag{7}
$$
where $t_{\mathrm{ctrl}}$ accounts for step-size control logic and termination checks (Dormand & Prince, 1980; see `docs/theory/field_line_tracing.md` for acceptance criteria).

**Practical implication.** Even if the external model is “fast,” tracing can be dominated by the multiplicative factor $N_{\mathrm{steps}}N_{\mathrm{eval}}$. Therefore, performance work often yields higher returns by reducing field-evaluation cost and by improving batching/occupancy for the RK stages.

### 3.3 Data transfer and serialization

For interactive visualization, the traced polylines must be transferred to the host and serialized for WebSocket streaming. Let $N_{\mathrm{out}}$ be the total number of output points across all lines (sum of per-line polyline lengths). If each point is stored as 3×`float32` for transmission (common for web rendering), the payload size is:
$$
S_{\mathrm{payload}} \approx 3 \, N_{\mathrm{out}} \, 4\ \text{bytes}.
\tag{8}
$$
**Source:** Byte-size arithmetic; included to connect output size to transfer time. The need for polyline output follows from field-line definition Eq. (1) (Tsyganenko, 2002; Dormand & Prince, 1980).

The transfer and serialization time can be modeled as:
$$
t_{\mathrm{IO}} \approx t_{\mathrm{D2H}}(S_{\mathrm{payload}}) + t_{\mathrm{ser}}(S_{\mathrm{payload}}),
\tag{9}
$$
where both terms are approximately linear in payload size for large arrays, but may have fixed overheads for small payloads.

**Expected bottleneck regimes.**
- Small $N_{\mathrm{lines}}$: fixed overheads (kernel launch, Python dispatch, synchronization) dominate.
- Large $N_{\mathrm{lines}}$ with long traces: compute dominates (Eq. (7)).
- Very large $N_{\mathrm{out}}$: D2H transfer and serialization dominate (Eq. (9)), especially if output is not chunked.

---

## 4. Scaling analysis

This section provides scaling laws to predict runtime as a function of workload parameters. These are not substitutes for measurement; they are used to interpret benchmark results and guide optimization.

### 4.1 Scaling with number of field lines and trace points

Let $N_{\mathrm{lines}}$ be the number of lines traced in a batch, and let $\bar N_{\mathrm{steps}}$ be the mean accepted steps per line. The total number of accepted steps is:
$$
N_{\mathrm{steps,tot}} = N_{\mathrm{lines}} \, \bar N_{\mathrm{steps}}.
\tag{10}
$$
**Source:** Definition; the dependence of steps on adaptivity is described by Dormand & Prince (1980) and applied to field lines in `docs/theory/field_line_tracing.md`.

If each accepted step requires $N_{\mathrm{eval}}$ field evaluations, the total number of field evaluations is:
$$
N_{\mathrm{pts}} = N_{\mathrm{steps,tot}} \, N_{\mathrm{eval}}.
\tag{11}
$$
**Source:** Dormand & Prince (1980), RK stage structure; see `docs/theory/field_line_tracing.md` stage equations.

Assuming the field evaluation is batched across all active lines per stage (GPU-friendly), the total trace time scales approximately as:
$$
t_{\mathrm{trace}} \approx N_{\mathrm{steps,tot}} \, N_{\mathrm{eval}} \, t_{\mathrm{pt}} + t_{\mathrm{overhead}}(N_{\mathrm{lines}}),
\tag{12}
$$
where $t_{\mathrm{overhead}}$ includes kernel launches, masking of terminated lines, and any compaction operations.

**GPU occupancy note.** On GPU, $t_{\mathrm{pt}}$ is not constant for very small batches because the device is under-occupied; thus Eq. (12) is most accurate once $N_{\mathrm{lines}}$ is large enough to saturate the GPU.

### 4.2 Scaling with IGRF spherical harmonic order $N$

The number of Gauss coefficients up to degree $N$ is:
$$
N_{\mathrm{coef}} = \sum_{n=1}^{N} (n+1) = \frac{(N+1)(N+2)}{2} - 1.
\tag{13}
$$
**Source:** Counting of $(n,m)$ pairs with $0\le m\le n$; the coefficient structure is defined by the IGRF spherical harmonic expansion (Alken et al., 2021), Eq. (3).

If the internal field evaluation performs $O(1)$ work per coefficient per point (multiplication by $\cos(m\phi)$, $\sin(m\phi)$, and $\bar P_n^m$), then:
$$
t_{\mathrm{int}}(N) \propto N_{\mathrm{coef}} \sim O(N^2).
\tag{14}
$$
**Source:** Complexity implied by the double sum in Eq. (3) (Alken et al., 2021). The exact constant depends on normalization and recurrence strategy (see `docs/theory/igrf.md`).

Combining Eq. (6) and Eq. (14), the per-point cost scales as:
$$
t_{\mathrm{pt}}(N) \approx c_0 + c_1 N^2,
\tag{15}
$$
where $c_0$ captures external-field and fixed overhead, and $c_1$ captures the per-coefficient internal-field cost.  
**Source:** Derived from Eq. (6) and Eq. (14); internal-field definition from Alken et al. (2021), external-field context from Tsyganenko (1995; 2005).

### 4.3 Scaling with external model complexity

Tsyganenko models are sums of current-system basis fields with parameter-dependent amplitudes (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). If the implementation evaluates $K$ modules (ring current, tail, FAC, magnetopause shielding, IMF penetration, etc.), then:
$$
t_{\mathrm{ext}} \approx \sum_{k=1}^{K} t_k,
\tag{16}
$$
where $t_k$ is the per-point cost of module $k$.  
**Source:** Model decomposition described in Tsyganenko (1995) and summarized in `docs/theory/tsyganenko_models.md`.

In practice, $K$ is fixed for a chosen model (e.g., T96 vs TS04), so external complexity affects constant factors rather than asymptotic scaling with $N_{\mathrm{lines}}$ or $N$.

### 4.4 Scaling with output polyline length

Let $\bar N_{\mathrm{out}}$ be the mean number of stored polyline points per line (which may be equal to $\bar N_{\mathrm{steps}}$ or a decimated version). Then:
$$
N_{\mathrm{out}} = N_{\mathrm{lines}} \, \bar N_{\mathrm{out}}.
\tag{17}
$$
**Source:** Definition; polyline output is a discretization of the curve defined by Eq. (1) (Tsyganenko, 2002; Dormand & Prince, 1980).

The payload size (Eq. (8)) and IO time (Eq. (9)) therefore scale linearly with $N_{\mathrm{lines}}$ and $\bar N_{\mathrm{out}}$:
$$
t_{\mathrm{IO}} \sim O(N_{\mathrm{lines}} \, \bar N_{\mathrm{out}}).
\tag{18}
$$

---

## 5. CPU vs GPU expected crossover point

### 5.1 Conceptual model

Let $t_{\mathrm{CPU}}(N_{\mathrm{pts}})$ and $t_{\mathrm{GPU}}(N_{\mathrm{pts}})$ be the time to evaluate the field at $N_{\mathrm{pts}}$ points (Scope A). A common performance model is:
$$
t_{\mathrm{CPU}}(N_{\mathrm{pts}}) \approx a_{\mathrm{CPU}} + b_{\mathrm{CPU}} N_{\mathrm{pts}},
\tag{19}
$$
$$
t_{\mathrm{GPU}}(N_{\mathrm{pts}}) \approx a_{\mathrm{GPU}} + b_{\mathrm{GPU}} N_{\mathrm{pts}} + t_{\mathrm{H2D}}(N_{\mathrm{pts}}) + t_{\mathrm{D2H}}(N_{\mathrm{pts}}),
\tag{20}
$$
where:
- $a_{\mathrm{CPU}}$ is Python/dispatch overhead on CPU,
- $a_{\mathrm{GPU}}$ is GPU launch + synchronization overhead,
- $b_{\mathrm{CPU}}$ and $b_{\mathrm{GPU}}$ are per-point slopes,
- transfer terms depend on whether inputs/outputs cross the host-device boundary.

**Source:** Standard linear throughput model; the need for repeated field evaluation is implied by Eq. (2) (Tsyganenko, 1995; Alken et al., 2021) and by RK staging in tracing (Dormand & Prince, 1980).

The crossover point $N_{\mathrm{pts}}^\star$ is the smallest $N_{\mathrm{pts}}$ such that $t_{\mathrm{GPU}}(N_{\mathrm{pts}}) < t_{\mathrm{CPU}}(N_{\mathrm{pts}})$.

### 5.2 Practical expectations for this repository

Given the repository’s constraints (PyTorch, `float64`, and potentially CPU-side Legendre recurrences for IGRF as suggested in `AGENT.md`), the GPU advantage is expected to appear when:
1. $N_{\mathrm{pts}}$ is large enough to amortize $a_{\mathrm{GPU}}$ and any transfers, and
2. the computation is sufficiently vectorized (large contiguous tensors, minimal Python loops).

For tracing (Scope B), the effective $N_{\mathrm{pts}}$ is $N_{\mathrm{lines}}\bar N_{\mathrm{steps}}N_{\mathrm{eval}}$ (Eq. (11)), which is typically large. Therefore, even if field evaluation alone has a moderate crossover, tracing workloads usually favor GPU earlier—provided the implementation batches stages across lines.

### 5.3 Crossover table template (to be filled by measurements)

| Workload | CPU time (ms) | GPU time (ms) | Notes |
|---|---:|---:|---|
| Field eval, $N_{\mathrm{pts}}=10^3$ | [TO BE FILLED] | [TO BE FILLED] | Include transfers? |
| Field eval, $N_{\mathrm{pts}}=10^5$ | [TO BE FILLED] | [TO BE FILLED] | Saturation regime |
| Trace, $N_{\mathrm{lines}}=256$ | [TO BE FILLED] | [TO BE FILLED] | Fixed tolerances |
| Trace, $N_{\mathrm{lines}}=2048$ | [TO BE FILLED] | [TO BE FILLED] | Interactive target |

**Validation note.** When filling this table, record whether outputs are kept on device (for subsequent GPU rendering) or transferred to host (for WebSocket). The latter can dominate (Eq. (9)).

---

## 6. Memory budget (GPU VRAM usage estimates)

### 6.1 Memory components

A typical tracing workload stores:
1. Seed positions: $N_{\mathrm{lines}}\times 3$.
2. Current tip positions for active lines: $N_{\mathrm{lines}}\times 3$.
3. RK stage buffers: multiple arrays of size $N_{\mathrm{lines}}\times 3$ (number depends on integrator implementation; RK45 has multiple stages per step; Dormand & Prince, 1980).
4. Field vectors $\mathbf{B}$ at stage points: $N_{\mathrm{lines}}\times 3$ per stage (may be reused).
5. Per-line step size, error estimates, and active masks: $N_{\mathrm{lines}}$.
6. Output polyline storage: $N_{\mathrm{out}}\times 3$ (if stored densely on device before transfer).

Let $\beta$ be bytes per scalar (8 for `float64`, 4 for `float32`). If positions and intermediate computations are `float64` (repository policy), then $\beta=8$ for most arrays.

### 6.2 Closed-form estimate

Define:
- $C_{\mathrm{state}}$: number of `float64` 3-vectors stored per line for integrator state and stages (implementation-dependent),
- $C_{\mathrm{scalar}}$: number of `float64` scalars stored per line (step size, error, etc.),
- $N_{\mathrm{out}}$: total output points stored on device (if applicable).

Then an approximate VRAM footprint is:
$$
M_{\mathrm{VRAM}} \approx
\beta \left[
(3 C_{\mathrm{state}}) N_{\mathrm{lines}} + C_{\mathrm{scalar}} N_{\mathrm{lines}} + 3 N_{\mathrm{out}}
\right]
+ M_{\mathrm{model}},
\tag{21}
$$
where $M_{\mathrm{model}}$ includes:
- IGRF coefficient arrays up to degree $N$ (Alken et al., 2021),
- Tsyganenko model constants and precomputed tables (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005),
- any coordinate transform matrices (Hapgood, 1992; Russell, 1971).

**Source:** Memory accounting derived from the data structures implied by Eq. (1) integration (Dormand & Prince, 1980) and Eq. (3) coefficient storage (Alken et al., 2021).

### 6.3 Typical workload estimates (template)

The following table is intentionally parameterized; fill with actual constants once the tracer implementation is finalized.

| Scenario | $N_{\mathrm{lines}}$ | $\bar N_{\mathrm{out}}$ | $C_{\mathrm{state}}$ | dtype | Estimated $M_{\mathrm{VRAM}}$ |
|---|---:|---:|---:|---|---:|
| Interactive preview | 512 | 500 | [TO BE FILLED] | float64 compute + float32 output | [TO BE FILLED] |
| Research batch | 4096 | 2000 | [TO BE FILLED] | float64 | [TO BE FILLED] |
| Stress test | 16384 | 2000 | [TO BE FILLED] | float64 | [TO BE FILLED] |

**Implementation note (output dtype).** A common strategy is to compute in `float64` but store output polylines in `float32` for visualization, reducing the $3N_{\mathrm{out}}$ term in Eq. (21) by 2×. This is a performance/accuracy trade: the physics is computed in double precision, but the rendered geometry is single precision.

### 6.4 Memory-pressure failure modes

Expected failure modes when $M_{\mathrm{VRAM}}$ approaches device limits:
- allocator fragmentation (many variable-length outputs),
- out-of-memory during peak stage-buffer allocation,
- performance collapse due to implicit paging (if supported) or repeated reallocation.

Mitigations:
- chunking lines into batches,
- preallocating fixed-size buffers,
- storing outputs in a compacted format (prefix sums + packed arrays) rather than per-line Python lists.

---

## 7. Optimization roadmap (what to optimize first)

This roadmap is ordered by expected impact on end-to-end throughput for tracing-heavy workloads.

### 7.1 First priority: maximize batching and minimize Python overhead

Because tracing requires repeated field evaluations (Eq. (12)), the highest leverage is ensuring that each RK stage evaluates $\mathbf{B}$ for all active lines in a single batched tensor operation. Avoid per-line Python loops.

**Rationale.** Kernel launch overhead and Python dispatch overhead are fixed costs that dominate small batches; batching increases arithmetic intensity and GPU occupancy.

### 7.2 Second priority: reduce device↔host transfers and serialization cost

For interactive visualization, output transfer and packing can dominate (Eq. (9)). Strategies:
- keep intermediate results on GPU until the final output,
- decimate polylines (store every $k$th accepted step) for visualization while preserving full-resolution traces for offline analysis,
- compress output (e.g., `float32`, delta encoding) before transfer.

**Physics constraint.** Decimation must not change the traced curve; it only changes the sampling density of the curve defined by Eq. (1) (Tsyganenko, 2002; Dormand & Prince, 1980).

### 7.3 Third priority: optimize field evaluation kernels

Field evaluation is the inner loop (Eq. (12)). Optimize:
- fuse operations to reduce intermediate allocations,
- precompute parameter-dependent constants for Tsyganenko modules once per frame (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005),
- for IGRF, reuse Legendre values across points only when valid (usually not, because $\theta$ varies per point), but ensure the recurrence is efficient (Alken et al., 2021; see `docs/theory/igrf.md`).

### 7.4 Fourth priority: adaptive-step control efficiency

Adaptive RK45 requires error estimation and step-size updates (Dormand & Prince, 1980). On GPU, divergence occurs because different lines accept/reject steps differently. Mitigations:
- group lines by similar step sizes (optional; complexity trade),
- use masks to keep a single batched kernel path,
- cap minimum/maximum step sizes to reduce pathological behavior near boundaries.

### 7.5 Fifth priority: coordinate transforms and magnetopause checks

Coordinate transforms (Hapgood, 1992; Russell, 1971) and magnetopause boundary checks (often Shue et al., 1998 in Tsyganenko contexts) can be nontrivial if done per point with trigonometric functions. Optimize by:
- precomputing rotation matrices per timestamp,
- using vectorized trig operations,
- minimizing branching in boundary checks.

**Cross-reference.** Magnetopause parameterization details are documented in `docs/theory/tsyganenko_models.md` (Shue et al., 1998; Tsyganenko, 1995).

---

## 8. Benchmark commands and expected output format

### 8.1 Repository benchmark entry points

This repository specifies that benchmarks live under `bench/` (see `AGENT.md`). This document does **not** invent benchmark scripts or CLI flags. Instead, it defines the expected command patterns and output schema that benchmark scripts in `bench/` should implement.

**Assumption (explicit).** There exists (or will exist) at least one benchmark runner in `bench/` that can be invoked via Python (e.g., `python -m bench.<name>`). If the repository uses a different mechanism (e.g., `pytest-benchmark`), adapt the commands below to that mechanism while preserving the output schema.

### 8.2 Command patterns (to be implemented by `bench/`)

**Field evaluation benchmark (Scope A):**
```bash
python -m bench.field_eval \
  --backend cpu \
  --model t96 \
  --igrf-degree 13 \
  --n-points 100000 \
  --warmup 10 \
  --runs 30 \
  --dtype float64 \
  --output-json bench_out/field_eval_cpu.json
```

```bash
python -m bench.field_eval \
  --backend gpu \
  --model t96 \
  --igrf-degree 13 \
  --n-points 100000 \
  --warmup 10 \
  --runs 30 \
  --dtype float64 \
  --output-json bench_out/field_eval_gpu.json
```

**Tracing benchmark (Scope B):**
```bash
python -m bench.trace \
  --backend gpu \
  --model t96 \
  --igrf-degree 13 \
  --n-lines 2048 \
  --seed-grid equatorial \
  --r-min 1.0 \
  --r-max 30.0 \
  --atol 1e-6 \
  --rtol 1e-6 \
  --warmup 10 \
  --runs 30 \
  --output-json bench_out/trace_gpu.json
```

**End-to-end benchmark (Scope C):**
```bash
python -m bench.end_to_end \
  --backend gpu \
  --model t96 \
  --igrf-degree 13 \
  --n-lines 2048 \
  --serialize websocket_float32 \
  --warmup 10 \
  --runs 30 \
  --output-json bench_out/e2e_gpu.json
```

### 8.3 Expected output format (JSON schema)

Benchmarks should emit a JSON object with at least:

```json
{
  "meta": {
    "timestamp_utc": "YYYY-MM-DDTHH:MM:SSZ",
    "git_commit": "abcdef0",
    "host": {
      "os": "...",
      "python": "...",
      "torch": "...",
      "rocm_or_cuda": "...",
      "cpu": "...",
      "gpu": "..."
    }
  },
  "config": {
    "scope": "field_eval|trace|end_to_end",
    "backend": "cpu|gpu",
    "model": "t96|ts04|...",
    "igrf_degree": 13,
    "dtype": "float64",
    "warmup": 10,
    "runs": 30,
    "n_points": 100000,
    "n_lines": 2048,
    "atol": 1e-6,
    "rtol": 1e-6
  },
  "results": {
    "times_s": [0.0123, 0.0121, 0.0124],
    "median_s": 0.0122,
    "mean_s": 0.0123,
    "std_s": 0.0002,
    "throughput_points_per_s": 8200000.0
  },
  "breakdown": {
    "field_s": 0.0100,
    "trace_s": 0.0000,
    "h2d_s": 0.0005,
    "d2h_s": 0.0008,
    "serialize_s": 0.0009
  }
}
```

**Notes.**
- `breakdown` keys are optional but strongly recommended for diagnosing bottlenecks (Section 3).
- `throughput_points_per_s` should be computed as $N_{\mathrm{pts}}/\tilde t$ for Scope A, where $N_{\mathrm{pts}}$ is the number of evaluated points and $\tilde t$ is the median time (Eq. (5) for statistics; Eq. (4) for timing).
- For tracing, report both “lines per second” and “field evals per second” using Eq. (11).

### 8.4 Benchmark result tables (placeholders)

**Field evaluation throughput (Scope A).**

| Backend | Model | $N$ (IGRF degree) | $N_{\mathrm{pts}}$ | Median time (ms) | Throughput (Mpts/s) |
|---|---|---:|---:|---:|---:|
| CPU | T96 | 13 | $10^5$ | [TO BE FILLED] | [TO BE FILLED] |
| GPU | T96 | 13 | $10^5$ | [TO BE FILLED] | [TO BE FILLED] |

**Tracing throughput (Scope B).**

| Backend | Model | $N_{\mathrm{lines}}$ | $\bar N_{\mathrm{steps}}$ | Median time (ms) | Lines/s |
|---|---|---:|---:|---:|---:|
| CPU | T96 | 512 | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] |
| GPU | T96 | 2048 | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] |

**End-to-end frame time (Scope C).**

| Backend | $N_{\mathrm{lines}}$ | Payload (MB) | Median frame time (ms) | FPS |
|---|---:|---:|---:|---:|
| GPU | 2048 | [TO BE FILLED] | [TO BE FILLED] | [TO BE FILLED] |

---

## 9. Validation (how to verify performance claims)

This document’s performance model is validated by running the benchmark suite and checking that measured scaling matches the predicted trends:

1. **Linear scaling with $N_{\mathrm{pts}}$** in Scope A once overheads are amortized (Eq. (19)–(20)).
2. **Approximately linear scaling with $N_{\mathrm{lines}}$** in Scope B at fixed tolerances, until GPU saturation or IO bottlenecks (Eq. (12)).
3. **Quadratic scaling with IGRF degree $N$** for internal-field-dominated workloads (Eq. (14)–(15)), consistent with the coefficient count in Eq. (13) (Alken et al., 2021).
4. **IO scaling with output size** (Eq. (18)) by varying decimation or maximum steps.

**Procedure.**
- Run the benchmark commands in Section 8 for multiple values of:
  - $N_{\mathrm{pts}}\in\{10^3,10^4,10^5,10^6\}$,
  - $N_{\mathrm{lines}}\in\{128,512,2048,8192\}$,
  - $N\in\{8,13\}$ (or other supported degrees).
- Plot median time vs parameter on log-log axes and fit slopes.
- Confirm slopes are consistent with Eq. (12), Eq. (15), and Eq. (18).

**Correctness guardrail.** Performance benchmarks must not silently change numerical results. Any optimization that changes dtype, tolerance, or termination logic must be accompanied by correctness checks against the theory/verification documents (see `docs/verification/` and the tracer theory in `docs/theory/field_line_tracing.md`). The physical definitions of GSM and tilt (Russell, 1971; Hapgood, 1992) must remain unchanged.

---

## 10. Limitations and interpretation guidance

1. **Empirical model validity vs performance.** Faster evaluation does not extend the physical validity range of the Tsyganenko models. Users must interpret results within the model’s intended parameter ranges (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
2. **Adaptive tracing variability.** $\bar N_{\mathrm{steps}}$ can vary strongly with seed location and driving conditions; performance numbers must report the seed distribution and parameters (Section 2.4).
3. **Hardware dependence.** GPU performance depends on VRAM bandwidth, compute capability, and driver stack. Always report the environment metadata (Section 8.3).
4. **Synchronization artifacts.** Wall-clock timing can be distorted by synchronization placement. Use consistent timing scopes and explicit synchronization (Section 2.2).

---

## 11. Bibliography

- Alken, P., Thébault, E., Beggan, C. D., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (IGRF definition and coefficients; see Eq. (3).)
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26. (RK45/DOPRI5 stages and adaptive control; see Eq. (1), Eq. (7)–(12) in tracer theory.)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717. (Coordinate transforms used to define GSM and related frames.)
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (GSM definition and dipole tilt conventions.)
- Shue, J.-H., Chao, J. K., Fu, H. C., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Magnetopause parameterization commonly used with Tsyganenko models; relevant to boundary checks and shielding contexts.)
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (Tail current sheet concepts; informs external-field complexity.)
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (T96 model decomposition and parameterization; see Eq. (2).)
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (TS04 storm-time model; external-field complexity and parameter dependence.)
