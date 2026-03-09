# Performance and Benchmarking White Paper (Implementation)

**Scope.** This document specifies a reproducible benchmarking methodology and a performance model for the GPU-accelerated Tsyganenko-class magnetospheric field simulation implemented in this repository. The focus is on *implementation-facing* performance questions: what is timed, where bottlenecks arise, how runtime scales with problem size, when GPU acceleration should dominate CPU execution, and how to budget GPU memory for typical workloads.

**Audience.** Graduate-level space physics researchers and engineers who need to (i) interpret benchmark results, (ii) design experiments that scale to large ensembles of field lines, and (iii) understand the performance implications of model choices (e.g., IGRF spherical harmonic truncation order, tracer tolerances).

**Repository context.** High-level system goals and architecture are defined in [`project_spec.md`](../../project_spec.md). The numerical structure of field-line tracing is described in [Field Line Tracing (Theory)](../theory/field_line_tracing.md). The internal field evaluation theory is described in [IGRF Theory](../theory/igrf.md), and the external field structure is described in [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md). Verification reports for performance-critical modules are expected in `docs/verification/` (see links below).

**Assumptions (explicit).**
1. The GPU backend is PyTorch with ROCm/CUDA support, and the CPU backend is NumPy; this follows the repository’s GPU strategy in [`project_spec.md`](../../project_spec.md).
2. All physics computations use **GSM** as the primary frame (Russell, 1971; Hapgood, 1992), with internal IGRF naturally evaluated in GEO and rotated as needed (Alken et al., 2021; Hapgood, 1992). This matters for performance because coordinate transforms can be a nontrivial fraction of runtime.
3. Magnetic field vectors are in **nT**, positions in **$R_E$**, and angles are in **radians** internally (project conventions in [`project_spec.md`](../../project_spec.md)).
4. This document provides *performance models and measurement protocol*; actual timing numbers depend on hardware and must be filled by running `bench/` scripts. Tables may include placeholders marked **[TO BE FILLED]** as permitted by the task request.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $N_{\mathrm{lines}}$ | – | Number of field lines traced in a batch |
| $N_{\mathrm{steps}}$ | – | Number of accepted integration steps per line (may vary per line for adaptive RK) |
| $N_{\mathrm{eval}}$ | – | Number of magnetic-field evaluations per accepted step (method-dependent; e.g., RK45 uses multiple stages) |
| $N_{\mathrm{pts}}$ | – | Number of points at which $\mathbf{B}$ is evaluated in a benchmark (for “field evaluation” microbenchmarks) |
| $N$ | – | IGRF maximum spherical harmonic degree (Alken et al., 2021) |
| $M$ | – | IGRF maximum order (typically $M=N$) (Alken et al., 2021) |
| $\mathbf{r}$ | $R_E$ | Position in GSM Cartesian coordinates unless stated otherwise (Russell, 1971; Hapgood, 1992) |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field at $\mathbf{r}$ (internal + external) |
| $t_{\mathrm{wall}}$ | s | Wall-clock time measured by the benchmark harness |
| $t_{\mathrm{kernel}}$ | s | Device-side execution time (GPU kernels / GPU ops), excluding host overhead |
| $t_{\mathrm{H2D}}$ | s | Host-to-device transfer time |
| $t_{\mathrm{D2H}}$ | s | Device-to-host transfer time |
| $S_{\mathrm{bytes}}$ | bytes | Total bytes transferred between host and device for a benchmark |
| $B_{\mathrm{w}}$ | bytes/s | Effective bandwidth (measured) |
| $F_{\mathrm{peak}}$ | FLOP/s | Peak floating-point throughput (hardware-dependent) |
| $\epsilon$ | – | Tracer error tolerance parameter(s) (see [Field Line Tracing (Theory)](../theory/field_line_tracing.md)) |

### 1.2 Timing decomposition (what we measure)

We decompose end-to-end runtime into:
- **Compute**: field evaluation and tracer integration arithmetic.
- **Control**: adaptive step-size logic, masking of active lines, termination checks.
- **Transfers**: CPU↔GPU copies and synchronization.
- **Serialization**: packing results for API/WebSocket output (if included in a benchmark).

This decomposition is used throughout Sections 2–7.

---

## 2. Benchmark methodology

### 2.1 Benchmark types and what is timed

We define three benchmark classes, each with a distinct purpose:

**(A) Field evaluation microbenchmark.** Measures throughput of $\mathbf{B}(\mathbf{r})$ evaluation for a large array of points:
- Input: $\{\mathbf{r}_i\}_{i=1}^{N_{\mathrm{pts}}}$ in GSM, plus model parameters (solar wind, Dst, tilt).
- Output: $\{\mathbf{B}(\mathbf{r}_i)\}$ in nT.
- Timed region: the call that computes $\mathbf{B}$ for all points, optionally including coordinate transforms if the internal field is evaluated in GEO and rotated to GSM (Hapgood, 1992; Alken et al., 2021).
- Excludes: random point generation and file I/O (coefficients, parameters) unless explicitly stated.

**(B) Tracer benchmark (compute-only).** Measures the field-line tracer integration loop:
- Input: seed points $\{\mathbf{r}_{0,k}\}_{k=1}^{N_{\mathrm{lines}}}$.
- Output: polyline samples per line (positions), plus termination flags.
- Timed region: the integration loop including all field evaluations and termination checks.
- Excludes: conversion to renderable geometry and network serialization.

**(C) End-to-end “frame” benchmark.** Measures a realistic pipeline segment:
- Input: seeds + model parameters.
- Output: packed arrays ready for the web client.
- Timed region: tracer + any postprocessing + serialization.
- Includes: device-to-host transfer if the server sends CPU arrays over WebSocket.

These benchmark types correspond to the architecture described in [`project_spec.md`](../../project_spec.md).

### 2.2 Warm-up, run counts, and statistical reporting

GPU timing is sensitive to one-time costs (kernel compilation, memory allocator initialization, cache warming). Therefore:

1. **Warm-up runs.** Perform $N_{\mathrm{warm}}$ warm-up iterations that are not recorded:
   - Recommended: $N_{\mathrm{warm}}=10$ for microbenchmarks and $N_{\mathrm{warm}}=3$ for end-to-end runs.
   - Rationale: amortize PyTorch graph setup, kernel selection, and memory pool initialization (implementation detail; PyTorch/ROCm behavior).

2. **Measured runs.** Perform $N_{\mathrm{run}}$ measured iterations:
   - Recommended: $N_{\mathrm{run}}=30$ for microbenchmarks and $N_{\mathrm{run}}=10$ for end-to-end runs.

3. **Statistics.** Report:
   - median $t_{\mathrm{wall}}$,
   - interquartile range (IQR),
   - minimum and maximum,
   - and (optionally) mean ± standard deviation if distributions are unimodal.

4. **Synchronization.** For GPU timing, ensure correct synchronization:
   - Use a device synchronize before starting and after ending the timed region to avoid measuring asynchronous launch overhead as “compute”.
   - In PyTorch this typically means `torch.cuda.synchronize()` (or the ROCm equivalent exposed through the same API).

### 2.3 Timing instrumentation: wall-clock vs device time

We distinguish:
- **Wall-clock time** $t_{\mathrm{wall}}$: measured with a high-resolution host timer around the timed region.
- **Device time** $t_{\mathrm{kernel}}$: measured using GPU events if available.

For reproducibility, the benchmark output must state which timing mode is used. If only $t_{\mathrm{wall}}$ is available, the benchmark must explicitly state that it includes launch overhead and synchronization.

### 2.4 Fixed inputs and determinism

To make comparisons meaningful:
- Use fixed seed points and fixed model parameters across runs.
- If random sampling is used (e.g., random points for microbenchmarks), fix the RNG seed and report it.
- Use `float64` consistently (repository policy) to avoid performance comparisons being confounded by dtype changes.

### 2.5 Benchmark environment metadata

Each benchmark run must record:
- GPU model and driver/runtime (ROCm/CUDA version),
- CPU model,
- PyTorch version,
- OS and kernel,
- dtype (`float64` expected),
- backend selection (CPU/NumPy vs GPU/PyTorch),
- and problem size parameters ($N_{\mathrm{pts}}$, $N_{\mathrm{lines}}$, $N_{\mathrm{steps}}$ summary).

This metadata is essential for interpreting results and for cross-machine comparisons.

---

## 3. Expected bottlenecks (implementation-level)

This section enumerates bottlenecks that are expected from the mathematical structure of the models and the tracer, and from the CPU↔GPU execution model.

### 3.1 Field evaluation per point

A single evaluation of $\mathbf{B}(\mathbf{r})$ typically includes:
1. **Internal field** $\mathbf{B}_{\mathrm{IGRF}}$ (Alken et al., 2021; see [IGRF Theory](../theory/igrf.md)).
2. **External field** $\mathbf{B}_{\mathrm{ext}}$ from a Tsyganenko model (e.g., T96; Tsyganenko, 1995; see [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md)).
3. **Coordinate transforms** between GEO and GSM (Hapgood, 1992; Russell, 1971) if internal and external fields are evaluated in different frames.

For performance, the dominant cost depends on implementation:
- If IGRF evaluation uses associated Legendre recurrences computed on CPU (as described as a common strategy in [`project_spec.md`](../../project_spec.md)), then **CPU-side sequential recurrence** can become a bottleneck for large $N_{\mathrm{pts}}$ even if the final summation is on GPU.
- If the external model uses many basis fields and nonlinear scalings (Tsyganenko, 1995), the external evaluation can dominate arithmetic intensity.

**Practical implication.** Microbenchmarks should separately time:
- internal-only,
- external-only,
- and combined internal+external,
to identify which module dominates.

### 3.2 Trace integration steps (RK45 stage count and adaptivity)

The tracer integrates the field-line ODE described in [Field Line Tracing (Theory)](../theory/field_line_tracing.md), which uses an adaptive RK45 method (Dormand & Prince, 1980; see that theory doc for the numerical method context). For performance modeling we only need the structural fact:

- Each accepted step requires multiple evaluations of $\mathbf{B}$ at intermediate stage points.
- Adaptive control introduces branching: some lines accept a step, others reject and retry with smaller step size; some lines terminate early.

Therefore, the tracer bottlenecks are:
1. **Field evaluation throughput** at the active line tips.
2. **Masking/compaction overhead**: maintaining a set of “active” lines on GPU without excessive scatter/gather.
3. **Divergence**: different lines taking different numbers of steps due to topology (closed vs open) and local field gradients.

A useful performance proxy is the total number of field evaluations:
$$
N_{\mathrm{B}} \equiv \sum_{k=1}^{N_{\mathrm{lines}}} N_{\mathrm{eval},k},
\tag{1}
$$
where $N_{\mathrm{eval},k}$ is the number of $\mathbf{B}$ evaluations performed for line $k$ (including rejected steps).  
**Source:** Dormand & Prince (1980), embedded RK methods require multiple RHS evaluations per step; applied to field-line tracing as described in [Field Line Tracing (Theory)](../theory/field_line_tracing.md).

Equation (1) is a bookkeeping identity used for performance accounting; it is not a physics equation.

### 3.3 Data transfer and synchronization

Even if compute is fast, end-to-end performance can be dominated by:
- transferring seed points to GPU ($t_{\mathrm{H2D}}$),
- transferring traced polylines back to CPU ($t_{\mathrm{D2H}}$),
- and synchronization barriers inserted for timing or for CPU-side postprocessing.

If the web server sends results to a browser, the pipeline may require CPU-resident arrays for serialization. In that case, $t_{\mathrm{D2H}}$ is unavoidable unless the serialization path is GPU-aware (not assumed here).

A simple transfer-time model is:
$$
t_{\mathrm{Xfer}} \approx \frac{S_{\mathrm{bytes}}}{B_{\mathrm{w}}},
\tag{2}
$$
where $S_{\mathrm{bytes}}$ is the transferred byte count and $B_{\mathrm{w}}$ is the effective bandwidth.  
**Source:** Standard bandwidth model; included here as an implementation performance model (no physics source). For context on system architecture and data flow, see [`project_spec.md`](../../project_spec.md).

---

## 4. Scaling analysis

We provide scaling laws that guide benchmark design and help interpret results. These are *expected* scalings; actual scaling depends on kernel fusion, memory layout, and backend.

### 4.1 Field evaluation scaling with number of points

Let $t_{\mathrm{B}}(N_{\mathrm{pts}})$ be the time to evaluate $\mathbf{B}$ at $N_{\mathrm{pts}}$ points in a single batch. A common model is:
$$
t_{\mathrm{B}}(N_{\mathrm{pts}}) \approx t_0 + \frac{N_{\mathrm{pts}}}{\Theta_{\mathrm{B}}},
\tag{3}
$$
where:
- $t_0$ is a fixed overhead (launch, setup, synchronization),
- $\Theta_{\mathrm{B}}$ is the steady-state throughput in points/s.

**Source:** Generic throughput model for batched kernels; included as an implementation performance model. For the physics content of $\mathbf{B}$, see [IGRF Theory](../theory/igrf.md) and [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md).

On CPU, $t_0$ is small but $\Theta_{\mathrm{B}}$ is lower; on GPU, $t_0$ can be larger but $\Theta_{\mathrm{B}}$ can be much higher.

### 4.2 Tracer scaling with number of lines and steps

Let $t_{\mathrm{trace}}$ be the time to trace $N_{\mathrm{lines}}$ lines. If we assume a batched tracer that evaluates $\mathbf{B}$ for all active lines at once, then a first-order model is:
$$
t_{\mathrm{trace}} \approx t_{\mathrm{setup}} + \sum_{n=1}^{N_{\mathrm{iter}}} t_{\mathrm{step}}(N_{\mathrm{active}}^{(n)}),
\tag{4}
$$
where:
- $N_{\mathrm{iter}}$ is the number of global integration iterations executed by the batched algorithm,
- $N_{\mathrm{active}}^{(n)}$ is the number of lines still active at iteration $n$,
- $t_{\mathrm{step}}(\cdot)$ includes the RK stage evaluations and control logic.

**Source:** Dormand & Prince (1980) for the multi-stage structure of RK methods; applied to field-line tracing as described in [Field Line Tracing (Theory)](../theory/field_line_tracing.md).

If we approximate $N_{\mathrm{active}}^{(n)} \approx N_{\mathrm{lines}}$ for most of the run (worst case: many long lines), and each accepted step uses $N_{\mathrm{eval}}$ field evaluations, then:
$$
t_{\mathrm{trace}} \approx t_{\mathrm{setup}} + N_{\mathrm{lines}}\,N_{\mathrm{steps}}\,N_{\mathrm{eval}} \cdot t_{\mathrm{B,pt}},
\tag{5}
$$
where $t_{\mathrm{B,pt}}$ is the amortized time per point for $\mathbf{B}$ evaluation in the batched regime.  
**Source:** Dormand & Prince (1980) for $N_{\mathrm{eval}}$ concept; performance accounting model.

Equation (5) highlights why field evaluation throughput is the primary lever for tracer performance.

### 4.3 Scaling with IGRF spherical harmonic degree/order

The IGRF internal field uses a truncated spherical harmonic expansion up to degree $N$ (Alken et al., 2021; see [IGRF Theory](../theory/igrf.md)). The number of $(n,m)$ terms is:
$$
N_{\mathrm{terms}} = \sum_{n=1}^{N} (n+1) = \frac{N(N+3)}{2}.
\tag{6}
$$
**Source:** Alken et al. (2021) define truncation by degree/order; Eq. (6) is the standard count of coefficients for $m=0,\dots,n$.

If the implementation performs a direct summation over all terms per point, then internal-field compute scales as:
$$
t_{\mathrm{IGRF}}(N_{\mathrm{pts}},N) \propto N_{\mathrm{pts}} \, N_{\mathrm{terms}} \sim N_{\mathrm{pts}}\,N^2.
\tag{7}
$$
**Source:** Alken et al. (2021) for the series structure; Eq. (7) is a computational complexity statement derived from Eq. (6).

**Implementation note.** Many implementations compute associated Legendre functions via recurrence (Winch et al., 2005; Alken et al., 2021). The recurrence cost also scales with $N^2$ per point, but with different constants and memory access patterns. If the recurrence is computed on CPU and the summation on GPU (as suggested as a possible strategy in [`project_spec.md`](../../project_spec.md)), then the CPU recurrence can become the limiting factor for large $N_{\mathrm{pts}}$.

### 4.4 Scaling with coordinate transforms

Coordinate transforms (GEO↔GSM) depend on time and Earth orientation (Hapgood, 1992; Russell, 1971). For a batch of points, applying a $3\times 3$ rotation is $O(N_{\mathrm{pts}})$ and typically memory-bandwidth bound:
$$
t_{\mathrm{rot}}(N_{\mathrm{pts}}) \approx t_{0,\mathrm{rot}} + c_{\mathrm{rot}}\,N_{\mathrm{pts}}.
\tag{8}
$$
**Source:** Hapgood (1992) for the existence/necessity of time-dependent rotations; Eq. (8) is a standard linear scaling model for batched matrix-vector products.

---

## 5. CPU vs GPU expected crossover point

### 5.1 Crossover model

Let $t_{\mathrm{CPU}}(N_{\mathrm{pts}})$ and $t_{\mathrm{GPU}}(N_{\mathrm{pts}})$ be the times for a field evaluation microbenchmark. Using the throughput model (Eq. (3)):
$$
t_{\mathrm{CPU}}(N_{\mathrm{pts}}) \approx t_{0,\mathrm{CPU}} + \frac{N_{\mathrm{pts}}}{\Theta_{\mathrm{CPU}}},
\qquad
t_{\mathrm{GPU}}(N_{\mathrm{pts}}) \approx t_{0,\mathrm{GPU}} + \frac{N_{\mathrm{pts}}}{\Theta_{\mathrm{GPU}}}.
\tag{9}
$$
**Source:** Generic throughput model; included as an implementation performance model.

The crossover point $N_{\mathrm{pts}}^\star$ where GPU becomes faster satisfies $t_{\mathrm{CPU}}(N_{\mathrm{pts}}^\star)=t_{\mathrm{GPU}}(N_{\mathrm{pts}}^\star)$:
$$
N_{\mathrm{pts}}^\star \approx \frac{t_{0,\mathrm{GPU}}-t_{0,\mathrm{CPU}}}{\frac{1}{\Theta_{\mathrm{CPU}}}-\frac{1}{\Theta_{\mathrm{GPU}}}}.
\tag{10}
$$
**Source:** Algebraic solution of Eq. (9); implementation performance model.

### 5.2 Practical expectations for this repository

Qualitatively:
- For small $N_{\mathrm{pts}}$ (tens to hundreds), GPU overhead $t_{0,\mathrm{GPU}}$ can dominate, so CPU may be faster.
- For large $N_{\mathrm{pts}}$ (thousands to millions), GPU throughput $\Theta_{\mathrm{GPU}}$ should dominate, especially when $\mathbf{B}$ evaluation is vectorized and avoids Python loops.

For tracing:
- GPU crossover typically occurs at smaller $N_{\mathrm{lines}}$ than for microbenchmarks because each line requires many field evaluations (Eq. (5)), increasing arithmetic intensity and amortizing overhead.

**Important limitation.** If any part of the pipeline forces frequent CPU↔GPU transfers inside the integration loop (e.g., CPU-side adaptive logic per step), the crossover point shifts upward dramatically. The tracer should keep the integration loop on-device as much as possible (see Section 7).

---

## 6. Memory budget (GPU VRAM usage estimates)

This section provides VRAM budgeting formulas for typical workloads. These are estimates; actual usage depends on tensor layout, padding, and framework allocator behavior.

### 6.1 Core arrays for batched tracing

Assume we trace $N_{\mathrm{lines}}$ lines and store up to $N_{\mathrm{max}}$ points per line (fixed allocation). Let dtype be float64 (8 bytes). Then:

- Positions array $\mathbf{R}$ of shape $[N_{\mathrm{lines}}, N_{\mathrm{max}}, 3]$:
$$
S_{\mathbf{R}} = N_{\mathrm{lines}}\,N_{\mathrm{max}}\,3 \cdot 8 \ \text{bytes}.
\tag{11}
$$

- Optional field array $\mathbf{B}$ of same shape (if stored):
$$
S_{\mathbf{B}} = N_{\mathrm{lines}}\,N_{\mathrm{max}}\,3 \cdot 8 \ \text{bytes}.
\tag{12}
$$

- Active mask / status arrays (int32 or bool), negligible compared to positions for large $N_{\mathrm{max}}$:
$$
S_{\mathrm{mask}} \approx N_{\mathrm{lines}} \cdot 4 \ \text{bytes}.
\tag{13}
$$

**Source:** Memory accounting identities; dtype policy from [`project_spec.md`](../../project_spec.md).

If the tracer stores only positions and termination metadata, the dominant term is $S_{\mathbf{R}}$.

### 6.2 Example VRAM estimates (placeholders for typical workloads)

The following table is a *planning tool*; fill with actual chosen $N_{\mathrm{max}}$ and whether $\mathbf{B}$ is stored.

| Workload | $N_{\mathrm{lines}}$ | $N_{\mathrm{max}}$ | Stored arrays | Estimated VRAM (GiB) |
|---|---:|---:|---|---:|
| Interactive preview | 2,048 | 1,024 | $\mathbf{R}$ only | [TO BE FILLED] |
| Research batch | 16,384 | 2,048 | $\mathbf{R}$ only | [TO BE FILLED] |
| High-res + store $\mathbf{B}$ | 8,192 | 4,096 | $\mathbf{R}$ + $\mathbf{B}$ | [TO BE FILLED] |

To compute the “$\mathbf{R}$ only” estimate, use Eq. (11) and convert bytes to GiB ($1\,\mathrm{GiB}=2^{30}$ bytes). If storing $\mathbf{B}$, add Eq. (12).

### 6.3 Additional memory consumers

Beyond tracer state, VRAM is used by:
- IGRF coefficient tensors (size depends on $N$; small compared to tracer arrays for large $N_{\mathrm{lines}}N_{\mathrm{max}}$),
- intermediate RK stage arrays (multiple $[N_{\mathrm{active}},3]$ tensors),
- coordinate transform matrices (tiny),
- PyTorch allocator fragmentation and caching.

**Rule of thumb.** Budget at least 1.3× the theoretical minimum from Eqs. (11)–(12) to account for intermediate tensors and allocator overhead.

---

## 7. Optimization roadmap (what to optimize first)

This roadmap is ordered by expected impact on end-to-end runtime for large ensembles.

### 7.1 First priority: reduce $\mathbf{B}$ evaluation cost per point

Because tracer runtime scales with the number of field evaluations (Eq. (5)), the highest leverage is improving $\Theta_{\mathrm{B}}$ in Eq. (3).

Actions:
1. **Fuse operations**: avoid multiple passes over the same arrays (e.g., compute internal+external in one batched function when possible).
2. **Avoid Python loops**: ensure all per-point operations are vectorized tensor ops.
3. **Minimize coordinate transforms**: if possible, evaluate both internal and external fields in a common frame with a single transform per point batch (Hapgood, 1992; Russell, 1971).
4. **Chunking strategy**: for very large $N_{\mathrm{pts}}$, process in chunks sized to saturate GPU without exceeding VRAM (see Section 6).

### 7.2 Second priority: keep the tracer loop on-device

Adaptive RK methods (Dormand & Prince, 1980) can be implemented with device-side masking and step-size updates. Performance pitfalls include:
- transferring active tips to CPU each step,
- CPU-side termination checks,
- or per-line Python control flow.

Actions:
1. **Device-side masks**: maintain an “active” boolean mask and update it on GPU.
2. **Avoid per-step D2H**: only transfer results at the end of tracing (or at coarse intervals for streaming).
3. **Batch termination checks**: compute $r=\|\mathbf{r}\|$ and compare to $r_{\min}, r_{\max}$ in a vectorized way (see [Field Line Tracing (Theory)](../theory/field_line_tracing.md) for termination concepts).

### 7.3 Third priority: reduce memory traffic and storage

Storing full polylines at high resolution can dominate VRAM and D2H transfer time (Eq. (2)).

Actions:
1. **Store positions only** unless $\mathbf{B}$ is required for analysis.
2. **Downsample for visualization**: keep a high-res trace internally but transmit a decimated polyline to the browser.
3. **Use float32 for visualization payloads** (only at the final serialization step) while keeping compute in float64 (repository policy).

### 7.4 Fourth priority: optimize IGRF evaluation strategy

IGRF evaluation scales roughly as $O(N^2)$ in degree (Eq. (7)) (Alken et al., 2021). If IGRF becomes a bottleneck:
1. Consider precomputing Legendre functions for repeated $\theta$ values (if the workload has structured grids).
2. Consider separating “physics accuracy” runs (full $N$) from “interactive” runs (reduced $N$), with explicit documentation of the truncation choice (Alken et al., 2021; see [IGRF Theory](../theory/igrf.md)).

**Caution.** Any truncation or approximation must be validated against IAGA synthetic values (Alken et al., 2021) and documented in the relevant verification report.

---

## 8. Benchmark commands and expected output format

### 8.1 Repository benchmark entry points

This repository reserves `bench/` for performance benchmarks (see `AGENT.md`). The exact scripts may vary; therefore this section specifies the *expected interface* and output format rather than inventing filenames.

**Assumption.** At least one benchmark script exists or will exist under `bench/` that can run:
- field evaluation microbenchmarks,
- tracer benchmarks,
- and end-to-end benchmarks.

If such scripts are not yet present, they should be added in a separate task (outside the scope of this documentation-only change).

### 8.2 Standard command pattern

Benchmarks should be runnable as:

```bash
python -m bench.<benchmark_module> --backend {cpu,gpu} \
  --n_pts 1000000 \
  --n_lines 4096 --n_max 2048 \
  --warmup 10 --runs 30 \
  --dtype float64 \
  --output_json artifacts/bench/<name>.json
```

and/or via a Makefile target if provided:

```bash
make bench FIELD=trace BACKEND=gpu N_LINES=4096 N_MAX=2048 RUNS=10
```

**Note.** The repository may not currently provide these exact entry points; the intent is to standardize future benchmark tooling.

### 8.3 Expected output schema (JSON)

Benchmarks should emit a JSON object with at least:

```json
{
  "name": "trace_gpu",
  "timestamp_utc": "2026-03-09T12:34:56Z",
  "backend": "gpu",
  "dtype": "float64",
  "problem": {
    "n_pts": 1000000,
    "n_lines": 4096,
    "n_max": 2048
  },
  "timing_seconds": {
    "warmup_runs": 10,
    "measured_runs": 30,
    "wall_times": [0.123, 0.121, 0.120],
    "median": 0.121,
    "iqr": 0.003
  },
  "transfers_bytes": {
    "h2d": 98304,
    "d2h": 100663296
  },
  "environment": {
    "os": "...",
    "python": "...",
    "torch": "...",
    "gpu": "...",
    "rocm_or_cuda": "..."
  }
}
```

This schema supports:
- plotting scaling curves,
- computing crossover points (Section 5),
- and tracking regressions over time.

### 8.4 Expected human-readable summary

In addition to JSON, benchmarks should print a concise summary:

```
BENCH trace (gpu, float64)
N_lines=4096  N_max=2048
warmup=3  runs=10
median_wall=0.121 s  iqr=0.003 s
H2D=0.1 MB  D2H=96.0 MB
```

---

## 9. Validation

This document is validated by ensuring that:
1. The benchmark harness follows the warm-up and run-count protocol in Section 2.
2. Output includes environment metadata and timing distributions (not just a single number).
3. Scaling curves produced from benchmark outputs are consistent with the qualitative models in Section 4:
   - linear scaling with $N_{\mathrm{pts}}$ at large sizes (Eq. (3)),
   - approximately linear scaling with $N_{\mathrm{lines}}$ when $N_{\mathrm{steps}}$ is fixed (Eq. (5)),
   - and approximately quadratic scaling with IGRF degree $N$ if internal evaluation is not otherwise optimized (Eq. (7)) (Alken et al., 2021).

For physics correctness validation of the underlying field models and tracer (distinct from performance validation), see:
- [IGRF Theory](../theory/igrf.md) and its verification report: [Verification](../verification/igrf_verification.md) (forthcoming).
- [Field Line Tracing (Theory)](../theory/field_line_tracing.md) and its verification report: [Verification](../verification/field_line_tracing_verification.md) (forthcoming).
- [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md) and its verification report: [Verification](../verification/t96_verification.md) (forthcoming).

---

## 10. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (IGRF definition and truncation by degree/order; see [IGRF Theory](../theory/igrf.md).)
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge-Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26. (Multi-stage RK structure underlying tracer cost model; see [Field Line Tracing (Theory)](../theory/field_line_tracing.md).)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717. (Time-dependent coordinate transforms; impacts performance via rotation costs.)
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (Definition of GSM and related frames.)
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Magnetopause parameterization used in Tsyganenko-class pipelines; relevant for termination/boundary checks in end-to-end workloads.)
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (Tail current structure context; informs external field evaluation complexity.)
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (T96 external field structure; see [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md).)
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (Later Tsyganenko model context; informs expected external evaluation complexity.)

---

## Related Documents

**References (cross-links used in this document):**
- [`project_spec.md`](../../project_spec.md)
- [IGRF Theory](../theory/igrf.md)
- [Field Line Tracing (Theory)](../theory/field_line_tracing.md)
- [Tsyganenko Models (T96) Theory](../theory/tsyganenko_models.md)
- [Verification: IGRF](../verification/igrf_verification.md) (forthcoming)
- [Verification: Field Line Tracing](../verification/field_line_tracing_verification.md) (forthcoming)
- [Verification: T96](../verification/t96_verification.md) (forthcoming)

**Documents that depend on this document (expected):**
- `docs/impl/tracer.md` (forthcoming) — should reference Sections 3–7 for performance guidance.
- `docs/impl/igrf.md` (forthcoming) — should reference Section 4.3 for $N$-scaling and Section 7.4 for optimization priorities.
- `docs/verification/performance_regression.md` (forthcoming) — should use Section 2 and Section 8 as the benchmark protocol and output schema.
