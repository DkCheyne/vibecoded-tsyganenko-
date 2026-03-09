# GPU Architecture for Tsyganenko-Class Magnetospheric Field Evaluation (Implementation White Paper)

**Scope.** This implementation white paper describes the GPU execution architecture used in this repository to accelerate evaluation of Tsyganenko-class magnetospheric magnetic field models and associated workflows (e.g., field-line tracing). The focus is on *engineering design choices* that preserve scientific correctness (double precision, reproducibility, and CPU fallback) while achieving high throughput for large batches of evaluation points.

**Audience.** Graduate-level space physics researchers and engineers who need to understand (i) why GPU acceleration is appropriate for magnetospheric field evaluation, (ii) how ROCm/HIP changes the usual CUDA-centric assumptions, and (iii) how the repository’s backend abstraction enables portable CPU/GPU execution.

**Coordinate and unit policy.** Unless explicitly stated, vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in tables). This document is implementation-oriented; for the physics and mathematical definitions of the field models, see the theory documents linked below.

**Repository context.**
- High-level system context: [`project_spec.md`](../../project_spec.md)
- Internal field theory: [IGRF Theory](../theory/igrf.md)
- External field theory: [Tsyganenko Models](../theory/tsyganenko_models.md)
- Field-line tracing theory: [Field Line Tracing](../theory/field_line_tracing.md)
- Corresponding verification report: [Verification](../verification/gpu_architecture_verification.md) (forthcoming)
- Related implementation docs: [IGRF Implementation](./igrf.md) (forthcoming), [Tracer Implementation](./tracer.md) (forthcoming)

**Assumptions (explicit).**
1. The primary performance bottleneck is repeated evaluation of $\mathbf{B}(\mathbf{r})$ at many points $\mathbf{r}_i$ (e.g., for dense grids, Monte Carlo sampling, or batched field-line tracing), rather than single-point latency (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
2. The GPU path uses **PyTorch** tensors with `dtype=float64` to preserve scientific accuracy; mixed precision is not used for production results unless explicitly enabled and validated (Alken et al., 2021).
3. The target platform is **AMD ROCm** under **WSL2**, so CUDA-only libraries (e.g., CuPy CUDA kernels) are not assumed to be available (AMD ROCm documentation; PyTorch ROCm documentation).
4. Sequential recurrences (e.g., associated Legendre recursion in IGRF) are treated as CPU-side precomputation unless and until a numerically stable GPU recurrence is implemented and verified (Alken et al., 2021; see [IGRF Theory](../theory/igrf.md)).

---

## 1. Overview: why GPU acceleration for magnetospheric field evaluation

### 1.1 Computational structure of Tsyganenko-class evaluation

A typical magnetospheric simulation step requires evaluating the total field
$$
\mathbf{B}(\mathbf{r}) = \mathbf{B}_{\mathrm{int}}(\mathbf{r}) + \mathbf{B}_{\mathrm{ext}}(\mathbf{r}; \mathbf{p}),
\tag{1}
$$
where $\mathbf{r}=(x,y,z)$ is position in GSM (units $R_E$), $\mathbf{B}$ is in nT, $\mathbf{B}_{\mathrm{int}}$ is the internal field (IGRF; Alken et al., 2021), and $\mathbf{B}_{\mathrm{ext}}$ is an external empirical model (e.g., T96; Tsyganenko, 1995) parameterized by solar wind / geomagnetic inputs $\mathbf{p}$ (e.g., $P_{\mathrm{dyn}}$, IMF $B_y$, IMF $B_z$, Dst, dipole tilt $\psi$).  
**Source:** Tsyganenko (1995), model decomposition; Tsyganenko & Sitnov (2005), external model usage; Alken et al. (2021), internal field definition.

In many workflows, Eq. (1) is evaluated for a large set of points $\{\mathbf{r}_i\}_{i=1}^N$:
- **Visualization grids** (e.g., vector field sampling for streamlines),
- **Field-line tracing** (each RK stage requires evaluating $\mathbf{B}$ at many active line tips; see [Field Line Tracing](../theory/field_line_tracing.md)),
- **Parameter scans** (varying $\mathbf{p}$ across time or ensembles).

The key observation is that, for fixed model parameters $\mathbf{p}$, the mapping
$$
\mathbf{r}_i \mapsto \mathbf{B}(\mathbf{r}_i)
\tag{2}
$$
is *embarrassingly parallel* across $i$ (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).  
**Source:** Tsyganenko (1995), empirical model evaluation as pointwise function; Tsyganenko & Sitnov (2005), repeated evaluation in storm-time modeling.

### 1.2 GPU suitability: throughput over many points

Modern GPUs are optimized for high-throughput execution of the same arithmetic pattern over large arrays. For magnetospheric field evaluation, the dominant operations are:
- element-wise arithmetic (polynomials, exponentials, trigonometric functions),
- vector norms and normalizations,
- reductions over basis terms (e.g., summing contributions from multiple current systems or spherical harmonic degrees).

These map naturally to tensor operations. The GPU advantage becomes pronounced when $N$ is large enough that:
1. kernel launch overhead is amortized, and
2. memory transfers are minimized by keeping intermediate arrays on device.

This repository therefore targets the regime where $N \gtrsim 10^4$ points per call (see §7), which is typical for dense sampling or batched tracing.

### 1.3 Scientific constraints: accuracy and reproducibility

Empirical magnetospheric models are used for quantitative comparisons (e.g., footpoint mapping, topology classification, and validation against reference implementations). For internal field evaluation, IGRF is a spherical harmonic model whose coefficients are published in nT and whose evaluation is sensitive to numerical stability (Alken et al., 2021). For external models, the published Fortran implementations are the de facto reference (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

Accordingly, the GPU architecture is designed around:
- **float64 everywhere** (device and host),
- deterministic CPU fallback for debugging and verification,
- chunking to avoid out-of-memory failures without silently changing results.

---

## 2. Hardware target: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2

### 2.1 Target environment and implications

The primary development and deployment target is:
- **GPU:** AMD Radeon RX 9070 XT
- **Driver/runtime:** ROCm 7.2
- **OS:** WSL2 Ubuntu 24.04 (host Windows)

This environment has two major implications for scientific GPU computing:

1. **CUDA is not the native runtime.** AMD GPUs use the HIP programming model and ROCm runtime. CUDA-specific libraries and custom `.cu` kernels are not portable without translation layers and are not assumed available (AMD ROCm documentation).

2. **PyTorch provides a stable abstraction.** PyTorch’s ROCm builds expose the familiar `torch.cuda` API even when the underlying runtime is HIP/ROCm (PyTorch ROCm documentation). This allows a single code path to run on AMD (ROCm) and NVIDIA (CUDA) with minimal conditional logic.

### 2.2 WSL2 considerations (engineering constraints)

WSL2 introduces practical constraints that influence architecture:
- GPU access is mediated through the WSL2 GPU paravirtualization stack; device enumeration and driver compatibility must be validated in the environment (AMD ROCm documentation).
- File I/O and inter-process communication can be slower across Windows/WSL boundaries; therefore, the compute pipeline should avoid frequent small transfers and should prefer batched operations.
- Debugging tools differ from native Linux; thus, a robust CPU fallback is essential for correctness debugging.

This document does not prescribe installation steps; it specifies the *software architecture* that remains valid once ROCm is functional.

---

## 3. PyTorch as GPU backend: why not CUDA/CuPy, and how `torch.cuda` maps to HIP

### 3.1 Why PyTorch (ROCm) is the primary backend

The repository’s GPU strategy prioritizes PyTorch tensor operations for three reasons:

1. **Portability across AMD and NVIDIA.** PyTorch supports both CUDA and ROCm builds. The same tensor code (broadcasting, reductions, element-wise ops) typically runs unchanged (PyTorch ROCm documentation).

2. **Mature float64 support.** Scientific magnetospheric modeling requires double precision for stable evaluation and for matching reference implementations (Alken et al., 2021). PyTorch supports `torch.float64` on GPU, subject to hardware capability and performance tradeoffs (PyTorch documentation).

3. **Integration with Python ecosystem.** PyTorch tensors interoperate with NumPy for CPU-side preprocessing and with Python control flow for chunking and dispatch.

### 3.2 Why not CUDA-only approaches (and why CuPy is optional at best)

Many GPU scientific Python stacks assume NVIDIA CUDA:
- custom CUDA kernels (`.cu`),
- CuPy arrays with CUDA backend,
- Numba CUDA.

On AMD ROCm, these are either unavailable or require specialized builds and may not support the full feature set. In particular, CuPy is historically CUDA-centric; ROCm support exists in some configurations but is not assumed stable or present in this repository’s baseline environment (AMD ROCm documentation; CuPy documentation—if used, it must be treated as optional).

Therefore:
- **CUDA kernels are not used** as a primary strategy.
- **CuPy is not required** and should not be a hard dependency for core functionality.

### 3.3 How `torch.cuda` behaves on ROCm (HIP mapping)

PyTorch uses the `torch.cuda` namespace for GPU devices even on ROCm builds. In practice:
- `torch.cuda.is_available()` returns `True` when a ROCm GPU is available and PyTorch is built with ROCm support.
- `torch.device("cuda")` selects the ROCm GPU device.
- Kernel execution is implemented via HIP under the hood (PyTorch ROCm documentation; AMD ROCm documentation).

**Engineering implication.** Code should not branch on “CUDA vs ROCm” for most tensor operations. Instead, it should:
- select `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`,
- ensure `dtype=torch.float64`,
- avoid CUDA-specific extensions.

---

## 4. Backend abstraction pattern: `xp` dispatch and automatic CPU fallback

### 4.1 Motivation: one codebase, multiple execution backends

A recurring requirement in scientific computing is to run the same algorithm:
- on CPU for correctness debugging and CI,
- on GPU for performance,
- possibly on different GPU vendors.

To support this, the repository adopts a backend abstraction pattern inspired by the reference GPU_IGRF project mentioned in `AGENT.md`. The core idea is to write array code against an abstract module `xp` that provides NumPy-like functions:
- `xp.asarray`, `xp.sin`, `xp.cos`, `xp.sqrt`, `xp.sum`, etc.

Then, `xp` can be bound to:
- `numpy` for CPU,
- `torch` (with tensor wrappers) for GPU,
- optionally `cupy` where available.

### 4.2 Dispatch rule: choose the best available backend, but never fail silently

The backend selection policy is:

1. If the user explicitly requests a backend (e.g., `"torch"`), attempt to use it.
2. If the requested backend is unavailable (e.g., torch not installed, or GPU not available), **fall back to NumPy** and emit a clear warning or log message.
3. If no backend is requested, choose:
   - torch GPU if available,
   - else NumPy CPU.

This ensures that scientific workflows remain runnable in CPU-only environments (e.g., CI) while enabling GPU acceleration when present.

### 4.3 `xp` pattern: what it is and what it is not

The `xp` pattern is effective for:
- element-wise operations,
- broadcasting,
- reductions,
- simple linear algebra.

It is **not** a universal abstraction for:
- Python-side control flow that depends on array values,
- operations requiring specialized kernels not present in all backends,
- recursive algorithms with data-dependent branching.

For those, the architecture uses a hybrid CPU→GPU pipeline (see §5).

### 4.4 Minimal interface contract for `xp`

To keep the abstraction maintainable, the `xp` interface should be minimal and explicit. A typical contract includes:

- Array creation and conversion:
  - `xp.asarray(x, dtype=...)`
  - `xp.zeros(shape, dtype=...)`
- Math:
  - `xp.sin`, `xp.cos`, `xp.sqrt`, `xp.exp`
- Reductions:
  - `xp.sum(x, axis=...)`
- Shape ops:
  - `xp.stack`, `xp.concatenate`
- Device transfer (backend-specific):
  - for torch: `.to(device)` and `.cpu().numpy()`.

**Assumption.** The repository already contains (or will contain) a backend module implementing this pattern, consistent with the GPU_IGRF reference described in `AGENT.md`. If the exact module path differs, the pseudocode in §8 must be adapted to the actual codebase.

---

## 5. CPU→GPU→CPU pipeline: what stays on CPU vs what goes to GPU

### 5.1 Principle: keep sequential recurrences on CPU, parallel summations on GPU

Many geomagnetic field computations have a mixed structure:
- a **sequential** recurrence that builds basis functions (e.g., associated Legendre functions in IGRF),
- a **parallel** evaluation that combines basis functions with coefficients across many points.

For IGRF, the scalar potential is (see [IGRF Theory](../theory/igrf.md)):
$$
V(r,\theta,\phi,t)
=
a\sum_{n=1}^{N}\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[g_n^m(t)\cos(m\phi)+h_n^m(t)\sin(m\phi)\right]\,
\bar P_n^m(\cos\theta),
\tag{3}
$$
and the field is $\mathbf{B}=-\nabla V$ (Alken et al., 2021, Eq. (2); Winch et al., 2005, Eq. set for spherical harmonic potential).  
**Source:** Alken et al. (2021), IGRF definition; Winch et al. (2005), spherical harmonic evaluation.

The associated Legendre functions $\bar P_n^m(\cos\theta)$ are typically computed via recurrence relations that depend on lower degrees/orders (Winch et al., 2005; see [IGRF Theory](../theory/igrf.md)). This recurrence is sequential in $(n,m)$ and can be numerically delicate.

**Architecture decision.**
- Compute $\bar P_n^m$ and $\partial_\theta \bar P_n^m$ on CPU (NumPy) for a batch of $\theta$ values.
- Transfer the resulting arrays to GPU (torch) for the large parallel summations over $n,m$ and over points.

This matches the “sequential on CPU, parallel on GPU” rule stated in `AGENT.md`.

### 5.2 What goes to GPU: batched evaluation over many points

For external models (e.g., T96), the evaluation is typically a sum of basis fields and shielding terms (Tsyganenko, 1995; see [Tsyganenko Models](../theory/tsyganenko_models.md)). While the exact basis functions are model-specific, the computational pattern is again:
- compute intermediate scalars/vectors per point,
- combine them linearly with parameter-dependent amplitudes,
- sum contributions.

This is well-suited to GPU tensor operations over an input tensor of shape `[N, 3]` for positions.

### 5.3 What returns to CPU: final results and optional diagnostics

The pipeline returns results to CPU when:
- the caller is CPU-only (NumPy arrays),
- results must be serialized (e.g., to send to a web client),
- verification compares against CPU reference values.

However, for chained GPU workflows (e.g., field-line tracing), it is preferable to keep $\mathbf{B}$ on GPU to avoid repeated transfers. The architecture therefore distinguishes:
- **evaluation API** that can return either torch tensors or NumPy arrays,
- **internal kernels** that operate on torch tensors on device.

### 5.4 Transfer minimization: amortize CPU↔GPU copies

Let $X \in \mathbb{R}^{N\times 3}$ be the position array in GSM ($R_E$). Let $B \in \mathbb{R}^{N\times 3}$ be the output field in nT. A naive pipeline might:
1. transfer $X$ to GPU,
2. compute partial results,
3. transfer partial results back to CPU,
4. continue.

This is inefficient. Instead, the architecture aims for:
- one transfer of inputs to GPU per chunk,
- all heavy arithmetic on GPU,
- one transfer of outputs back to CPU per chunk (if needed).

This is particularly important under WSL2 where transfer overhead can be nontrivial.

---

## 6. Memory management: chunking large inputs and float64 everywhere

### 6.1 Why chunking is required

GPU memory is finite, and double precision doubles memory footprint relative to float32. For a batch of $N$ points, storing:
- positions: $3N$ float64,
- outputs: $3N$ float64,
- intermediate arrays: often multiple tensors of size $N$ or $N\times K$,

can exceed device memory for large $N$.

Therefore, the architecture uses **chunking**: split the input points into chunks of size $N_c$ and process each chunk independently.

### 6.2 Default chunk size: 100k points

The default chunk size is specified as:
- $N_c = 100{,}000$ points per chunk.

This value is a pragmatic compromise:
- large enough to amortize overhead and saturate GPU,
- small enough to fit in memory with float64 intermediates for typical model implementations.

**Important limitation.** The optimal chunk size depends on:
- the number and size of intermediate tensors,
- GPU memory capacity,
- ROCm allocator behavior,
- whether other processes share the GPU.

Therefore, the chunk size should be configurable via a function argument or environment variable.

### 6.3 Dtype policy: float64 end-to-end

All scientific computations in this repository use float64:
- CPU arrays: `numpy.float64`,
- GPU tensors: `torch.float64`.

This is motivated by:
- IGRF coefficient magnitudes and cancellation behavior in spherical harmonic sums (Alken et al., 2021; Winch et al., 2005),
- the need to match reference implementations for verification,
- stability of field-line tracing when normalizing $\mathbf{B}$ (see [Field Line Tracing](../theory/field_line_tracing.md)).

**Performance note.** float64 is slower than float32 on many consumer GPUs. The architecture accepts this cost for correctness. If a float32 “preview mode” is later added, it must be explicitly labeled and validated against float64 outputs.

### 6.4 Memory reuse and allocator behavior

PyTorch uses a caching allocator on GPU. Engineering implications:
- repeated allocations of large tensors can fragment memory and increase peak usage,
- reusing buffers (where possible) can improve stability.

In practice, the simplest robust approach is:
- chunk inputs,
- keep intermediate tensors within the chunk scope,
- allow PyTorch to reuse cached blocks across chunks.

If memory pressure is observed, explicit `torch.cuda.empty_cache()` can be used sparingly for debugging, but it is not a performance strategy (PyTorch documentation).

---

## 7. Performance expectations: speedup over NumPy for $N > 10^4$ points

### 7.1 Throughput model: when GPU wins

Let $T_{\mathrm{cpu}}(N)$ be CPU time for $N$ points and $T_{\mathrm{gpu}}(N)$ be GPU time. A simplified model is:
$$
T_{\mathrm{gpu}}(N) \approx T_{\mathrm{H2D}}(N) + T_{\mathrm{kernel}}(N) + T_{\mathrm{D2H}}(N),
\tag{4}
$$
where $T_{\mathrm{H2D}}$ and $T_{\mathrm{D2H}}$ are host↔device transfer times and $T_{\mathrm{kernel}}$ is device compute time.  
**Source:** General GPU performance decomposition as used in scientific GPU computing; PyTorch documentation discusses host-device transfers and asynchronous execution (PyTorch documentation).

For small $N$, transfer and launch overhead dominate, so CPU can be faster. For large $N$, $T_{\mathrm{kernel}}(N)$ scales well and GPU wins.

### 7.2 Expected crossover around $N \sim 10^4$

Based on typical tensor workloads (element-wise + reductions) and the overhead of Python dispatch and transfers, a reasonable expectation is:
- **GPU speedup becomes significant for $N \gtrsim 10^4$ points**,
- for $N \lesssim 10^3$, CPU may be comparable or faster.

This document does not claim a specific numeric speedup factor because it depends on:
- the exact model implementation (number of basis terms, use of trig/exp),
- chunk size,
- ROCm version and driver,
- WSL2 overhead.

Instead, the repository should provide benchmarks in `bench/` that measure:
- wall-clock time vs $N$,
- CPU vs GPU,
- float64 only.

### 7.3 Performance-critical engineering practices

To approach the expected speedups:
1. **Vectorize over points.** Avoid Python loops over $i$; use tensor operations.
2. **Minimize transfers.** Keep data on GPU across chained operations when possible.
3. **Chunk large inputs.** Prevent OOM and reduce allocator churn.
4. **Avoid scalar `.item()` calls in loops.** These synchronize GPU and destroy performance.
5. **Prefer fused operations where possible.** PyTorch may fuse some patterns; explicit fusion is backend-dependent.

---

## 8. Code examples: backend dispatch and chunked evaluation (pseudocode)

**Important constraint.** This section uses *pseudocode* that references **expected** module paths consistent with repository conventions (`src/igrf/`, `src/tsyganenko/`, etc.). If the exact paths differ in the current repository state, adapt the imports accordingly. This document does not invent APIs; it illustrates the architectural pattern described in `AGENT.md`.

### 8.1 Backend selection and `xp` dispatch (pattern)

```python
# PSEUDOCODE — adapt module paths to actual repository structure.

from src.backend import get_xp, get_device  # expected pattern (see AGENT.md)

xp = get_xp(prefer="torch")  # returns numpy-like module
device = get_device(prefer="cuda")  # torch.device("cuda") if available else "cpu"

# Create arrays in a backend-agnostic way
x = xp.asarray(x_cpu, dtype=xp.float64)  # numpy array or torch tensor
```

**Design intent.**
- `get_xp()` returns an object that behaves like NumPy for the subset of operations used.
- If torch is selected and GPU is available, `xp.asarray` returns a `torch.Tensor` on GPU.
- If torch is unavailable, it returns a NumPy array and the computation proceeds on CPU.

### 8.2 Chunking wrapper for large point clouds

```python
# PSEUDOCODE — chunking wrapper

def eval_field_chunked(field_fn, positions_cpu, chunk_size=100_000):
    """
    positions_cpu: numpy.ndarray of shape [N, 3], dtype float64, GSM in Re
    returns: numpy.ndarray of shape [N, 3], dtype float64, nT
    """
    import numpy as np

    N = positions_cpu.shape[0]
    out = np.empty((N, 3), dtype=np.float64)

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        out[i0:i1] = field_fn(positions_cpu[i0:i1])  # field_fn may use GPU internally

    return out
```

**Engineering note.** The chunking loop is on CPU, but each chunk can be evaluated on GPU. This keeps the GPU kernels large while bounding memory usage.

### 8.3 CPU→GPU→CPU pipeline for IGRF-like evaluation

The IGRF evaluation involves computing associated Legendre functions $\bar P_n^m(\cos\theta)$ and their derivatives (see [IGRF Theory](../theory/igrf.md)). The recurrence is sequential in $(n,m)$ (Winch et al., 2005), so we compute it on CPU and transfer the resulting arrays to GPU for the summation.

```python
# PSEUDOCODE — IGRF hybrid evaluation

import numpy as np
import torch

from src.igrf.legendre import legendre_schmidt_cpu  # expected: CPU recurrence
from src.igrf.coeffs import load_igrf_coeffs        # expected: coefficient loader
from src.igrf.core_torch import igrf_sum_gpu        # expected: GPU summation kernel

def igrf_field(positions_gsm_re, time_decimal_year, chunk_size=100_000):
    """
    positions_gsm_re: np.ndarray [N,3] in GSM, Re
    returns: np.ndarray [N,3] in GSM, nT
    """
    # 1) Transform GSM->GEO on CPU (coordinate transforms documented elsewhere)
    #    See Hapgood (1992) and Russell (1971) for frame definitions.
    positions_geo_re = gsm_to_geo_cpu(positions_gsm_re, time_decimal_year)  # expected

    # 2) Convert to spherical (r, theta, phi) on CPU
    r, theta, phi = cart_to_sph_cpu(positions_geo_re)  # expected

    # 3) CPU recurrence for Legendre functions (sequential in degree/order)
    P, dP = legendre_schmidt_cpu(theta)  # arrays shaped for later summation

    # 4) Load/interpolate Gauss coefficients on CPU
    g, h = load_igrf_coeffs(time_decimal_year)  # float64 arrays

    # 5) Transfer to GPU and perform parallel summation over points and (n,m)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B_geo = igrf_sum_gpu(r, theta, phi, P, dP, g, h, device=device)  # torch tensor [N,3]

    # 6) Transfer back and rotate GEO->GSM on CPU
    B_geo_cpu = B_geo.detach().cpu().numpy()
    B_gsm = geo_to_gsm_cpu(B_geo_cpu, time_decimal_year)  # expected

    return B_gsm
```

**Why this split is scientifically motivated.**
- The Legendre recurrence is sensitive and benefits from CPU-side control and debugging (Alken et al., 2021; Winch et al., 2005).
- The summation over many points is the throughput bottleneck and is GPU-friendly.

### 8.4 External model evaluation as pure tensor code (preferred)

For external models like T96, the evaluation is typically a composition of algebraic expressions and basis-field sums (Tsyganenko, 1995). These can often be implemented as pure tensor code without sequential recurrences.

```python
# PSEUDOCODE — external model evaluation on GPU

import torch

from src.tsyganenko.t96 import t96_field_torch  # expected: torch implementation

def t96_field(positions_gsm_re, params, chunk_size=100_000):
    """
    positions_gsm_re: np.ndarray [N,3], float64
    params: dataclass-like container with Pdyn, ByIMF, BzIMF, Dst, psi (radians)
    returns: np.ndarray [N,3], float64
    """
    import numpy as np

    N = positions_gsm_re.shape[0]
    out = np.empty((N, 3), dtype=np.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)

        x = torch.as_tensor(
            positions_gsm_re[i0:i1],
            dtype=torch.float64,
            device=device,
        )

        B = t96_field_torch(x, params)  # returns torch.Tensor [Nc,3], float64
        out[i0:i1] = B.detach().cpu().numpy()

    return out
```

**Engineering note.** This pattern is the simplest robust approach under ROCm:
- it uses only PyTorch tensor ops,
- it avoids custom kernels,
- it supports CPU fallback by selecting `device="cpu"`.

### 8.5 Total field composition and keeping data on GPU for tracing

For field-line tracing, repeated evaluation of $\mathbf{B}$ is required at RK stages (Dormand & Prince, 1980; see [Field Line Tracing](../theory/field_line_tracing.md)). To avoid CPU↔GPU transfers at every stage, the tracer should call a field function that accepts and returns torch tensors on device:

```python
# PSEUDOCODE — GPU-resident field function for tracer

def total_field_torch(positions_gsm_re_torch, time_decimal_year, params):
    """
    positions_gsm_re_torch: torch.Tensor [N,3] on GPU, float64
    returns: torch.Tensor [N,3] on GPU, float64
    """
    B_int = igrf_field_torch(positions_gsm_re_torch, time_decimal_year)  # expected GPU path
    B_ext = t96_field_torch(positions_gsm_re_torch, params)
    return B_int + B_ext
```

**Limitation.** If the IGRF implementation requires CPU-side Legendre recurrence, then `igrf_field_torch` may not be fully GPU-resident. In that case, the tracer may:
- use a dipole approximation for interactive tracing (with explicit labeling), or
- accept the transfer overhead for IGRF until a verified GPU recurrence exists.

This limitation is discussed in §9.

---

## 9. Limitations and engineering risks (scientific and platform)

### 9.1 float64 performance on consumer AMD GPUs

Double precision throughput on consumer GPUs can be substantially lower than float32. This is a known tradeoff. The architecture prioritizes correctness and verification parity over raw speed. If performance is insufficient, options include:
- algorithmic optimization (reduce intermediate allocations, fuse operations),
- caching of slowly varying quantities (e.g., coefficients, transforms),
- optional float32 preview mode with explicit validation.

### 9.2 CPU-side sequential recurrences can become bottlenecks

If the CPU-side Legendre recurrence is computed for every call and for very large $N$, it can become a bottleneck. Mitigations include:
- caching Legendre values for repeated $\theta$ grids (when applicable),
- moving recurrence to GPU only after a numerically stable and verified implementation is available (Alken et al., 2021; Winch et al., 2005).

### 9.3 WSL2 and ROCm maturity

ROCm under WSL2 is improving but can have:
- driver/runtime compatibility issues,
- differences in performance and tooling compared to native Linux.

Therefore, the CPU fallback is not optional; it is part of the correctness and usability story.

---

## 10. Validation

### 10.1 Correctness validation strategy

Validation of the GPU architecture is not a single numeric test; it is a set of invariants and comparisons:

1. **CPU vs GPU parity (float64).** For a representative set of points $\{\mathbf{r}_i\}$ and parameters $\mathbf{p}$, verify:
   $$
   \max_i \|\mathbf{B}_{\mathrm{cpu}}(\mathbf{r}_i) - \mathbf{B}_{\mathrm{gpu}}(\mathbf{r}_i)\| \le \varepsilon,
   \tag{5}
   $$
   where $\varepsilon$ is a tolerance chosen based on expected floating-point differences and the sensitivity of the model.  
   **Source:** General numerical verification practice; model definitions from Tsyganenko (1995) and Alken et al. (2021) determine expected magnitudes.

2. **Chunking invariance.** Verify that changing `chunk_size` does not change results beyond floating-point roundoff:
   $$
   \mathbf{B}^{(N_c=10^5)}(\mathbf{r}_i) \approx \mathbf{B}^{(N_c=10^4)}(\mathbf{r}_i).
   \tag{6}
   $$
   **Source:** Engineering invariant for chunked evaluation; correctness requirement for scientific reproducibility.

3. **Reference dataset comparisons.**
   - For IGRF, compare against IAGA synthetic values (Alken et al., 2021; see [IGRF Theory](../theory/igrf.md) and [Verification](../verification/igrf_verification.md) (forthcoming)).
   - For external models, compare against the canonical Fortran outputs for selected points and parameter sets (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005; see [Tsyganenko Models](../theory/tsyganenko_models.md)).

### 10.2 Performance validation strategy

Performance validation should be done with a benchmark script that:
- sweeps $N$ logarithmically (e.g., $10^2$ to $10^6$),
- measures CPU NumPy time and GPU torch time,
- reports crossover point and speedup.

This benchmark belongs in `bench/` and should be run on the target ROCm/WSL2 environment.

---

## 11. Notation

### 11.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates |
| $N$ | – | Number of evaluation points |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field at $\mathbf{r}$ |
| $\mathbf{B}_{\mathrm{int}}$ | nT | Internal field (IGRF) contribution |
| $\mathbf{B}_{\mathrm{ext}}$ | nT | External field (Tsyganenko-class) contribution |
| $\mathbf{p}$ | – | External model parameter vector (e.g., $P_{\mathrm{dyn}}$, IMF, Dst, $\psi$) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure |
| $B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}$ | nT | IMF components in GSM |
| $\mathrm{Dst}$ | nT | Dst geomagnetic index |
| $\psi$ | rad | Dipole tilt angle (GSM) |
| $N_c$ | – | Chunk size (points per GPU batch) |
| $T_{\mathrm{H2D}}$ | s | Host-to-device transfer time |
| $T_{\mathrm{D2H}}$ | s | Device-to-host transfer time |
| $T_{\mathrm{kernel}}$ | s | GPU kernel execution time (tensor ops) |
| `xp` | – | Backend-dispatched array API (NumPy-like) |

---

## 12. Bibliography

- **Alken, P., et al. (2021).** *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (IGRF definition and evaluation considerations; see [IGRF Theory](../theory/igrf.md).)
- **AMD ROCm Documentation.** ROCm 7.x platform documentation (HIP runtime, WSL2 support, and GPU compute stack). (Cited for platform/runtime constraints.)
- **Dormand, J. R., & Prince, P. J. (1980).** *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26. (Referenced for tracing workload structure; see [Field Line Tracing](../theory/field_line_tracing.md).)
- **Hapgood, M. A. (1992).** *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717. (Coordinate frame policy; GSM usage.)
- **PyTorch ROCm Documentation.** PyTorch build and runtime notes for ROCm (device selection via `torch.cuda`, float64 support, and tensor execution model). (Cited for backend choice and HIP mapping.)
- **Russell, C. T. (1971).** *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (GSM definition and conventions.)
- **Shue, J.-H., et al. (1998).** *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Context for magnetopause usage in Tsyganenko pipelines; see [Tsyganenko Models](../theory/tsyganenko_models.md).)
- **Tsyganenko, N. A. (1989).** *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (Context for tail current modeling; informs external model structure.)
- **Tsyganenko, N. A. (1995).** *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (External model evaluation as pointwise function; motivates parallel evaluation.)
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (External model usage and repeated evaluation in storm-time contexts.)

---

## Related Documents

**This document references:**
- [`project_spec.md`](../../project_spec.md)
- [IGRF Theory](../theory/igrf.md)
- [Tsyganenko Models](../theory/tsyganenko_models.md)
- [Field Line Tracing](../theory/field_line_tracing.md)
- [Verification](../verification/gpu_architecture_verification.md) (forthcoming)
- [IGRF Implementation](./igrf.md) (forthcoming)
- [Tracer Implementation](./tracer.md) (forthcoming)

**Documents that depend on this one (expected):**
- `docs/impl/igrf.md` (forthcoming) — will cite the CPU→GPU split and dtype/chunking policy.
- `docs/impl/t96.md` (forthcoming) — will cite the torch/ROCm backend choice and chunking.
- `docs/impl/tracer.md` (forthcoming) — will cite the “keep tensors on GPU” guidance.
- `docs/verification/gpu_architecture_verification.md` (forthcoming) — will validate CPU/GPU parity and chunk invariance.
- `bench/` benchmark reports (forthcoming) — will quantify the $N\sim 10^4$ crossover behavior on ROCm/WSL2.
