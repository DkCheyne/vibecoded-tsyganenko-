# GPU Architecture and Backend Abstraction for Tsyganenko-Class Magnetospheric Field Evaluation
*(Implementation White Paper — PyTorch/ROCm on AMD GPUs, GSM primary frame)*

**Scope.** This document specifies the GPU execution architecture used in this repository to accelerate evaluation of magnetospheric magnetic field models of the Tsyganenko class (e.g., T96, TS04) together with an internal field model (IGRF). The emphasis is on *implementation decisions* that preserve scientific correctness (double precision, consistent units, GSM frame) while achieving high throughput for large batches of evaluation points and field-line tracing workloads.

**Target audience.** Graduate-level space physics researchers and engineers who need to understand (i) why GPU acceleration is appropriate for this workload, (ii) how the AMD/ROCm stack is used under WSL2, and (iii) how the codebase is structured to support CPU fallback and future backend extensions.

**Coordinate and unit policy.** Unless explicitly stated, vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in tables). This matches the theory documents in `docs/theory/` (see `docs/theory/igrf.md`, `docs/theory/tsyganenko_models.md`, and `docs/theory/field_line_tracing.md`).

**Assumptions (explicit).**
1. The external field models are evaluated in GSM, consistent with Tsyganenko model conventions (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
2. The internal field (IGRF) is naturally defined in an Earth-fixed geocentric frame and is rotated into GSM using standard transforms (Hapgood, 1992; Russell, 1971; Alken et al., 2021).
3. The repository uses **PyTorch** as the primary GPU backend because the target hardware is AMD and the deployment stack is ROCm (AMD ROCm Documentation; PyTorch ROCm Documentation).
4. Double precision (`float64`) is required end-to-end for research-grade reproducibility; performance claims are therefore relative to NumPy `float64` baselines, not `float32`.

---

## 1. Overview: Why GPU acceleration for magnetospheric field evaluation

### 1.1 Computational structure of Tsyganenko-class evaluation

A typical magnetospheric simulation step requires evaluating the total field
$$
\mathbf{B}(\mathbf{r}) = \mathbf{B}_{\mathrm{int}}(\mathbf{r}) + \mathbf{B}_{\mathrm{ext}}(\mathbf{r}; \mathbf{p}),
\tag{1}
$$
where $\mathbf{r}=(x,y,z)$ is the position in GSM (units $R_E$), $\mathbf{B}$ is in nT, and $\mathbf{p}$ denotes solar-wind and geomagnetic driving parameters (e.g., $P_{\mathrm{dyn}}$, IMF $B_y$, $B_z$, Dst, dipole tilt $\psi$).  
**Source:** Tsyganenko (1995), model decomposition; Tsyganenko & Sitnov (2005), storm-time parameterization; Alken et al. (2021), internal field definition.

In interactive visualization and field-line tracing, Eq. (1) is evaluated at *many* points:
- For a grid evaluation (e.g., a 3D volume or a 2D slice), $N \sim 10^5$–$10^7$ points is common.
- For field-line tracing, each line requires repeated evaluations along an integration path; if $N_{\text{lines}}$ lines are traced with $N_{\text{steps}}$ steps each, the total number of evaluations is approximately $N \approx N_{\text{lines}} N_{\text{steps}}$ (Dormand & Prince, 1980; see also `docs/theory/field_line_tracing.md`).

The key observation is that **each point evaluation is independent** given fixed parameters $\mathbf{p}$. This yields an embarrassingly parallel workload well-suited to GPU execution.

### 1.2 Arithmetic intensity and GPU suitability

Let $N$ be the number of evaluation points. For many Tsyganenko and IGRF computations, the per-point work consists of:
- coordinate transforms (matrix-vector products),
- evaluation of basis functions (trigonometric, rational, exponential terms),
- linear combinations of basis fields,
- reductions over harmonic degree/order (IGRF) or over basis terms (T96/TS04).

This is dominated by element-wise operations and small reductions, which map efficiently to GPU tensor kernels when batched. The GPU advantage emerges when:
1. The batch size $N$ is large enough to amortize CPU↔GPU transfer overhead.
2. The computation is expressed as vectorized tensor operations rather than Python loops.

The repository therefore adopts a **batch-first** design: all public evaluation APIs accept arrays/tensors of shape `[N, 3]` for positions and return `[N, 3]` for $\mathbf{B}$.

### 1.3 Scientific constraints that shape the GPU design

The GPU architecture is constrained by scientific requirements:

- **GSM primary frame.** External models are defined in GSM (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). Transformations from GEO/GSE/SM must follow canonical definitions (Hapgood, 1992; Russell, 1971). This implies that coordinate transforms are part of the compute pipeline and must be consistent across CPU and GPU paths.

- **Double precision.** Many magnetospheric applications are sensitive to small differences in $\mathbf{B}$, especially when integrated over many steps (field-line tracing) or when comparing to reference implementations. The repository policy is `float64` everywhere, including on GPU. This is consistent with the IGRF formulation and typical reference implementations (Alken et al., 2021).

- **No fabricated coefficients.** Model coefficients (IGRF Gauss coefficients; Tsyganenko basis constants) must be loaded from authoritative sources rather than inlined (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). This affects GPU design because coefficients must be staged into GPU memory in a controlled way.

---

## 2. Hardware target: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2

### 2.1 Target platform and why it matters

The target execution environment is:

- **GPU:** AMD Radeon RX 9070 XT  
- **Driver/runtime:** ROCm 7.2  
- **OS:** WSL2 Ubuntu 24.04 (host Windows)  

This combination strongly influences backend choices. In particular, raw CUDA kernels and NVIDIA-specific tooling are not portable to AMD. ROCm provides a HIP-based runtime and libraries that PyTorch can target (AMD ROCm Documentation; PyTorch ROCm Documentation).

### 2.2 ROCm execution model (HIP) and PyTorch integration

ROCm’s GPU programming model is HIP (Heterogeneous-Compute Interface for Portability). PyTorch’s “CUDA” device API is used as a *front-end* even on ROCm builds; internally, PyTorch maps many CUDA-like calls to HIP equivalents when compiled for ROCm (PyTorch ROCm Documentation; AMD ROCm Documentation).

This has two practical consequences:

1. **User-facing API stability.** Code written against `torch.cuda` idioms (device selection, tensor placement, streams) can run on AMD ROCm builds with minimal changes, provided the PyTorch installation is ROCm-enabled.

2. **Terminology mismatch.** Even on AMD, the device string is typically `"cuda"` in PyTorch. This is a PyTorch convention, not a statement that NVIDIA CUDA is being used (PyTorch ROCm Documentation).

### 2.3 WSL2 considerations

WSL2 adds constraints that matter for scientific compute:

- **Driver pass-through and device visibility.** GPU access depends on the Windows host driver and WSL2 integration. The repository’s implementation must therefore detect GPU availability at runtime and fall back to CPU when unavailable.

- **Reproducibility and deployment.** WSL2 environments can vary across machines; the code must avoid assumptions about system-level ROCm paths and instead rely on PyTorch’s packaged runtime where possible (PyTorch ROCm Documentation; AMD ROCm Documentation).

**Implementation requirement.** Every GPU-accelerated module must have a CPU fallback path that produces numerically consistent results (within floating-point tolerance) and can run in environments without ROCm.

---

## 3. PyTorch as GPU backend: why not CUDA/CuPy, and how `torch.cuda` maps to HIP

### 3.1 Why PyTorch (ROCm) is the primary GPU backend

The repository uses PyTorch as the primary GPU backend for three reasons:

1. **AMD compatibility.** PyTorch provides official ROCm builds that run on AMD GPUs (PyTorch ROCm Documentation). By contrast, CUDA is NVIDIA-only.

2. **Tensor programming model.** The field evaluation workload is naturally expressed as batched tensor operations (broadcasting, element-wise functions, reductions). PyTorch provides these operations with GPU acceleration and automatic kernel fusion in some cases.

3. **Ecosystem and testing.** PyTorch is widely used in scientific Python stacks, making it easier to integrate with existing tooling and to write tests that run on CPU and GPU with the same code paths.

### 3.2 Why not raw CUDA kernels

Raw CUDA kernels (`.cu`) are not portable to AMD GPUs. While HIP can translate some CUDA code, maintaining a dual CUDA/HIP kernel codebase is a significant engineering burden and conflicts with the repository’s portability goals (AMD ROCm Documentation). Therefore, the project policy is:

- **Do not use raw CUDA kernels.** Prefer PyTorch tensor ops.

### 3.3 Why not CuPy as the primary backend

CuPy provides a NumPy-like API for GPU arrays, but its primary support is CUDA/NVIDIA. While there are experimental or alternative backends in the ecosystem, CuPy is not the stable choice for AMD ROCm in the same way PyTorch is (PyTorch ROCm Documentation; AMD ROCm Documentation).

Therefore:

- CuPy may exist as an *optional* backend for NVIDIA environments, but it is not the primary path for the AMD target.

### 3.4 How `torch.cuda` behaves on ROCm

In ROCm-enabled PyTorch builds:

- `torch.cuda.is_available()` can return `True` on AMD GPUs.
- `torch.device("cuda")` selects the ROCm GPU device.
- Many CUDA-named APIs (streams, events) are implemented via HIP under the hood.

This is a PyTorch design choice to preserve API compatibility (PyTorch ROCm Documentation). The implementation documentation must therefore be explicit: “cuda” in code means “GPU device via PyTorch,” not necessarily NVIDIA CUDA.

---

## 4. Backend abstraction pattern: `xp` dispatch and automatic CPU fallback

### 4.1 Motivation: one codebase, multiple execution targets

The repository must support:
- CPU-only execution (NumPy) for correctness, CI, and environments without GPUs.
- GPU execution (PyTorch/ROCm) for performance on the target AMD system.
- Potential future backends (e.g., CuPy on NVIDIA) without rewriting physics code.

To achieve this, we adopt a backend abstraction pattern inspired by the reference project mentioned in `AGENT.md` (“GPU_IGRF”), specifically:
- an `xp` dispatch object that provides NumPy-like functions,
- a backend selector that chooses among `numpy`, `torch`, and optionally `cupy`,
- automatic fallback to CPU when GPU is unavailable.

### 4.2 The `xp` dispatch concept

Define `xp` as a module-like object that supplies array creation and math functions. In the simplest form:

- If backend is NumPy: `xp = numpy`
- If backend is CuPy: `xp = cupy`
- If backend is PyTorch: `xp` is a thin adapter exposing NumPy-like names that call `torch` equivalents.

The key is that physics code is written as:
```python
# pseudocode
x = xp.asarray(x)
y = xp.sin(x) + xp.cos(x)
```
rather than hard-coding `np.` or `torch.` everywhere.

This pattern is particularly effective for code that is already vectorized and uses a limited set of array operations.

### 4.3 Automatic CPU fallback

GPU availability is not guaranteed (e.g., CI runners, CPU-only laptops, misconfigured WSL2). Therefore, backend selection must be robust:

- If the user requests GPU but `torch.cuda.is_available()` is false, the system must:
  1. emit a clear warning (or log message),
  2. fall back to CPU NumPy,
  3. preserve numerical behavior.

This is consistent with the repository’s “graceful fallback” rule in `AGENT.md`.

### 4.4 Backend abstraction and scientific reproducibility

Backend abstraction is not only an engineering convenience; it is a scientific validation tool:

- CPU NumPy serves as a reference implementation.
- GPU PyTorch results can be compared against CPU results for a set of test points.
- Differences can be attributed to floating-point ordering, fused operations, or backend-specific math implementations.

This is essential for validating that GPU acceleration does not change the physics.

---

## 5. CPU→GPU→CPU pipeline: what stays on CPU, what goes to GPU

### 5.1 Principle: keep sequential recurrences on CPU, parallel sums on GPU

Some parts of geomagnetic field evaluation have **sequential dependencies** that are awkward on GPU without custom kernels. A canonical example is the associated Legendre function recurrence used in IGRF evaluation (Alken et al., 2021; see `docs/theory/igrf.md`).

Let $\bar P_n^m(\cos\theta)$ denote Schmidt quasi-normalized associated Legendre functions. Stable computation typically uses recurrence relations in degree $n$ and order $m$, where each term depends on previous degrees/orders (Alken et al., 2021; Winch et al., 2005 as cited in `docs/theory/igrf.md`). This recurrence is naturally computed on CPU for each $\theta$.

However, once $\bar P_n^m$ and its derivatives are available, the field components are computed via large batched sums over $(n,m)$, which are parallelizable.

This motivates a **hybrid pipeline**:

1. CPU computes recurrence outputs (Legendre arrays) for all points.
2. CPU transfers these arrays and coefficients to GPU.
3. GPU performs batched multiplications and reductions to compute $\mathbf{B}$.
4. GPU results are transferred back to CPU (or kept on GPU if the next stage is GPU-based, e.g., tracing).

### 5.2 Formalizing the pipeline

Let $N$ be the number of evaluation points, and let $K$ be the number of basis terms (e.g., harmonic coefficients or Tsyganenko basis fields). Define:

- $\mathbf{R}\in\mathbb{R}^{N\times 3}$: positions in GSM ($R_E$).
- $\mathbf{C}\in\mathbb{R}^{K}$: model coefficients (nT scaling).
- $\mathbf{F}(\mathbf{R})\in\mathbb{R}^{N\times K\times 3}$: basis field vectors evaluated at each point (nT per unit coefficient).

Then the external field can be written abstractly as:
$$
\mathbf{B}_{\mathrm{ext}}(\mathbf{R}) = \sum_{k=1}^{K} C_k \, \mathbf{F}_k(\mathbf{R}),
\tag{2}
$$
where $\mathbf{F}_k(\mathbf{R})\in\mathbb{R}^{N\times 3}$ is the $k$-th basis field evaluated at all points.  
**Source:** Tsyganenko (1995), basis-field linear combination structure; Tsyganenko & Sitnov (2005), similar modular/basis approach.

Equation (2) is a batched linear combination and is GPU-friendly.

For IGRF, the analogous structure is a sum over spherical harmonic terms (Alken et al., 2021; see `docs/theory/igrf.md`):
$$
\mathbf{B}_{\mathrm{int}}(\mathbf{R}) = \sum_{n=1}^{N_{\max}}\sum_{m=0}^{n} \mathbf{T}_{n,m}(\mathbf{R}) \, g_n^m(t) + \mathbf{U}_{n,m}(\mathbf{R}) \, h_n^m(t),
\tag{3}
$$
where $\mathbf{T}_{n,m}$ and $\mathbf{U}_{n,m}$ are geometry-dependent vector terms built from $\bar P_n^m(\cos\theta)$, $\partial_\theta \bar P_n^m$, and trigonometric factors in $\phi$.  
**Source:** Alken et al. (2021), IGRF spherical harmonic field expressions; Winch et al. (2005), derivation of component formulas (as cited in `docs/theory/igrf.md`).

The recurrence to compute $\bar P_n^m$ is sequential; the summation in Eq. (3) is parallel.

### 5.3 Keeping data on GPU when tracing

Field-line tracing repeatedly evaluates $\mathbf{B}(\mathbf{r})$ along trajectories (Dormand & Prince, 1980; Tsyganenko usage context described in `docs/theory/field_line_tracing.md`). If tracing is implemented on GPU, it is inefficient to transfer $\mathbf{B}$ back to CPU at each step.

Therefore, the pipeline is:

- **If the consumer is CPU** (e.g., a one-off evaluation requested by a CPU-only caller): GPU results are transferred back once.
- **If the consumer is GPU** (e.g., tracer): keep tensors on GPU and only transfer final polyline outputs (or downsampled results) to CPU for serialization.

This design reduces PCIe/WSL2 transfer overhead and is essential for performance.

---

## 6. Memory management: chunking large inputs, `float64` everywhere

### 6.1 Why chunking is required

GPU memory is finite, and the intermediate arrays in field evaluation can be large:

- Positions: $\mathbf{R}$ is `[N, 3]` in `float64` → $24N$ bytes.
- Intermediate basis arrays can be `[N, K]` or `[N, K, 3]`, which can dominate memory.

For example, if $N=10^6$ and an intermediate array of shape `[N, 100]` is created in `float64`, that is $8\times 10^6 \times 100 = 800$ MB, which is not acceptable for many GPUs once multiple arrays are present.

Therefore, the implementation must process points in **chunks**:
- Choose a chunk size $N_c$ (default 100,000 points).
- Loop over chunks on CPU, transferring each chunk to GPU, computing results, and writing into an output array.

### 6.2 Default chunk size and rationale

The repository default is specified as **100k points** per chunk. This is a pragmatic compromise:

- Large enough to saturate GPU throughput for typical tensor kernels.
- Small enough to avoid out-of-memory errors for common intermediate allocations.

**Important limitation.** The optimal chunk size depends on:
- GPU VRAM size,
- model complexity (number of intermediate arrays),
- whether tracing is active (which may hold additional state on GPU),
- WSL2 overhead.

Therefore, chunk size should be configurable via an environment variable or function argument in the implementation modules.

### 6.3 `float64` everywhere: correctness vs throughput

The repository policy is `dtype=float64` for all scientific computations. This affects:

- GPU throughput: many consumer GPUs have lower FP64 throughput than FP32.
- Memory bandwidth: FP64 doubles memory traffic relative to FP32.

However, for research-grade magnetospheric modeling, FP64 is often necessary to:
- match reference implementations,
- avoid accumulation error in long traces,
- preserve small perturbations when summing multiple contributions.

This is consistent with the IGRF and Tsyganenko usage in scientific contexts (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

**Implementation note.** PyTorch defaults to `float32` in many operations; the code must explicitly set `dtype=torch.float64` when creating tensors and ensure that constants are also `float64` to avoid unintended upcasting/downcasting.

---

## 7. Performance expectations: speedup over NumPy for $N>10^4$ points

### 7.1 Qualitative performance model

Let:
- $T_{\mathrm{cpu}}(N)$ be the time to evaluate $\mathbf{B}$ at $N$ points using NumPy.
- $T_{\mathrm{gpu}}(N)$ be the time using GPU.

A simplified model is:
$$
T_{\mathrm{gpu}}(N) \approx T_{\mathrm{transfer}}(N) + T_{\mathrm{kernel}}(N),
\tag{4}
$$
where $T_{\mathrm{transfer}}(N)$ includes CPU→GPU and GPU→CPU transfers (if needed), and $T_{\mathrm{kernel}}(N)$ is the GPU compute time.  
**Source:** General GPU performance modeling; for this project, the relevance is the batch evaluation structure implied by Tsyganenko (1995) and Alken et al. (2021).

For small $N$, $T_{\mathrm{transfer}}$ dominates and GPU may be slower. For large $N$, $T_{\mathrm{kernel}}$ dominates and GPU wins.

### 7.2 Expected crossover near $N \sim 10^4$

The repository expectation is:

- For $N \lesssim 10^4$, NumPy may be competitive or faster due to transfer overhead and kernel launch overhead.
- For $N \gtrsim 10^4$, GPU acceleration should provide a speedup, often increasing with $N$ until memory bandwidth becomes limiting.

This expectation is consistent with typical batched tensor workloads and is the rationale for chunking and batch-first APIs.

**Important limitation (explicit).** This document does not provide a numeric speedup factor because it depends on:
- the exact model implementation (T96 vs TS04, shielding complexity),
- the number of intermediate allocations,
- ROCm/PyTorch version,
- WSL2 overhead,
- GPU FP64 performance characteristics.

Performance claims must be validated with repository benchmarks (see `bench/`), and results should be reported with full environment details (PyTorch ROCm Documentation; AMD ROCm Documentation).

### 7.3 What “speedup” means in this repository

We define speedup as:
$$
S(N) = \frac{T_{\mathrm{cpu}}(N)}{T_{\mathrm{gpu}}(N)},
\tag{5}
$$
where both implementations:
- use `float64`,
- compute the same physical model,
- return results in nT,
- use GSM coordinates consistently.  
**Source:** Standard definition of speedup; scientific equivalence requirement follows from Tsyganenko (1995) and Alken et al. (2021) model definitions.

When tracing, the relevant metric is often *field evaluations per second* or *lines traced per second*, but Eq. (5) remains a useful primitive measure.

---

## 8. Code examples: backend pattern and CPU→GPU pipeline (pseudocode with repository paths)

**Repository constraint.** This section uses *pseudocode* that references module paths described in `AGENT.md` (e.g., `src/igrf/`, `src/tsyganenko/`, `src/tracer/`). It does not assert the existence of specific functions beyond those paths. If the actual repository API differs, the pseudocode should be adapted to match the implemented interfaces.

### 8.1 Backend selection and `xp` dispatch (pattern)

**Goal.** Provide a single entry point that selects CPU or GPU backend.

```python
# pseudocode: src/<module>/backend.py
def select_backend(prefer_gpu: bool = True):
    """
    Returns a backend descriptor with:
      - xp: numpy-like API (numpy or adapter)
      - device: torch.device or None
      - to_cpu: function converting backend arrays to numpy
    """
    import numpy as np

    if not prefer_gpu:
        return {"name": "numpy", "xp": np, "device": None, "to_cpu": lambda a: a}

    try:
        import torch
        if torch.cuda.is_available():  # True on ROCm builds when AMD GPU is visible
            device = torch.device("cuda")
            xp = torch  # or a small adapter exposing numpy-like names
            return {
                "name": "torch",
                "xp": xp,
                "device": device,
                "to_cpu": lambda t: t.detach().cpu().numpy(),
            }
    except Exception:
        pass

    # fallback
    return {"name": "numpy", "xp": np, "device": None, "to_cpu": lambda a: a}
```

**Implementation note.** If `xp=torch`, the physics code must avoid NumPy-only idioms (e.g., `np.newaxis`) and use tensor-friendly broadcasting. Many projects implement a small adapter to unify naming differences (`asarray`, `stack`, etc.).

**Source context.** The need for backend selection and fallback is an engineering requirement driven by the AMD/ROCm target (AMD ROCm Documentation; PyTorch ROCm Documentation) and by the scientific need for CPU reference computations (Alken et al., 2021).

### 8.2 CPU Legendre recurrence + GPU summation (IGRF pattern)

The IGRF theory document (`docs/theory/igrf.md`) explains that associated Legendre functions are computed via recurrence (Alken et al., 2021). The implementation pattern is:

1. CPU computes $\bar P_n^m(\cos\theta)$ and $\partial_\theta \bar P_n^m$ for all points.
2. GPU computes the harmonic sums.

```python
# pseudocode: src/igrf/core.py
def igrf_field_gsm(positions_gsm, time, prefer_gpu=True):
    """
    positions_gsm: array-like [N,3] in Re (GSM)
    returns: [N,3] in nT (GSM)
    """
    # 1) transform GSM -> GEO (Hapgood, 1992; Russell, 1971)
    #    (actual transform code lives in src/coords/)
    positions_geo = gsm_to_geo(positions_gsm, time)

    # 2) convert GEO Cartesian -> spherical (r, theta, phi)
    r, theta, phi = cart_to_sph(positions_geo)

    # 3) CPU recurrence for Legendre functions (sequential in n,m)
    P, dP = legendre_schmidt_cpu(theta)  # numpy arrays

    # 4) interpolate Gauss coefficients g_n^m(t), h_n^m(t) from file
    g, h = load_igrf_coeffs(time)  # numpy arrays

    # 5) GPU summation over (n,m) for all points
    backend = select_backend(prefer_gpu=prefer_gpu)
    if backend["name"] == "torch":
        import torch
        device = backend["device"]

        P_t  = torch.tensor(P,  dtype=torch.float64, device=device)
        dP_t = torch.tensor(dP, dtype=torch.float64, device=device)
        g_t  = torch.tensor(g,  dtype=torch.float64, device=device)
        h_t  = torch.tensor(h,  dtype=torch.float64, device=device)
        phi_t = torch.tensor(phi, dtype=torch.float64, device=device)
        r_t   = torch.tensor(r,   dtype=torch.float64, device=device)

        # compute Br, Btheta, Bphi in spherical via batched ops
        Br_t, Bth_t, Bph_t = igrf_sph_sum_torch(r_t, theta, phi_t, P_t, dP_t, g_t, h_t)

        # spherical -> Cartesian GEO
        B_geo_t = sph_to_cart_field_torch(Br_t, Bth_t, Bph_t, theta, phi_t)

        # GEO -> GSM
        B_gsm_t = geo_to_gsm_field(B_geo_t, time)

        return B_gsm_t.detach().cpu().numpy()

    # CPU fallback: do the same sums in numpy
    Br, Bth, Bph = igrf_sph_sum_numpy(r, theta, phi, P, dP, g, h)
    B_geo = sph_to_cart_field_numpy(Br, Bth, Bph, theta, phi)
    B_gsm = geo_to_gsm_field(B_geo, time)
    return B_gsm
```

**Where the equations come from.** The spherical harmonic sums and component formulas are derived from the IGRF potential expansion (Alken et al., 2021; see `docs/theory/igrf.md`, Eq. set around the potential and field components). The coordinate transforms follow Hapgood (1992) and Russell (1971).

### 8.3 Chunked evaluation wrapper (memory management)

Chunking is implemented as a wrapper around any batched evaluator:

```python
# pseudocode: src/tsyganenko/eval.py or src/igrf/eval.py
def eval_in_chunks(field_fn, positions, chunk_size=100_000):
    """
    field_fn: callable accepting [M,3] and returning [M,3]
    positions: [N,3]
    """
    import numpy as np
    N = positions.shape[0]
    out = np.empty((N, 3), dtype=np.float64)

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        out[i0:i1] = field_fn(positions[i0:i1])

    return out
```

**Implementation note.** If the downstream consumer is GPU (e.g., tracer), chunking may instead operate on GPU tensors and avoid CPU round-trips. The correct strategy depends on the call graph.

### 8.4 External field evaluation (Tsyganenko) as batched tensor ops

The T96/TS04 theory documents describe the external field as a sum of current-system contributions (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005; see also `docs/theory/tsyganenko_models.md`). The GPU implementation should mirror this modular structure:

```python
# pseudocode: src/tsyganenko/t96.py
def t96_field(positions_gsm, params, prefer_gpu=True):
    """
    positions_gsm: [N,3] in Re
    params: driving parameters (Pdyn, ByIMF, BzIMF, Dst, tilt psi, ...)
    returns: [N,3] in nT
    """
    backend = select_backend(prefer_gpu=prefer_gpu)

    if backend["name"] == "torch":
        import torch
        device = backend["device"]
        r = torch.as_tensor(positions_gsm, dtype=torch.float64, device=device)

        # Each module returns [N,3] tensors
        B_rc   = t96_ring_current_torch(r, params)
        B_tail = t96_tail_current_torch(r, params)
        B_fac  = t96_fac_torch(r, params)
        B_imf  = t96_imf_penetration_torch(r, params)
        B_cf   = t96_shielding_torch(r, params)  # or shielding applied per-module

        B = B_rc + B_tail + B_fac + B_imf + B_cf
        return B.detach().cpu().numpy()

    # CPU fallback
    r = positions_gsm.astype("float64", copy=False)
    B = (
        t96_ring_current_numpy(r, params)
        + t96_tail_current_numpy(r, params)
        + t96_fac_numpy(r, params)
        + t96_imf_penetration_numpy(r, params)
        + t96_shielding_numpy(r, params)
    )
    return B
```

**Source context.** The decomposition into current systems is described in Tsyganenko (1995) and extended in Tsyganenko & Sitnov (2005). The magnetopause boundary commonly uses Shue et al. (1998) in Tsyganenko-class workflows (see `docs/theory/tsyganenko_models.md`).

### 8.5 Field-line tracing: keep state on GPU

The field-line tracing theory document (`docs/theory/field_line_tracing.md`) uses RK45 (Dormand & Prince, 1980). The GPU implementation should batch all active lines:

```python
# pseudocode: src/tracer/rk45.py
def trace_field_lines(seeds_gsm, field_fn, ds0=0.1, max_steps=5000, prefer_gpu=True):
    """
    seeds_gsm: [Nlines,3] in Re
    field_fn: callable that accepts [M,3] and returns [M,3] in nT
    """
    backend = select_backend(prefer_gpu=prefer_gpu)

    if backend["name"] == "torch":
        import torch
        device = backend["device"]
        r = torch.as_tensor(seeds_gsm, dtype=torch.float64, device=device)

        # Batched RK45 loop (Dormand & Prince, 1980)
        # Keep r on GPU; call field_fn with GPU tensors.
        # Only transfer final polylines to CPU for serialization.
        polylines_t = rk45_batched_torch(r, field_fn, ds0=ds0, max_steps=max_steps)
        return polylines_t.detach().cpu().numpy()

    # CPU fallback
    return rk45_batched_numpy(seeds_gsm, field_fn, ds0=ds0, max_steps=max_steps)
```

**Scientific note.** The tracer integrates the unit direction $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ as described in `docs/theory/field_line_tracing.md` (Tsyganenko usage context; Dormand & Prince, 1980 for RK45). This normalization must be implemented consistently on CPU and GPU.

---

## 9. Limitations and failure modes (engineering + scientific)

### 9.1 Numerical differences across backends

Even with `float64`, CPU and GPU results may differ at the level of $\sim 10^{-12}$–$10^{-9}$ relative due to:
- different reduction orders (associativity),
- fused multiply-add behavior,
- backend-specific implementations of transcendental functions.

These differences can accumulate in long traces. Validation must therefore use tolerances appropriate to the application and should compare against authoritative reference outputs where available (Alken et al., 2021 synthetic tests for IGRF; Tsyganenko Fortran reference for external models).

### 9.2 ROCm/PyTorch feature gaps

Some PyTorch operations may have different performance characteristics or limited support on ROCm compared to CUDA. The implementation should:
- prefer common tensor ops with strong ROCm support,
- avoid exotic operations that may fall back to CPU,
- include runtime checks for unexpected device placement.

This is an engineering constraint documented in ROCm and PyTorch ROCm guidance (AMD ROCm Documentation; PyTorch ROCm Documentation).

### 9.3 WSL2 overhead and device availability

WSL2 can introduce:
- additional overhead in memory transfers,
- variability in device visibility depending on host configuration.

Therefore, the code must be robust to `torch.cuda.is_available()==False` and must provide CPU fallback without breaking scientific workflows.

### 9.4 Model validity domains

GPU acceleration does not change the physical validity limits of the models:

- Tsyganenko models are empirical fits with validity ranges in solar wind conditions and spatial domains (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
- Magnetopause models (e.g., Shue et al., 1998) have their own parameter validity ranges.

The implementation should expose warnings when inputs are outside recommended ranges, but the authoritative validity statements are in the original papers and model documentation (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005; Shue et al., 1998).

---

## 10. Validation: how to verify correctness and performance

### 10.1 CPU↔GPU numerical equivalence tests

**Goal.** Ensure that GPU and CPU implementations produce consistent results for the same inputs.

Procedure:
1. Select a set of $N$ random GSM points in a representative domain (e.g., $r\in[1,30]\,R_E$).
2. Evaluate $\mathbf{B}$ on CPU (NumPy) and GPU (PyTorch) with identical parameters.
3. Compute error metrics:
   - absolute error: $\|\mathbf{B}_{\mathrm{gpu}}-\mathbf{B}_{\mathrm{cpu}}\|$ (nT),
   - relative error: $\|\Delta \mathbf{B}\|/\|\mathbf{B}_{\mathrm{cpu}}\|$.

Acceptance criteria should be set based on:
- expected floating-point differences,
- sensitivity of downstream tasks (e.g., tracing).

**Source context.** The need for equivalence follows from the scientific requirement that GPU acceleration not alter the model definition (Alken et al., 2021; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

### 10.2 IGRF validation against authoritative synthetic values

IGRF provides synthetic test values distributed by IAGA/NOAA (Alken et al., 2021). The repository should:
- download the official synthetic dataset,
- run spot checks at a small number of points/times,
- compare computed values to the published synthetic outputs.

This is described conceptually in `docs/theory/igrf.md` and is required for research-grade correctness.

### 10.3 External model validation against reference Fortran

Tsyganenko models are distributed with reference Fortran implementations (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). Validation should:
- run the Fortran reference for a small set of points and parameters,
- compare to the Python CPU implementation,
- then compare GPU to CPU.

**Important limitation.** This document does not include reference numeric vectors because they must be taken from authoritative sources (repository policy; see `AGENT.md`).

### 10.4 Performance benchmarking

Benchmark procedure:
1. Measure CPU NumPy throughput for increasing $N$ (e.g., $10^3,10^4,10^5,10^6$).
2. Measure GPU PyTorch throughput with chunking enabled and `float64`.
3. Report:
   - wall time,
   - effective evaluations per second,
   - speedup $S(N)$ from Eq. (5),
   - environment details (GPU model, ROCm version, PyTorch version, WSL2 kernel).

**Source context.** ROCm and PyTorch documentation specify that performance depends on version and configuration (AMD ROCm Documentation; PyTorch ROCm Documentation).

---

## 11. Notation

### 11.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates (Russell, 1971; Hapgood, 1992) |
| $N$ | – | Number of evaluation points in a batch |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field at $\mathbf{r}$ |
| $\mathbf{B}_{\mathrm{int}}$ | nT | Internal field (IGRF) (Alken et al., 2021) |
| $\mathbf{B}_{\mathrm{ext}}$ | nT | External field (Tsyganenko class) (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005) |
| $\mathbf{p}$ | mixed | Driving parameters (e.g., $P_{\mathrm{dyn}}$, IMF $B_y,B_z$, Dst, $\psi$) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure (used by Tsyganenko models) |
| $B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}$ | nT | IMF components in GSM (input) |
| $\mathrm{Dst}$ | nT | Disturbance storm time index (proxy for ring current strength) |
| $\psi$ | rad | Dipole tilt angle (Russell, 1971; Hapgood, 1992) |
| `xp` | – | Backend-dispatch object providing array/tensor operations |
| $N_c$ | – | Chunk size for batched GPU evaluation |
| $T_{\mathrm{cpu}}(N)$ | s | CPU evaluation time for $N$ points |
| $T_{\mathrm{gpu}}(N)$ | s | GPU evaluation time for $N$ points |
| $S(N)$ | – | Speedup ratio, Eq. (5) |

---

## 12. Bibliography

This document’s physics context relies on the core model references and coordinate conventions:

- **Russell, C. T. (1971).** Geophysical coordinate transformations and dipole tilt conventions used in magnetospheric physics. *(Coordinate frame definitions; cited for GSM conventions.)*
- **Hapgood, M. A. (1992).** Space physics coordinate transformations: a user guide. *(Coordinate transforms; cited for GEO/GSM rotations.)*
- **Shue, J.-H., et al. (1998).** Magnetopause location under extreme solar wind conditions. *(Magnetopause parameterization commonly used with Tsyganenko models.)*
- **Tsyganenko, N. A. (1989).** Warped tail current sheet model. *(Background on tail warping concepts.)*
- **Tsyganenko, N. A. (1995).** Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. *(T96 model; modular decomposition and shielding.)*
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms. *(TS04 model; storm-time dynamics.)*
- **Alken, P., et al. (2021).** International Geomagnetic Reference Field: the thirteenth generation. *(IGRF-13 definition, coefficients, and usage.)*

GPU/software stack references (implementation-specific):

- **PyTorch ROCm Documentation.** PyTorch installation and runtime behavior on ROCm, including the use of `torch.cuda` APIs on AMD GPUs. *(Cited for backend choice and API mapping.)*
- **AMD ROCm Documentation.** ROCm runtime, HIP programming model, and platform support notes relevant to WSL2 deployments. *(Cited for hardware/runtime constraints.)*

**Repository cross-references.**
- Theory of IGRF and its recurrence structure: `docs/theory/igrf.md` (Alken et al., 2021).
- Theory of Tsyganenko external models and magnetopause usage: `docs/theory/tsyganenko_models.md` (Tsyganenko, 1995; Shue et al., 1998).
- Theory of field-line tracing and RK45: `docs/theory/field_line_tracing.md` (Dormand & Prince, 1980; coordinate context per Hapgood, 1992; Russell, 1971).
