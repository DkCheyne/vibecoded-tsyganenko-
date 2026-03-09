You are implementing or optimizing GPU-accelerated compute modules for a scientific simulation.

Context:
- Target hardware: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2 Ubuntu 24.04.
- Primary GPU backend: **PyTorch** (`torch.cuda` — works on AMD via ROCm's HIP→CUDA API mapping).
- CuPy is NVIDIA-only. **Do NOT use CuPy RawKernel or raw .cu CUDA files.**
- A reference implementation exists at `~/code/Special_Projects/GPU_IGRF/` with proven
  PyTorch GPU patterns for IGRF on AMD. Consult `GPU_IGRF/AGENTS.md` for patterns.
- All physics computations use float64 for scientific accuracy.

GPU acceleration patterns (use in this order of preference):

1. **PyTorch tensor ops** — `torch.tensor(data, dtype=torch.float64, device="cuda")`.
   Use matrix multiply, element-wise ops, reductions. Works on both AMD and NVIDIA.
2. **xp dispatch** (optional, NVIDIA-only path) — Replace `np.` with `xp.` and pass
   `xp=cupy` for NVIDIA GPUs. Keep as secondary fallback if desired.
3. **CPU→GPU→CPU pipeline** — Sequential/recursive parts (Legendre recurrence, etc.)
   stay on CPU with NumPy. Transfer intermediate results to GPU as tensors for the
   parallel heavy-lifting, then transfer back with `tensor.cpu().numpy()`.

Deliverables:
- Write/update Python modules under /src with both:
  - A CPU (NumPy) implementation that is always available
  - A PyTorch GPU implementation using `torch.cuda` with `dtype=torch.float64`
- Include a backend selection mechanism (see GPU_IGRF/src/gpu_igrf/backend.py for pattern)
- Provide automatic GPU memory chunking for large inputs (default 100k points)
- Include graceful fallback: if no GPU detected, silently use CPU path
- Include "Validation" section with exact commands to run

TEST PLAN (MANDATORY — do NOT skip):
- Every GPU module MUST have a dedicated test file that imports and exercises it.
- At minimum: one test comparing GPU output to CPU reference within tolerance.
- Tests MUST `from src.<module> import <class_or_func>` — not import something else.
- Verify your code can be imported: `python -c "import src.<module>"` must succeed.
- If torch is required, guard imports with try/except and skip the test gracefully
  if torch is not installed (use `pytest.importorskip("torch")`).
- If your module depends on packages not in requirements.txt, update requirements.txt.

Hard constraints:
- NEVER use CUDA C (.cu), CuPy RawKernel, or Numba CUDA — these are NVIDIA-only
- Use GSM coordinates (Earth radii) and nT for magnetic field
- Adaptive step-size algorithms must document their error control strategy
- Use float64 everywhere (not float32)
- Minimize CPU↔GPU transfers — batch GPU work

CRITICAL — Scientific data handling:
- NEVER generate, fabricate, or inline scientific data (coefficients, lookup tables,
  reference values). You do not have these values memorized accurately.
- Coefficient data and lookup tables must be loaded at runtime from files downloaded
  from authoritative sources. See AGENT.md "Scientific Data Rule" for URLs.
- For test reference values, use only 3–5 spot-check values from cited sources.

Output all changes as FILE blocks.
