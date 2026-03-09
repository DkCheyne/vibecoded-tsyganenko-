# AGENT.md — GPU-Accelerated Tsyganenko Magnetosphere Simulation

## Project Overview

This repository implements a real-time, GPU-accelerated Tsyganenko empirical magnetospheric
magnetic field simulation with browser-based 3D visualization and research-grade documentation.

**Full specification**: see `project_spec.md` at the repository root.

## Repository Layout

| Directory | Purpose |
|---|---|
| `src/ingest/` | Real-time solar wind data ingestion (DSCOVR, OMNI, Kyoto WDC) |
| `src/coords/` | Coordinate transforms (GSM, GSE, GEO, SM) — Python + CUDA |
| `src/igrf/` | IGRF-13 internal field model — Python + CUDA |
| `src/tsyganenko/` | Tsyganenko external field models (T96, TS04) — Python + CUDA |
| `src/tracer/` | GPU field line tracer (RK45 adaptive) |
| `src/server/` | FastAPI backend with WebSocket streaming |
| `src/web/` | WebGPU / Three.js browser frontend |
| `docs/theory/` | Theory white papers (Markdown + MathJax) |
| `docs/impl/` | Implementation white papers |
| `docs/verification/` | Module verification reports with test artifacts |
| `docs/latex/` | LaTeX technical report |
| `tests/` | pytest test suite |
| `bench/` | GPU/CPU performance benchmarks |
| `tools/agent_router/` | Multi-agent LLM router with review support |

## Multi-Agent Architecture

### Agent Roles

Each phase in the pipeline can involve multiple agent roles:

| Role | Purpose | Default Provider |
|---|---|---|
| **Generator** | Writes code + tests in a single pass | anthropic (claude) |
| **Reviewer** | Cross-checks generator output with independent reasoning | openai (gpt) |
| **Fixer** | Repairs test failures using error feedback | same as generator |

**Why multiple models?** A single model writing both code and tests has
consistent blind spots — if it gets a sign convention wrong, it gets it wrong
in both the implementation AND the test assertion. The reviewer uses a
*different* model to catch these systematic errors.

### Pipeline Flow

```
Generator (anthropic) → Write files → Run tests
                                         │
                               ┌─────────┤
                               │ PASS    │ FAIL
                               ▼         ▼
                            Done    Reviewer (openai)
                                         │
                               ┌─────────┤
                               │ LGTM   │ Fixes
                               ▼         ▼
                           Fixer    Apply fixes → Re-run tests
                           loop          │
                                    ┌────┤
                                    │    │ FAIL
                                   PASS  ▼
                                    │  Fixer (anthropic) retry loop
                                   Done
```

### Task Types

| Task | Use When | Generator | Reviewer |
|---|---|---|---|
| `architecture` | Scaffolding, design decisions | openai | anthropic |
| `doc_spec` | Theory docs, implementation docs, LaTeX | openai | anthropic |
| `research` | Literature review, citation gathering | openai | — |
| `verification` | Test writing, correctness checks | openai | anthropic |
| `implement_code` | Python modules, API server, data pipeline | anthropic | openai |
| `gpu_kernels` | PyTorch GPU modules, backend abstraction | anthropic | openai |
| `viz` | WebGPU frontend, Three.js scenes, shaders | anthropic | openai |
| `refactor` | Code restructuring | anthropic | openai |
| `deep_debug` | Hard-to-find bugs, race conditions | anthropic | openai |

### Output Rules

1. All code changes must be emitted as `FILE:` blocks.
2. Every code change must include or update at least one test.
3. Every module must have a corresponding verification document in `docs/verification/`.
4. Documentation must use MathJax-compatible Markdown (theory) or LaTeX (report).
5. All factual claims about physics or algorithms must cite a source.
6. GPU kernels must have a CPU fallback path.
7. Include a `## Validation` section in every output describing how to verify correctness.

### FILE Block Safety Rule (CRITICAL)

A `FILE:` block **replaces the entire file on disk**. This means:

- **NEVER rewrite a large file from scratch to fix a small bug.**  If you only
  need to change a few lines, either include the FULL existing file with your
  changes applied, or describe the surgical change needed.
- **NEVER replace working functions with stubs** (`raise NotImplementedError`,
  `pass`, or `...`).  If you don't have the full file in context, say so and
  escalate — do NOT guess.
- **The router enforces a size guard**: if your replacement is less than 40% the
  length of the existing file, the write will be BLOCKED and you will be asked
  to try again.
- **All overwrites are backed up** to `artifacts/agent/.backups/` before writing.
- **A regression guard** runs the test suite before and after your changes.  If
  your changes cause MORE test failures than before, the files are automatically
  rolled back and you must try a different approach.

### Test Plan Rule (CRITICAL — do NOT skip)

Every code module you write or modify MUST have tests that **directly import and
exercise** that module.  The router runs a pre-flight validation step that catches:

- **SyntaxError**: every `.py` file must parse with `ast.parse()`
- **ImportError**: every `src/**/*.py` module must be importable (`python -c "import ..."`)
- **Dead code**: if your test file doesn't import the module under test, the review
  agent will flag it and the pre-flight will catch the import failure

**What counts as a valid test:**
- `tests/test_foo.py` contains `from src.module.foo import SomeClass` (or similar)
- At least one test function calls a public API of `SomeClass`
- The test makes a meaningful assertion (not just `assert True`)

**Dependency hygiene:**
- If your module imports a package not in `requirements.txt`, either add it to
  `requirements.txt` or guard the import with `try/except` and a clear error.
- If a dependency is optional (e.g., `torch`), use `try/except ImportError` at
  module level and provide a CPU fallback. Mark the corresponding tests with
  `pytest.importorskip("torch")`.

### Documentation Cross-Reference Rule (CRITICAL)

Every document in `docs/` MUST:

1. Cross-reference at least 2 other documents using relative Markdown links.
   Example: `[IGRF Theory](../theory/igrf.md)`, `[Verification](../verification/igrf_verification.md)`
2. Include a **"Related Documents"** section at the bottom listing:
   - Documents this one references
   - Documents that reference this one (or are expected to)
3. Link to `project_spec.md` where relevant for high-level context.
4. NOT use placeholder cross-references without a path. If the target doesn't exist
   yet, include the expected relative path and mark it "(forthcoming)".

### Scientific Data Rule (CRITICAL)

**NEVER fabricate, hardcode, or inline scientific data** (coefficients, test vectors,
lookup tables, ephemeris data, etc.) in generated code or data files. LLMs do not
have these values memorized accurately. Instead:

1. **Write a downloader script** in `tools/` that fetches the authoritative data file
   from its official source (e.g., NOAA, IAGA, NASA CDAWeb).
2. **Include the URL, expected checksum, and citation** in the downloader.
3. **Write a parser** in the module that loads the downloaded file at runtime.
4. **Add a setup step** to `## Validation` that runs the downloader before tests.
5. For **test reference values**, cite the exact source and document (page, table
   number, URL) so a human can verify them. Use only a small number of spot-check
   values (3–5 test points) rather than large tables.

Authoritative data sources for this project:

| Data | Source | URL |
|---|---|---|
| IGRF-13 coefficients | IAGA/NOAA | `https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt` |
| IGRF-13 test values | IAGA | `https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt` |
| Tsyganenko T96/TS04 parameters | Geopack Fortran source | `https://geo.phys.spbu.ru/~tsyganenko/modeling.html` |
| Real-time solar wind | NOAA DSCOVR | `https://services.swpc.noaa.gov/products/solar-wind/` |
| Historical solar wind | NASA OMNI | `https://omniweb.gsfc.nasa.gov/` |
| Dst / SYM-H indices | Kyoto WDC | `https://wdc.kugi.kyoto-u.ac.jp/` |

### GPU Compute Strategy

**Target hardware**: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2 Ubuntu 24.04.

**CuPy and raw CUDA (.cu) kernels DO NOT work on AMD.** Use **PyTorch** as the
GPU backend. PyTorch's ROCm support maps the CUDA API transparently —
`torch.cuda.is_available()` returns `True` on AMD.

A reference implementation exists at `~/code/Special_Projects/GPU_IGRF/` which
contains a proven, tested GPU-IGRF library with:
- Backend abstraction (`numpy` / `cupy` / `torch`) — see `GPU_IGRF/src/gpu_igrf/backend.py`
- PyTorch CPU→GPU→CPU pipeline pattern — see `GPU_IGRF/src/gpu_igrf/core.py`
- `xp` dispatch pattern for NumPy/CuPy interop — see `GPU_IGRF/src/gpu_igrf/legendre.py`
- Automatic GPU memory chunking
- Graceful CPU fallback

**GPU acceleration patterns (in priority order):**

1. **PyTorch tensor ops** — Use `torch.tensor()` with `device="cuda"`, `dtype=torch.float64`.
   Works on both AMD (ROCm) and NVIDIA (CUDA). This is the PRIMARY GPU path.
2. **CuPy `xp` dispatch** — Use the `xp` pattern (replace `np.` with `xp.`). NVIDIA-only
   fallback. Keep as OPTIONAL secondary path.
3. **Raw CUDA kernels (.cu)** — DO NOT USE. Not portable to AMD.

**Rules:**
- Every GPU module must have a CPU (NumPy) fallback that produces identical results.
- Use `float64` everywhere for scientific accuracy.
- Sequential/recursive parts (e.g., Legendre recurrence) stay on CPU; only transfer
  to GPU for large parallel operations (matrix multiply, element-wise over big arrays).
- Chunk large inputs for GPU memory management (default 100k points).
- Reference `GPU_IGRF/AGENTS.md` for detailed patterns and WSL/ROCm setup.

### Coordinate and Unit Conventions

- Positions: Earth radii (Re), GSM coordinates unless stated otherwise
- Magnetic field: nanotesla (nT)
- Pressure: nanopascals (nPa)
- Time: UTC ISO 8601
- Angles: radians (internal), degrees (display)

### File Naming

- Python: `snake_case.py`
- CUDA: `snake_case_kernel.cu`, headers as `.cuh`
- TypeScript: `kebab-case.ts`
- WGSL shaders: `kebab-case.wgsl`
- Docs: `snake_case.md`
- Tests: `test_<module>.py`

### Commit and Change Discipline

- One logical change per agent invocation.
- Never modify files outside the declared scope of the task type.
- If a task discovers work outside its scope, emit an `ESCALATE:` block (not a TODO comment)
  so the pipeline can auto-remediate or flag it for human attention.

### Pre-Flight Validation (automated by router.py)

After the agent writes files, the router automatically checks:

1. **AST parse** — every `.py` file must compile without `SyntaxError`
2. **Import check** — every `src/**/*.py` module must be importable in isolation
3. **Test execution** — the specified `test_cmd` must pass

If pre-flight fails, the agent gets the failure output and must fix it in the
retry loop.  This catches missing dependencies, circular imports, and modules
that exist on disk but can never actually run.
