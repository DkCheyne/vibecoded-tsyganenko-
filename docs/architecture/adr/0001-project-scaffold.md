# ADR 0001: Project scaffold and configuration

## Status
Accepted — implemented and extended (see Update below)

## Context
This repository contains a Python backend and a browser frontend. We need a minimal, conventional scaffold that supports:
- Editable installs for Python (`pip install -e .`)
- A Vite + TypeScript frontend (`npm install`, `npm run dev`)
- A documentation tree matching repository conventions

## Decision
- Use `pyproject.toml` with `setuptools` and `src/` layout.
- Keep Python dependencies minimal and GPU-optional (CuPy not required by default).
- Use Vite + TypeScript for `src/web/` with Three.js as the only runtime dependency.
- Create placeholder docs files and `.gitkeep` markers to ensure empty directories are tracked.

## Consequences
- GPU acceleration will be enabled later via optional installation of CuPy; CPU fallback remains possible.
- Additional tooling (linting/formatting) can be added later if required.

---

## Update: Implementation State (2026-03-11)

The following decisions were made or confirmed during implementation:

### Real T96 field model via geopack
The `geopack` Python package (installed via `pip install geopack`) is used for all real T96 field evaluation. It wraps the canonical Fortran GEOPACK/T96 code via `ctypes`. Implementation is in `src/tsyganenko/t96_external.py`. The package requires a monkey-patch to suppress a NOAA HTTP request on import (`update_igrf = lambda local_dir: None`) which would hang in WSL2 environments.

### PyTorch/ROCm GPU tracer
A GPU-accelerated batch field line tracer (`src/server/gpu_tracer.py`) was added using PyTorch tensors (ROCm backend on AMD RX 9070 XT). It evaluates the IGRF+T96 field on a 3D grid via multiprocessing (each subprocess owns its own geopack state) and runs all field lines in parallel on the GPU with a fixed-step RK4 integrator. Falls back gracefully to the CPU tracer when PyTorch or the GPU is unavailable.

### JSON REST transport (current implementation)
The deployed system uses **JSON REST** (`GET /api/trace`, `POST /api/trace`) rather than the binary WebSocket protocol originally planned. The WebSocket endpoint (`/ws/stream`) is implemented and functional but returns JSON, not binary. The binary protocol specified in the visualization white paper remains the target architecture for future high-throughput streaming work.

### Vite build + static file serving
The frontend is built with `npm run build` (Vite) to `src/web/dist/`. FastAPI mounts `dist/assets/` at `/assets` so Vite's content-hashed filenames resolve correctly. The root route `GET /` serves `dist/index.html`. The server runs on port 8000 (not 8080 as originally specified).

### Running tests
```bash
source .venv/bin/activate
pytest tests/ -q --ignore=tests/test_tsyganenko.py
```
The `test_tsyganenko.py` file requires PyTorch and geopack; exclude it for faster unit/integration testing. As of 2026-03-11 all 35 physics tests and server integration tests pass.
