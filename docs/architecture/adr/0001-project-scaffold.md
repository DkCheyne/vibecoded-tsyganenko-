# ADR 0001: Project scaffold and configuration

## Status
Accepted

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
