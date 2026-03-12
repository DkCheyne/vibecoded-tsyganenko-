# Implementation Documentation

This directory contains implementation white papers for the Tsyganenko magnetosphere visualizer. Each document describes a specific subsystem at a level suitable for graduate-level space physics engineers: mathematical definitions, engineering decisions, data formats, and API contracts.

## Documents

### [Visualization Pipeline](visualization.md)

The primary white paper for this directory. Covers the end-to-end visualization subsystem: how field-line traces become renderable geometry, how data are transported from the backend to the browser, and how interactive parameter changes trigger re-tracing. Includes:
- FastAPI backend + Three.js frontend architecture (JSON REST current, binary WebSocket planned).
- Geometry pipeline: polyline representation, segment expansion, BufferGeometry GPU upload.
- Binary WebSocket protocol specification (target architecture for future high-throughput streaming).
- All three field line color modes: topology (open/closed), L-shell gradient, and field-strength per-vertex coloring.
- All seven seed distribution presets with their use cases and camera auto-presets.
- Seven overlay layers (magnetopause, bow shock, current sheet, solar wind particles, equatorial heatmap, polar caps, Dst timeline).
- Real-time NOAA DSCOVR data integration.
- Time animation and MP4 export.

### Additional documents (forthcoming)

| Document | Status | Content |
|---|---|---|
| `gpu_architecture.md` | Planned | PyTorch tensor pipeline, CPU→GPU→CPU pattern, ROCm/AMD notes, backend abstraction |
| `data_pipeline.md` | Planned | Ingestion sources, caching strategy, parameter derivation, failover |
| `performance.md` | Planned | Benchmarks, scaling analysis, bottleneck identification, optimization history |
| `tracer.md` | Planned | Adaptive RK45 tracer, GPU batch tracer, seed generation |
| `server.md` | Planned | FastAPI endpoints, request/response schemas, tracing strategy selection |

## Running the Tests Referenced in This Directory

```bash
source .venv/bin/activate
pytest tests/ -q --ignore=tests/test_tsyganenko.py
```

- `tests/test_visualization_physics.py` — 35 physics tests covering magnetopause geometry, bow shock, color modes, seed distributions, and overlay calculations.
- `tests/test_server.py` — server integration tests for all REST endpoints.
