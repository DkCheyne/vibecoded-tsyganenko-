# Architecture Decision Records (ADR)

Placeholder directory for ADRs. Add new ADRs as `NNNN-title.md`.

## Validation
- Python: `python -m pip install -e .` should succeed.
- Tests: `pytest` should discover the suite (even if empty beyond scaffolding).
- Web: `cd src/web && npm install && npm run build` should succeed.