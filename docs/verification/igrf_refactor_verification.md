# IGRF Refactor Verification Report

**Scope:** Verification that the `src/igrf/` refactor resolves duplicate/broken
module conflicts while preserving the canonical working implementation.

**Related Documents:**
- [IGRF Theory](../theory/igrf.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)
- [Project Specification](../../project_spec.md)

---

## 1. Problem Statement

The `src/igrf/` directory contained duplicate conflicting implementations and broken shims.

---

## 2. Changes Made (Summary)

- `legendre.py`: added `compute_legendre = schmidt_legendre` alias.
- `core.py`, `model.py`, `parser.py`, `loader.py`: replaced with compatibility shims.
- `__init__.py`: made public API robust to canonical naming differences (do not hard-fail if
  `igrf_field` is not exported by the canonical module).
- Tests: fixed `tests/test_igrf_coords.py` to parse and directly test `_cartesian_to_spherical`;
  added smoke tests for import hygiene.

---

## 3. Validation

### 3.1 Run tests

```bash
pytest -q
```

### 3.2 Import checks

```bash
python -c "import src.igrf; print('src.igrf import OK')"
python -c "from src.igrf.core import _cartesian_to_spherical; print('core OK')"
python -c "from src.igrf.legendre import compute_legendre; print('legendre OK')"
```

---

## Related Documents

- [IGRF Theory](../theory/igrf.md)
- [Field Line Tracing Theory](../theory/field_line_tracing.md)
- [Project Specification](../../project_spec.md)
