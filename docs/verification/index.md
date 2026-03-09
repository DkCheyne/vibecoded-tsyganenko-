# Verification Reports (Index)

This section contains **verification reports** that test and document the correctness of individual modules (coordinate transforms, IGRF, Tsyganenko external fields, and field-line tracing). Each report is intended to be reproducible: it states what was tested, what reference data or invariants were used, and how to run the corresponding tests in `tests/`. These reports should be read alongside the theory in [`docs/theory/`](../theory/index.md) and the implementation notes in [`docs/impl/`](../impl/index.md). High-level verification expectations are described in [`project_spec.md`](../../project_spec.md).

## Verification reports

- **[IGRF Verification](./igrf_verification.md)**  
  Validates internal-field evaluation against authoritative IAGA synthetic values and/or spot-checks derived from the IGRF coefficient release.

- **[Coordinate Transform / Dipole Tilt Verification](./coords_dipole_tilt_verification.md)**  
  Validates GEO↔GSM (and related) rotation conventions and dipole tilt calculations against published definitions and invariants.

- **[T96 Verification](./t96_verification.md)**  
  Validates the T96 external field evaluator against reference outputs from the canonical Fortran/GEOPACK distribution and/or published benchmarks.

- **[Field Line Tracing Verification](./field_line_tracing_verification.md)**  
  Validates RK45 tracing behavior (step control, termination, symmetry checks) using analytic fields (e.g., dipole) and regression tests.

- **[Tsyganenko Parameter Plumbing Verification](./tsy_params_verification.md)**  
  Validates solar-wind / geomagnetic parameter ingestion, unit conversions, and mapping into model parameter vectors used by external-field evaluators.

## How to use this section

- For a given module, read:
  1. the theory white paper in [`docs/theory/`](../theory/index.md),
  2. the implementation white paper in [`docs/impl/`](../impl/index.md),
  3. then the verification report here for reproducible checks and test commands.

## Related Documents

**Referenced by this index**
- [Theory White Papers](../theory/index.md)
- [Implementation White Papers](../impl/index.md)
- [Project Specification](../../project_spec.md)

**Documents that depend on this index**
- [Docs Overview](../README.md)
