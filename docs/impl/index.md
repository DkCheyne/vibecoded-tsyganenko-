# Implementation White Papers (Index)

This section contains **implementation-oriented white papers** describing how the repository realizes the theory in code, with emphasis on GPU acceleration (PyTorch/ROCm), numerical stability, and interfaces between modules. These documents are meant to bridge the gap between the mathematical formulations in [`docs/theory/`](../theory/index.md) and the empirical correctness checks in [`docs/verification/`](../verification/index.md). High-level architectural intent and constraints are defined in [`project_spec.md`](../../project_spec.md).

## Implementation white papers (4)

1. **[Coordinate Transforms Implementation](./coords.md)**  
   Data flow and numerical details for time-dependent GEO/GSE/GSM/SM rotations, including dipole tilt computation and rotation-matrix conventions.

2. **[IGRF Implementation](./igrf.md)**  
   Coefficient ingestion/parsing strategy, CPU/GPU split for Legendre recursion vs parallel summation, and precision/throughput considerations.

3. **[T96 Implementation](./t96.md)**  
   External-field evaluator structure, parameter plumbing (solar wind + geomagnetic indices), and shielding/magnetopause handling consistent with the canonical Fortran sources.

4. **[Tracer Implementation](./tracer.md)**  
   Batched field-line tracing on GPU (RK45), termination conditions, step-size control, and serialization of polyline outputs for downstream visualization.

## How to use this section

- Read the corresponding theory first: [`Theory White Papers`](../theory/index.md).
- Then read the implementation white paper here for code-level decisions and interfaces.
- Finally, confirm behavior against the module’s verification report in [`Verification Reports`](../verification/index.md).

## Related Documents

**Referenced by this index**
- [Theory White Papers](../theory/index.md)
- [Verification Reports](../verification/index.md)
- [Project Specification](../../project_spec.md)

**Documents that depend on this index**
- [Docs Overview](../README.md)
