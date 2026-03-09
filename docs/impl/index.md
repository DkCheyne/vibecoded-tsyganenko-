# Implementation White Papers

This section documents **how the theory is realized in code** in this repository: data flow, module boundaries, GPU/CPU backend strategy (PyTorch/ROCm with CPU fallback), numerical stability considerations, and interfaces between components (e.g., coordinate transforms → field evaluation → tracer → server → web client). These papers are intended to be read alongside the corresponding theory documents in [`docs/theory/`](../theory/index.md) and the verification reports in [`docs/verification/`](../verification/index.md).

## White papers (implementation)

1. [`README.md`](./README.md) — Implementation documentation conventions and how to map papers to `src/` modules.
2. [`_template.md`](./_template.md) — Required structure for implementation papers (assumptions, API contracts, validation steps).
3. [`backend_abstraction.md`](./backend_abstraction.md) — Backend selection and array/tensor dispatch patterns (NumPy vs PyTorch GPU) used across compute modules.
4. [`gpu_execution_model.md`](./gpu_execution_model.md) — GPU execution strategy (batching/chunking, float64 policy, transfer minimization) for field evaluation and tracing.

---

## Navigation

- Up: [`docs/README.md`](../README.md)
- Related theory: [`docs/theory/index.md`](../theory/index.md)
- Related verification: [`docs/verification/index.md`](../verification/index.md)
