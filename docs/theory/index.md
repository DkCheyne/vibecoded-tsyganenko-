# Theory White Papers

This section contains the **physics and numerical-methods theory** underlying the GPU-accelerated Tsyganenko-class magnetospheric field simulation. The documents here define the governing equations, coordinate and unit conventions (with **GSM** as the primary frame), and the mathematical structure of the internal (IGRF) and external (Tsyganenko) field components, as well as the field-line tracing formulation used throughout the repository.

## White papers (theory)

1. [`igrf.md`](./igrf.md) — Internal geomagnetic field via the IGRF spherical-harmonic potential, including coefficient time dependence and GEO→GSM usage notes.
2. [`tsyganenko_models.md`](./tsyganenko_models.md) — External field modeling with Tsyganenko-class models (focus on T96 structure, inputs, and magnetopause confinement).
3. [`field_line_tracing.md`](./field_line_tracing.md) — Field-line ODE formulation and adaptive RK45 (Dormand–Prince) integration with termination criteria.
4. [`_template.md`](./_template.md) — House style and required sections for theory white papers (MathJax, notation tables, validation, bibliography).
5. [`README.md`](./README.md) — Section-level notes and conventions specific to `docs/theory/` (how these papers relate to implementation and verification).

---

## Navigation

- Up: [`docs/README.md`](../README.md)
- Next: [`docs/impl/index.md`](../impl/index.md)
- Next: [`docs/verification/index.md`](../verification/index.md)
