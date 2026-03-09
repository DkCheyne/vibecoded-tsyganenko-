# Theory White Papers (Index)

This section contains the **theoretical foundations** for the GPU-accelerated Tsyganenko-class magnetospheric field simulation described in [`project_spec.md`](../../project_spec.md). Each white paper is written to be implementation-oriented: it defines the governing equations, coordinate and unit conventions (GSM primary), and numerical considerations needed to implement and verify the corresponding module in `src/`. These documents are intended to be read alongside the implementation notes in [`docs/impl/`](../impl/index.md) and the module-level verification reports in [`docs/verification/`](../verification/index.md).

## Theory white papers (5)

1. **[IGRF-13/IGRF-14 Internal Geomagnetic Field Model](./igrf.md)**  
   Spherical-harmonic potential formulation of the internal field, coefficient time interpolation, and numerically stable evaluation strategy (with GEO→GSM context).

2. **[Tsyganenko T96 External Magnetic Field Model](./tsyganenko_models.md)**  
   Modular decomposition of the external field into current systems, parameter dependence, and magnetopause confinement context (paired with Shue et al. magnetopause).

3. **[Field Line Tracing in Tsyganenko-Class Models](./field_line_tracing.md)**  
   Field-line ODE formulation and adaptive RK45 (Dormand–Prince) integration theory for tracing in GSM with robust termination logic.

4. **[Coordinate Systems and Transformations (GEO/GSE/GSM/SM)](./coords.md)**  
   Canonical definitions and time-dependent rotations used to move between Earth-fixed and solar-wind-aligned frames (Russell, 1971; Hapgood, 1992).

5. **[Magnetopause and Bow Shock Geometry](./boundaries.md)**  
   Boundary surfaces used for “inside/outside” logic and visualization, including Shue et al. (1998) magnetopause parameterization and related geometric quantities.

## How to use this section

- Start with the high-level system and physics overview in [`project_spec.md`](../../project_spec.md).
- For any module you are implementing or reviewing, read the relevant theory white paper here, then consult:
  - the corresponding implementation white paper in [`docs/impl/`](../impl/index.md), and
  - the corresponding verification report in [`docs/verification/`](../verification/index.md).

## Related Documents

**Referenced by this index**
- [Implementation White Papers](../impl/index.md)
- [Verification Reports](../verification/index.md)
- [Project Specification](../../project_spec.md)

**Documents that depend on this index**
- [Docs Overview](../README.md)
