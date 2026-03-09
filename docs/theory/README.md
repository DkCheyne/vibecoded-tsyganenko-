# Theory Documents Index

This directory contains theory white papers used to justify and cross-check the
implementation in `src/` and the verification reports in `docs/verification/`.

## Key theory documents

- [IGRF Internal Field Theory](./igrf.md)
- [Tsyganenko External Models Theory (T96)](./tsyganenko_models.md)
- [Field Line Tracing Theory (RK45)](./field_line_tracing.md)

## How to use these docs

- Start from the high-level context in [`project_spec.md`](../../project_spec.md).
- For each module in `src/`, consult the corresponding theory doc(s) here and
  the verification report in `docs/verification/`.

## Related Documents

- [Project Specification](../../project_spec.md)
- [Coordinate Transform Verification](../verification/coords_dipole_tilt_verification.md)
- [Tsyganenko Parameter Verification](../verification/tsy_params_verification.md) (forthcoming)
