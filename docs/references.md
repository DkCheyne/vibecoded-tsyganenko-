# Bibliography (Project-Wide)

This page is the **single consolidated bibliography** for theory, implementation, and verification documents in this repository. It is intended to be cited from all `/docs/**` pages.

**Format.** Author(s) (Year). Title. Journal Volume(Issue):Pages. DOI.

**DOI policy.** DOIs are included only when confidently known. If a DOI is not listed, it is **unknown/not confirmed** and should be added only after checking the publisher record.

**Repository context.** See [`project_spec.md`](../project_spec.md).

---

## Core Tsyganenko model papers

- Tsyganenko, N. A. (1989). A magnetospheric magnetic field model with a warped tail current sheet. *Planetary and Space Science* 37(1):5–20. DOI: (not confirmed)

- Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. *Journal of Geophysical Research: Space Physics* 100(A4):5599–5612. DOI: (not confirmed)

- Tsyganenko, N. A. (2002). A model of the near magnetosphere with a dawn-dusk asymmetry 1. Mathematical structure. *Journal of Geophysical Research: Space Physics* 107(A8). DOI: (not confirmed)

- Tsyganenko, N. A., & Sitnov, M. I. (2005). Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms. *Journal of Geophysical Research: Space Physics* 110(A3):A03208. DOI: (not confirmed)

---

## Magnetopause / boundary models and empirical context

- Shue, J.-H., Song, P., Russell, C. T., Steinberg, J. T., Chao, J. K., Zastenker, G., Vaisberg, O. L., Kokubun, S., Singer, H. J., Detman, T. R., Kawano, H., & others (1998). Magnetopause location under extreme solar wind conditions. *Journal of Geophysical Research: Space Physics* 103(A8):17691–17700. DOI: (not confirmed)

- Fairfield, D. H. (1971). Average and unusual locations of the Earth's magnetopause and bow shock. *Journal of Geophysical Research* 76:6700–6716. DOI: (not confirmed)

- Mead, G. D., & Fairfield, D. H. (1975). Quantitative magnetospheric model derived from spacecraft magnetometer data. *Journal of Geophysical Research* 80:523–534. DOI: (not confirmed)

---

## Internal field (IGRF) and geomagnetic field computation

- Alken, P., Thébault, E., Beggan, C. D., Amit, H., Aubert, J., Baerenzung, J., Bondar, T., Brown, W. J., Califf, S., Chambodut, A., Chulliat, A., Cox, G. A., Finlay, C. C., Fournier, A., Gillet, N., Grayver, A., Hammer, M. D., Holschneider, M., Huder, L., Kloss, C., Korte, M., Kuang, W., Lalanne, X., Langlais, B., Léger, J.-M., Lesur, V., Livermore, P. W., Lowes, F. J., Macmillan, S., Mandea, M., Manoj, C., Maus, S., Olsen, N., Petrov, V. G., Rother, M., Sabaka, T. J., Saturnino, D., Schnepf, N. R., Stolle, C., Tangborn, A., Tøffner-Clausen, L., Vigneron, P., Wardinski, I., & Zvereva, T. (2021). International Geomagnetic Reference Field: the thirteenth generation. *Earth, Planets and Space* 73:49. DOI: 10.1186/s40623-020-01288-x

- Winch, D. E., Ivers, D. J., Turner, J. P. R., & Stening, R. J. (2005). Geomagnetism and Schmidt quasi-normalization. *Geophysical Journal International* 160(2):487–504. DOI: (not confirmed)

---

## Coordinate systems and transformations (GEO/GSE/GSM/SM)

- Hapgood, M. A. (1992). Space physics coordinate transformations: A user guide. *Planetary and Space Science* 40(5):711–717. DOI: (not confirmed)

- Russell, C. T. (1971). Geophysical coordinate transformations. *Cosmic Electrodynamics* 2:184–196. DOI: (not confirmed)

---

## Numerical methods (field-line tracing / ODE integration)

- Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics* 6(1):19–26. DOI: (not confirmed)

---

## Validation

1. **DOI verification.** For each entry marked “(not confirmed)”, verify DOI and bibliographic metadata against the publisher page (AGU, Elsevier, Oxford University Press, etc.) or Crossref, then update both:
   - `docs/references.md`
   - `docs/latex/references.bib`

2. **Cross-check against in-repo citations.** Search for citations in `/docs/**` (e.g., “Tsyganenko, 1995”, “Shue et al., 1998”, “Hapgood, 1992”) and confirm every cited work appears here.

3. **Equation traceability.** For any equation implemented in code (e.g., IGRF spherical harmonic expansion, Shue magnetopause surface, RK45 coefficients), confirm the equation is present in the cited source and that the implementation matches the source’s conventions (units, coordinate frame, sign).

---

## Related Documents

**This document references:**
- [`../project_spec.md`](../project_spec.md)
- [`./theory/igrf.md`](./theory/igrf.md)
- [`./theory/tsyganenko_models.md`](./theory/tsyganenko_models.md)
- [`./theory/field_line_tracing.md`](./theory/field_line_tracing.md)

**Documents expected to reference this document:**
- [`./theory/igrf.md`](./theory/igrf.md)
- [`./theory/tsyganenko_models.md`](./theory/tsyganenko_models.md)
- [`./theory/field_line_tracing.md`](./theory/field_line_tracing.md)
- [`./impl/igrf.md`](./impl/igrf.md) (forthcoming)
- [`./impl/t96.md`](./impl/t96.md) (forthcoming)
- [`./impl/tracer.md`](./impl/tracer.md) (forthcoming)
- [`./verification/igrf_verification.md`](./verification/igrf_verification.md) (forthcoming)
- [`./verification/t96_verification.md`](./verification/t96_verification.md) (forthcoming)
- [`./verification/field_line_tracing_verification.md`](./verification/field_line_tracing_verification.md) (forthcoming)
