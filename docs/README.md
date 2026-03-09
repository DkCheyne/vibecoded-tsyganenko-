# Documentation Overview

This `docs/` tree provides research-grade documentation for the GPU-accelerated Tsyganenko magnetospheric field simulation. The documentation is organized into (i) **theory white papers** that define the mathematical and physical formulations, (ii) **implementation white papers** that describe how those formulations are realized in code (including GPU/CPU strategy), (iii) **verification reports** that demonstrate correctness against reference data and invariants, and (iv) **architecture decision records (ADRs)** that capture key engineering decisions and constraints. The overall project scope and requirements are defined in [`project_spec.md`](../project_spec.md).

## Sections

- **[Theory White Papers](./theory/index.md)**  
  Mathematical formulations and physical assumptions (GSM primary; units and conventions).

- **[Implementation White Papers](./impl/index.md)**  
  Code-level design notes, GPU acceleration strategy, and module interfaces.

- **[Verification Reports](./verification/index.md)**  
  Reproducible correctness checks and links to test artifacts.

- **[Architecture & Decisions](./architecture/index.md)**  
  ADRs and decision logs documenting major engineering choices.

- **[References](./references.md)**  
  Centralized citation list used across the documentation set.

## How to navigate

1. Start with the high-level context in [`project_spec.md`](../project_spec.md).
2. For any subsystem, read the relevant theory paper(s) first: [`docs/theory/`](./theory/index.md).
3. Then read the implementation notes: [`docs/impl/`](./impl/index.md).
4. Finally, consult the verification report(s): [`docs/verification/`](./verification/index.md).

## Related Documents

**Referenced by this overview**
- [Project Specification](../project_spec.md)
- [Theory White Papers](./theory/index.md)
- [Implementation White Papers](./impl/index.md)
- [Verification Reports](./verification/index.md)
- [Architecture & Decisions](./architecture/index.md)
- [References](./references.md)

**Documents that depend on this overview**
- [Theory Index](./theory/index.md)
- [Implementation Index](./impl/index.md)
- [Verification Index](./verification/index.md)
- [Architecture Index](./architecture/index.md)
