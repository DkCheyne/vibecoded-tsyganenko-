# Documentation

This `docs/` tree provides research-grade documentation for the GPU-accelerated Tsyganenko magnetospheric field simulation. The documentation is organized into **theory** (physics and mathematics), **implementation** (how the repository realizes the theory in code and on GPU), **verification** (evidence of correctness and reproducibility), and **architecture** (design decisions and ADRs). All Markdown documents are intended to be served as MathJax-friendly web pages.

## Sections

- **Theory** — governing equations, coordinate conventions (GSM primary), and model formulations.  
  See: [`docs/theory/index.md`](./theory/index.md)

- **Implementation** — module interfaces, GPU/CPU backend strategy, and numerical/engineering details.  
  See: [`docs/impl/index.md`](./impl/index.md)

- **Verification** — test reports, reference comparisons, and validation procedures.  
  See: [`docs/verification/index.md`](./verification/index.md)

- **Architecture** — architectural decision records (ADRs) and design rationale.  
  See: [`docs/architecture/index.md`](./architecture/index.md)

- **References** — shared citation and bibliography resources used across documents.  
  See: [`docs/references.md`](./references.md) and [`docs/latex/references.bib`](./latex/references.bib)

## How to use this documentation

1. Start with **Theory** to understand the mathematical objects being computed.
2. Read **Implementation** to see how those objects are represented and evaluated efficiently (including GPU constraints).
3. Consult **Verification** to confirm numerical correctness and to reproduce checks locally.
4. Use **Architecture** to understand why the system is structured the way it is and what tradeoffs were made.

---

## Navigation

- Repository root spec: [`project_spec.md`](../project_spec.md)
- Agent conventions: [`AGENT.md`](../AGENT.md)
