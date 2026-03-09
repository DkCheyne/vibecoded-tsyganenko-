# Architecture & Decisions (Index)

This section records **architecture decision records (ADRs)** and other decision documents that justify major engineering choices in the repository (GPU backend strategy, coordinate-frame policy, data ingestion constraints, testing/verification expectations, and documentation conventions). These decisions provide the rationale that connects the high-level requirements in [`project_spec.md`](../../project_spec.md) to the concrete implementation described in [`docs/impl/`](../impl/index.md) and validated in [`docs/verification/`](../verification/index.md).

## Decision documents

- **[Architecture Decision Records (ADR)](./adr/README.md)**  
  Index of ADRs capturing major design choices and their consequences.

- **[Decisions Log](./decisions.md)**  
  Consolidated list of smaller decisions and conventions that do not warrant a full ADR.

## How to use this section

- If you are changing a cross-cutting concern (GPU backend, coordinate conventions, data sources, API contracts), consult the ADRs first.
- When a new major decision is made, add an ADR and link it from the ADR index.

## Related Documents

**Referenced by this index**
- [Project Specification](../../project_spec.md)
- [Implementation White Papers](../impl/index.md)
- [Verification Reports](../verification/index.md)

**Documents that depend on this index**
- [Docs Overview](../README.md)
