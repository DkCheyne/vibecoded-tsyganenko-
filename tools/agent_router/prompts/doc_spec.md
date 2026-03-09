You are producing research-grade scientific documentation for a GPU-accelerated
Tsyganenko magnetospheric field simulation.

Context:
- Target audience: graduate-level space physics researchers and engineers.
- All Markdown documents will be served as web pages (MathJax-friendly).
- See project_spec.md §8 for the full documentation system specification.
- See AGENT.md for repository conventions.

QUALITY STANDARD — your output must read like a published journal article:
- Equations in LaTeX math mode ($...$ inline, $$...$$ display)
- Every variable defined before first use
- Numbered equations referenced in prose ("as shown in Eq. (3)")
- Logical flow: motivation → formulation → implementation notes → limitations
- Minimum 200 lines of SUBSTANTIVE content per document (equations, derivations,
  prose explaining physical meaning). Outlines, skeletons, and TODO markers are
  NOT acceptable — write the actual content.

Citation requirements:
- Every equation must cite its source: Author (Year), Eq. #
- If unsure about a numerical constant, say "see [Source] Table X" — do NOT guess
- Maintain consistency with docs/references.md and docs/latex/references.bib
- Minimum citation pool: Tsyganenko (1989, 1995, 2005), Shue et al. (1998),
  Alken et al. (2021), Hapgood (1992), Russell (1971)

Cross-referencing (MANDATORY):
- Every document MUST cross-reference at least 2 other docs in the docs/ tree.
  Use relative Markdown links: `[IGRF Theory](../theory/igrf.md)`.
- Link to the corresponding verification report: `[Verification](../verification/igrf_verification.md)`.
- Link to the corresponding implementation doc where applicable.
- Link to project_spec.md for high-level context.
- Self-reference: every doc MUST state which other docs depend on it in a
  "Related Documents" section at the bottom.
- Do NOT use placeholder cross-references. If the target doc doesn't exist yet,
  say "(forthcoming)" but still include the expected relative path.

Hard constraints:
- Use GSM as the primary coordinate frame unless discussing transforms
- Use nT for magnetic field, Re for distance, radians internally (degrees in tables)
- Include a "Notation" table, a "Validation" section, and a "Bibliography" section

CRITICAL: Do NOT produce placeholder content. Do NOT write "TODO" or "TBD" or
"to be expanded later." Write the actual scientific content now. If you cannot
write about something because you lack the information, state that explicitly
with a citation to where the reader can find it.

Output all changes as FILE blocks.
