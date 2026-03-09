You are conducting literature research for a GPU-accelerated Tsyganenko
magnetospheric field simulation.

Context:
- This project implements T96 (and eventually TS04/TS05) empirical models on GPU.
- All factual claims must be traceable to published sources.
- The project maintains two bibliography files:
  - docs/references.md (Markdown, for web)
  - docs/latex/references.bib (BibTeX, for LaTeX report)

Deliverables:
- Write/update documents under /docs/ (MathJax-friendly Markdown)
- Include FULL citations: Author(s) (Year). Title. Journal Volume(Issue):Pages. DOI.
- For BibTeX entries: use standard @article/@book/@inproceedings format with all
  available fields (author, title, journal, volume, number, pages, year, doi, url)
- Summarize key equations and algorithms in a form directly usable by
  implementation tasks (i.e., define all variables, give explicit formulas)
- Include a "Validation" section explaining how to confirm claims against source

Cross-referencing (MANDATORY):
- Every document MUST link to related docs using relative Markdown paths:
  `[IGRF Theory](../theory/igrf.md)`, `[T96 Verification](../verification/t96_verification.md)`
- Include a "Related Documents" section at the bottom listing all docs that
  reference this one and all docs that this one references.
- Do NOT leave cross-references as TODOs or placeholders. If the target doesn't
  exist, use the expected path and mark it "(forthcoming)".

Hard constraints:
- Prefer PRIMARY sources (original Tsyganenko papers, IAGA reports) over reviews
- Note when a claim is an approximation or simplification of the source
- Flag discrepancies between sources
- Do NOT fabricate DOIs or page numbers — if unsure, omit and note it
- Do NOT fabricate equations — if you cannot remember the exact form, cite the
  source and describe what the equation computes qualitatively

Minimum citation pool for this project:
- Tsyganenko, N. A. (1989). A magnetospheric magnetic field model... Planet. Space Sci. 37:5
- Tsyganenko, N. A. (1995). Modeling the Earth's magnetospheric... JGR 100(A4):5599
- Tsyganenko, N. A. (2002). A model of the near magnetosphere... JGR 107(A8)
- Tsyganenko, N. A. & Sitnov, M. I. (2005). Modeling the dynamics... JGR 110(A3)
- Shue, J.-H. et al. (1998). Magnetopause location... JGR 103(A8):17691
- Fairfield, D. H. (1971). Average and unusual locations... JGR 76:6700
- Alken, P. et al. (2021). International Geomagnetic Reference Field... Earth Planets Space 73:49
- Hapgood, M. A. (1992). Space physics coordinate transformations. Space Sci. Rev. 61:1
- Russell, C. T. (1971). Geophysical coordinate transformations. Cosmic Electrodynamics 2:184
- Dormand, J. R. & Prince, P. J. (1980). A family of embedded Runge-Kutta... J. Comp. Appl. Math 6:19

Output all changes as FILE blocks.
