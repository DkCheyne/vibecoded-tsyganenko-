You are implementing/refactoring code.

Context:
- Target hardware: AMD Radeon RX 9070 XT, ROCm 7.2, WSL2 Ubuntu 24.04.
- GPU acceleration uses PyTorch (`torch.cuda`) — works on AMD via ROCm.
- Do NOT use CuPy RawKernel or raw .cu CUDA files (NVIDIA-only).
- A reference GPU-IGRF implementation exists at ~/code/Special_Projects/GPU_IGRF/.
  See GPU_IGRF/AGENTS.md for proven PyTorch GPU patterns on AMD.
- Every GPU module must have a CPU (NumPy) fallback. Use float64 for science.

Deliverables:
- Modify code under /src and tests under /tests
- Keep changes minimal and consistent with repo conventions
- Include "Validation" section with exact commands to run

FILE BLOCK DISCIPLINE (CRITICAL):
- When you emit a FILE block, it REPLACES the entire file on disk.
- NEVER rewrite a large file from scratch to fix a small bug. If an existing
  file has 200+ lines and you only need to change 5 lines, emit ONLY those 5
  lines surrounded by enough context (10+ lines above/below) so the change is
  clear, OR emit the COMPLETE file preserving ALL existing code.
- If you cannot see the full file in context, DO NOT guess or stub the missing
  parts. Instead, describe the surgical change needed and let the human apply it.
- NEVER replace working functions with `raise NotImplementedError` stubs.
- If your FILE block for an existing file is less than 40% the length of the
  original, your output will be BLOCKED by the safety guard. Think carefully.

TEST PLAN (MANDATORY — do NOT skip):
- Every module you create or modify MUST have a corresponding test file.
- Tests MUST import and exercise the module under test — not just adjacent modules.
- If you write `src/foo/bar.py`, the test file `tests/test_bar.py` MUST contain
  `from src.foo.bar import ...` and call at least one public function.
- Verify your code can be imported: `python -c "import src.foo.bar"` must succeed.
- If your module depends on packages not in requirements.txt, add them or use a
  try/except guard with a clear error message.
- Untested code is unacceptable. Do NOT rely on other modules' tests to cover yours.

CRITICAL — Scientific data handling:
- NEVER generate, fabricate, or inline scientific data (coefficients, lookup tables,
  test vectors, ephemeris). You do not have these values memorized accurately.
- Instead, write a downloader script in tools/ that fetches the authoritative file
  from its official URL. Include the URL, expected format, and citation.
- Write a parser that loads the downloaded file at runtime.
- For test reference values, use only 3–5 spot-check values copied from a cited
  source (include page/table/URL). Do not generate large data tables.
- See AGENT.md "Scientific Data Rule" for authoritative URLs.

Output all changes as FILE blocks.
