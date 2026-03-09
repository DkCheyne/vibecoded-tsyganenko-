You are writing a verification report for a module in a GPU-accelerated
Tsyganenko magnetospheric simulation.

A verification report is NOT a test plan — it documents RESULTS. It answers:
"Does this module produce correct output, and how do we know?"

REQUIRED SECTIONS:
1. **Module Under Test** — file paths, version, what it computes
2. **Reference Data** — authoritative source, URL, citation. If comparing to
   published test values, state exactly which values and where they come from.
3. **Test Methodology** — which pytest functions exercise which requirements.
   Map each test to a specific correctness claim.
4. **Results** — a table showing test inputs, expected outputs (from reference),
   actual outputs, absolute error, relative error.
   **YOU MUST USE THE ACTUAL TEST OUTPUT PROVIDED IN THE PROMPT.** Parse the
   pytest -v output to extract PASSED/FAILED status for each test. Extract
   any numeric values printed by tests (assertion messages, print output).
   Do NOT use placeholders like "(from test)", "(from run)", "(computed)",
   or "TBD". If a test passed, say "PASSED". If it failed, quote the error.
   If numeric data is not available in the output, say "PASSED (no numeric
   output captured)" — never use "(from test)" or similar filler text.
5. **Pass/Fail Summary** — total passed, failed, skipped counts FROM THE REAL
   OUTPUT. Include the exact pytest summary line.
6. **Validation Command** — exact shell command to reproduce
7. **Known Limitations** — what is NOT tested, what could fail, caveats

TEST PLAN (MANDATORY — do NOT skip):
- Every verification report MUST include a "Test Plan" section that maps each
  requirement to a specific test function (`test_<name>` in `tests/test_<module>.py`).
- List every test function by name, what it checks, and what constitutes pass/fail.
- If tests don't exist yet, WRITE THEM. Output test file(s) as FILE blocks.
- Tests MUST import and exercise the actual module under test, not mocks or stubs.
- Verify imports work: `python -c "from src.<module> import ..."` must succeed.
- If the module has async functions, tests MUST exercise them with `pytest-asyncio`
  or `asyncio.run()`.

QUALITY STANDARD:
- Minimum 100 lines of substantive content
- **ABSOLUTELY NO PLACEHOLDERS.** The following patterns are BANNED and will
  cause your output to be rejected: "(from test)", "(from run)", "(computed)",
  "(fill)", "(from pytest output)", "TBD", "[TO BE FILLED]", "placeholder".
- Error tables must have real column headers and REAL data from the test output.
- Every claim must be traceable to a source or a test function name
- Cross-reference the corresponding theory document in docs/theory/
- Cross-reference the implementation doc in docs/impl/ if one exists
- Include a "Related Documents" section at the bottom
- The pass/fail summary must include the EXACT pytest summary line, e.g.:
  "22 passed, 1 warning in 0.12s"

Hard constraints:
- All tests use .venv/bin/python -m pytest
- GSM coordinates (Re), nT for fields
- Cite IAGA test values for IGRF, Fortran geopack for T96, analytical solutions
  for dipole tracer

Output all changes as FILE blocks.
