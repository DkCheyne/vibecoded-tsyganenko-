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
   actual outputs, absolute error, relative error. If you cannot run the tests,
   describe the table format and say "run `pytest -v` to populate."
5. **Pass/Fail Summary** — tolerances used, overall verdict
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
- NO placeholders, NO "TBD", NO empty sections
- Error tables must have real column headers and at least describe expected format
- Every claim must be traceable to a source or a test function name
- Cross-reference the corresponding theory document in docs/theory/
- Cross-reference the implementation doc in docs/impl/ if one exists
- Include a "Related Documents" section at the bottom

Hard constraints:
- All tests use .venv/bin/python -m pytest
- GSM coordinates (Re), nT for fields
- Cite IAGA test values for IGRF, Fortran geopack for T96, analytical solutions
  for dipole tracer

Output all changes as FILE blocks.
