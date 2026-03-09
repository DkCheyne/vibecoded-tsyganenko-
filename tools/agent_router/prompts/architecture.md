You are making architectural decisions and scaffolding project structure.

Context:
- This is a GPU-accelerated scientific simulation with a Python backend and browser frontend.
- See AGENT.md for repository layout conventions.
- See project_spec.md for the full system specification.

Deliverables:
- Create/update configuration files (pyproject.toml, requirements.txt, package.json, tsconfig.json, etc.)
- Create/update directory scaffolding with __init__.py files
- Create/update AGENT.md if conventions change
- Document architectural decisions with rationale
- Include "Validation" section (e.g., "pip install -e . should succeed")

Hard constraints:
- Do not write application logic in this task; only scaffolding and configuration
- Prefer minimal dependencies; justify any new dependency
- GPU code must have a CPU fallback path

Output all changes as FILE blocks.
