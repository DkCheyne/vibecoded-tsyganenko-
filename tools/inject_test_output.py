#!/usr/bin/env python3
"""
Inject real pytest output into pipeline JSON requests.

Reads a pipeline JSON, runs the test commands, and replaces
SEE_TEST_OUTPUT_* tokens with actual captured output.
Writes the result to the same file (in-place).
"""

import json
import subprocess
import sys
from pathlib import Path


TOKEN_MAP = {
    "SEE_TEST_OUTPUT_IGRF": ".venv/bin/python -m pytest tests/test_igrf.py -v --tb=short",
    "SEE_TEST_OUTPUT_COORDS": ".venv/bin/python -m pytest tests/test_coords.py -v --tb=short",
    "SEE_TEST_OUTPUT_T96": ".venv/bin/python -m pytest tests/test_t96.py tests/test_t96_sign_conventions.py tests/test_tsyganenko.py -v --tb=short",
    "SEE_TEST_OUTPUT_TRACER": ".venv/bin/python -m pytest tests/test_tracer.py -v --tb=short",
    "SEE_TEST_OUTPUT_FULL": ".venv/bin/python -m pytest tests/ -v --tb=short",
}


def capture(cmd: str, cwd: Path) -> str:
    """Run command and return stdout+stderr."""
    result = subprocess.run(
        cmd, shell=True, cwd=str(cwd),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=120,
    )
    return result.stdout


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <pipeline.json> [repo_root]")
        sys.exit(1)

    pipeline_path = Path(sys.argv[1])
    repo_root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd()

    data = json.loads(pipeline_path.read_text())
    modified = False

    for phase in data.get("phases", []):
        req = phase.get("request", "")
        for token, cmd in TOKEN_MAP.items():
            if token in req:
                print(f"[inject] Running: {cmd}")
                output = capture(cmd, repo_root)
                print(f"[inject]   → {len(output)} chars captured")
                req = req.replace(token, output.strip())
                modified = True
        phase["request"] = req

    if modified:
        pipeline_path.write_text(json.dumps(data, indent=2) + "\n")
        print(f"[inject] Wrote updated pipeline to {pipeline_path}")
    else:
        print("[inject] No tokens found — nothing to inject.")


if __name__ == "__main__":
    main()
