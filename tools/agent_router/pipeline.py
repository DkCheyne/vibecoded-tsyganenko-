#!/usr/bin/env python3
"""
pipeline.py — Executes a sequence of agent router phases with dependency tracking.

Reads a pipeline definition (JSON or inline), executes each phase via router.py,
carries context forward, and skips phases whose outputs already exist.

Usage:
    # Run the full pipeline
    python tools/agent_router/pipeline.py --pipeline tools/agent_router/pipelines/igrf.json

    # Run a single phase (with retries)
    python tools/agent_router/pipeline.py --phase igrf_cpu

    # Resume from a specific phase
    python tools/agent_router/pipeline.py --pipeline pipelines/igrf.json --resume-from igrf_gpu

    # Dry-run to see what would execute
    python tools/agent_router/pipeline.py --pipeline pipelines/igrf.json --dry-run
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Phase:
    id: str
    task: str
    request: str
    test_cmd: str = ""
    depends_on: List[str] = field(default_factory=list)
    max_retries: int = 1
    skip_if_exists: List[str] = field(default_factory=list)
    provider: str = "auto"
    review: bool = True

    def should_skip(self, repo_root: Path) -> Optional[str]:
        if not self.skip_if_exists:
            return None
        for rel in self.skip_if_exists:
            p = repo_root / rel
            if not p.exists():
                return None
        return f"all skip_if_exists files present: {self.skip_if_exists}"


@dataclass
class PipelineResult:
    phase_id: str
    exit_code: int
    attempts: int
    elapsed_s: float
    skipped: bool = False
    skip_reason: str = ""
    escalations: List[dict] = field(default_factory=list)
    loop_detected: bool = False


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def run_phase(phase: Phase, repo_root: Path, extra_args: List[str] = None) -> PipelineResult:
    """Execute a single phase via router.py, streaming stderr in real-time."""
    t0 = time.monotonic()

    skip_reason = phase.should_skip(repo_root)
    if skip_reason:
        eprint(f"  SKIP: {skip_reason}")
        return PipelineResult(
            phase_id=phase.id, exit_code=0, attempts=0,
            elapsed_s=0, skipped=True, skip_reason=skip_reason,
        )

    cmd = [
        sys.executable, "-u",
        str(repo_root / "tools" / "agent_router" / "router.py"),
        "--task", phase.task,
        "--request", phase.request,
        "--context", "auto",
        "--write",
        "--save-raw",
        "--max-retries", str(phase.max_retries),
    ]

    if phase.test_cmd:
        cmd.extend(["--run-test-cmd", phase.test_cmd])

    if phase.review:
        cmd.append("--review")

    if phase.provider != "auto":
        cmd.extend(["--provider", phase.provider])

    if extra_args:
        cmd.extend(extra_args)

    eprint(f"  CMD: {' '.join(cmd[:6])} ...")

    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    # Stream stderr line-by-line in real-time
    stderr_lines: List[str] = []
    while True:
        line = proc.stderr.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            stripped = line.rstrip("\n")
            stderr_lines.append(stripped)
            eprint(f"  | {stripped}")

    # Drain any remaining stderr after process exits
    remaining = proc.stderr.read()
    if remaining:
        for line in remaining.splitlines():
            stderr_lines.append(line)
            eprint(f"  | {line}")

    # Read stdout (the JSON summary)
    stdout_data = proc.stdout.read()
    proc.wait()

    elapsed = time.monotonic() - t0

    # Parse summary from stdout
    attempts = 1
    escalations: List[dict] = []
    loop_detected = False
    if stdout_data.strip():
        try:
            summary = json.loads(stdout_data.strip())
            attempts = summary.get("attempts", 1)
            escalations = summary.get("escalations", [])
            loop_detected = summary.get("loop_detected", False)
        except json.JSONDecodeError:
            pass

    return PipelineResult(
        phase_id=phase.id,
        exit_code=proc.returncode,
        attempts=attempts,
        elapsed_s=elapsed,
        escalations=escalations,
        loop_detected=loop_detected,
    )


def load_pipeline(path: Path) -> List[Phase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    phases = []
    for p in data["phases"]:
        phases.append(Phase(
            id=p["id"],
            task=p["task"],
            request=p["request"],
            test_cmd=p.get("test_cmd", ""),
            depends_on=p.get("depends_on", []),
            max_retries=p.get("max_retries", 2),
            skip_if_exists=p.get("skip_if_exists", []),
            review=p.get("review", True),
            provider=p.get("provider", "auto"),
        ))
    return phases


def topo_sort(phases: List[Phase]) -> List[Phase]:
    """Topological sort respecting depends_on."""
    by_id: Dict[str, Phase] = {p.id: p for p in phases}
    visited: set = set()
    order: List[Phase] = []

    def visit(pid: str) -> None:
        if pid in visited:
            return
        visited.add(pid)
        p = by_id.get(pid)
        if p is None:
            eprint(f"WARNING: unknown dependency '{pid}'")
            return
        for dep in p.depends_on:
            visit(dep)
        order.append(p)

    for p in phases:
        visit(p.id)
    return order


def _build_remediation_phase(
    source_phase_id: str,
    escalations: List[dict],
    test_cmd: str,
) -> Optional[Phase]:
    """Build a follow-up phase from escalation details.

    Returns None if the escalations aren't actionable (e.g., missing system
    dependencies that require human intervention).
    """
    NON_ACTIONABLE = {
        "missing_torch_dependency", "missing_pip_dependency",
        "missing_system_package", "missing_gpu_driver",
    }

    actionable = [e for e in escalations if e.get("title", "") not in NON_ACTIONABLE]
    non_actionable = [e for e in escalations if e.get("title", "") in NON_ACTIONABLE]

    if non_actionable:
        eprint(f"[pipeline] {len(non_actionable)} escalation(s) require human action:")
        for esc in non_actionable:
            eprint(f"    ⚠ {esc.get('title', '?')} — CANNOT auto-fix")

    if not actionable:
        return None

    descriptions = []
    for esc in actionable:
        title = esc.get("title", "unknown")
        body = esc.get("body", "")
        descriptions.append(f"- {title}: {body}")

    request = (
        f"A previous agent phase ({source_phase_id}) escalated the following issues "
        f"that it could not fix within its scope. Your job is to fix ALL of them.\n\n"
        + "\n".join(descriptions)
        + "\n\nFor each issue:\n"
        "1. Read the affected files listed in the escalation.\n"
        "2. Understand what the existing code and tests expect.\n"
        "3. Fix the source code to match what tests expect, OR fix tests if "
        "their expectations are wrong (check the physics from first principles).\n"
        "4. Output FILE blocks for every file you change.\n"
        "5. If you encounter issues that YOU also cannot fix, output ESCALATE blocks.\n\n"
        "Do NOT narrow your scope — you may modify ANY file in src/ or tests/ to resolve these."
    )

    return Phase(
        id=f"{source_phase_id}_remediation",
        task="implement_code",
        request=request,
        test_cmd=test_cmd,
        depends_on=[],
        max_retries=0,
        review=True,
    )


def run_pipeline(
    phases: List[Phase],
    repo_root: Path,
    resume_from: Optional[str] = None,
    dry_run: bool = False,
    stop_on_fail: bool = True,
    auto_remediate: bool = True,
) -> List[PipelineResult]:

    ordered = topo_sort(phases)
    results: List[PipelineResult] = []
    completed: set = set()
    skipping = resume_from is not None
    remediation_queue: List[Phase] = []

    eprint(f"\n{'='*60}")
    eprint(f"PIPELINE: {len(ordered)} phases")
    eprint(f"{'='*60}")
    for i, p in enumerate(ordered):
        deps = f" (after: {', '.join(p.depends_on)})" if p.depends_on else ""
        eprint(f"  {i+1}. [{p.task}] {p.id}{deps}")
    eprint("")

    for i, phase in enumerate(ordered):
        if skipping:
            if phase.id == resume_from:
                skipping = False
            else:
                eprint(f"[{i+1}/{len(ordered)}] SKIP {phase.id} (resuming from {resume_from})")
                completed.add(phase.id)
                continue

        # Check dependencies
        unmet = [d for d in phase.depends_on if d not in completed]
        if unmet:
            eprint(f"[{i+1}/{len(ordered)}] BLOCKED {phase.id} — unmet deps: {unmet}")
            if stop_on_fail:
                break
            continue

        eprint(f"\n[{i+1}/{len(ordered)}] PHASE: {phase.id}  task={phase.task}")
        eprint(f"  request: {phase.request[:100]}...")

        if dry_run:
            eprint("  DRY-RUN: would execute")
            completed.add(phase.id)
            results.append(PipelineResult(
                phase_id=phase.id, exit_code=0, attempts=0,
                elapsed_s=0, skipped=True, skip_reason="dry-run",
            ))
            continue

        result = run_phase(phase, repo_root)
        results.append(result)

        if result.skipped:
            completed.add(phase.id)
            continue

        if result.exit_code == 0:
            eprint(f"  PASS ({result.attempts} attempt(s), {result.elapsed_s:.0f}s)")
            completed.add(phase.id)
        else:
            tag = ""
            if result.loop_detected:
                tag = " [LOOP]"
            elif result.escalations:
                tag = f" [ESCALATED {len(result.escalations)}]"
            eprint(f"  FAIL (exit {result.exit_code}, {result.attempts} attempt(s), {result.elapsed_s:.0f}s){tag}")

            if result.escalations:
                for esc in result.escalations:
                    eprint(f"    ⚠ {esc.get('title', '?')}")

            # Auto-remediation: create a follow-up phase from escalations
            if auto_remediate and (result.escalations or result.loop_detected):
                escalations = result.escalations
                if result.loop_detected and not escalations:
                    escalations = [{
                        "title": f"stuck_loop_in_{phase.id}",
                        "body": (
                            f"Phase {phase.id} got stuck in a retry loop. "
                            f"The test command was: {phase.test_cmd}. "
                            f"The remaining failures are likely caused by code outside "
                            f"the original task scope. Read the test output, identify "
                            f"every failing test, and fix the root cause in the source."
                        ),
                    }]

                remedy = _build_remediation_phase(
                    phase.id, escalations, phase.test_cmd,
                )
                if remedy:
                    eprint(f"\n[pipeline] AUTO-REMEDIATION: queuing {remedy.id}")
                    eprint(f"  Will attempt to fix {len(escalations)} escalated issue(s)")
                    remediation_queue.append(remedy)
                    completed.add(phase.id)
                    continue

            if stop_on_fail:
                eprint(f"\n[pipeline] Stopping at {phase.id} due to failure.")
                break

    # Run queued remediations
    if remediation_queue and not dry_run:
        eprint(f"\n{'='*60}")
        eprint(f"REMEDIATION: {len(remediation_queue)} follow-up phase(s)")
        eprint(f"{'='*60}")

        for ri, remedy in enumerate(remediation_queue):
            eprint(f"\n[R{ri+1}/{len(remediation_queue)}] {remedy.id}")
            eprint(f"  request: {remedy.request[:100]}...")

            result = run_phase(remedy, repo_root)
            results.append(result)

            if result.exit_code == 0:
                eprint(f"  PASS ({result.attempts} attempt(s), {result.elapsed_s:.0f}s)")
                completed.add(remedy.id)
            else:
                tag = ""
                if result.loop_detected:
                    tag = " [LOOP]"
                elif result.escalations:
                    tag = f" [ESCALATED {len(result.escalations)}]"
                eprint(f"  FAIL (exit {result.exit_code}, {result.attempts} attempt(s), {result.elapsed_s:.0f}s){tag}")

                if result.escalations:
                    for esc in result.escalations:
                        eprint(f"    ⚠ {esc.get('title', '?')}")

                if stop_on_fail:
                    eprint(f"\n[pipeline] Stopping at {remedy.id} — remediation failed.")
                    break

    # Summary
    eprint(f"\n{'='*60}")
    eprint("PIPELINE SUMMARY")
    eprint(f"{'='*60}")
    for r in results:
        status = "SKIP" if r.skipped else ("PASS" if r.exit_code == 0 else "FAIL")
        tag = ""
        if r.loop_detected:
            tag = " ⟲LOOP"
        elif r.escalations:
            tag = f" ⚠ESC×{len(r.escalations)}"
        eprint(f"  {status:4s}  {r.phase_id}  ({r.attempts} attempts, {r.elapsed_s:.0f}s){tag}")

    # Escalation summary
    all_escalations = []
    for r in results:
        for esc in r.escalations:
            all_escalations.append((r.phase_id, esc))

    loops = [r for r in results if r.loop_detected]

    if all_escalations or loops:
        eprint(f"\n{'!'*60}")
        eprint("HUMAN ATTENTION REQUIRED")
        eprint(f"{'!'*60}")
        if all_escalations:
            eprint(f"\n{len(all_escalations)} escalation(s):")
            for phase_id, esc in all_escalations:
                eprint(f"  [{phase_id}] {esc.get('title', '?')}")
                body_lines = esc.get("body", "").strip().splitlines()
                for line in body_lines[:2]:
                    eprint(f"    {line}")
        if loops:
            eprint(f"\n{len(loops)} loop(s) detected:")
            for r in loops:
                eprint(f"  [{r.phase_id}] Agent stuck after {r.attempts} attempts")
        eprint(f"\nSee artifacts/agent/*/ESCALATION.md and LOOP_DETECTED.md for details.")

    failed = [r for r in results if not r.skipped and r.exit_code != 0]
    if failed:
        eprint(f"\n{len(failed)} phase(s) FAILED.")
    else:
        eprint(f"\nAll phases passed.")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Pipeline runner for the agent router.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Run a single pipeline
  python pipeline.py --pipeline pipelines/01_integration_fixes.json

  # Run multiple pipelines in sequence
  python pipeline.py --pipeline pipelines/01_integration_fixes.json \\
                     --pipeline pipelines/02_theory_and_verification.json \\
                     --pipeline pipelines/03_impl_docs_and_latex.json

  # Dry-run to see the plan
  python pipeline.py --pipeline pipelines/01_integration_fixes.json --dry-run

  # Resume from a specific phase
  python pipeline.py --pipeline pipelines/01_integration_fixes.json --resume-from fix_coords_tilt
""",
    )
    ap.add_argument("--pipeline", type=Path, action="append", dest="pipelines",
                    help="Path to pipeline JSON file (repeatable for multi-pipeline runs)")
    ap.add_argument("--phase", help="Run a single phase by ID from the pipeline")
    ap.add_argument("--resume-from", help="Skip phases before this ID")
    ap.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    ap.add_argument("--no-stop-on-fail", action="store_true", help="Continue past failures")
    ap.add_argument("--no-auto-remediate", action="store_true",
                    help="Disable auto-remediation (default: on)")
    args = ap.parse_args()

    repo_root = Path(__file__).parent.parent.parent.resolve()

    if not args.pipelines:
        eprint("ERROR: --pipeline is required (at least one)")
        return 2

    all_results: List[PipelineResult] = []

    for pipeline_path in args.pipelines:
        if not pipeline_path.exists():
            eprint(f"ERROR: pipeline file not found: {pipeline_path}")
            return 2

        data = json.loads(pipeline_path.read_text(encoding="utf-8"))
        pipeline_name = data.get("name", pipeline_path.stem)

        if len(args.pipelines) > 1:
            eprint(f"\n{'#'*60}")
            eprint(f"# PIPELINE: {pipeline_name}")
            eprint(f"# File: {pipeline_path}")
            eprint(f"{'#'*60}")

        phases = load_pipeline(pipeline_path)

        if args.phase:
            phases = [p for p in phases if p.id == args.phase]
            if not phases:
                eprint(f"WARNING: phase '{args.phase}' not found in {pipeline_path.name}, skipping")
                continue

        results = run_pipeline(
            phases, repo_root,
            resume_from=args.resume_from,
            dry_run=args.dry_run,
            stop_on_fail=not args.no_stop_on_fail,
            auto_remediate=not args.no_auto_remediate,
        )
        all_results.extend(results)

        failed = [r for r in results if not r.skipped and r.exit_code != 0]
        if failed and not args.no_stop_on_fail:
            eprint(f"\n[master] Stopping after {pipeline_name} due to failures.")
            break

    if len(args.pipelines) > 1:
        eprint(f"\n{'#'*60}")
        eprint("MASTER SUMMARY")
        eprint(f"{'#'*60}")
        for r in all_results:
            status = "SKIP" if r.skipped else ("PASS" if r.exit_code == 0 else "FAIL")
            eprint(f"  {status:4s}  {r.phase_id}  ({r.attempts} attempts, {r.elapsed_s:.0f}s)")
        total_failed = [r for r in all_results if not r.skipped and r.exit_code != 0]
        if total_failed:
            eprint(f"\n{len(total_failed)} phase(s) FAILED across all pipelines.")
        else:
            eprint(f"\nAll {len(all_results)} phases passed across all pipelines.")

    failed = [r for r in all_results if not r.skipped and r.exit_code != 0]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
