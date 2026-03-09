#!/usr/bin/env python3
"""
agent_watcher.py — Live monitor for the multi-agent pipeline.

Watches the artifacts directory for new files and displays a color-coded
timeline of agent activity: prompts sent, model outputs received, files
written, test results, retries, and handoffs between phases.

Usage:
    # Watch mode: run in a separate terminal while the pipeline runs
    python tools/agent_watcher.py

    # Watch a specific task only
    python tools/agent_watcher.py --task implement_code

    # Replay: show what already happened (don't wait for new events)
    python tools/agent_watcher.py --replay

    # Pipe mode: pipe pipeline output through the watcher
    python tools/agent_router/pipeline.py --pipeline ... 2>&1 | python tools/agent_watcher.py --pipe
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "agent"

# ---------------------------------------------------------------------------
# ANSI colors
# ---------------------------------------------------------------------------

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"
    BG_RED  = "\033[41m"
    BG_GREEN = "\033[42m"

    @staticmethod
    def disable():
        for attr in dir(C):
            if attr.isupper() and not attr.startswith("_"):
                setattr(C, attr, "")


if not sys.stdout.isatty():
    C.disable()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def header(text: str) -> str:
    try:
        w = min(os.get_terminal_size().columns, 80)
    except OSError:
        w = 80
    pad = max(0, w - len(text) - 4)
    return f"{C.BOLD}{C.CYAN}{'═' * 2} {text} {'═' * pad}{C.RESET}"


def phase_banner(phase_id: str, task: str, status: str = "RUNNING") -> str:
    colors = {
        "RUNNING": C.YELLOW,
        "PASS": C.GREEN,
        "FAIL": C.RED,
        "SKIP": C.DIM,
    }
    color = colors.get(status, C.WHITE)
    icon = {"RUNNING": "▶", "PASS": "✓", "FAIL": "✗", "SKIP": "⊘"}.get(status, "?")
    return (
        f"\n{color}{C.BOLD}{icon} Phase: {phase_id}  "
        f"[task={task}]  {status}{C.RESET}"
    )


def ts_now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s"


def truncate(text: str, max_len: int = 120) -> str:
    text = text.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


# ---------------------------------------------------------------------------
# Artifact file classifier
# ---------------------------------------------------------------------------

def classify_artifact(name: str) -> tuple[str, str]:
    """Return (kind, timestamp_str) for an artifact filename."""
    m = re.match(r"(\d{8}-\d{6})_(.+)", name)
    if not m:
        return ("unknown", "")
    ts, rest = m.group(1), m.group(2)

    if rest == "prompt.txt":
        return ("prompt", ts)
    elif rest == "review_prompt.txt":
        return ("review_prompt", ts)
    elif rest == "review_output.txt":
        return ("review_output", ts)
    elif rest == "output.txt":
        return ("output", ts)
    elif rest.startswith("postcmd_review_"):
        return ("review_test", ts)
    elif rest.startswith("postcmd_"):
        return ("test", ts)
    elif rest == "NO_FILE_BLOCKS.md":
        return ("no_blocks", ts)
    elif rest == "WRITE_ERROR.md":
        return ("write_error", ts)
    elif rest == "ESCALATION.md":
        return ("escalation", ts)
    elif rest == "LOOP_DETECTED.md":
        return ("loop_detected", ts)
    else:
        return ("other", ts)


def parse_artifact_ts(ts_str: str) -> Optional[datetime]:
    try:
        return datetime.strptime(ts_str, "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def summarize_output(path: Path) -> dict:
    """Extract key info from a model output artifact."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    files = re.findall(r"(?:^|\n)FILE:\s*([^\n]+)", text)
    char_count = len(text)
    line_count = text.count("\n")
    return {
        "files": [f.strip() for f in files],
        "chars": char_count,
        "lines": line_count,
    }


def summarize_test(path: Path) -> dict:
    """Extract pass/fail summary from a test output artifact."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    passed = failed = errors = skipped = 0
    m = re.search(r"(\d+) passed", text)
    if m:
        passed = int(m.group(1))
    m = re.search(r"(\d+) failed", text)
    if m:
        failed = int(m.group(1))
    m = re.search(r"(\d+) error", text)
    if m:
        errors = int(m.group(1))
    m = re.search(r"(\d+) skipped", text)
    if m:
        skipped = int(m.group(1))

    # Grab last few lines of failure output
    lines = text.strip().splitlines()
    tail = lines[-5:] if lines else []

    return {
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "tail": tail,
    }


def summarize_prompt(path: Path) -> dict:
    """Extract the user request from a prompt artifact."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    m = re.search(r"USER REQUEST\s*[-=]*\s*\n(.*?)(?:\n\n|\n[-=]{3,}|\Z)", text, re.DOTALL)
    request = m.group(1).strip() if m else ""
    return {"request": request, "chars": len(text)}


# ---------------------------------------------------------------------------
# Event display
# ---------------------------------------------------------------------------

def print_event(kind: str, ts_str: str, task: str, details: dict):
    ts_dt = parse_artifact_ts(ts_str)
    time_label = ts_dt.strftime("%H:%M:%S") if ts_dt else ts_str

    if kind == "prompt":
        req = details.get("request", "")
        chars = details.get("chars", 0)
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.BLUE}📤 PROMPT SENT{C.RESET}  "
            f"({chars:,} chars)"
        )
        if req:
            print(f"           {C.DIM}{truncate(req, 100)}{C.RESET}")

    elif kind == "output":
        files = details.get("files", [])
        chars = details.get("chars", 0)
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.MAGENTA}📥 MODEL OUTPUT{C.RESET}  "
            f"({chars:,} chars, {len(files)} file blocks)"
        )
        for f in files[:8]:
            print(f"           {C.CYAN}→ {f}{C.RESET}")
        if len(files) > 8:
            print(f"           {C.DIM}  ... and {len(files) - 8} more{C.RESET}")

    elif kind == "test":
        p = details.get("passed", 0)
        f = details.get("failed", 0)
        e = details.get("errors", 0)
        s = details.get("skipped", 0)
        if f == 0 and e == 0:
            icon = f"{C.GREEN}✓ TESTS PASSED{C.RESET}"
        else:
            icon = f"{C.RED}✗ TESTS FAILED{C.RESET}"
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{icon}  "
            f"({p} passed, {f} failed, {e} errors, {s} skipped)"
        )
        if f > 0 or e > 0:
            for line in details.get("tail", [])[-3:]:
                print(f"           {C.RED}{truncate(line, 100)}{C.RESET}")

    elif kind == "no_blocks":
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.YELLOW}⚠ NO FILE BLOCKS{C.RESET}  "
            f"(model returned prose only)"
        )

    elif kind == "review_prompt":
        chars = details.get("chars", 0)
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.MAGENTA}🔍 REVIEW SENT{C.RESET}  "
            f"({chars:,} chars)"
        )

    elif kind == "review_output":
        files = details.get("files", [])
        chars = details.get("chars", 0)
        if not files:
            print(
                f"  {C.DIM}{time_label}{C.RESET}  "
                f"{C.GREEN}🔍 REVIEW: LGTM{C.RESET}  "
                f"({chars:,} chars)"
            )
        else:
            print(
                f"  {C.DIM}{time_label}{C.RESET}  "
                f"{C.YELLOW}🔍 REVIEW: {len(files)} fix(es){C.RESET}  "
                f"({chars:,} chars)"
            )
            for f in files[:5]:
                print(f"           {C.YELLOW}→ {f}{C.RESET}")

    elif kind == "review_test":
        p = details.get("passed", 0)
        f = details.get("failed", 0)
        e = details.get("errors", 0)
        s = details.get("skipped", 0)
        if f == 0 and e == 0:
            icon = f"{C.GREEN}✓ POST-REVIEW TESTS PASSED{C.RESET}"
        else:
            icon = f"{C.RED}✗ POST-REVIEW TESTS FAILED{C.RESET}"
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{icon}  "
            f"({p} passed, {f} failed, {e} errors, {s} skipped)"
        )

    elif kind == "write_error":
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.RED}💥 WRITE ERROR{C.RESET}"
        )

    elif kind == "escalation":
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.RED}{C.BOLD}⚠ ESCALATION — human attention needed{C.RESET}"
        )
        esc_path = details.get("path")
        if esc_path:
            try:
                content = Path(esc_path).read_text()
                for line in content.splitlines()[:8]:
                    if line.startswith("## ESCALATE:"):
                        print(f"           {C.RED}{line}{C.RESET}")
                    elif line.strip():
                        print(f"           {C.DIM}{line}{C.RESET}")
            except Exception:
                pass

    elif kind == "loop_detected":
        print(
            f"  {C.DIM}{time_label}{C.RESET}  "
            f"{C.YELLOW}{C.BOLD}⟲ LOOP DETECTED — agent stuck, broke retry loop{C.RESET}"
        )


# ---------------------------------------------------------------------------
# Pipe mode: parse pipeline stderr in real-time
# ---------------------------------------------------------------------------

def run_pipe_mode():
    """Read pipeline/router output from stdin and colorize it."""
    print(header("Agent Pipeline — Live Feed"))
    print()

    for raw_line in sys.stdin:
        line = raw_line.rstrip("\n")

        # Pipeline banners
        if line.startswith("=") and "PIPELINE" in line:
            print(f"\n{C.BOLD}{C.CYAN}{line}{C.RESET}")
            continue
        if line.startswith("="):
            print(f"{C.CYAN}{line}{C.RESET}")
            continue

        # Phase headers
        m = re.match(r"\s*\[(\d+)/(\d+)\]\s+PHASE:\s+(\S+)\s+task=(\S+)", line)
        if m:
            idx, total, phase_id, task = m.groups()
            print(phase_banner(phase_id, task))
            continue

        # Skip
        if "SKIP:" in line:
            print(f"  {C.DIM}⊘ {line.strip()}{C.RESET}")
            continue

        # Review tags
        if "[review]" in line:
            stripped = re.sub(r"^\s*\|\s*", "", line)
            if "LGTM" in stripped:
                print(f"  {C.GREEN}{stripped}{C.RESET}")
            elif "ERROR" in stripped:
                print(f"  {C.RED}{stripped}{C.RESET}")
            elif "found issues" in stripped or "fix" in stripped.lower():
                print(f"  {C.YELLOW}{stripped}{C.RESET}")
            elif "PASSED" in stripped:
                print(f"  {C.GREEN}{stripped}{C.RESET}")
            else:
                print(f"  {C.MAGENTA}{stripped}{C.RESET}")
            continue

        # Pre-flight tags
        if "[preflight]" in line:
            stripped = re.sub(r"^\s*\|\s*", "", line)
            if "✗" in stripped or "failed" in stripped.lower():
                print(f"  {C.RED}{stripped}{C.RESET}")
            elif "✓" in stripped:
                print(f"  {C.GREEN}{stripped}{C.RESET}")
            else:
                print(f"  {C.YELLOW}{stripped}{C.RESET}")
            continue

        # Router tags
        if "[router]" in line:
            stripped = re.sub(r"^\s*\|\s*", "", line)

            if "ERROR" in stripped:
                print(f"  {C.RED}{stripped}{C.RESET}")
            elif "SUCCESS" in stripped:
                print(f"  {C.GREEN}{C.BOLD}{stripped}{C.RESET}")
            elif "FAILED" in stripped or "tests FAILED" in stripped:
                print(f"  {C.RED}{stripped}{C.RESET}")
            elif "tests PASSED" in stripped or "✓" in stripped:
                print(f"  {C.GREEN}{stripped}{C.RESET}")
            elif "Calling" in stripped:
                print(f"  {C.BLUE}⏳ {stripped}{C.RESET}")
            elif "Response received" in stripped:
                print(f"  {C.MAGENTA}{stripped}{C.RESET}")
            elif "Running tests" in stripped:
                print(f"  {C.YELLOW}🧪 {stripped}{C.RESET}")
            elif "Tests finished" in stripped:
                print(f"  {C.CYAN}{stripped}{C.RESET}")
            elif "pre-flight" in stripped:
                print(f"  {C.YELLOW}{stripped}{C.RESET}")
            elif "wrote" in stripped:
                print(f"  {C.CYAN}{stripped}{C.RESET}")
            elif "attempt" in stripped:
                print(f"  {C.YELLOW}{stripped}{C.RESET}")
            elif "task=" in stripped:
                print(f"  {C.BLUE}{stripped}{C.RESET}")
            else:
                print(f"  {stripped}")
            continue

        # Stream progress
        if "[stream]" in line:
            stripped = re.sub(r"^\s*\|\s*", "", line)
            if "FILE:" in stripped:
                print(f"  {C.CYAN}{stripped}{C.RESET}")
            elif "done:" in stripped:
                print(f"  {C.DIM}{stripped}{C.RESET}")
            continue

        # Pipeline summary lines
        m_summary = re.match(r"\s*(SKIP|FAIL|OK)\s+(\S+)\s+\((.+)\)", line)
        if m_summary:
            status, phase_id, info = m_summary.groups()
            color = {
                "OK": C.GREEN, "FAIL": C.RED, "SKIP": C.DIM
            }.get(status, C.WHITE)
            icon = {"OK": "✓", "FAIL": "✗", "SKIP": "⊘"}.get(status, " ")
            print(f"  {color}{icon} {phase_id:20s} {info}{C.RESET}")
            continue

        # Indented pipe output from pipeline.py
        if line.startswith("  | "):
            inner = line[4:]
            if "[preflight]" in inner:
                if "✗" in inner or "failed" in inner.lower():
                    print(f"  {C.RED}{inner}{C.RESET}")
                elif "✓" in inner:
                    print(f"  {C.GREEN}{inner}{C.RESET}")
                else:
                    print(f"  {C.YELLOW}{inner}{C.RESET}")
            elif "[router]" in inner:
                if "ESCALATION REPORT" in inner or "HUMAN ATTENTION" in inner:
                    print(f"\n  {C.RED}{C.BOLD}{inner}{C.RESET}")
                elif "ESCALATE:" in inner or "⚠" in inner:
                    print(f"  {C.RED}{inner}{C.RESET}")
                elif "LOOP DETECTED" in inner or "STUCK" in inner:
                    print(f"\n  {C.YELLOW}{C.BOLD}{inner}{C.RESET}")
                elif "ERROR" in inner:
                    print(f"  {C.RED}{inner}{C.RESET}")
                elif "SUCCESS" in inner:
                    print(f"  {C.GREEN}{C.BOLD}{inner}{C.RESET}")
                elif "ESCALATED" in inner:
                    print(f"  {C.RED}{C.BOLD}{inner}{C.RESET}")
                elif "FAILED" in inner:
                    print(f"  {C.RED}{inner}{C.RESET}")
                elif "PASSED" in inner or "✓" in inner:
                    print(f"  {C.GREEN}{inner}{C.RESET}")
                elif "Calling" in inner:
                    print(f"  {C.BLUE}⏳ {inner}{C.RESET}")
                elif "Response received" in inner:
                    print(f"  {C.MAGENTA}{inner}{C.RESET}")
                elif "Running tests" in inner:
                    print(f"  {C.YELLOW}🧪 {inner}{C.RESET}")
                elif "Tests finished" in inner:
                    print(f"  {C.CYAN}{inner}{C.RESET}")
                elif "pre-flight" in inner:
                    print(f"  {C.YELLOW}{inner}{C.RESET}")
                elif "wrote" in inner:
                    print(f"  {C.CYAN}{inner}{C.RESET}")
                elif "attempt" in inner:
                    print(f"  {C.YELLOW}{inner}{C.RESET}")
                else:
                    print(f"  {inner}")
            elif "[review]" in inner:
                if "LGTM" in inner:
                    print(f"  {C.GREEN}{inner}{C.RESET}")
                elif "ERROR" in inner:
                    print(f"  {C.RED}{inner}{C.RESET}")
                elif "found issues" in inner or "fix" in inner.lower():
                    print(f"  {C.YELLOW}{inner}{C.RESET}")
                elif "PASSED" in inner or "✓" in inner:
                    print(f"  {C.GREEN}{inner}{C.RESET}")
                elif "Calling" in inner or "prompt" in inner:
                    print(f"  {C.BLUE}⏳ {inner}{C.RESET}")
                elif "Response received" in inner:
                    print(f"  {C.MAGENTA}{inner}{C.RESET}")
                elif "Re-running tests" in inner:
                    print(f"  {C.YELLOW}🧪 {inner}{C.RESET}")
                elif "Tests finished" in inner:
                    print(f"  {C.CYAN}{inner}{C.RESET}")
                else:
                    print(f"  {C.MAGENTA}{inner}{C.RESET}")
            elif "[stream]" in inner:
                if "FILE:" in inner:
                    print(f"  {C.CYAN}{inner}{C.RESET}")
                elif "done:" in inner:
                    print(f"  {C.DIM}{inner}{C.RESET}")
            else:
                print(f"  {C.DIM}{inner}{C.RESET}")
            continue

        # Pipeline-level escalation / loop summary
        if "HUMAN ATTENTION REQUIRED" in line:
            print(f"\n{C.RED}{C.BOLD}{'!'*60}")
            print(f"{line}")
            print(f"{'!'*60}{C.RESET}")
            continue
        if "escalation(s)" in line or "loop(s) detected" in line:
            print(f"  {C.RED}{C.BOLD}{line}{C.RESET}")
            continue
        if line.strip().startswith("⚠") or line.strip().startswith("⟲"):
            print(f"  {C.RED}{line}{C.RESET}")
            continue
        if "⚠ESC" in line or "⟲LOOP" in line:
            print(f"  {C.RED}{line}{C.RESET}")
            continue

        # Pipeline result lines
        if "FAIL" in line and "phase(s)" in line:
            print(f"\n{C.RED}{C.BOLD}{line}{C.RESET}")
            continue
        if "All phases" in line and ("passed" in line.lower() or "succeeded" in line.lower()):
            print(f"\n{C.GREEN}{C.BOLD}{line}{C.RESET}")
            continue

        # Anything else
        if line.strip():
            print(line)

    print(f"\n{header('Feed ended')}")


# ---------------------------------------------------------------------------
# Watch mode: monitor artifacts directory for new files
# ---------------------------------------------------------------------------

def scan_artifacts(base: Path, task_filter: Optional[str] = None) -> List[tuple]:
    """Scan artifacts directory and return sorted list of (mtime, task, path, kind, ts_str)."""
    events = []
    if not base.exists():
        return events

    for task_dir in sorted(base.iterdir()):
        if not task_dir.is_dir():
            continue
        task = task_dir.name
        if task_filter and task != task_filter:
            continue
        for f in task_dir.iterdir():
            if not f.is_file():
                continue
            kind, ts_str = classify_artifact(f.name)
            if kind == "unknown":
                continue
            events.append((f.stat().st_mtime, task, f, kind, ts_str))

    events.sort(key=lambda x: x[0])
    return events


def run_watch_mode(task_filter: Optional[str], replay: bool):
    """Watch artifacts directory for new files and display events."""
    print(header("Agent Watcher — Monitoring artifacts/agent/"))
    if task_filter:
        print(f"  Filtering: task={task_filter}")
    print(f"  Artifacts dir: {ARTIFACTS_DIR}")
    print()

    seen: Set[str] = set()
    current_task: Optional[str] = None

    if not replay:
        # Mark all existing files as seen (only show new ones)
        for _, task, path, kind, ts_str in scan_artifacts(ARTIFACTS_DIR, task_filter):
            seen.add(str(path))
        print(f"  {C.DIM}Skipped {len(seen)} existing artifact(s). Watching for new activity...{C.RESET}")
        print(f"  {C.DIM}(Use --replay to see historical events){C.RESET}")
        print()

    try:
        while True:
            events = scan_artifacts(ARTIFACTS_DIR, task_filter)
            new_events = [(mt, task, path, kind, ts_str)
                         for mt, task, path, kind, ts_str in events
                         if str(path) not in seen]

            for mtime, task, path, kind, ts_str in new_events:
                seen.add(str(path))

                if task != current_task:
                    current_task = task
                    print(f"\n{C.BOLD}{C.BLUE}┌─ Task: {task} {'─' * max(0, 50 - len(task))}{C.RESET}")

                if kind == "prompt":
                    details = summarize_prompt(path)
                elif kind == "review_prompt":
                    details = {"chars": path.stat().st_size}
                elif kind in ("output", "review_output"):
                    details = summarize_output(path)
                elif kind in ("test", "review_test"):
                    details = summarize_test(path)
                elif kind in ("escalation", "loop_detected"):
                    details = {"path": str(path)}
                else:
                    details = {}

                print_event(kind, ts_str, task, details)

            if replay and not new_events:
                if events:
                    print(f"\n  {C.DIM}── Replay complete: {len(events)} event(s) ──{C.RESET}")
                else:
                    print(f"  {C.DIM}No artifacts found.{C.RESET}")
                break

            if not replay:
                time.sleep(1.5)

    except KeyboardInterrupt:
        print(f"\n\n{header('Watcher stopped')}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Live monitor for the multi-agent pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Watch for new activity (run in separate terminal)
  python tools/agent_watcher.py

  # Replay all past events
  python tools/agent_watcher.py --replay

  # Pipe pipeline output for colorized display
  python tools/agent_router/pipeline.py ... 2>&1 | python tools/agent_watcher.py --pipe

  # Watch only gpu_kernels tasks
  python tools/agent_watcher.py --task gpu_kernels
""",
    )
    parser.add_argument(
        "--pipe", action="store_true",
        help="Read pipeline/router output from stdin and colorize it.",
    )
    parser.add_argument(
        "--replay", action="store_true",
        help="Show all past events instead of waiting for new ones.",
    )
    parser.add_argument(
        "--task", type=str, default=None,
        help="Filter to a specific task type (e.g., implement_code, gpu_kernels).",
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="Disable ANSI color output.",
    )

    args = parser.parse_args()

    if args.no_color:
        C.disable()

    if args.pipe:
        run_pipe_mode()
    else:
        run_watch_mode(task_filter=args.task, replay=args.replay)


if __name__ == "__main__":
    main()
