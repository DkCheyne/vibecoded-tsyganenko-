#!/usr/bin/env python3
"""
router.py — project-agnostic multi-provider LLM router for VS Code workflows.

Key ideas:
- Route by task class (doc/spec vs code vs verify).
- Keep repo memory in files, not chat context.
- Enforce output contracts via simple "FILE:" blocks.
- Provide dry-run mode for safe iteration.

Providers supported:
- OpenAI (Chat Completions style endpoint)
- Anthropic (Messages endpoint)

This is a baseline; customize prompt templates and context gatherers per repo.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Auto-load .env file from repo root so API keys are always available.
_repo_root = Path(__file__).resolve().parent.parent.parent
_dotenv_path = _repo_root / ".env"
if _dotenv_path.exists():
    with open(_dotenv_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#"):
                _line = _line.removeprefix("export ")
                if "=" in _line:
                    _key, _, _val = _line.partition("=")
                    os.environ.setdefault(_key.strip(), _val.strip())

# Optional dependency: httpx (recommended).
try:
    import httpx  # type: ignore
except Exception:
    httpx = None  # noqa: N816


# -----------------------------
# Configuration
# -----------------------------

DEFAULT_CONFIG = {
    "models": {
        # Set these to what you actually use.
        "openai": {
            "model": "gpt-5",  # change as desired
            "base_url": "https://api.openai.com/v1",
        },
        "anthropic": {
            "model": "claude-3-5-sonnet-20241022",  # change as desired
            "base_url": "https://api.anthropic.com/v1",
        },
    },
    "routing": {
        # Default routing by task class
        "doc_spec": "openai",
        "research": "openai",
        "verification": "openai",
        "implement_code": "anthropic",
        "refactor": "anthropic",
        "gpu_kernels": "anthropic",
        "viz": "anthropic",
    },
    "paths": {
        "prompts_dir": "tools/agent_router/prompts",
        "artifacts_dir": "artifacts/agent",
        "handoff_template": "docs/dev/HANDOFF_TEMPLATE.md",
        "agent_md": "AGENT.md",
    },
    "context": {
        # How much local context to include
        "max_chars_per_file": 12000,
        "max_files": 8,
        # Globs to consider when --context auto is used
        "default_globs": [
            "AGENT.md",
            "docs/dev/HANDOFF_TEMPLATE.md",
            "docs/theory/**/*.md",
            "src/**/*.py",
            "src/**/*.cu",
            "src/**/*.cuh",
            "src/**/*.cpp",
            "src/**/*.h",
            "tests/**/*.py",
            "bench/**/*.py",
        ],
        # Exclusions
        "exclude_globs": [
            ".git/**",
            "**/__pycache__/**",
            "**/.pytest_cache/**",
            "**/node_modules/**",
            "dist/**",
            "build/**",
            ".venv/**",
            "venv/**",
        ],
    },
    "output": {
        "require_file_blocks_for_write": True,
        "file_block_header": "FILE:",
    },
}


@dataclasses.dataclass
class RouteDecision:
    provider: str  # "openai" | "anthropic"
    model: str
    reason: str


# -----------------------------
# Utilities
# -----------------------------

def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(read_text(path))


def safe_relpath(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def run_cmd(cmd: List[str], cwd: Path) -> Tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        return p.returncode, p.stdout
    except FileNotFoundError:
        return 127, f"Command not found: {cmd[0]}"
    except Exception as ex:
        return 1, f"Command failed: {ex}"


def _count_test_failures(test_output: str) -> int:
    """Parse pytest output to count the number of FAILED tests."""
    import re
    m = re.search(r"(\d+) failed", test_output)
    return int(m.group(1)) if m else 0


def _count_test_passed(test_output: str) -> int:
    """Parse pytest output to count the number of passed tests."""
    import re
    m = re.search(r"(\d+) passed", test_output)
    return int(m.group(1)) if m else 0


# -----------------------------
# Config loading
# -----------------------------

def load_config(repo_root: Path) -> dict:
    """
    Load config from (in order):
      1) tools/agent_router/config.json
      2) tools/agent_router/config.local.json (ignored by git usually)
      3) DEFAULT_CONFIG
    Merge shallowly for simplicity.
    """
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy via json
    cfg_paths = [
        repo_root / "tools" / "agent_router" / "config.json",
        repo_root / "tools" / "agent_router" / "config.local.json",
    ]
    for p in cfg_paths:
        if p.exists():
            user_cfg = load_json(p)
            cfg = shallow_merge(cfg, user_cfg)
    return cfg


def shallow_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = shallow_merge(out[k], v)
        else:
            out[k] = v
    return out


# -----------------------------
# Routing logic
# -----------------------------

def decide_route(task: str, cfg: dict, provider_override: Optional[str], model_override: Optional[str]) -> RouteDecision:
    routing = cfg.get("routing", {})
    models = cfg.get("models", {})

    if provider_override and provider_override != "auto":
        prov = provider_override
        model = model_override or models.get(prov, {}).get("model", "")
        return RouteDecision(provider=prov, model=model, reason=f"Forced by --provider {provider_override}")

    # Auto route
    prov = routing.get(task)
    if not prov:
        # Fallback heuristic
        if "doc" in task or "spec" in task or "research" in task or "verif" in task:
            prov = "openai"
            reason = "Heuristic: docs/spec/research/verification → openai"
        else:
            prov = "anthropic"
            reason = "Heuristic: code/implementation → anthropic"
    else:
        reason = f"Config routing: task '{task}' → {prov}"

    model = model_override or models.get(prov, {}).get("model", "")
    return RouteDecision(provider=prov, model=model, reason=reason)


# -----------------------------
# Prompt assembly
# -----------------------------

PROMPT_HEADER = """\
You are an engineering agent operating inside a repository.

Hard constraints:
- Do not invent files or APIs.
- If you make assumptions, list them explicitly.
- Prefer writing to files using FILE blocks.
- When editing code, include minimal tests or a runnable snippet.
- Keep changes minimal and targeted.

Output format:
- If you are asked to create/modify files, respond with one or more blocks of:
  FILE: relative/path.ext
  <full file contents>
- Otherwise, respond in Markdown.
"""


def load_task_prompt(prompts_dir: Path, task: str) -> str:
    """
    Loads a task prompt template from prompts/<task>.md.
    If missing, use a generic template.
    """
    p = prompts_dir / f"{task}.md"
    if p.exists():
        return read_text(p)
    # Generic template
    return textwrap.dedent(f"""\
    TASK: {task}

    Produce the deliverables required for this task following the repository's AGENT.md.
    If code changes are needed, output FILE blocks.
    If documentation is needed, output FILE blocks under /docs.
    Always include a Validation section describing how to test/verify.
    """)


def gather_context(
    repo_root: Path,
    cfg: dict,
    context_mode: str,
    context_paths: Optional[List[str]],
) -> str:
    """
    context_mode:
      - "none": no context
      - "auto": gather from default globs (limited)
      - "paths": gather from explicit paths passed via --context-path
    """
    if context_mode == "none":
        return ""

    max_chars = int(cfg["context"].get("max_chars_per_file", 12000))
    max_files = int(cfg["context"].get("max_files", 8))

    files: List[Path] = []

    if context_mode == "paths":
        if not context_paths:
            return ""
        for p in context_paths:
            pp = (repo_root / p).resolve()
            if pp.exists() and pp.is_file():
                files.append(pp)
    elif context_mode == "auto":
        # Very lightweight globbing without external deps:
        include = cfg["context"].get("default_globs", [])
        exclude = cfg["context"].get("exclude_globs", [])
        files = glob_limited(repo_root, include, exclude, max_files=max_files)
    else:
        return ""

    # Truncate and format
    blocks: List[str] = []
    for f in files[:max_files]:
        rel = safe_relpath(f, repo_root)
        txt = read_text(f)
        if len(txt) > max_chars:
            txt = txt[:max_chars] + "\n\n...[truncated]...\n"
        blocks.append(f"---\nCONTEXT FILE: {rel}\n---\n{txt}\n")
    return "\n".join(blocks).strip()


def glob_limited(repo_root: Path, include_globs: List[str], exclude_globs: List[str], max_files: int) -> List[Path]:
    """
    Simple include/exclude glob resolver.
    """
    matched: List[Path] = []
    excluded: set[Path] = set()

    for eg in exclude_globs:
        for p in repo_root.glob(eg):
            excluded.add(p)

    for ig in include_globs:
        for p in repo_root.glob(ig):
            if p in excluded:
                continue
            if p.is_file():
                matched.append(p)

    # De-dup, stable-ish ordering
    uniq: List[Path] = []
    seen = set()
    for p in matched:
        rp = str(p)
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)

    # Prefer “structural” files first if present
    priority = [
        repo_root / "AGENT.md",
        repo_root / "docs" / "dev" / "HANDOFF_TEMPLATE.md",
    ]
    prioritized = [p for p in priority if p in uniq]
    rest = [p for p in uniq if p not in prioritized]
    return (prioritized + rest)[:max_files]


def build_prompt(
    repo_root: Path,
    cfg: dict,
    task: str,
    user_request: str,
    context: str,
    extra: Optional[str],
) -> str:
    prompts_dir = repo_root / cfg["paths"]["prompts_dir"]
    task_prompt = load_task_prompt(prompts_dir, task)

    parts = [
        PROMPT_HEADER.strip(),
        "",
        f"REPO ROOT: {repo_root.name}",
        "",
        "AGENT CONTRACT (if present):",
        f"- See {cfg['paths'].get('agent_md','AGENT.md')}",
        "",
        "TASK TEMPLATE:",
        task_prompt.strip(),
        "",
        "USER REQUEST:",
        user_request.strip(),
    ]

    if extra:
        parts.extend(["", "EXTRA CONSTRAINTS / NOTES:", extra.strip()])

    if context:
        parts.extend(["", "REPOSITORY CONTEXT:", context])

    return "\n".join(parts).strip()


# -----------------------------
# Response parsing: FILE blocks
# -----------------------------

FILE_BLOCK_RE = re.compile(
    r"(^|\n)FILE:\s*(?P<path>[^\n]+)\n(?P<body>.*?)(?=\nFILE:\s*[^\n]+\n|\Z)",
    re.DOTALL,
)

def _strip_code_fences(body: str) -> str:
    """Strip markdown code fences wrapping a FILE block body.

    Models often emit:
        FILE: path/to/file.py
        ```python
        <code>
        ```
        (optional prose before next FILE block)

    This unwraps to just <code>.
    """
    stripped = body.strip()
    if not stripped.startswith("```"):
        return body
    first_nl = stripped.find("\n")
    if first_nl < 0:
        return body
    last_fence = stripped.rfind("\n```")
    if last_fence > first_nl:
        return stripped[first_nl + 1 : last_fence]
    return body


def _strip_trailing_prose(path: str, body: str) -> str:
    """Strip non-code prose that models append after Python code.

    Models frequently append a markdown section like:
        ## What went wrong
        **Fix — two-pronged approach**:
        ...
    after the last line of Python. This is not valid Python and causes
    SyntaxError on import.
    """
    if not path.endswith(".py"):
        return body
    import ast
    try:
        ast.parse(body)
        return body
    except SyntaxError:
        pass

    lines = body.splitlines(keepends=True)
    for cut in range(len(lines), 0, -1):
        candidate = "".join(lines[:cut])
        try:
            ast.parse(candidate)
            if cut < len(lines):
                eprint(f"[router] Stripped {len(lines) - cut} lines of trailing prose from {path}")
            return candidate
        except SyntaxError:
            continue
    return body


def parse_file_blocks(text: str) -> List[Tuple[str, str]]:
    """Extract FILE blocks from model output.

    Returns list of (relative_path, content).
    """
    out: List[Tuple[str, str]] = []
    for m in FILE_BLOCK_RE.finditer(text):
        path = m.group("path").strip()
        body = m.group("body")
        if body.startswith("\n"):
            body = body[1:]
        body = _strip_code_fences(body)
        body = _strip_trailing_prose(path, body)
        body = body.rstrip() + "\n"
        out.append((path, body))
    return out


def _backup_dir(repo_root: Path) -> Path:
    """Return (and create) the .backups/ directory inside artifacts/agent/."""
    d = repo_root / "artifacts" / "agent" / ".backups"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _backup_file(repo_root: Path, dest: Path) -> None:
    """Snapshot an existing file before overwriting it."""
    if not dest.exists():
        return
    import shutil
    from datetime import datetime as _dt
    ts = _dt.now().strftime("%Y%m%d-%H%M%S")
    rel = dest.relative_to(repo_root)
    backup = _backup_dir(repo_root) / f"{ts}_{str(rel).replace('/', '__')}"
    shutil.copy2(dest, backup)
    eprint(f"[backup] {rel} → {backup.name}")


def apply_file_blocks(repo_root: Path, blocks: List[Tuple[str, str]]) -> List[Path]:
    written: List[Path] = []
    seen_paths: Dict[str, int] = {}
    deduped: List[Tuple[str, str]] = []
    for rel_path, content in blocks:
        norm = rel_path.replace("\\", "/").lstrip("/")
        if norm in seen_paths:
            eprint(f"[router] WARNING: duplicate FILE block for '{norm}' — keeping first occurrence, skipping duplicate")
            continue
        seen_paths[norm] = len(deduped)
        deduped.append((norm, content))

    for rel_path, content in deduped:
        if ".." in Path(rel_path).parts:
            raise ValueError(f"Refusing to write path with '..': {rel_path}")
        dest = (repo_root / rel_path).resolve()
        if repo_root not in dest.parents and dest != repo_root:
            raise ValueError(f"Refusing to write outside repo: {dest}")

        new_lines = content.count("\n")
        if dest.exists():
            old_lines = dest.read_text(encoding="utf-8").count("\n")
            if old_lines > 50 and new_lines < old_lines * 0.4:
                eprint(
                    f"[guard] BLOCKED write to {rel_path}: "
                    f"existing file has {old_lines} lines, replacement has {new_lines} lines "
                    f"({new_lines/old_lines:.0%}). This looks like a destructive rewrite. "
                    f"Skipping — the agent should patch, not replace."
                )
                continue
            _backup_file(repo_root, dest)

        write_text(dest, content)
        written.append(dest)
    return written


# -----------------------------
# Provider clients
# -----------------------------

def require_httpx() -> None:
    if httpx is None:
        raise RuntimeError("Missing dependency: httpx. Install with: pip install httpx")


class StreamProgress:
    """Tracks and displays streaming progress to stderr."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model
        self.chunks: List[str] = []
        self.token_count = 0
        self.file_blocks_seen: List[str] = []
        self.start = time.monotonic()
        self._last_status_len = 0

    def feed(self, text: str) -> None:
        self.chunks.append(text)
        self.token_count += 1
        full = "".join(self.chunks)
        current_files = re.findall(r"(?:^|\n)FILE:\s*([^\n]+)", full)
        if len(current_files) > len(self.file_blocks_seen):
            for f in current_files[len(self.file_blocks_seen):]:
                self._clear_status()
                eprint(f"[stream]   FILE: {f.strip()}")
            self.file_blocks_seen = current_files
        if self.token_count % 20 == 0:
            self._print_status()

    def _clear_status(self) -> None:
        if self._last_status_len:
            sys.stderr.write("\r" + " " * self._last_status_len + "\r")
            sys.stderr.flush()
            self._last_status_len = 0

    def _print_status(self) -> None:
        elapsed = time.monotonic() - self.start
        tok_s = self.token_count / elapsed if elapsed > 0 else 0
        status = (
            f"\r[stream] {self.provider}/{self.model}  "
            f"{self.token_count} chunks  "
            f"{elapsed:.0f}s elapsed  "
            f"~{tok_s:.0f} chunks/s  "
            f"{len(self.file_blocks_seen)} FILE blocks"
        )
        sys.stderr.write(status)
        sys.stderr.flush()
        self._last_status_len = len(status)

    def finish(self) -> str:
        self._clear_status()
        elapsed = time.monotonic() - self.start
        full = "".join(self.chunks)
        eprint(
            f"[stream] done: {self.token_count} chunks, "
            f"{len(full)} chars, "
            f"{len(self.file_blocks_seen)} FILE blocks, "
            f"{elapsed:.1f}s"
        )
        return full


def _iter_sse_lines(response: "httpx.Response"):
    """Yield parsed SSE data lines from a streaming httpx response."""
    for line in response.iter_lines():
        if line.startswith("data: "):
            payload = line[6:]
            if payload.strip() == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                continue


def call_openai(cfg: dict, model: str, prompt: str) -> str:
    require_httpx()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    defaults = cfg.get("defaults", {})
    temperature = defaults.get("temperature", 0.2)
    max_tokens = defaults.get("openai", {}).get("max_output_tokens", 16000)

    base_url = cfg["models"]["openai"].get("base_url", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful engineering assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "stream": True,
    }

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
    progress = StreamProgress("openai", model)

    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", url, headers=headers, json=payload) as r:
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"OpenAI {r.status_code}: {r.text}")
            for data in _iter_sse_lines(r):
                choices = data.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    text = delta.get("content")
                    if text:
                        progress.feed(text)

    return progress.finish()


def call_anthropic(cfg: dict, model: str, prompt: str) -> str:
    require_httpx()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    defaults = cfg.get("defaults", {})
    temperature = defaults.get("temperature", 0.2)
    max_tokens = defaults.get("anthropic", {}).get("max_tokens", 16000)
    anthropic_version = cfg["models"]["anthropic"].get("anthropic_version", "2023-06-01")

    base_url = cfg["models"]["anthropic"].get("base_url", "https://api.anthropic.com/v1").rstrip("/")
    url = f"{base_url}/messages"

    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }

    headers = {
        "x-api-key": api_key,
        "anthropic-version": anthropic_version,
        "content-type": "application/json",
    }

    eprint(f"[router] anthropic payload: model={model} max_tokens={max_tokens} temperature={temperature}")
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
    progress = StreamProgress("anthropic", model)

    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", url, headers=headers, json=payload) as r:
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"Anthropic {r.status_code}: {r.text}")
            current_event = ""
            for line in r.iter_lines():
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: "):
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if current_event == "content_block_delta":
                        delta = data.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                progress.feed(text)
                    elif current_event == "error":
                        err = data.get("error", {})
                        raise RuntimeError(
                            f"Anthropic stream error: {err.get('type')}: {err.get('message')}"
                        )

    return progress.finish()


# -----------------------------
# Main execution
# -----------------------------

def ensure_repo_root(start: Path) -> Path:
    """
    Find repo root by walking upward for .git or AGENT.md.
    """
    cur = start.resolve()
    for _ in range(10):
        if (cur / ".git").exists() or (cur / "AGENT.md").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return start.resolve()


def call_provider(cfg: dict, decision: RouteDecision, prompt: str) -> str:
    if decision.provider == "openai":
        return call_openai(cfg, decision.model, prompt)
    elif decision.provider == "anthropic":
        return call_anthropic(cfg, decision.model, prompt)
    raise RuntimeError(f"Unknown provider: {decision.provider}")


def validate_written_files(repo_root: Path, written: List[Path]) -> Tuple[bool, str]:
    """Pre-flight: syntax-check and import-check every written .py file.

    Returns (ok, report_text).  If ok is False, the report describes what
    broke — this gets fed back to the fix prompt just like test failures.
    """
    import ast as _ast

    py_files = [p for p in written if p.suffix == ".py"]
    if not py_files:
        return True, ""

    eprint(f"[preflight] Validating {len(py_files)} .py file(s)...")
    failures: List[str] = []
    for p in py_files:
        rel = safe_relpath(p, repo_root)

        # 1. AST parse check (catches SyntaxError, trailing prose, bad encoding)
        try:
            source = p.read_text(encoding="utf-8")
            _ast.parse(source, filename=str(rel))
        except SyntaxError as e:
            failures.append(f"SyntaxError in {rel} line {e.lineno}: {e.msg}")
            eprint(f"[preflight]   ✗ {rel}: SyntaxError line {e.lineno}")
            continue

        # 2. Import check for src/ modules (catches missing deps, circular imports)
        parts = p.relative_to(repo_root).parts
        if parts[0] == "src" and p.name != "__init__.py":
            module = ".".join(parts).removesuffix(".py")
            eprint(f"[preflight]   checking import {module}...")
            rc, out = run_cmd(
                [sys.executable, "-c", f"import {module}"],
                cwd=repo_root,
            )
            if rc != 0:
                first_lines = "\n".join(out.strip().splitlines()[-5:])
                failures.append(
                    f"ImportError for {module}:\n{first_lines}"
                )
                eprint(f"[preflight]   ✗ {module}: import failed")
            else:
                eprint(f"[preflight]   ✓ {module}")

    if failures:
        report = "PRE-FLIGHT VALIDATION FAILURES:\n\n" + "\n\n".join(failures)
        eprint(f"[router] pre-flight: {len(failures)} file(s) failed validation")
        for line in failures:
            eprint(f"  ! {line.splitlines()[0]}")
        return False, report
    return True, ""


def run_single_pass(
    repo_root: Path,
    cfg: dict,
    decision: RouteDecision,
    prompt: str,
    artifacts_dir: Path,
    write: bool,
    save_raw: bool,
    test_cmd: str,
) -> Tuple[int, str, str]:
    """Execute one generate → write → validate → test cycle.

    Returns (exit_code, model_output, test_output).
    exit_code 0 means success (including tests passing).
    """
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    eprint(f"[router] Calling {decision.provider}/{decision.model} ({len(prompt)} char prompt)...")
    t_api = time.monotonic()
    try:
        output = call_provider(cfg, decision, prompt)
    except Exception as ex:
        eprint(f"[router] ERROR calling provider after {time.monotonic()-t_api:.0f}s: {ex}")
        write_text(artifacts_dir / f"{timestamp}_prompt.txt", prompt)
        return (1, "", "")
    eprint(f"[router] Response received ({len(output)} chars, {time.monotonic()-t_api:.0f}s)")

    if save_raw or not write:
        write_text(artifacts_dir / f"{timestamp}_output.txt", output)

    blocks = parse_file_blocks(output)

    if not write:
        return (0, output, "")

    if cfg["output"].get("require_file_blocks_for_write", True) and not blocks:
        write_text(artifacts_dir / f"{timestamp}_NO_FILE_BLOCKS.md", output)
        eprint("[router] No FILE blocks found; wrote raw output to artifacts.")
        return (3, output, "")

    # Baseline: run tests BEFORE writing to measure current state
    baseline_failures = -1
    baseline_passed = 0
    if test_cmd.strip():
        eprint(f"[guard] Running baseline tests before writing: {test_cmd}")
        cmd = test_cmd.strip().split()
        _brc, baseline_out = run_cmd(cmd, cwd=repo_root)
        baseline_failures = _count_test_failures(baseline_out)
        baseline_passed = _count_test_passed(baseline_out)
        eprint(f"[guard] Baseline: {baseline_passed} passed, {baseline_failures} failed")

    try:
        written = apply_file_blocks(repo_root, blocks)
    except Exception as ex:
        write_text(artifacts_dir / f"{timestamp}_WRITE_ERROR.md", output)
        eprint(f"[router] ERROR writing files: {ex}")
        return (4, output, "")

    eprint(f"[router] wrote {len(written)} file(s):")
    for p in written:
        eprint(f"  - {safe_relpath(p, repo_root)}")

    # Pre-flight: syntax + import validation before running tests
    preflight_ok, preflight_report = validate_written_files(repo_root, written)
    if not preflight_ok:
        write_text(artifacts_dir / f"{timestamp}_PREFLIGHT_FAIL.txt", preflight_report)
        if not test_cmd.strip():
            return (5, output, preflight_report)
        eprint(f"[router] Running tests despite pre-flight failures: {test_cmd}")
        cmd = test_cmd.strip().split()
        rc, test_out = run_cmd(cmd, cwd=repo_root)
        combined = preflight_report + "\n\nTEST OUTPUT:\n" + test_out
        write_text(artifacts_dir / f"{timestamp}_postcmd_{cmd[0]}.txt", combined)
        eprint(f"[router] test rc={rc} (pre-flight already failed)")
        return (5, output, combined)

    if not test_cmd.strip():
        return (0, output, "")

    eprint(f"[router] Running tests: {test_cmd}")
    cmd = test_cmd.strip().split()
    t_test = time.monotonic()
    rc, test_out = run_cmd(cmd, cwd=repo_root)
    eprint(f"[router] Tests finished in {time.monotonic()-t_test:.0f}s, rc={rc}: {' '.join(cmd)}")
    write_text(artifacts_dir / f"{timestamp}_postcmd_{cmd[0]}.txt", test_out)

    if rc == 0:
        eprint("[router] tests PASSED ✓")
        return (0, output, test_out)

    # Regression guard: if agent made things WORSE, roll back from backups
    post_failures = _count_test_failures(test_out)
    post_passed = _count_test_passed(test_out)
    if baseline_failures >= 0 and post_failures > baseline_failures:
        eprint(
            f"[guard] REGRESSION DETECTED: {baseline_failures} failures → {post_failures} failures "
            f"(passed: {baseline_passed} → {post_passed}). "
            f"Rolling back {len(written)} file(s) from backups."
        )
        backup_base = _backup_dir(repo_root)
        for dest in written:
            rel = dest.relative_to(repo_root)
            safe_name = str(rel).replace("/", "__")
            candidates = sorted(backup_base.glob(f"*_{safe_name}"), reverse=True)
            if candidates:
                import shutil
                shutil.copy2(candidates[0], dest)
                eprint(f"  [rollback] {rel} ← {candidates[0].name}")
            elif dest.exists():
                eprint(f"  [rollback] {rel} — no backup found, leaving as-is")
        test_out += f"\n\n[GUARD] Rolled back {len(written)} file(s) due to test regression."

    eprint("[router] tests FAILED — output saved to artifacts")
    return (5, output, test_out)


def build_fix_prompt(
    original_prompt: str,
    previous_output: str,
    test_output: str,
    attempt: int,
    max_attempts: int,
) -> str:
    return "\n\n".join([
        original_prompt,
        "=" * 72,
        f"AUTOMATIC FIX REQUEST (attempt {attempt}/{max_attempts})",
        "=" * 72,
        "The code you generated above was written to disk and tests were run.",
        "The tests FAILED with the following output:",
        "",
        "```",
        test_output[-4000:] if len(test_output) > 4000 else test_output,
        "```",
        "",
        "Your previous response (for reference — do NOT repeat unchanged files):",
        "",
        previous_output[-3000:] if len(previous_output) > 3000 else previous_output,
        "",
        "INSTRUCTIONS:",
        "",
        "STEP 1 — TRIAGE each test failure into one of three categories:",
        "  (a) IN-SCOPE: caused by code YOU wrote/modified in this task. You can fix it.",
        "  (b) PRE-EXISTING: caused by code/dependencies that exist OUTSIDE your task",
        "      scope (e.g., missing pip packages, broken imports in other modules,",
        "      classes that other tasks are responsible for). You CANNOT fix these.",
        "  (c) TEST BUG: the test assertion itself is wrong (wrong expected value,",
        "      wrong sign, wrong physical assumption). Fix the test.",
        "",
        "STEP 2 — For each IN-SCOPE or TEST BUG error, output FILE blocks to fix it.",
        "  - FIRST: determine whether the BUG is in the implementation or the test.",
        "  - Check the physics / math / logic from first principles before deciding.",
        "  - Do NOT re-emit files that are already correct.",
        "",
        "STEP 3 — For each PRE-EXISTING error, output an ESCALATE block:",
        "  ESCALATE: short_title",
        "  One-line description of what is broken and what needs to happen.",
        "  Affected files: file1.py, file2.py",
        "  Suggested fix: what another agent or human should do",
        "",
        "  Example:",
        "  ESCALATE: missing_torch_dependency",
        "  torch is not installed but src/tsyganenko/t96.py imports it at module level.",
        "  Affected files: src/tsyganenko/t96.py, requirements.txt",
        "  Suggested fix: pip install torch or guard the import with try/except",
        "",
        "IMPORTANT: If ALL remaining failures are PRE-EXISTING (category b), you MUST",
        "still re-emit your corrected FILE blocks from the previous attempt so they",
        "are not lost, then add ESCALATE blocks for the pre-existing issues.",
        "Do NOT loop trying to fix things outside your task scope.",
    ])


# ---------------------------------------------------------------------------
# Escalation parsing
# ---------------------------------------------------------------------------

ESCALATE_RE = re.compile(
    r"(^|\n)ESCALATE:\s*(?P<title>[^\n]+)\n(?P<body>.*?)(?=\nESCALATE:\s*[^\n]+\n|\nFILE:\s*[^\n]+\n|\Z)",
    re.DOTALL,
)


@dataclasses.dataclass
class Escalation:
    title: str
    body: str


def parse_escalations(text: str) -> List[Escalation]:
    out: List[Escalation] = []
    for m in ESCALATE_RE.finditer(text):
        title = m.group("title").strip()
        body = m.group("body").strip()
        out.append(Escalation(title=title, body=body))
    return out


def detect_loop(previous_output: str, current_output: str) -> bool:
    """Detect if the agent is stuck emitting the same output."""
    if not previous_output or not current_output:
        return False
    prev_blocks = set(p for p, _ in parse_file_blocks(previous_output))
    curr_blocks = set(p for p, _ in parse_file_blocks(current_output))
    if not prev_blocks or not curr_blocks:
        return False
    if prev_blocks == curr_blocks:
        prev_stripped = re.sub(r'\s+', '', previous_output[-2000:])
        curr_stripped = re.sub(r'\s+', '', current_output[-2000:])
        if prev_stripped == curr_stripped:
            return True
        from difflib import SequenceMatcher
        similarity = SequenceMatcher(None, prev_stripped, curr_stripped).ratio()
        if similarity > 0.92:
            return True
    return False


# ---------------------------------------------------------------------------
# Review agent: cross-check code + tests before running
# ---------------------------------------------------------------------------

REVIEW_PROMPT_TEMPLATE = """\
You are a scientific code REVIEWER, not a generator. Your job is to find bugs
in code and tests that were written by another AI agent.

CRITICAL RULES:
- The generating agent often makes sign errors, off-by-one errors, wrong
  physical assumptions in tests, and coordinate convention mistakes.
- Tests written by the generator are NOT ground truth. Verify test assertions
  against the physics independently.
- Check mathematical derivations from first principles.
- Pay special attention to:
  * Sign conventions (is Bz positive or negative at the equator?)
  * Boundary conditions (does the model diverge at certain angles?)
  * Off-by-one errors in array indexing
  * Incorrect keyword argument names vs function signatures
  * Prose/markdown accidentally appended after Python code

OUTPUT FORMAT:
If you find bugs, respond with FILE blocks containing the corrected files.
If everything looks correct, respond with exactly: LGTM: No issues found.

Do NOT re-emit files that are already correct.
Include a brief explanation of each fix with the physics/math reasoning.

CODE TO REVIEW:
{generated_output}

TEST RESULTS (if available):
{test_output}
"""


def build_review_prompt(
    repo_root: Path,
    cfg: dict,
    generated_output: str,
    test_output: str,
    context: str,
) -> str:
    """Build a prompt for the review agent to cross-check generated code."""
    prompts_dir = repo_root / cfg["paths"]["prompts_dir"]
    review_task_prompt = ""
    review_prompt_path = prompts_dir / "review.md"
    if review_prompt_path.exists():
        review_task_prompt = read_text(review_prompt_path)

    parts = []
    if review_task_prompt:
        parts.append(review_task_prompt.strip())
        parts.append("")
    parts.append(REVIEW_PROMPT_TEMPLATE.format(
        generated_output=generated_output[-12000:] if len(generated_output) > 12000 else generated_output,
        test_output=test_output[-4000:] if len(test_output) > 4000 else test_output,
    ))
    if context:
        parts.append(f"\nREPOSITORY CONTEXT:\n{context}")
    return "\n".join(parts)


def run_review_pass(
    repo_root: Path,
    cfg: dict,
    generator_output: str,
    test_output: str,
    artifacts_dir: Path,
    context: str,
) -> tuple[bool, str]:
    """Run a review agent to cross-check generated code.

    Uses a different provider than the generator when possible for
    diverse reasoning. Returns (has_fixes, review_output).
    """
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    review_cfg = cfg.get("roles", {}).get("reviewer", {})
    review_provider = review_cfg.get("provider", "openai")
    review_model = review_cfg.get("model") or cfg.get("models", {}).get(review_provider, {}).get("model", "")

    if not review_model:
        eprint("[review] WARNING: no reviewer model configured, skipping review")
        return False, ""

    decision = RouteDecision(
        provider=review_provider,
        model=review_model,
        reason="Review agent cross-check",
    )

    review_prompt = build_review_prompt(repo_root, cfg, generator_output, test_output, context)
    write_text(artifacts_dir / f"{timestamp}_review_prompt.txt", review_prompt)

    eprint(f"[review] Calling review agent: {review_provider}/{review_model} ({len(review_prompt)} char prompt)...")
    t_review = time.monotonic()

    try:
        review_output = call_provider(cfg, decision, review_prompt)
    except Exception as ex:
        eprint(f"[review] ERROR calling review provider after {time.monotonic()-t_review:.0f}s: {ex}")
        return False, ""

    eprint(f"[review] Response received ({len(review_output)} chars, {time.monotonic()-t_review:.0f}s)")
    write_text(artifacts_dir / f"{timestamp}_review_output.txt", review_output)

    if "LGTM" in review_output and "No issues found" in review_output:
        eprint("[review] Reviewer says LGTM — no issues found")
        return False, review_output

    blocks = parse_file_blocks(review_output)
    if blocks:
        eprint(f"[review] Reviewer found issues and proposed {len(blocks)} fix(es):")
        for path, _ in blocks:
            eprint(f"  - {path}")
        try:
            written = apply_file_blocks(repo_root, blocks)
            eprint(f"[review] Applied {len(written)} review fix(es)")
        except Exception as ex:
            eprint(f"[review] ERROR applying review fixes: {ex}")
    else:
        eprint("[review] Reviewer returned commentary but no FILE blocks")

    return bool(blocks), review_output


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Multi-provider agent router with review support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Agent roles:
  generator   Writes code + tests (default: anthropic)
  reviewer    Cross-checks output from a different perspective (default: openai)
  fixer       Repairs failures (default: same as generator)

The review step uses a DIFFERENT model to catch blind spots the generator
can't see in its own output. Configure roles in config.json under "roles".
""",
    )
    ap.add_argument("--task", required=True, help="Task key (e.g., doc_spec, implement_code, verification)")
    ap.add_argument("--request", default="", help="User request text. If empty, reads from stdin.")
    ap.add_argument("--provider", default="auto", choices=["auto", "openai", "anthropic"], help="Force provider")
    ap.add_argument("--model", default=None, help="Override model name")
    ap.add_argument("--context", default="auto", choices=["auto", "none", "paths"], help="Context mode")
    ap.add_argument("--context-path", action="append", default=[], help="Explicit context paths (repeatable)")
    ap.add_argument("--extra", default="", help="Extra constraints/notes to append")
    ap.add_argument("--dry-run", action="store_true", help="Do not call API; print prompt and exit")
    ap.add_argument("--write", action="store_true", help="Write FILE blocks to disk")
    ap.add_argument("--save-raw", action="store_true", help="Save raw model output to artifacts")
    ap.add_argument("--run-test-cmd", default="", help="Command to run after write, e.g. 'pytest tests/test_igrf.py -v'")
    ap.add_argument("--max-retries", type=int, default=0, help="Max fix attempts if tests fail (0 = no retry)")
    ap.add_argument("--review", action="store_true",
                    help="Enable review agent: a second model cross-checks generated code before/after testing")
    ap.add_argument("--no-review", action="store_true", help="Explicitly disable review even if config enables it")
    args = ap.parse_args()

    repo_root = ensure_repo_root(Path.cwd())
    cfg = load_config(repo_root)

    user_request = args.request.strip()
    if not user_request:
        user_request = sys.stdin.read().strip()

    if not user_request:
        eprint("No request provided. Use --request or pipe stdin.")
        return 2

    decision = decide_route(args.task, cfg, args.provider, args.model)
    artifacts_dir = repo_root / cfg["paths"]["artifacts_dir"] / args.task

    # Determine if review is enabled
    review_enabled = args.review or cfg.get("roles", {}).get("reviewer", {}).get("enabled", False)
    if args.no_review:
        review_enabled = False

    ctx = gather_context(
        repo_root=repo_root,
        cfg=cfg,
        context_mode=args.context,
        context_paths=args.context_path if args.context == "paths" else None,
    )

    prompt = build_prompt(
        repo_root=repo_root,
        cfg=cfg,
        task=args.task,
        user_request=user_request,
        context=ctx,
        extra=args.extra,
    )

    if args.dry_run:
        print(f"ROUTE: provider={decision.provider} model={decision.model}")
        print(f"REASON: {decision.reason}")
        print(f"REVIEW: {'enabled' if review_enabled else 'disabled'}\n")
        print(prompt)
        return 0

    eprint(f"[router] task={args.task} provider={decision.provider} model={decision.model}")
    eprint(f"[router] reason: {decision.reason}")
    if review_enabled:
        rev_cfg = cfg.get("roles", {}).get("reviewer", {})
        eprint(f"[router] review: enabled ({rev_cfg.get('provider', 'openai')}/{rev_cfg.get('model', 'default')})")

    # --- Pass 1: initial generation ---
    total_attempts = 1 + args.max_retries
    eprint(f"[router] attempt 1/{total_attempts}")

    rc, output, test_out = run_single_pass(
        repo_root, cfg, decision, prompt, artifacts_dir,
        write=args.write, save_raw=args.save_raw, test_cmd=args.run_test_cmd,
    )

    # --- Review step: cross-check with a different model ---
    if review_enabled and output and args.write:
        eprint(f"\n{'─'*60}")
        eprint("[router] Starting review pass (different model cross-check)")
        eprint(f"{'─'*60}")

        # Re-gather context after write
        review_ctx = gather_context(
            repo_root=repo_root, cfg=cfg, context_mode=args.context,
            context_paths=args.context_path if args.context == "paths" else None,
        )

        had_fixes, review_output = run_review_pass(
            repo_root, cfg, output, test_out, artifacts_dir, review_ctx,
        )

        if had_fixes:
            if args.run_test_cmd.strip():
                eprint(f"[review] Re-running tests after review fixes: {args.run_test_cmd}")
                cmd = args.run_test_cmd.strip().split()
                t_test = time.monotonic()
                test_rc, test_out = run_cmd(cmd, cwd=repo_root)
                eprint(f"[review] Tests finished in {time.monotonic()-t_test:.0f}s, rc={test_rc}")
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                write_text(artifacts_dir / f"{timestamp}_postcmd_review_{cmd[0]}.txt", test_out)
                if test_rc == 0:
                    eprint("[review] Tests PASSED after review fixes! ✓")
                    rc = 0
                else:
                    eprint("[review] Tests still failing after review fixes")
                    rc = 5

    # --- Retry loop: feed failures back to the model ---
    attempt = 1
    all_escalations: List[Escalation] = []
    previous_loop_output = ""
    loop_detected = False

    while rc == 5 and attempt < total_attempts:
        attempt += 1
        eprint(f"\n{'='*60}")
        eprint(f"[router] tests failed — starting fix attempt {attempt}/{total_attempts}")
        eprint(f"{'='*60}\n")

        previous_loop_output = output

        ctx = gather_context(
            repo_root=repo_root,
            cfg=cfg,
            context_mode=args.context,
            context_paths=args.context_path if args.context == "paths" else None,
        )

        fix_prompt = build_fix_prompt(prompt, output, test_out, attempt, total_attempts)

        if ctx:
            fix_prompt += "\n\nCURRENT REPOSITORY CONTEXT (after previous write):\n" + ctx

        rc, output, test_out = run_single_pass(
            repo_root, cfg, decision, fix_prompt, artifacts_dir,
            write=args.write, save_raw=args.save_raw, test_cmd=args.run_test_cmd,
        )

        # Check for escalations
        if output:
            escalations = parse_escalations(output)
            if escalations:
                seen_titles = {e.title for e in all_escalations}
                new_escalations = [e for e in escalations if e.title not in seen_titles]
                all_escalations.extend(new_escalations)
                if new_escalations:
                    eprint(f"\n[router] ⚠ Agent escalated {len(new_escalations)} new issue(s):")
                    for esc in new_escalations:
                        eprint(f"  ESCALATE: {esc.title}")
                        for line in esc.body.splitlines()[:3]:
                            eprint(f"    {line}")

        # Loop detection
        if output and detect_loop(previous_loop_output, output):
            loop_detected = True
            eprint(f"\n[router] ⚠ LOOP DETECTED — agent is emitting identical output.")
            eprint(f"[router] Breaking retry loop. Remaining errors are likely out of scope.")
            break

        # Review after each fix attempt
        if review_enabled and rc == 5 and output and args.write:
            eprint(f"\n{'─'*60}")
            eprint(f"[router] Review pass after fix attempt {attempt}")
            eprint(f"{'─'*60}")
            review_ctx = gather_context(
                repo_root=repo_root, cfg=cfg, context_mode=args.context,
                context_paths=args.context_path if args.context == "paths" else None,
            )
            had_fixes, _ = run_review_pass(
                repo_root, cfg, output, test_out, artifacts_dir, review_ctx,
            )
            if had_fixes and args.run_test_cmd.strip():
                eprint(f"[review] Re-running tests after fix-attempt review: {args.run_test_cmd}")
                cmd = args.run_test_cmd.strip().split()
                t_test = time.monotonic()
                test_rc, test_out = run_cmd(cmd, cwd=repo_root)
                eprint(f"[review] Tests finished in {time.monotonic()-t_test:.0f}s, rc={test_rc}")
                if test_rc == 0:
                    eprint("[review] Tests PASSED after review fixes! ✓")
                    rc = 0

    # --- Escalation report ---
    if output:
        final_escalations = parse_escalations(output)
        for esc in final_escalations:
            if not any(e.title == esc.title for e in all_escalations):
                all_escalations.append(esc)

    if all_escalations:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        escalation_report = [f"# Escalation Report — {args.task}", ""]
        escalation_report.append(f"Generated: {timestamp}")
        escalation_report.append(f"Phase: {args.task}")
        escalation_report.append(f"Attempts: {attempt}/{total_attempts}")
        if loop_detected:
            escalation_report.append("Loop detected: YES — agent was stuck")
        escalation_report.append("")
        for esc in all_escalations:
            escalation_report.append(f"## ESCALATE: {esc.title}")
            escalation_report.append("")
            escalation_report.append(esc.body)
            escalation_report.append("")
        report_text = "\n".join(escalation_report)
        report_path = artifacts_dir / f"{timestamp}_ESCALATION.md"
        write_text(report_path, report_text)
        eprint(f"\n[router] {'!'*60}")
        eprint(f"[router] ESCALATION REPORT: {len(all_escalations)} issue(s) need human attention")
        eprint(f"[router] Report: {safe_relpath(report_path, repo_root)}")
        eprint(f"[router] {'!'*60}")
        for esc in all_escalations:
            eprint(f"  ⚠ {esc.title}")

    if loop_detected and not all_escalations:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        report_text = "\n".join([
            f"# Loop Detection Report — {args.task}",
            "",
            f"Generated: {timestamp}",
            f"Attempts: {attempt}/{total_attempts}",
            "",
            "The agent emitted near-identical output across consecutive retry attempts,",
            "indicating the remaining test failures are outside the scope of this task.",
            "",
            "## Last test output (tail)",
            "",
            "```",
            test_out[-3000:] if len(test_out) > 3000 else test_out,
            "```",
        ])
        report_path = artifacts_dir / f"{timestamp}_LOOP_DETECTED.md"
        write_text(report_path, report_text)
        eprint(f"\n[router] ⚠ Loop report: {safe_relpath(report_path, repo_root)}")

    # --- Summary ---
    blocks = parse_file_blocks(output) if output else []
    summary: Dict[str, object] = {
        "task": args.task,
        "provider": decision.provider,
        "model": decision.model,
        "reason": decision.reason,
        "review_enabled": review_enabled,
        "file_blocks": len(blocks),
        "attempts": attempt,
        "max_attempts": total_attempts,
        "final_exit_code": rc,
        "loop_detected": loop_detected,
        "escalations": [{"title": e.title, "body": e.body} for e in all_escalations],
        "artifacts_dir": str(artifacts_dir),
    }

    if rc == 0:
        eprint(f"\n[router] SUCCESS after {attempt} attempt(s)")
    elif all_escalations:
        eprint(f"\n[router] ESCALATED after {attempt} attempt(s) — {len(all_escalations)} issue(s) for human")
    elif loop_detected:
        eprint(f"\n[router] STUCK after {attempt} attempt(s) — loop detected, likely out-of-scope errors")
    else:
        eprint(f"\n[router] FAILED after {attempt} attempt(s), exit code {rc}")

    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
