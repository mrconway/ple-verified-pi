# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-stage adversarial-verified Pi agent harness (`ple-verified-pi` v2).

Upgrades the baseline single-pass Pi harness to address the primary failure modes
and Pareto cost bottlenecks identified on the 29-task PLE dev set while
remaining 100% task-agnostic and model-agnostic across all 11 Google-sponsored
`google-cloud/*` models:

  1. Zero-output collapse (timeouts mid-tool-call & premature discovery stops):
     A deterministic multi-root filesystem snapshot (covering `session.workdir`,
     `/filesystem`, `/app/output`, `/app/files`, and `/app/tools/.apps_data`)
     detects when Stage 1 produced zero new/modified files and triggers a
     focused Recovery pass (Stage 1b).
  2. Structured Spec-Matrix Handoff (`/tmp/_ple_brief.md`) & Context Hygiene:
     Stage 1 records required deliverable paths, hard-constraint/register IDs,
     and key extracted source parameters to `/tmp/_ple_brief.md` so Stage 2
     skips redundant PDF/IFC/DXF re-dumping; `task-tools.ts` caps oversized bash
     outputs in context (spilling full output to local temp logs).
  3. Adversarial Zero-Shared-Code Re-Derivation & Vision Audit (Stage 2):
     A fresh-context Independent Verifier writes and runs `/tmp/_ple_audit.py`
     reading ONLY the final deliverables on disk and raw input files (never
     importing solver scratch scripts), re-derives every reported governing
     label/quantity/register ID, inspects visual drawings via native Vision when
     applicable, and returns `VERDICT: PASS` or `VERDICT: FAIL`.
  4. Patch-Only Targeted Fix + Deterministic Post-Fix Regression Gate (Stages
     3 & 4):
     On `FAIL`, Stage 3 patches ONLY verified defects and must pass
     `/tmp/_ple_audit.py`. Afterwards, the harness deterministically re-executes
     `/tmp/_ple_audit.py` at zero LLM cost and runs a concise post-fix
     consistency check (`recheck`, with at most one final surgical `fix2`) so
     fixes never introduce new label/table/constraint regressions.
  5. Token & Time Budget Governor + Fast Smoke Handling:
     Tracks cumulative tokens across stages (halting optional stages before the
     100M Stage 2 cap), skips multi-stage overhead on tight smoke/MCP checks
     (`<= SHORT_TASK_THRESHOLD_SEC`), and checks cancellation before every stage.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")

DEFAULT_SOLVE_THINKING = "max"
DEFAULT_VERIFY_THINKING = "high"

STOP_BEFORE_SEC = 90
CATALOG_TIMEOUT_SEC = 30

# Tasks at or below this total time limit (e.g., kit check smoke=600s, mcp=420s)
# run single-pass without multi-stage recovery/verify/fix overhead.
SHORT_TASK_THRESHOLD_SEC = 900

# Time-budget thresholds (seconds) for multi-stage verification & recovery.
MIN_RECOVERY_SEC = 180
MIN_VERIFY_SEC = 240
MIN_FIX_SEC = 240
MIN_RECHECK_SEC = 180
VERIFY_RESERVE_SEC = 900  # Reserve time at end of Stage 1 for verify + fix + recheck

# Cumulative token safety governor (leaves headroom under Stage 2's 100M cap).
MAX_STAGE_TOKENS = 75_000_000

# Container scratch paths (outside deliverable roots) for cross-stage handoff.
BRIEF_PATH = "/tmp/_ple_brief.md"
AUDIT_SCRIPT_PATH = "/tmp/_ple_audit.py"
BRIEF_MAX_CHARS = 8_000
AUDIT_OUT_MAX_CHARS = 6_000

# Official Pi production settings: streaming cache warming refreshes Claude's
# 5-minute ephemeral prompt cache during long commands; 1-hour HTTP idle timeout
# prevents mid-thought disconnects; 8-retry exponential backoff (~4 min total).
SETTINGS: dict[str, Any] = {
    "defaultProjectTrust": "never",
    "quietStartup": True,
    "cacheWarming": "streaming",
    "retry": {"maxRetries": 8, "baseDelayMs": 2000, "maxAgentDelayMs": 60000},
    "httpIdleTimeoutMs": 3_600_000,
}

# Request features the Google Cloud route for Claude refuses.
COMPAT: dict[str, bool] = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}

# Fallback limits for models absent from Pi's built-in catalog.
UNKNOWN_MODEL: dict[str, Any] = {
    "input": ["text"],
    "contextWindow": 128000,
    "maxTokens": 16384,
}

# Published limits for models Pi 1.1.0's catalog predates (ple/docs/models.md).
# `reasoning` stays False for Gemini 4: this Pi would send it a thinkingBudget,
# which Gemini 4 refuses with a 400. With no thinking setting in the request,
# the gateway applies the sponsored level (XHIGH for Neon/Hydrogen, HIGH for
# Argon/Carbon).
KNOWN_MODELS: dict[str, dict[str, Any]] = {
    "gemini-4-argon": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 1_048_576,
        "maxTokens": 65_536,
    },
    "gemini-4-neon": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 1_048_576,
        "maxTokens": 65_536,
    },
    "gemini-4-carbon": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 1_048_576,
        "maxTokens": 65_536,
    },
    "gemini-4-hydrogen": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 1_048_576,
        "maxTokens": 65_536,
    },
    "gemini-3.8-flash": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 1_048_576,
        "maxTokens": 65_536,
    },
    "gemma-4-26b": {
        "reasoning": False,
        "input": ["text", "image"],
        "contextWindow": 131_072,
        "maxTokens": 32_768,
    },
}

# Standard container directories where engineering deliverables may reside.
EXTRA_SNAPSHOT_ROOTS: tuple[str, ...] = (
    "/filesystem",
    "/app/output",
    "/app/files",
    "/app/tools/.apps_data",
)

SOLVER_NOTE = (
    "You are an expert physical-engineering agent working in the task's Linux"
    " container (working directory: {workdir}; no internet access).\n"
    "Follow this disciplined workflow:\n"
    "1. MAP FIRST & RECORD SPEC BRIEF: Read the entire instruction, referenced"
    " project documents, spreadsheets, drawings, databases, templates, and"
    " available MCP tools before designing your solution. Never dump raw"
    " multi-megabyte files directly to stdout; parse them concisely with"
    " Python. Write a concise structured spec brief (<= 150 lines) to"
    f" `{BRIEF_PATH}` (never inside deliverable directories) listing:\n"
    "   - Exact required output file paths and archive members.\n"
    "   - Every hard constraint, code clause, schema/property-set name,"
    " register/checklist ID, and rubric requirement extracted from the task"
    " and source documents.\n"
    "   - Key extracted source file paths, units, and governing parameters.\n"
    "2. DELIVER EARLY, THEN ITERATE: Create a complete, valid version of every"
    " requested deliverable at the exact output path well before running"
    " prolonged parameter sweeps or optimizations so a timeout never leaves"
    " zero output. Then refine deliverables in place.\n"
    "3. HARD-CONSTRAINT GATE & REGISTER COMPLETENESS FIRST: Satisfaction AND"
    " explicit documentation/registration of EVERY hard constraint (safety,"
    " code compliance, schema validity, zero clashes, connectivity, exact"
    " paths/IDs) takes strict priority over minor objective optimization. Never"
    " leave any known gap, placeholder, or unverified edge case unresolved.\n"
    "4. SELF-CONSISTENCY & NUMERICAL CHECK: Execute scripts, inspect unpacked"
    " archive contents, verify every reported summary value and governing"
    " case/scenario label matches the exact re-derived maximum/minimum from"
    " your calculations, and confirm every output file exists and is non-empty"
    " on disk. If source inputs or deliverables include drawings/plans/PDFs,"
    " inspect rendered PNGs with `read` when helpful.\n"
    "5. Do NOT stop mid-plan. When finished, reply with a concise summary"
    " listing every deliverable file path and verification check run."
)

TIME_NOTE = (
    "\nTime budget: approximately {minutes} minutes remaining; pace work and"
    " ensure all final deliverables are written well before the cutoff."
)

RECOVERY_NOTE = (
    "You are recovering an engineering task in {workdir} (no internet access)."
    " A deterministic filesystem check found NO new or updated deliverable"
    " files after the first pass. Immediately inspect existing workspace and"
    " scratch files, synthesize the complete solution, and write every"
    " required deliverable to the exact output path requested in the"
    " instruction. Verify every output file exists and is non-empty before"
    " replying."
)

VERIFIER_NOTE = (
    "You are an independent QA/peer-review engineer auditing deliverables in"
    " {workdir} (no internet access). Do NOT modify any deliverable files.\n"
    "Be efficient and rigorous — use the solver's spec brief (if provided) as"
    " an index rather than blindly re-dumping every library file, while"
    " independently verifying critical source numbers and clauses.\n"
    f"Write and run a standalone audit script at `{AUDIT_SCRIPT_PATH}`"
    " (never importing or trusting the solver's scratch calculation/verify"
    " scripts) that reads ONLY the final deliverables on disk (unpacking"
    " archives to `/tmp/_qa_unpack`) and raw project source files:\n"
    "1. EXACT DELIVERABLES & SCHEMA: Verify paths, filenames, archive members,"
    " non-empty content, and schema/IFC/DXF/XLSX/JSON/script execution.\n"
    "2. INDEPENDENT RE-DERIVATION & SELF-CONSISTENCY: Independently re-derive"
    " key reported numbers, totals, ratios, and governing case/scenario labels"
    " from raw inputs/equations and assert exact agreement across ALL output"
    " tables, registers, and memos (flag ANY label/number mismatch as FAIL).\n"
    "3. 100% CONSTRAINT, REGISTER & RUBRIC COVERAGE: Confirm every hard"
    " constraint ID, code requirement, and rubric item in the task & project"
    " docs is BOTH satisfied AND explicitly registered/documented (no missing"
    " IDs, placeholders, or admitted gaps; for memos/reports, verify quoted"
    " facts/numbers against raw workspace files and MCP records).\n"
    "4. VISUAL CHECK (when applicable): If deliverables include drawings,"
    " schematics, CAD, or PDF figures, render key pages to `/tmp/_qa_page*.png`"
    " and visually inspect them with `read`.\n"
    f"Keep `{AUDIT_SCRIPT_PATH}` exiting 0 on pass and non-zero on defect.\n"
    "End your response with a final line containing EXACTLY one of:\n"
    "  VERDICT: PASS\n"
    "  VERDICT: FAIL\n"
    "If FAIL, include a concise numbered list of concrete, verifiable defects"
    " citing exact file paths and required fixes. Return PASS only if every"
    " hard constraint, consistency check, and requirement is genuinely met."
)

FIX_NOTE = (
    "You are patching verified QA defects in deliverables in {workdir} (no"
    " internet access). Make MINIMAL, TARGETED fixes addressing EVERY numbered"
    " item in the independent QA review below — do NOT redesign passing"
    " components from scratch unless required by a hard-constraint failure.\n"
    f"After updating deliverables on disk, run `python3 {AUDIT_SCRIPT_PATH}`"
    " (if present) and verify ALL checks pass with exit code 0 without relaxing"
    " any true requirement. Also verify no temporary scratch files were left"
    " inside deliverable directories. Reply with a concise summary of every"
    " fix applied and final deliverable paths."
)

RECHECK_NOTE = (
    "You are performing a fast, focused POST-FIX REGRESSION AUDIT in {workdir}"
    " (no internet access). Do NOT modify deliverable files.\n"
    "In at most 8–12 concise tool calls, verify TWO things only:\n"
    "1. Every numbered defect from the previous QA review is genuinely fixed"
    " in the final deliverable files currently on disk.\n"
    "2. The fix introduced ZERO new regressions — especially governing"
    " scenario/case labels matching re-derived calculations, intact archive"
    " members/schemas, complete constraint/register ID coverage, and clean"
    " deliverable directories.\n"
    "End your response with a final line containing EXACTLY one of:\n"
    "  VERDICT: PASS\n"
    "  VERDICT: FAIL\n"
    "If FAIL, list only concrete remaining or newly introduced defects."
)

VERDICT_RE = re.compile(r"(?im)^\s*VERDICT\s*:\s*(PASS|FAIL)\b")


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry."""
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def thinking_level(model: str, stage: str) -> str:
  """Selects a model-appropriate reasoning level for the given pipeline stage.

  Per `ple/docs/models.md`, Gemini 4 Argon reasons less at `MAX` than at
  `high`, so `max` is automatically mapped to `high` for Gemini models.
  """
  if stage in ("verify", "recheck"):
    level = os.environ.get("PI_VERIFY_THINKING", DEFAULT_VERIFY_THINKING)
  else:
    level = os.environ.get("PI_THINKING", DEFAULT_SOLVE_THINKING)
  level = level.strip().lower() or DEFAULT_SOLVE_THINKING
  if "gemini" in model.lower() and level in ("max", "xhigh"):
    return "high"
  return level


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`."""
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task."""
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  models.write_text(json.dumps({"providers": {name: config}}))
  if not in_catalog(name, model, env):
    config["models"] = [
        {"id": model, "name": model, **KNOWN_MODELS.get(model, UNKNOWN_MODEL)}
    ]
    models.write_text(json.dumps({"providers": {name: config}}))
  (agent_dir / "settings.json").write_text(json.dumps(SETTINGS))
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"]), "timeout": 300}
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return name, model


def build_snapshot_cmd(workdir: str) -> str:
  """Builds a shell command that snapshots files across candidate output roots.

  Covers `workdir` plus standard container deliverable roots (`/filesystem`,
  `/app/output`, `/app/files`, `/app/tools/.apps_data`) while skipping noisy
  VCS/cache directories.
  """
  roots: list[str] = []
  for candidate in (workdir, *EXTRA_SNAPSHOT_ROOTS):
    if candidate and candidate not in roots:
      roots.append(candidate)
  quoted_roots = " ".join(shlex.quote(r) for r in roots)
  return (
      f"for d in {quoted_roots}; do "
      '[ -d "$d" ] && find "$d" -maxdepth 8 '
      "\\( -name .git -o -name __pycache__ -o -name node_modules "
      "-o -name .pytest_cache \\) -prune -o "
      "-type f ! -name '*.pyc' ! -name '.DS_Store' "
      "-exec stat -c '%n|%Y|%s' {} + 2>/dev/null; "
      "done | sort -u"
  )


async def snapshot_files(
    session: taskbridge.Session,
) -> dict[str, tuple[str, str]]:
  """Returns `{path: (mtime, size)}` across candidate deliverable roots."""
  try:
    res = await session.exec(build_snapshot_cmd(session.workdir), timeout_sec=30)
  except (taskbridge.TaskError, taskbridge.Cancelled):
    return {}
  out: dict[str, tuple[str, str]] = {}
  for line in (res.get("output") or "").splitlines():
    parts = line.rsplit("|", 2)
    if len(parts) == 3:
      out[parts[0]] = (parts[1], parts[2])
  return out


async def read_brief(session: taskbridge.Session) -> str:
  """Reads Stage 1's optional structured spec brief from `BRIEF_PATH`."""
  cmd = (
      f"[ -f {shlex.quote(BRIEF_PATH)} ] && "
      f"head -c {BRIEF_MAX_CHARS} {shlex.quote(BRIEF_PATH)} || true"
  )
  try:
    res = await session.exec(cmd, timeout_sec=15)
  except (taskbridge.TaskError, taskbridge.Cancelled):
    return ""
  return (res.get("output") or "").strip()


async def run_audit_script(
    session: taskbridge.Session,
) -> tuple[bool, int, str]:
  """Runs Stage 2's standalone audit script if present (zero LLM tokens).

  Returns `(ran, exit_code, truncated_output)`.
  """
  quoted = shlex.quote(AUDIT_SCRIPT_PATH)
  cmd = (
      f"if [ -f {quoted} ]; then "
      f"echo '__PLE_AUDIT_FOUND__'; python3 {quoted} 2>&1; "
      "else echo '__PLE_AUDIT_MISSING__'; fi"
  )
  try:
    res = await session.exec(cmd, timeout_sec=120)
  except (taskbridge.TaskError, taskbridge.Cancelled):
    return False, 0, ""
  raw = res.get("output") or ""
  if "__PLE_AUDIT_MISSING__" in raw and "__PLE_AUDIT_FOUND__" not in raw:
    return False, 0, ""
  body = raw.replace("__PLE_AUDIT_FOUND__", "", 1).strip()
  if len(body) > AUDIT_OUT_MAX_CHARS:
    body = body[:3000] + "\n...[truncated]...\n" + body[-2800:]
  exit_code = int(res.get("exit_code", 0))
  return True, exit_code, body


def changed_files(
    before: dict[str, tuple[str, str]],
    after: dict[str, tuple[str, str]],
) -> list[str]:
  """Returns sorted file paths created or modified between two snapshots."""
  return sorted(
      p for p, meta in after.items() if p not in before or before[p] != meta
  )


def parse_verdict(text: str) -> str:
  """Parses the final `VERDICT: PASS|FAIL` line from verifier output."""
  matches = VERDICT_RE.findall(text or "")
  if not matches:
    return "UNKNOWN"
  return matches[-1].upper()


def initial_budget_sec(session: taskbridge.Session) -> float | None:
  """Returns the task's configured `limits.agent_timeout_sec`, or `None`."""
  budget = (session.limits or {}).get("agent_timeout_sec")
  if isinstance(budget, (int, float)) and budget > 0:
    return float(budget)
  return None


def is_short_task(session: taskbridge.Session) -> bool:
  """Returns True for tight/smoke/MCP checks that should run single-pass."""
  budget = initial_budget_sec(session)
  return budget is not None and budget <= SHORT_TASK_THRESHOLD_SEC


def effective_stop_before(session: taskbridge.Session, desired: int) -> int:
  """Clamps `stop_before_sec` safely when running under tight time budgets."""
  budget = initial_budget_sec(session)
  if budget is None:
    return desired
  max_safe = max(15, int(budget * 0.2))
  return min(desired, max_safe) if budget <= SHORT_TASK_THRESHOLD_SEC else desired


def format_system_note(template: str, session: taskbridge.Session) -> str:
  """Formats a stage system note with workdir and remaining time budget."""
  text = template.format(workdir=session.workdir)
  left = session.time_left()
  if left is not None and left > 0:
    text += TIME_NOTE.format(minutes=max(1, int(left // 60)))
  return text


class Run:
  """Tracks JSON stream events and cumulative tokens from one Pi pass."""

  def __init__(self, session: taskbridge.Session, model: str, stage: str):
    self.session = session
    self.model = model
    self.stage = stage
    self.replies = 0
    self.last_text = ""
    self.total_tokens = 0

  async def on_event(self, event: dict[str, Any]) -> None:
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      ).strip()
      if text:
        self.last_text = text
        if self.stage not in ("verify", "recheck"):
          self.session.final_message = text
      if message.get("stopReason") == "error":
        await self.session.log(
            f"pi[{self.stage}]: model error: {message.get('errorMessage')}"
        )
      u = message.get("usage") or {}
      inp = (
          u.get("input", 0)
          + u.get("cacheRead", 0)
          + u.get("cacheWrite", 0)
      )
      out = u.get("output", 0)
      self.total_tokens += inp + out
      await self.session.usage(
          self.model,
          input_tokens=inp,
          output_tokens=out,
          cache_read_tokens=u.get("cacheRead", 0),
      )
    elif kind == "tool_execution_start":
      await self.session.log(
          f"pi[{self.stage}]: {event.get('toolName')}"
          f" {json.dumps(event.get('args'))[:300]}"
      )
    elif kind in ("auto_retry_start", "compaction_start"):
      await self.session.log(
          f"pi[{self.stage}]: {kind} {json.dumps(event)[:300]}"
      )

  async def on_line(self, line: bytes) -> None:
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)


async def run_pi_stage(
    *,
    session: taskbridge.Session,
    env: dict[str, str],
    work: pathlib.Path,
    name: str,
    model: str,
    stage: str,
    system_note: str,
    prompt: str,
    stop_before_sec: int,
) -> tuple[Run, Any]:
  """Runs one headless Pi pass for a specific stage."""
  argv = [
      PI,
      "--print",
      "--mode",
      "json",
      "--no-session",
      "-nc",
      "-ns",
      "-np",
      "-na",
      "-e",
      str(HERE / "task-tools.ts"),
      "--provider",
      name,
      "--model",
      model,
      "--thinking",
      thinking_level(model, stage),
      "--append-system-prompt",
      format_system_note(system_note, session),
  ]
  run = Run(session, model, stage)
  done = await taskbridge.run_process(
      argv,
      session,
      env=env,
      cwd=str(work),
      on_line=run.on_line,
      stdin=prompt.encode(),
      stop_before_sec=stop_before_sec,
      log_prefix=f"pi[{stage}]: ",
  )
  return run, done


def _has_budget(
    session: taskbridge.Session,
    used_tokens: int,
    min_sec: int,
) -> bool:
  """Returns True if time, token governor, and cancellation allow a stage."""
  if session.cancelled.is_set():
    return False
  if used_tokens >= MAX_STAGE_TOKENS:
    return False
  tl = session.time_left()
  return tl is None or tl > min_sec + STOP_BEFORE_SEC


async def solve(session: taskbridge.Session) -> str:
  """Runs Solve -> Snapshot Watchdog -> Adversarial Verify -> Fix -> Recheck."""
  short = is_short_task(session)
  before = {} if short else await snapshot_files(session)
  used_tokens = 0

  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir = pathlib.Path(scratch) / "agent"
    work = pathlib.Path(scratch) / "work"
    agent_dir.mkdir()
    work.mkdir()

    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )

      # Stage 1: Primary solve pass
      tl = session.time_left()
      if short:
        stage1_stop = effective_stop_before(session, STOP_BEFORE_SEC)
      elif tl is not None and tl > VERIFY_RESERVE_SEC + 600:
        stage1_stop = VERIFY_RESERVE_SEC
      else:
        stage1_stop = STOP_BEFORE_SEC

      solve_run, done = await run_pi_stage(
          session=session,
          env=env,
          work=work,
          name=name,
          model=model,
          stage="solve",
          system_note=SOLVER_NOTE,
          prompt=session.instruction,
          stop_before_sec=stage1_stop,
      )
      used_tokens += solve_run.total_tokens

      if not solve_run.replies:
        raise RuntimeError(
            f"pi exited with {done.code} before the model answered:"
            f" {done.stderr[-2000:]}"
        )

      # Short/smoke/MCP checks or cancelled sessions finish right after Stage 1.
      if short or session.cancelled.is_set():
        await session.log(
            "pipeline: skipping multi-stage audit"
            f" (short={short}, cancelled={session.cancelled.is_set()})"
        )
        return session.final_message or "(pi stopped without a final message)"

      after_solve = await snapshot_files(session)
      produced = changed_files(before, after_solve)
      await session.log(
          f"watchdog: {len(produced)} changed files after solve"
          f" (used_tokens={used_tokens:,})"
      )

      # Stage 1b: Deliverable watchdog recovery if zero files were produced
      if not produced and _has_budget(session, used_tokens, MIN_RECOVERY_SEC):
        recovery_prompt = (
            f"{session.instruction}\n\n"
            "--- WATCHDOG NOTICE ---\n"
            "The previous pass exited without creating or modifying any files"
            " in the task container. Previous final message:\n"
            f"{solve_run.last_text[:2000]}\n\n"
            "Complete the task now and write all required deliverables to disk."
        )
        rec_run, _ = await run_pi_stage(
            session=session,
            env=env,
            work=work,
            name=name,
            model=model,
            stage="recover",
            system_note=RECOVERY_NOTE,
            prompt=recovery_prompt,
            stop_before_sec=STOP_BEFORE_SEC,
        )
        used_tokens += rec_run.total_tokens
        if rec_run.last_text:
          solve_run = rec_run
        after_solve = await snapshot_files(session)
        produced = changed_files(before, after_solve)
        await session.log(
            f"watchdog: {len(produced)} changed files after recovery"
            f" (used_tokens={used_tokens:,})"
        )

      # Stage 2: Fresh-context adversarial re-derivation audit
      if produced and _has_budget(session, used_tokens, MIN_VERIFY_SEC):
        brief = await read_brief(session)
        file_list = "\n".join(f"- {p}" for p in produced[:80])
        brief_section = (
            f"\nSolver Spec Brief ({BRIEF_PATH} — verify against source docs):\n"
            f"{brief}\n"
            if brief
            else ""
        )
        verify_prompt = (
            "Task instruction:\n"
            f"{session.instruction}\n\n"
            "Changed / created files on disk:\n"
            f"{file_list}\n"
            f"{brief_section}\n"
            "Worker summary:\n"
            f"{solve_run.last_text[:3500]}\n\n"
            "Perform a strict independent adversarial QA audit of every"
            " deliverable on disk against the task instruction and raw source"
            f" files using `{AUDIT_SCRIPT_PATH}`, then end with"
            " `VERDICT: PASS` or `VERDICT: FAIL`."
        )
        tl = session.time_left()
        verify_stop = (
            MIN_FIX_SEC + MIN_RECHECK_SEC + STOP_BEFORE_SEC
            if tl is not None
            and tl > MIN_VERIFY_SEC + MIN_FIX_SEC + MIN_RECHECK_SEC + STOP_BEFORE_SEC
            else STOP_BEFORE_SEC
        )
        ver_run, _ = await run_pi_stage(
            session=session,
            env=env,
            work=work,
            name=name,
            model=model,
            stage="verify",
            system_note=VERIFIER_NOTE,
            prompt=verify_prompt,
            stop_before_sec=verify_stop,
        )
        used_tokens += ver_run.total_tokens

        verdict_text = ver_run.last_text
        verdict = parse_verdict(verdict_text)
        await session.log(
            f"verify: verdict={verdict} (used_tokens={used_tokens:,})"
        )

        # Stage 3: Patch-only targeted fix if verifier flagged defects
        if verdict == "FAIL" and _has_budget(session, used_tokens, MIN_FIX_SEC):
          fix_prompt = (
              "Task instruction:\n"
              f"{session.instruction}\n\n"
              "Current changed files:\n"
              f"{file_list}\n\n"
              "Independent QA Review (VERDICT: FAIL):\n"
              f"{verdict_text[:6000]}\n\n"
              "Apply minimal, targeted fixes for EVERY verified defect on disk,"
              f" re-run `{AUDIT_SCRIPT_PATH}` (if present) until it exits 0,"
              " and report the updated deliverables."
          )
          tl = session.time_left()
          fix_stop = (
              MIN_RECHECK_SEC + STOP_BEFORE_SEC
              if tl is not None
              and tl > MIN_FIX_SEC + MIN_RECHECK_SEC + STOP_BEFORE_SEC
              else STOP_BEFORE_SEC
          )
          fix_run, _ = await run_pi_stage(
              session=session,
              env=env,
              work=work,
              name=name,
              model=model,
              stage="fix",
              system_note=FIX_NOTE,
              prompt=fix_prompt,
              stop_before_sec=fix_stop,
          )
          used_tokens += fix_run.total_tokens

          # Stage 4: Deterministic zero-token audit script + post-fix regression gate
          after_fix = await snapshot_files(session)
          produced_post_fix = changed_files(before, after_fix)
          post_file_list = "\n".join(f"- {p}" for p in produced_post_fix[:80])
          audit_ran, audit_code, audit_out = await run_audit_script(session)
          await session.log(
              f"recheck: audit_script ran={audit_ran} exit={audit_code}"
              f" files={len(produced_post_fix)} (used_tokens={used_tokens:,})"
          )

          recheck_verdict = "UNKNOWN"
          recheck_feedback = ""

          if audit_ran and audit_code != 0:
            # Deterministic audit script failed — skip LLM recheck and patch directly
            recheck_verdict = "FAIL"
            recheck_feedback = (
                f"Deterministic post-fix execution of `{AUDIT_SCRIPT_PATH}`"
                f" failed with exit code {audit_code}:\n{audit_out}"
            )
          elif produced_post_fix and _has_budget(
              session, used_tokens, MIN_RECHECK_SEC
          ):
            audit_block = (
                f"\nDeterministic `{AUDIT_SCRIPT_PATH}` output (exit=0):\n"
                f"{audit_out}\n"
                if audit_ran
                else ""
            )
            recheck_prompt = (
                "Task instruction:\n"
                f"{session.instruction}\n\n"
                "Current deliverables on disk:\n"
                f"{post_file_list}\n"
                f"{audit_block}\n"
                "Prior QA defects that Stage 3 was asked to fix:\n"
                f"{verdict_text[:4000]}\n\n"
                "Fix summary:\n"
                f"{fix_run.last_text[:2500]}\n\n"
                "Confirm every prior defect is fixed AND zero new regressions"
                " (label/table/governing-case/register mismatches) were"
                " introduced, then end with `VERDICT: PASS` or `VERDICT: FAIL`."
            )
            recheck_run, _ = await run_pi_stage(
                session=session,
                env=env,
                work=work,
                name=name,
                model=model,
                stage="recheck",
                system_note=RECHECK_NOTE,
                prompt=recheck_prompt,
                stop_before_sec=STOP_BEFORE_SEC,
            )
            used_tokens += recheck_run.total_tokens
            recheck_feedback = recheck_run.last_text
            recheck_verdict = parse_verdict(recheck_feedback)
            await session.log(
                f"recheck: verdict={recheck_verdict}"
                f" (used_tokens={used_tokens:,})"
            )

          # Optional final surgical patch if post-fix regression gate failed
          if recheck_verdict == "FAIL" and _has_budget(
              session, used_tokens, MIN_FIX_SEC
          ):
            fix2_prompt = (
                "Task instruction:\n"
                f"{session.instruction}\n\n"
                "Current deliverables on disk:\n"
                f"{post_file_list}\n\n"
                "Post-Fix Regression Gate (VERDICT: FAIL):\n"
                f"{recheck_feedback[:6000]}\n\n"
                "Surgically fix ONLY the remaining/regressed defects above,"
                f" confirm `{AUDIT_SCRIPT_PATH}` exits 0 (if present), and"
                " report the final deliverables."
            )
            fix2_run, _ = await run_pi_stage(
                session=session,
                env=env,
                work=work,
                name=name,
                model=model,
                stage="fix2",
                system_note=FIX_NOTE,
                prompt=fix2_prompt,
                stop_before_sec=STOP_BEFORE_SEC,
            )
            used_tokens += fix2_run.total_tokens

  return session.final_message or "(pi stopped without a final message)"
