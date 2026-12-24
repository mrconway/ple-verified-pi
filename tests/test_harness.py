"""Unit tests for `ple-verified-pi` v2 (`my-harness/harness.py`).

Mocks `taskbridge.Session`, `taskbridge.Relay`, and `taskbridge.run_process`
so the full multi-stage control flow (Solve -> Watchdog -> Spec Brief ->
Adversarial Verify -> Fix -> Deterministic Audit & Post-Fix Regression Gate),
timeout & token budgeting, cancellation handling, and cross-model routing can
be verified locally without Docker or API keys.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import pathlib
import sys
from typing import Any
from unittest import mock

import pytest

HARNESS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(HARNESS_DIR) not in sys.path:
  sys.path.insert(0, str(HARNESS_DIR))

import harness  # noqa: E402
import taskbridge  # noqa: E402


@dataclasses.dataclass
class FakeProcessDone:
  code: int = 0
  stderr: str = ""


class FakeSession:
  """Minimal async mock of `taskbridge.Session`."""

  def __init__(
      self,
      *,
      instruction: str = "Design the structural package and save submission.zip.",
      workdir: str = "/app",
      agent_timeout_sec: float | None = 21600.0,
      remaining_sec: float | None = None,
      mcp_servers: list[dict[str, Any]] | None = None,
      snapshot_outputs: list[str] | None = None,
      brief_text: str = "",
      audit_result: tuple[bool, int, str] = (False, 0, ""),
  ):
    self.instruction = instruction
    self.workdir = workdir
    self.limits = (
        {"agent_timeout_sec": agent_timeout_sec}
        if agent_timeout_sec is not None
        else {}
    )
    self._remaining = (
        agent_timeout_sec if remaining_sec is None else remaining_sec
    )
    self.mcp_servers = mcp_servers or []
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self.logs: list[str] = []
    self.usage_events: list[dict[str, Any]] = []
    self.exec_calls: list[str] = []
    self._snapshot_outputs = list(snapshot_outputs or [])
    self._brief_text = brief_text
    self._audit_result = audit_result

  def time_left(self) -> float | None:
    return self._remaining

  async def log(self, text: str) -> None:
    self.logs.append(text)

  async def usage(
      self,
      model: str,
      *,
      input_tokens: int = 0,
      output_tokens: int = 0,
      cache_read_tokens: int = 0,
  ) -> None:
    self.usage_events.append({
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
    })

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    self.exec_calls.append(command)
    if harness.BRIEF_PATH in command:
      return {"ok": True, "exit_code": 0, "output": self._brief_text, "truncated": False}
    if harness.AUDIT_SCRIPT_PATH in command:
      ran, code, out = self._audit_result
      if not ran:
        return {"ok": True, "exit_code": 0, "output": "__PLE_AUDIT_MISSING__\n", "truncated": False}
      return {"ok": True, "exit_code": code, "output": f"__PLE_AUDIT_FOUND__\n{out}", "truncated": False}
    out = self._snapshot_outputs.pop(0) if self._snapshot_outputs else ""
    return {"ok": True, "exit_code": 0, "output": out, "truncated": False}


class FakeRelay:
  """Async context manager mocking `taskbridge.Relay`."""

  def __init__(self, session: FakeSession):
    self.session = session

  async def __aenter__(self) -> FakeRelay:
    return self

  async def __aexit__(self, *exc: Any) -> None:
    return None

  def env(self) -> dict[str, str]:
    return {"TASK_RELAY_URL": "http://127.0.0.1:19999"}

  def mcp_url(self, name: str) -> str:
    return f"http://127.0.0.1:19999/mcp/{name}"


def _assistant_event(text: str, inp: int = 100, out: int = 50, cache: int = 80) -> bytes:
  return json.dumps({
      "type": "message_end",
      "message": {
          "role": "assistant",
          "content": [{"type": "text", "text": text}],
          "usage": {
              "input": inp,
              "cacheRead": cache,
              "cacheWrite": 10,
              "output": out,
          },
      },
  }).encode()


@pytest.fixture
def model_env(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("MODEL_NAME", "claude-opus-5-5")
  monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:4000")
  monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
  monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
  monkeypatch.delenv("MODEL_BASE_URL", raising=False)
  monkeypatch.delenv("PI_THINKING", raising=False)
  monkeypatch.delenv("PI_VERIFY_THINKING", raising=False)


def _patch_harness(
    fake_run_process: Any,
    *,
    in_catalog: bool = True,
):
  return mock.patch.multiple(
      harness,
      in_catalog=mock.MagicMock(return_value=in_catalog),
  ), mock.patch.multiple(
      taskbridge,
      Relay=FakeRelay,
      run_process=fake_run_process,
  )


def test_normal_solve_and_verify_pass_skips_fix(model_env: None) -> None:
  """(a) Normal solve produces files + brief -> verify PASS -> skips fix & recheck."""
  stages: list[dict[str, Any]] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append({
        "stage": stage,
        "argv": argv,
        "stdin": stdin.decode(),
        "stop_before_sec": stop_before_sec,
    })
    if stage == "solve":
      await on_line(_assistant_event("Deliverable saved to /filesystem/out/submission.zip."))
    elif stage == "verify":
      await on_line(_assistant_event("All checks passed.\nVERDICT: PASS"))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      brief_text="- Hard constraints: H01..H21, S01..S07\n- Deliverable: submission.zip",
      snapshot_outputs=[
          "/filesystem/input/spec.pdf|1000|500\n",
          "/filesystem/input/spec.pdf|1000|500\n/filesystem/out/submission.zip|1050|12345\n",
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert [s["stage"] for s in stages] == ["solve", "verify"]
  assert "H01..H21" in stages[1]["stdin"]
  assert final == "Deliverable saved to /filesystem/out/submission.zip."
  assert "VERDICT: PASS" not in final  # verifier never overwrites final_message
  assert stages[0]["stop_before_sec"] == harness.VERIFY_RESERVE_SEC
  assert "--thinking" in stages[1]["argv"]
  assert stages[1]["argv"][stages[1]["argv"].index("--thinking") + 1] == "high"
  assert len(session.usage_events) == 2


def test_zero_file_solve_triggers_watchdog_recovery(model_env: None) -> None:
  """(b) Zero created/modified files after solve triggers watchdog recovery pass."""
  stages: list[dict[str, Any]] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append({"stage": stage, "stdin": stdin.decode()})
    if stage == "solve":
      await on_line(_assistant_event("Let me check API access."))
    elif stage == "recover":
      await on_line(_assistant_event("Recovered and wrote /filesystem/out/submission.zip."))
    elif stage == "verify":
      await on_line(_assistant_event("Verified all requirements.\nVERDICT: PASS"))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      snapshot_outputs=[
          "/filesystem/input/spec.pdf|1000|500\n",  # before solve
          "/filesystem/input/spec.pdf|1000|500\n",  # after solve -> 0 changed!
          "/filesystem/input/spec.pdf|1000|500\n/filesystem/out/submission.zip|1099|8000\n",  # after recover
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert [s["stage"] for s in stages] == ["solve", "recover", "verify"]
  assert "WATCHDOG NOTICE" in stages[1]["stdin"]
  assert "Let me check API access." in stages[1]["stdin"]
  assert "/filesystem/out/submission.zip" in stages[2]["stdin"]
  assert final == "Recovered and wrote /filesystem/out/submission.zip."


def test_verifier_fail_fix_and_recheck_pass(model_env: None) -> None:
  """(c) Verifier FAIL -> Fix -> Audit OK -> Recheck PASS skips fix2."""
  stages: list[dict[str, Any]] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append({"stage": stage, "stdin": stdin.decode()})
    if stage == "solve":
      await on_line(_assistant_event("Initial solution.py written."))
    elif stage == "verify":
      await on_line(
          _assistant_event(
              "1. Missing Pset_DCM_Routing on IfcPipeSegment in output/solution.py.\n"
              "VERDICT: FAIL"
          )
      )
    elif stage == "fix":
      await on_line(_assistant_event("Fixed Pset_DCM_Routing and re-validated IFC4."))
    elif stage == "recheck":
      await on_line(_assistant_event("All defects resolved, zero regressions.\nVERDICT: PASS"))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      audit_result=(True, 0, "ALL 28 CHECKS PASSED"),
      snapshot_outputs=[
          "/app/input/A-101.png|1000|2000\n",
          "/app/input/A-101.png|1000|2000\n/app/output/solution.py|1050|40000\n",
          "/app/input/A-101.png|1000|2000\n/app/output/solution.py|1080|40500\n",
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert [s["stage"] for s in stages] == ["solve", "verify", "fix", "recheck"]
  assert "Missing Pset_DCM_Routing" in stages[2]["stdin"]
  assert "ALL 28 CHECKS PASSED" in stages[3]["stdin"]
  assert final == "Fixed Pset_DCM_Routing and re-validated IFC4."


def test_deterministic_audit_fail_bypasses_llm_recheck_to_fix2(model_env: None) -> None:
  """(c2) Non-zero `/tmp/_ple_audit.py` exit skips LLM recheck and runs surgical fix2."""
  stages: list[dict[str, Any]] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append({"stage": stage, "stdin": stdin.decode()})
    if stage == "solve":
      await on_line(_assistant_event("Initial zip written."))
    elif stage == "verify":
      await on_line(_assistant_event("1. S07 label mismatch.\nVERDICT: FAIL"))
    elif stage == "fix":
      await on_line(_assistant_event("Attempted fix."))
    elif stage == "fix2":
      await on_line(_assistant_event("Fixed Z2/Z3 governing labels to S08/S07."))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      audit_result=(True, 1, "AssertionError: Z2 reported S02, re-derived S08"),
      snapshot_outputs=[
          "/filesystem/spec.pdf|1000|500\n",
          "/filesystem/spec.pdf|1000|500\n/filesystem/out/submission.zip|1050|9999\n",
          "/filesystem/spec.pdf|1000|500\n/filesystem/out/submission.zip|1090|9998\n",
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert [s["stage"] for s in stages] == ["solve", "verify", "fix", "fix2"]
  assert "Z2 reported S02, re-derived S08" in stages[3]["stdin"]
  assert final == "Fixed Z2/Z3 governing labels to S08/S07."


def test_recheck_fail_triggers_surgical_fix2(model_env: None) -> None:
  """(c3) LLM recheck catching a regression triggers one final surgical fix2."""
  stages: list[str] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append(stage)
    if stage == "solve":
      await on_line(_assistant_event("Initial zip."))
    elif stage == "verify":
      await on_line(_assistant_event("Defect 1.\nVERDICT: FAIL"))
    elif stage == "fix":
      await on_line(_assistant_event("Patched."))
    elif stage == "recheck":
      await on_line(_assistant_event("New regression in S07.\nVERDICT: FAIL"))
    elif stage == "fix2":
      await on_line(_assistant_event("Regression fixed cleanly."))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      audit_result=(False, 0, ""),
      snapshot_outputs=[
          "/app/in.pdf|1|1\n",
          "/app/in.pdf|1|1\n/app/out.zip|2|5\n",
          "/app/in.pdf|1|1\n/app/out.zip|3|6\n",
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert stages == ["solve", "verify", "fix", "recheck", "fix2"]
  assert final == "Regression fixed cleanly."


def test_token_budget_governor_skips_extra_stages(model_env: None) -> None:
  """Cumulative token governor halts optional stages before the 100M Stage 2 cap."""
  stages: list[str] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append(stage)
    # Report 80M tokens (> MAX_STAGE_TOKENS = 75M) during Stage 1
    await on_line(_assistant_event("Done heavy solve.", inp=80_000_000, out=100_000, cache=0))
    return FakeProcessDone(code=0)

  session = FakeSession(
      agent_timeout_sec=21600,
      snapshot_outputs=[
          "/app/in.pdf|1|1\n",
          "/app/in.pdf|1|1\n/app/out.zip|2|5\n",
      ],
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert stages == ["solve"]
  assert final == "Done heavy solve."


@pytest.mark.parametrize("budget_sec", [600, 420, 120])
def test_short_or_smoke_timeout_skips_multistage_cleanly(
    model_env: None, budget_sec: int
) -> None:
  """(d) Tight/smoke/MCP timeouts (<=900s) skip snapshot/recovery/verify/fix."""
  stages: list[dict[str, Any]] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stage = log_prefix.split("[")[1].split("]")[0]
    stages.append({"stage": stage, "stop_before_sec": stop_before_sec})
    await on_line(_assistant_event("done"))
    return FakeProcessDone(code=0)

  session = FakeSession(
      instruction="Create /app/hello.txt containing HELLO and reply done.",
      agent_timeout_sec=budget_sec,
  )

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert [s["stage"] for s in stages] == ["solve"]
  assert session.exec_calls == []  # zero snapshot overhead on smoke/MCP checks
  assert stages[0]["stop_before_sec"] <= min(harness.STOP_BEFORE_SEC, max(15, int(budget_sec * 0.2)))
  assert final == "done"


def test_zero_replies_raises_runtime_error(model_env: None) -> None:
  """(e) If Pi exits before any assistant reply, raise RuntimeError for retry."""

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    return FakeProcessDone(code=1, stderr="FATAL: upstream gateway 503")

  session = FakeSession(agent_timeout_sec=21600)

  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    with pytest.raises(RuntimeError, match=r"pi exited with 1 before the model answered.*503"):
      asyncio.run(harness.solve(session))


def test_cancelled_session_skips_subsequent_stages(model_env: None) -> None:
  """Cancellation during Stage 1 returns best summary immediately."""
  stages: list[str] = []

  async def fake_run_process(argv, session, *, on_line, stdin, stop_before_sec, log_prefix, **kw):
    stages.append(log_prefix.split("[")[1].split("]")[0])
    await on_line(_assistant_event("Partial memo saved before timeout."))
    session.cancelled.set()
    return FakeProcessDone(code=0)

  session = FakeSession(agent_timeout_sec=21600)
  p1, p2 = _patch_harness(fake_run_process)
  with p1, p2:
    final = asyncio.run(harness.solve(session))

  assert stages == ["solve"]
  assert final == "Partial memo saved before timeout."


def test_cross_model_provider_and_thinking_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify provider detection & Gemini `max`->`high` reasoning mapping."""
  # Claude / Anthropic
  monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://proxy")
  monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
  name, cfg = harness.provider()
  assert name == "anthropic" and cfg["api"] == "anthropic-messages"
  assert harness.thinking_level("claude-opus-5-5", "solve") == "max"
  assert harness.thinking_level("claude-opus-5-5", "verify") == "high"
  assert harness.thinking_level("claude-opus-5-5", "recheck") == "high"

  # Gemini 4 (Argon / Neon / Carbon / Hydrogen)
  monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
  monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://proxy")
  name, cfg = harness.provider()
  assert name == "google" and cfg["api"] == "google-generative-ai"
  assert cfg["baseUrl"].endswith("/v1beta")
  for gm in ("gemini-4-argon", "gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen"):
    assert harness.thinking_level(gm, "solve") == "high"
    assert harness.thinking_level(gm, "verify") == "high"

  # Open-weight OpenAI-compatible (gpt-oss-120b, glm-5.2, etc.)
  monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
  monkeypatch.setenv("MODEL_BASE_URL", "http://proxy/v1")
  name, cfg = harness.provider()
  assert name == "model" and cfg["api"] == "openai-completions"


def test_gemini_4_and_gemma_limits_without_thinking_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
  """All Gemini 4 & Gemma models get exact limits without `reasoning` (thinkingBudget)."""
  monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
  monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://proxy")
  session = mock.MagicMock(mcp_servers=[])
  with mock.patch.object(harness, "in_catalog", return_value=False):
    for model, window in (
        ("gemini-4-argon", 1_048_576),
        ("gemini-4-neon", 1_048_576),
        ("gemini-4-carbon", 1_048_576),
        ("gemini-4-hydrogen", 1_048_576),
        ("gemini-3.8-flash", 1_048_576),
        ("gemma-4-26b", 131_072),
        ("other", 128_000),
    ):
      monkeypatch.setenv("MODEL_NAME", model)
      harness.configure(tmp_path, mock.MagicMock(), session, {})
      written = json.loads((tmp_path / "models.json").read_text())
      [entry] = written["providers"]["google"]["models"]
      assert entry["id"] == model and entry["contextWindow"] == window
      assert not entry.get("reasoning")


def test_parse_verdict_and_snapshot_helpers() -> None:
  """Verify verdict parsing uses final VERDICT line and snapshot covers /filesystem."""
  text = (
      "I checked whether to issue VERDICT: FAIL for minor formatting.\n"
      "All hard constraints are satisfied.\n"
      "VERDICT: PASS\n"
  )
  assert harness.parse_verdict(text) == "PASS"
  assert harness.parse_verdict("Defects found.\n  verdict: fail  \n") == "FAIL"
  assert harness.parse_verdict("No verdict emitted.") == "UNKNOWN"

  cmd = harness.build_snapshot_cmd("/app")
  for root in ("/app", "/filesystem", "/app/output", "/app/files", "/app/tools/.apps_data"):
    assert root in cmd

  before = {"/filesystem/a.txt": ("100", "10"), "/app/b.txt": ("100", "20")}
  after = {
      "/filesystem/a.txt": ("100", "10"),
      "/app/b.txt": ("101", "25"),
      "/filesystem/out/submission.zip": ("105", "999"),
  }
  assert harness.changed_files(before, after) == [
      "/app/b.txt",
      "/filesystem/out/submission.zip",
  ]
