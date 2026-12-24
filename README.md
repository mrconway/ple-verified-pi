# `ple-verified-pi` (v2) — Multi-Stage Adversarial-Verified Agent Harness for PLE-Bench

An open-source (Apache-2.0) multi-stage autonomous engineering harness built on `@earendil-works/pi-coding-agent` and `taskbridge` for **Google — Agent Harness on Physical-Engineering's Last Exam (PLE)**.

## Architecture (v2)

`ple-verified-pi` runs a deterministic, task-agnostic five-stage pipeline over the PLE WebSocket serve protocol (`taskbridge.Session` + `taskbridge.Relay` + `task-tools.ts`):

1. **Stage 1 — Primary Solve + Spec Brief (`solve`)**: Guided engineering workflow emphasizing full workspace/MCP discovery, concise spec-matrix extraction to `/tmp/_ple_brief.md` (outside deliverable dirs), early deliverable creation, hard-constraint prioritization (`G = 1` gate & complete register coverage), and numerical self-consistency checks. Reserves `VERIFY_RESERVE_SEC = 900s` on long tasks.
2. **Stage 1b — Multi-Root Snapshot Watchdog & Recovery (`recover`)**: Diffs container files across `session.workdir`, `/filesystem`, `/app/output`, `/app/files`, and `/app/tools/.apps_data`. If Stage 1 terminates with zero created/modified files, triggers a focused recovery pass.
3. **Stage 2 — Fresh-Context Adversarial Re-Derivation Verifier (`verify`)**: Reads `/tmp/_ple_brief.md` as an index and writes a standalone, zero-shared-code audit script (`/tmp/_ple_audit.py`) inspecting ONLY the final deliverables on disk and raw input files (re-deriving governing labels/totals, verifying 100% constraint/register ID coverage, and inspecting rendered PNG drawings via native Vision). Emits `VERDICT: PASS` or `VERDICT: FAIL`.
4. **Stage 3 — Minimal Patch-Only Fix (`fix`)**: Runs **only** on `VERDICT: FAIL`, patching verified defects and running `python3 /tmp/_ple_audit.py` until exit code `0`.
5. **Stage 4 — Deterministic Audit & Post-Fix Regression Gate (`recheck` / `fix2`)**: Deterministically executes `python3 /tmp/_ple_audit.py` at zero LLM token cost after Stage 3, then runs a concise post-fix regression audit (allowing at most one final surgical `fix2`) so fixes never introduce label/table/register regressions.

### Context Hygiene, Budget Governance & Cross-Model Generalizability

- **14 KB Bash Output Context-Bloat Guard (`task-tools.ts`)**: Caps oversized bash dumps in conversation history (preserving 7 KB head + 5 KB tail and spilling full output losslessly to `<tmpdir>/pi-bash-<hex>.log` readable via Pi's `read` tool).
- **Token & Time Budget Governor**: Tracks cumulative tokens across stages (halting optional stages before `MAX_STAGE_TOKENS = 75M`, safely inside Stage 2's 100M cap) and skips multi-stage overhead on tight smoke/MCP checks (`agent_timeout_sec <= 900s`).
- **All 11 `google-cloud/*` Models**: Automatically routes Claude (Anthropic Messages + streaming prompt-cache warming), Gemini 4 (`gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.8-flash`, `gemma-4-26b` with full `KNOWN_MODELS` limits and `reasoning: False` so Pi never sends an unsupported `thinkingBudget`), and open-weight models (`gpt-oss-120b`, `glm-5.2`, `llama-4-maverick`) to OpenAI Chat Completions.
- **Zero Secrets**: Declares `google-cloud/gemini-4-neon` in `submission.yaml` and reads evaluator-injected runtime environment variables only.

## Verification & Pilot Results (`google-cloud/gemini-4-neon`)

- **Unit Tests:** `14 / 14` Python tests (`pytest tests/test_harness.py`) + TypeScript `capExecOutput` test PASS.
- **Kit Checks:** `uv run python -m kit check` PASS (`139 MiB` bundle, Neon live `4.1s`, smoke `18s`, MCP `23s`) and `uv run python -m kit artifacts` PASS (`foundation-strategy` + `roof-deck-design` exported cleanly).
- **Verified Dev Pilot (`JUDGE_MODEL=gemini-4-neon`, `$25` hard spend cap):**
  - `foundation-strategy` (Civil `checks-judge`): **`0.7805`** (raw `0.8613`, all 4 stages executed cleanly: `solve -> verify FAIL -> fix -> audit_script exit=0 -> recheck PASS`, `96.9%` prompt cache hit rate) vs **`0.0000`** baseline (`+0.7805`).
  - `roof-deck-design` (Structural `checks`): **`0.2714`** (`O_raw = 0.7576`, delivered early in Stage 1 for `$7.90` before reaching the local `$25` spend cap prior to Stage 2 verification).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
