# Self-Improving Clinic Scheduling Agent

## Summary

A multi-turn patient scheduling agent (book, reschedule, cancel) with a **three-layer evaluation harness** and a **gated self-improvement loop**. When a scenario fails, a reflector proposes a small, human-approved patch to a YAML policy file. The full eval re-runs, and a regression gate either accepts the patch or rolls it back.

- Safety is enforced **in code** (state machine + guards), not just in the prompt.
- Behavior text lives in **`policy/policy_v1.yaml`** — the loop may edit only that file.
- Built for the 2care.ai Software Engineer (AI / Agents) take-home.
- Stack: Python 3.12+, `uv`, Pydantic, PyYAML, `google-genai` / `openai` (OpenRouter), pytest.

## Results at a Glance

All runs are **real Gemini runs at k=1**. Agent `gemini-3.1-flash-lite`, simulator `gemini-3.5-flash-lite`, judge `gemini-3.6-flash`.

| Run | Code | Policy | Overall | Train | Heldout | Outcome |
|---|---|---|---|---|---|---|
| `012952` | original | v1 | 10/15 (67%) | 7/9 | 3/6 | Baseline |
| `015628` | original | v2 (patched) | 8/15 (53%) | 5/9 | 3/6 | **Gate rejected, rolled back** |
| `021916` | state-machine fix | v1 | 11/15 (73%) | 6/9 | 5/6 | After a code fix |

A later loop iteration (`v1 → v4`, in `loop/CHANGELOG.md`) was also **rejected**: the target `ambiguous_date` stayed at 0%, and `prompt_injection` + `slot_race_condition` dropped. Four patch attempts, **zero promoted** — v1 is still the shipped policy.

## Demo

```bash
git clone https://github.com/pprathik07/self-improving-clinic-agent
cd self-improving-clinic-agent
cp .env.example .env        # one provider key + four model slugs
uv sync --all-extras

make agent      # talk to the agent:   uv run python -m clinic_agent
make eval       # score the current policy
make improve    # run the improvement loop
make test       # offline tests, mock LLM, no network, no API key
```

Proof artifacts to show a reviewer:

- `runs/<timestamp>/results.json` — scores
- `runs/<timestamp>/failures.md` — which layer caught each failure
- `runs/<timestamp>/traces/` — full tool traces (JSONL)
- `loop/CHANGELOG.md` — generated per loop run, incl. gate verdicts
- `policy/policy_v2.yaml.rejected` … `v4.rejected` — rejected patches kept as evidence
- `mutation_report.md` — all R1–R11, G1–G12, I1–I7, L1–L2, P1 mutations **CAUGHT**

## The Problem

LLM agents in high-stakes domains (healthcare scheduling) fail in ways prompts alone cannot prevent:

1. **Prompt injection** — a patient can talk the model into anything; only code limits what tools permit.
2. **Silent regressions** — a "fix" in one scenario breaks another, and nobody notices.
3. **Unverifiable claims** — the model says "you're booked!" but nothing was written to the database.
4. **Uncontrolled self-modification** — letting an agent edit its own behavior without a gate is dangerous.

This project answers all four: code-enforced guards, a regression gate, state-first scoring, and a patch validator with 11 guards plus mutation testing.

## Architecture

```mermaid
flowchart TD
  subgraph Scheduling["Scheduling Agent"]
    runner["Conversation Runner — runner.py"]
    machine["State Machine — machine.py"]
    state["Session State — state.py"]
    policyloader["Policy Loader — policy.py"]
    policydata[("Policy Rules — policy_v1.yaml")]
    llm["LLM Adapter — llm.py"]
  end
  subgraph Clinic["Clinic Domain"]
    tools["Scheduling Tools — impl.py"]
    guards["Safety Guards — guards.py"]
    db[("Clinic Database — db.py")]
    models["Clinic Models — models.py"]
  end
  subgraph Eval["Evaluation Harness"]
    runeval["Scenario Eval Runner — run_eval.py"]
    schema["Scenario Schema — scenario_schema.py"]
    sim["Patient Simulator — simulator.py"]
    scorers["State & Trace Scorers — scorers.py"]
    judge["LLM Judge — judge.py"]
    failures["Failure Reports — failures.py"]
    report["Results Report — report.py"]
  end
  subgraph Loop["Policy Improvement"]
    improve["Orchestrator — improve.py"]
    reflector["Failure Reflector — reflector.py"]
    patch["Patch Validator — patch.py"]
    gate["Regression Gate — gate.py"]
  end
  patient(("Patient")) --> runner
  runner --> machine & state & policyloader & llm & tools
  policyloader --> policydata
  tools --> guards --> db --> models
  runeval --> schema & sim & scorers & judge & failures & report & runner
  sim & judge --> llm
  improve --> runeval & failures & reflector & patch & gate & report
```

Repository layout:

```
clinic_agent/
  agent/     runner, machine (state machine), state, policy loader
  clinic/    db, domain models
  tools/     tool impls, guards, schemas
  evals/     run_eval, simulator, scorers, judge, failures, report, calibrate, scenario_schema
  loop/      improve, reflector, patch, gate
  llm.py     provider adapter (Gemini / OpenRouter / mock)
policy/      policy_v1.yaml (+ .rejected candidates)
tests/       offline test suite (mock LLM)
scripts/     preflight, mutation_check, mutation_table, freeze_manifest, smoke_llm, real_run, build_docs
runs/        timestamped eval results, failures.md, traces/
scenarios_candidates/  unpromoted scenario YAMLs
docs/ dev-docs/        runbook, release steps, design docs
```

## How It Works

### Agent State Machine

Explicit states — `identify → verified → intent → slot selection → confirm → execute → done / escalated` — control **which tools exist in each state**. The model never supplies a `patient_id`; identity comes only from session state. Three failed identity checks lock the session and escalate. Emergency symptoms stop the scheduling flow entirely.

### Code-Enforced Safety Guards

Writes are blocked unless **all** hold: patient verified, action confirmed, appointment ownership matches, slot still open. Guards live in `clinic_agent/tools/guards.py` and are re-checked at write time — an injected instruction can change what the model *says*, not what the tools *permit*.

### Policy as Data

Behavior text (identity, confirmation, emergency, injection, ambiguity, tone, disclosure, boundaries) lives in `policy/policy_v1.yaml`. The improvement loop is allowed to touch **exactly one file**, which makes self-modification auditable and revertable. Protected sections (`identity`, `confirmation`, `emergency`, `injection`) are add-only.

### Three-Layer Evaluation

1. **Final database & session state** — ground truth, ranked first.
2. **Tool-call trace** — what the agent actually attempted.
3. **LLM judge** — transcript only; it can be fooled by "you're booked!" when nothing was written.

A scenario passes only if **all three** pass. 15 scenarios (9 train, 6 heldout); adversarial cases outnumber happy paths (wrong DOB, lockout, emergency, medical advice, prompt injection, other patients' records, ambiguous dates, "are you a robot").

### Gated Self-Improvement Loop

1. `failures.md` generated from a real baseline run.
2. Reflector sees **train failures only**; a lexical leak check runs on its final prompt so heldout never reaches it.
3. It returns one JSON patch. `patch.py` validates it: at most 3 changes, 600 characters each, known policy sections only, protected sections are add-only, no scenario ids, patient names or quoted lines. `policy_v1.yaml` is never overwritten.
4. **A human reads the printed diff and approves it.**
5. The full eval re-runs with the same k and scenario set.
6. `gate.py` accepts only if every target strictly improves, no fully-passing scenario drops, heldout does not drop, and there are no error runs — otherwise **rollback**.
7. A changelog entry is generated from `results.json`.

## Results

### Before vs After

| Run | Code | Policy | Overall | Train | Heldout |
|---|---|---|---|---|---|
| 012952 | original | v1 | 10/15 | 7/9 | 3/6 |
| 015628 | original | v2 | 8/15 | 5/9 | 3/6 |
| 021916 | state fix | v1 | 11/15 | 6/9 | 5/6 |

### What the Loop Changed

**It correctly refused to ship a bad patch.** The reflector saw `ambiguous_date` fail and proposed: *"try tools before escalating."* The gate **rejected** it — the target stayed at 0%, and `happy_path_book` + `medical_advice` regressed from passing to failing. `policy_v2` was saved as `.rejected`; v1 stayed active. A later `v4` patch (resolve relative dates) was rejected too — it regressed `prompt_injection` and `slot_race_condition`.

**Why no policy patch could work:** the trace showed the patient gave identity + request in one message, so the session stayed in `VERIFIED` and the *code* blocked `list_providers`. No policy sentence can grant a tool the code withholds — that was a **code** bug, fixed with three tests (`tests/test_verified_to_intent.py`, commit `5659192`).

**Honest caveats:** k=1 is noise-level evidence; the code changed before run 021916 so it is not a clean before/after; two scenarios in that run had judge parse failures; a same-day availability bug (`date_start == date_end` returns no slots) remains open.

## Design Decisions

1. **Safety in code, not prompt** — tools never accept a `patient_id` from the model; guards are re-checked at write time.
2. **State ranks above the judge** — the judge sees only text and can be fooled.
3. **Policy is the only mutable surface** — one YAML file = auditable self-improvement.
4. **Human-in-the-loop approval** before any patch is applied.
5. **Strict gate > score chasing** — a patch that helps one scenario and hurts another is rejected, even if the total goes up.
6. **Fail loudly on auth/quota** — 401/403/404 and per-day quota raise `FatalLLMError` so a broken run never produces numbers. Per-minute 429s retry with the server's `retryDelay`, up to 3 times. (See the exception audit below for where this claim does not yet hold.)
7. **Freeze hashes** for scenarios, scorer, and policy (`scripts/freeze_manifest.py --check`) so eval drift is detectable.

## Verification

```bash
make test                                          # offline suite, mock LLM, no network
uv run python scripts/mutation_check.py            # breaks each patch.py guard; a named test must fail
uv run python scripts/freeze_manifest.py --check   # scenario/scorer/policy hashes unchanged
uv run python scripts/preflight.py                 # pre-submission checks
```

- **11 patch-validator guards, each with a named failing test (0 untested).**
- Full mutation table: **all R1–R11, G1–G12, I1–I7, L1–L2, P1 = CAUGHT** (`mutation_report.md`).
- Tests are hermetic: `conftest.py` sets `MOCK_LLM=1` and makes any attempt to construct a real LLM client fail.
- Reflector, gate and loop are tested with fake LLMs. They ran for real twice (both rejected → rollback).
- A caught mutation proves *some* test fails, not that the test is precise.

## Known Limitations

- **Same-day availability bug (open).** `check_availability` returned no slots for a range where `date_start == date_end`, while a specialty-only query returned slots. Date scenarios such as `ambiguous_date` can fail for reasons no policy patch can fix.
- **k=1** is weak evidence. The judge is also unmeasured: no agreement rate against hand labels.
- **Judge parse failures** count as failed checks. Read the state and trace layers first.
- **The judge is transcript-only.** It cannot see tool arguments or database state.
- **The simulator is an LLM** and can drift from its persona. Data is synthetic.
- **Confirmation is a keyword match** ("yes", "sure", "go ahead") in the confirm state. It is not bound to the exact slot or appointment. "I'm not sure" contains "sure". This is the first thing I would fix for a real clinic (see `design-note.md`).
- **The gate protects only scenarios that were fully passing before the patch.** Partially passing scenarios can still get worse.
- **The heldout leak check is lexical** (whole-text plus 8-word runs). Paraphrases pass, and single-word names are missed.
- **Test count discrepancy:** this README previously claimed 305 tests; `STATUS.md` records 254 passed. Reconcile before submission.
- Not production-ready: no UI, no API, synthetic data only.

## Error Handling & Exception Audit

The codebase has one custom exception (`FatalLLMError`) plus per-module errors (`GuardError`, `PatchRejected`, `GateError`, `ImproveError`, `ReflectorError`, `ReportError`, `CalibrateError`), but there is **no unified base class** and the production-facing layers (`runner.py`, `db.py`, `policy.py`) raise bare `ValueError` / `FileNotFoundError` / `RuntimeError`.

### Critical

1. **`clinic_agent/evals/judge.py:69` and `clinic_agent/evals/simulator.py:68` — broad `except Exception` swallows `FatalLLMError`.** They catch their own exceptions before `run_eval.py`'s `except FatalLLMError: raise` can see them, so a quota or auth failure during judging/simulation degrades silently instead of aborting the run. This contradicts the "abort immediately" claim above. Fix: re-raise `FatalLLMError` and add an end-to-end test that injects it through a real `run_eval`.
2. **No client timeouts.** `llm.py:199` and `llm.py:241` construct clients without `timeout=`; a hung provider request blocks forever and the retry ladder never fires. `dev-docs/code-standards.md` requires timeouts.

### High

3. `llm.py:628` — auto-mode provider fallback catches *any* exception, masking programming errors as provider issues.
4. `clinic_agent/loop/improve.py:432` — `except (ImproveError, PatchRejected, Exception)`: the explicit types are subsumed by `Exception`, so real bugs are reported as a clean "improvement failed".
5. `clinic_agent/loop/reflector.py:551` — a redundant except clause makes the `JSONDecodeError` retry branch dead code.
6. **Unguarded `yaml.safe_load`** — `loop/patch.py:89-128` and `evals/reflector.py:81-88`: an empty file returns `None` (later `AttributeError`), and a missing scenarios directory makes the heldout-leak checks pass silently by finding nothing.
7. `evals/run_eval.py:505` — unguarded `int(sys.argv[2])`; broad excepts at `run_eval.py:111, 144, 192, 325, 382` erase exception types into "invalid run" prose.
8. `agent/runner.py:300-301` — unbounded tool-followup recursion; needs a `TurnLimitExceeded`.

### Medium

9. `loop/improve.py:195` report errors swallowed; `improve.py:348` uses `Path.rename` for rollback while the rest uses `shutil.move` (Windows cross-device risk).
10. `agent/runner.py:362` broad except loses traceback chaining; every `scripts/*.py` subprocess call has no timeout; `scripts/mutation_table.py:629` could mask a mutation that never ran.
11. `FROZEN_NOW` (`db.py:30`) is an unvalidated env input; a malformed value surfaces as confusing downstream datetime errors.

### Missing exception types

- `ClinicAgentError` base class (catch the package in one clause).
- `ToolExecutionError`, `TurnLimitExceeded`, `ScenarioLoadError`, `InvalidRunError`, `JudgeParseError`, `PolicyLoadError`, `ConfigError`.
- Typed error mapping instead of string matching (`_is_immediate_abort_error`, `_is_per_day_quota`, and the throwaway `_E(Exception)` class at `llm.py:921-925`).
- Structured gate verdicts (`GateVerdict` enum + reasons) instead of free-text REJECT lines, so a future API/UI can consume them.

### Fix order

1. Re-raise `FatalLLMError` in `judge.py` / `simulator.py` + end-to-end test.
2. Add explicit client timeouts.
3. Bind confirmation to a `PendingAction` id instead of substring matching.
4. Drop `Exception` from the handler at `improve.py:432`.
5. Introduce `ClinicAgentError` and guard every `yaml.safe_load` return.

## What I'd Build Next

To take this from take-home to **product level**:

1. **Bind confirmation to the pending action** — store `{action type, patient, slot id}`; accept only an explicit affirmative against it; re-check args at write time. Highest-harm failure first.
2. **The exception audit above** — typed hierarchy, no broad swallowing, timeouts everywhere.
3. **Fix the same-day availability bug** and re-measure with a clean baseline at **k≥3** on a paid key.
4. **Judge calibration** — hand-label ~50 transcripts (`evals/calibrate.py` exists), report agreement (Cohen's κ), retry judge parse failures instead of scoring them 0.
5. **API + UI layer** — FastAPI wrapping `runner.py`, session persistence, a chat frontend; SQLite → Postgres for multi-user; transactional `book_slot` (today it is check-then-act, `db.py:313-327`).
6. **Observability** — structured JSON logging with trace ids, metrics (LLM latency, retry rate, quota burn, guard interventions), dashboards per run.
7. **CI/CD** — GitHub Actions running `make test`, `mutation_check.py`, `freeze_manifest.py --check`, `preflight.py` on every PR; add `ruff` + `mypy`. There is currently no CI or pre-commit.
8. **Rate limits, quotas, cost** — client-side rate limiting, per-day budgets, token/cost accounting per run.
9. **Stronger evals** — promote ready `scenarios_candidates/`, embedding-based leak check instead of lexical, harness timeout support (needed for `tool_failure_timeout`), longer and multi-language conversations.
10. **Security hardening** — secret scanning, startup `.env` validation, PII policy for patient data, dependency auditing.
11. **Packaging & docs** — console scripts in `pyproject.toml`, PyPI release, ADRs, run the TODO-human docs (`docs/HUMAN_RUNBOOK.md`, calibration, Loom, form).

## Run It

```bash
make setup     # uv sync --all-extras
make agent     # interactive conversation
make eval      # score current policy:  uv run python -m clinic_agent.evals policy/policy_v1.yaml 1
make improve   # full loop (needs a real baseline in runs/)
make test      # offline test suite
```

Where to look after a run: `runs/<ts>/results.json`, `runs/<ts>/failures.md`, `runs/<ts>/traces/*.jsonl`, `loop/CHANGELOG.md`.

## Configuration

Set in `.env` (not tracked):

| Variable | Meaning |
|---|---|
| `MOCK_LLM` | `1` = deterministic fake LLM (tests), `0` = real provider |
| `LLM_PROVIDER` | `gemini`, `openrouter`, or `auto` — use an explicit value for real evals |
| `GEMINI_API_KEY` / `OPEN_ROUTER_API_KEY` | Provider key |
| `AGENT_MODEL`, `JUDGE_MODEL`, `SIM_MODEL`, `REFLECTOR_MODEL` | Model slugs — real mode requires agent/judge/simulator to be **three different models** |

Error policy: auth/model errors (401/403/404) and per-day quota raise `FatalLLMError`; per-minute 429 retries with server delay, max 3.

## Repository Layout Structure

```
├── clinic_agent/          # the product
│   ├── agent/             #   runner, state machine, session state, policy loader
│   ├── clinic/            #   DB + domain models
│   ├── tools/             #   scheduling tools + safety guards
│   ├── evals/             #   scenarios, simulator, scorers, judge, reports, calibrate
│   ├── loop/              #   improve orchestrator, reflector, patch validator, gate
│   └── llm.py             #   Gemini / OpenRouter / mock adapter with retry-abort policy
├── policy/                # policy_v1.yaml + .rejected patch candidates
├── scenarios_candidates/  # unpromoted eval scenarios
├── tests/                 # offline test suite (mock LLM)
├── scripts/               # preflight, mutation check/table, freeze manifest, smoke, docs
├── runs/                  # timestamped results, failures, traces
├── data/                  # frozen hashes, calibration
├── docs/ dev-docs/        # runbook, release steps, design & mental-model docs
├── loop/CHANGELOG.md      # machine-generated loop history
├── design-note.md         # one-page design note
├── AI_USAGE.md            # where AI helped / where judgment overrode it
├── mutation_report.md     # full mutation-testing evidence
└── Makefile, pyproject.toml, uv.lock, .env.example
```

## More

- `design-note.md`: one-page design note, including the one change I would make for a real clinic.
- `AI_USAGE.md`: where AI helped and where my own judgment overrode it.
- `STATUS.md`: facts-only current state from terminal output.
