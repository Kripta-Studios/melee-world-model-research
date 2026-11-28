# Fox `neutral2` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans.

**Goal:** Implement and finish a bounded Mac CPU experiment for a confidence-gated
two-proposal Fox neutral policy.

**Spec:** `docs/superpowers/specs/2026-11-28-fox-neutral2-design.md`

## Global Constraints

- No laptop GPU or paid cloud.
- Upstream pinned checkouts remain untouched; install only local overrides.
- New seeds, balanced stage/port/order, 4-game smoke and 16-game exploration.
- Separate artifacts under `research/fox_neutral2/`.

## Review Focus

- Ineligible edge or airborne frames must preserve Faynt's sampled proposal.
- Reset/inactive lanes must not accumulate selector observations.
- Greedy decoding must reuse hidden state without advancing the KV cache.
- A missing portable-backend diagnostic must fail clearly.
- Raw A/B normalization must preserve the candidate's port and score.

### Task 1: Selector and portable hook

**Files:**
- Modify: `ops/mac/faynt_backend_override.py`
- Create: `ops/mac/faynt_neutral2_override.py`
- Create: `ops/mac/run_faynt_neutral2.py`
- Test: `ops/mac/tests/test_faynt_neutral2_override.py`

**Interfaces:** Produces a `neutral2=1` local Faynt runner and structured telemetry.

- [ ] Write tests for eligibility, confidence gating, passthrough and metrics.
- [ ] Run tests and observe failure because the selector is absent.
- [ ] Implement the minimal selector and expose the last hidden/model output from
      the existing portable step.
- [ ] Run focused and existing Mac override tests.

### Task 2: Frozen experiment and analysis

**Files:**
- Create: `research/fox_neutral2/prereg.json`
- Create: `research/fox_neutral2/analyze.py`
- Test: `research/fox_neutral2/test_analyze.py`
- Create: `research/fox_neutral2/run_mac.sh`

**Interfaces:** Consumes farm JSONL and emits candidate-normalized `summary.json`.

- [ ] Write normalization/balance tests and observe failure.
- [ ] Implement strict validation and summary generation.
- [ ] Freeze hashes/specs/seeds before launching.
- [ ] Run smoke; then run the 16-game bounded cohort if integration is valid.

### Task 3: Closeout

**Files:**
- Create: `research/fox_neutral2/README.md`
- Preserve: `research/fox_neutral2/smoke/`, `research/fox_neutral2/cohort/`

- [ ] Copy raw evidence and telemetry from the Mac without overwriting it.
- [ ] Regenerate analysis locally and compare hashes/counts.
- [ ] Run the focused suites and document scope, result and limitations.
- [ ] Verify the Mac has no residual experiment process.

