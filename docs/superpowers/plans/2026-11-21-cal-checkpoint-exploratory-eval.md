# CAL Checkpoint Exploratory Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate six already-paid CAL checkpoints on a fixed local val subset without training, test access, or remote GPU spend.

**Architecture:** A standalone evaluator validates and loads immutable artifacts, derives the preregistered anchors,
runs only the specified q/W0/W1 inference paths, and writes long-form per-game metrics plus a descriptive paired
summary. Remote transfer is a separate read-only SCP step into an external directory.

**Tech Stack:** Python 3.14, PyTorch, NumPy, CSV/JSON, SHA-256, OpenSSH SCP.

**Spec:** `evidence/E1/reduced_predictability/CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md`

## Global Constraints

- Train/val only; never load holdout/test.
- Copy only `ckpt.pt`, `config.json`, `timing.json`; no remote writes.
- Seed 0 only, 24 fixed games × 256 anchors, ≤30 minutes local inference.
- No modification to sealed files or model checkpoints; outputs are exploratory.

## Review Focus

- Reject config/checkpoint architecture mismatches rather than partially loading.
- Verify base/alternative use identical games, anchors, targets and event counts.
- Preserve OTHER as a direct predicted class in W0/W1 accuracy.
- Ensure W1 target observations never enter its rollout inputs.
- Abort before any accidental test split or runtime overrun.

---

### Task 1: Artifact inventory and immutable copy

**Files:** external `D:/melee-data/runpod_cal_checkpoint/`; create evidence manifest after copy.

- [ ] Confirm all six remote runs completed and obtain the read-only SSH endpoint.
- [ ] Copy only the three allowed files per run, compute sizes/SHA-256, and verify six complete triplets.
- [ ] Record source paths and hashes without reading training/evaluation result files.

### Task 2: Standalone evaluator and tests

**Files:** create `pilot/e1/cal_checkpoint_eval.py`; create `pilot/e1/tests/test_cal_checkpoint_eval.py`.

- [ ] Test deterministic game/anchor selection against the exact protocol list and 256 anchors/game.
- [ ] Test strict artifact/config validation, direct OTHER scoring, paired event-count equality and no-test guard.
- [ ] Implement checkpoint construction/loading plus q, W0 oracle/present_q and W1 oracle inference.
- [ ] Run focal CPU synthetic tests and compile check.

### Task 3: Local bounded inference

**Files:** create external raw outputs; create `evidence/E1/reduced_predictability/cal_checkpoint_exploratory/` summary.

- [ ] Wait for pipeline GPU release, verify no E1 training process, and record preflight device state.
- [ ] Run core evaluation with a 30-minute deadline and fixed command; conditionally run present_q per protocol.
- [ ] Hash every input/output and record throughput, latency, VRAM/RSS, wall time and local cost.

### Task 4: Scientific summary

**Files:** create result JSON/Markdown under the exploratory evidence directory.

- [ ] Validate paired `n`, finite metrics and exact 24-game coverage before aggregation.
- [ ] Produce paired descriptive deltas and game-bootstrap intervals with the fixed seed.
- [ ] State one-seed/train-val limitations and any incompatibility without altering protocol or rerunning by result.
