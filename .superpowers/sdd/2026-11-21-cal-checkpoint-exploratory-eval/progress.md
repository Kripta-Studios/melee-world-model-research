# SDD ledger — plan: docs/superpowers/plans/2026-11-21-cal-checkpoint-exploratory-eval.md

Pre-flight: Task 1 artifacts feed Task 2 strict loader and Task 3 inference; hashes and exact triplets are required.
Pre-flight: Task 2 rows feed Task 4 paired aggregator; schema fixes game, metric, horizon, variant, n and value.
Ruling: no isolated worktree or commits — the repository is an explicitly shared multi-agent workspace and unrelated live changes must remain visible; all new evaluator/evidence files stay isolated by name. Cost if wrong: weaker branch-level isolation, mitigated by focal paths and hashes.

- [x] Protocolo fijado antes de copiar checkpoints o leer métricas.
- [x] Copiados exactamente 18 artefactos de seis perfiles remotos; SHA-256 preservados.
- [x] Evaluador con carga estricta, selección hash, métricas directas y emparejamiento exacto de `n`.
- [x] Núcleo y `present_q` K=8 ejecutados en GPU local, solo val, sin test ni entrenamiento.
- [x] Evidencia pseudonimizada, hashes registrados y resumen científico escrito.

Verificación final: `pilot/e1/tests/test_cal_checkpoint_eval.py` 10/10; 672 filas, 336 pares, 18/18 hashes.
