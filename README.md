# melee-world-model-research

Investigación: ¿aporta valor medible un modelo del mundo aprendido (JEPA / LeJEPA / LeWorldModel) a un agente de
Super Smash Bros. Melee frente a imitación, RL sin dinámica explícita y búsqueda con el simulador existente?

Estado (2026-11-22): E0 está reproducida y E1 llegó a calibración completa train/val en GPU local y RTX 4090.
La campaña confirmatoria está **parada**: la proyección prudente es 77,535 h, por encima del stop de 75 h. Nada se
ha ejecutado todavía en el juego porque no se ha aportado una ISO; el test independiente permanece reservado.

**Para continuar el trabajo: lee [`HECHO.md`](HECHO.md) y después [`PENDIENTE.md`](PENDIENTE.md).**

Resultados recientes: [calibración 6/6 local y remota](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) ·
[comparación exploratoria de checkpoints](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) ·
[riesgo–cobertura](evidence/E1/predictability_reliability/RELIABILITY.md) ·
[proyección y stop](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md).

Empieza por `deliverables/FINAL_RECOMMENDATION.md`; la decisión razonada está en `decision/DECISION.md` y sus correcciones en `deliverables/CRITICAL_REVIEW.md` §7.

| Ruta | Contenido |
|---|---|
| `handoff/melee_swarm/` | Paquete de encargo original (prompt maestro, dossier, catálogo de fuentes, protocolo). |
| `swarm/` | Brief común y organización del swarm de agentes. |
| `deliverables/` | Los ocho entregables consolidados (auditoría, mapa, baselines, diseño, plan, crítica, recomendación, evidencia). |
| `decision/` | Brainstorming (defensor, escéptico, pragmático) y decisión. |
| `evidence/A1…A8/` | Informes y evidencias por rol. |
| `ops/` | Inventario de clones/revisiones y script que construye `EVIDENCE.jsonl`. |
| `pilot/` | Código de la etapa E0: tubería de datos (`e0/`), latencia y envoltorio de plazo (`e0_timing/`), banco de A7 (`a7_bench/`). |

Las fuentes externas se clonan en `sources/` (no versionado); sus revisiones están en `ops/clone_inventory.txt`.
