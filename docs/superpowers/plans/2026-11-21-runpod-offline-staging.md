# RunPod Offline Staging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear herramientas offline y fail-closed para preparar, transferir, extraer y validar un bundle RunPod E1 train/val.

**Architecture:** Un validador Python concentra hashes y contrato; scripts Bash pequeños orquestan bundle, rsync,
extracción, preflight y smoke. Ninguna operación remota o GPU ocurre sin dos opt-ins y un sello válido.

**Tech Stack:** Python 3.10+, Bash, GNU tar+zstd, rsync, ssh, SHA-256, PyTorch CUDA.

**Spec:** `docs/superpowers/specs/2026-11-21-runpod-offline-staging-design.md`

## Global Constraints

- Sólo train/val: 2.199/333/0 y hashes fijados en `evidence/E1/reduced_predictability/contract.json`.
- No crear Pod, transferir ni ejecutar GPU durante esta implementación.
- `--execute` requiere `RUNPOD_AUTHORIZED=YES`; GPU requiere además sello válido.
- No incluir `test`, `independent_test`, holdout ni rutas privadas en bundles.
- Persistencia bajo `/workspace`; extracción idempotente por SHA-256.

## Review Focus

- Sello ausente o contrato `PROPOSED`: bloquear smoke antes de invocar Python de entrenamiento.
- Cache con igual longitud pero split test o hash distinto: bloquear bundle/preflight.
- Transferencia interrumpida: conservar parcial y reanudar verificando bytes.
- Marker de extracción de otro archive: extraer de nuevo de forma atómica.
- Host/credenciales ausentes: dry-run útil, `--execute` falla sin iniciar red.

---

### Task 1: Guard Python y pruebas

**Files:**
- Create: `pilot/e1/runpod/runpod_bundle.py`
- Create: `pilot/e1/tests/test_runpod_bundle.py`

**Interfaces:**
- Produces: `validate_payload(cache_dir, projectiles, contract_path) -> dict`,
  `verify_campaign_seal(repo, seal_path) -> dict`, `verify_bundle_manifest(path, base_dir) -> dict`.

- [ ] Escribir pruebas que cubran cache train/val válida, test prohibido, hashes incorrectos, sello ausente y manifest alterado.
- [ ] Ejecutarlas y observar RED por módulo ausente.
- [ ] Implementar el guard mínimo y ejecutar GREEN.

### Task 2: Preparación y extracción idempotente

**Files:**
- Create: `pilot/e1/runpod/common.sh`
- Create: `pilot/e1/runpod/prepare_bundle.sh`
- Create: `pilot/e1/runpod/extract_once.sh`

**Interfaces:**
- Consumes: guard Python de Task 1.
- Produces: `e1_full_trval_data.tar.zst`, snapshot `campaign_snapshot.tar`, manifests y markers SHA-256.

- [ ] Añadir pruebas shell sintéticas invocadas desde `test_runpod_bundle.py` para dry-run y marker reutilizado.
- [ ] Verificar RED, implementar scripts y verificar GREEN.

### Task 3: Sync, preflight y calibration smoke

**Files:**
- Create: `pilot/e1/runpod/sync.sh`
- Create: `pilot/e1/runpod/preflight.sh`
- Create: `pilot/e1/runpod/calibration_smoke.sh`

**Interfaces:**
- Consumes: bundle manifest, seal, cache y variables `RUNPOD_*`.
- Produces: comandos auditables y ejecución sólo con doble opt-in.

- [ ] Probar que dry-run no llama red/GPU y que `--execute` sin autorización/sello falla.
- [ ] Implementar rsync `--partial --append-verify`, checks CUDA/PyTorch y comandos q/W0/W1.
- [ ] Ejecutar pruebas focales y discovery E1 completo.

### Task 4: Documentación operativa

**Files:**
- Create: `pilot/e1/runpod/README.md`
- Modify: `pilot/e1/README.md`

**Interfaces:**
- Documents: preparación local/WSL, precarga de Network Volume si ya existe, provisión posterior, verificación y smoke.

- [ ] Documentar comandos exactos, variables, layout, recuperación y límites de autorización.
- [ ] Verificar enlaces, `bash -n` y comandos `--help`/dry-run sin red.
