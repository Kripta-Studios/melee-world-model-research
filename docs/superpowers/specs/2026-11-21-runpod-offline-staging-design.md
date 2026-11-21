# RunPod Offline Staging Design

## Intent

Preparar, sin crear un Pod ni transferir datos, un bundle Linux reproducible para la campaña E1 reducida. El
operador debe poder precargar un volumen persistente, verificar hashes y extraer cada bundle una sola vez, y
ejecutar un smoke de calibración únicamente después de que exista autorización explícita y un contrato sellado.

## Goals and constraints

- Bundle local por defecto en `D:/melee-data/runpod_bundle`, dividido en código y datos.
- Layout remoto persistente bajo `/workspace`: datos en `/workspace/data/e1_full_trval`, código en
  `/workspace/src/melee-world-model-research` y runs en `/workspace/runs/e1`.
- Sólo cache train/val (2.199/333/0), `index.json`, `vocab.json` y sidecar de proyectiles alineado.
- Manifiesto SHA-256; descarga reanudable con `rsync --partial --append-verify`; extracción idempotente por hash.
- Preflight fail-closed para montaje, imagen, CUDA, PyTorch, dependencias, contrato, sello y hashes de datos.
- Todo comando remoto o GPU permanece dry-run salvo `--execute`, `RUNPOD_AUTHORIZED=YES` y sello válido.
- Prohibido incluir rutas o artefactos que contengan `test`, `independent_test`, holdout o metadata privada.

## Non-goals

- Crear/alquilar un Pod, subir archivos, instalar drivers o iniciar entrenamiento.
- Construir cache desde parsed en tiempo alquilado.
- Abrir, copiar o evaluar el test independiente.

## Approaches

1. **Selected:** dos archives (`code.tar.zst`, `e1_full_trval.tar.zst`) con manifiesto. Ofrece identidad atómica,
   transferencia reanudable y extracción única.
2. Subir parsed y construir cache remotamente: conserva una ruta más baja desde fuente, pero consume tiempo y
   almacenamiento alquilado y amplía la superficie de datos.
3. Sincronizar árboles sueltos: permite deltas pequeños, pero complica la identidad y puede dejar estados mixtos.

Root seleccionó el enfoque 1. Holdout fijó el layout y la inclusión del sidecar; audit exigió que infraestructura y
GPU sigan bloqueadas hasta un sello posterior.

## Components

- `prepare_data.py`/`prepare_bundle.sh`: crean y validan `e1_full_trval_data.tar.zst` desde train/val.
- `execution_seal.py`: crea el snapshot de código mínimo `campaign_snapshot.tar` y su manifest canónico.
- `runpod_bundle.py`: valida contrato/sello, cache, sidecar y manifiestos sin depender de shell.
- `sync.sh`: muestra o ejecuta rsync reanudable hacia un host ya provisto.
- `extract_once.sh`/`extract_code_once.sh`: validan y reutilizan extracciones cuyo marker contiene el SHA-256.
- `preflight.sh`: comprueba Linux, mount persistente, espacio, NVIDIA/CUDA, PyTorch y el guard de datos/contrato.
- `calibration_smoke.sh`: imprime o ejecuta la calibración q/W0/W1 tras todos los guards.
- `README.md`: flujo operativo, precarga antes del alquiler y límites de permisos/credenciales.
