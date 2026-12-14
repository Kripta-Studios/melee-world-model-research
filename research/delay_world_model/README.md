# Delay World Model · Melee

Implementación local del plan R3, con dos árboles de código en WSL. El repositorio de investigación conserva el registro de acceso, los contratos y los informes. La granja original solo proporciona su entorno de Python y vendor en lectura.

## Arranque en Ubuntu 24.04

Desde el directorio fuente montado, antes de modificar el fork por primera vez, ejecutar

    bash scripts/sync_wsl.sh --snapshot-base
    source ~/melee-farm/dwm-code/scripts/env.sh
    cd "$DWM"
    "$PY" -m pytest tests/test_env.py -q

El primer comando registra la huella de los archivos de código del fork, incluidos los cambios locales y los archivos nuevos de neutral2. Las sincronizaciones posteriores se hacen con `bash scripts/sync_wsl.sh`. Una base ya publicada se verifica y nunca se regenera. Los enlaces a vendor se validan pero quedan fuera del hash. No se sincronizan registros, resultados, datos, credenciales ni pesos.

## Reproducción

- El orden de trabajo y los criterios se generan desde `../plan_sota_melee/10_ROADMAP_AGENTE.md` con `"$PY" tools/roadmap.py --write`. El modo sin argumentos valida el espejo.
- Los estados comprobados se conservan en `$DWM_REG/task_log.jsonl`. El registro narrativo se encuentra en `../plan_sota_melee/IMPLEMENTACION_LOG.md`.
- El código utiliza `$DWM` y `$MD`. Los datos, pesos y salidas se separan en `$DWM_DATA`, `$DWM_CKPT` y `$DWM_RUNS`. La única autoridad de registro es `$DWM_REG` en el repositorio de investigación.
- Antes de ejecutar la granja se comprueban procesos ajenos, memoria y disco. El sello E1 permanece cerrado y las reservas se comprueban antes de leer filas. Los conjuntos sintéticos se construyen en memoria y carecen de autorización sobre filas reales.
- Las pruebas sin integración pueden ejecutarse con `"$PY" -m pytest tests -q -m "not sim and not weights and not slow and not data and not dolphin and not hist"`.

El estado de cada tarea se consulta en la bitácora. La presencia de scripts de arranque no certifica que sus módulos o campañas hayan superado las pruebas.
