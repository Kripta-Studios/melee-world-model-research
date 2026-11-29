# HECHO — estado del trabajo a 2026-11-22

Los dos nuevos Fox entrenados desde cero sumaron cero victorias en cuatro partidas cada uno contra CPU 9. El control neutral2 ganó las cuatro. En el simulador, el selector sin dinámica eligió el primer golpe en 74 de 173 posiciones frente a 64 de W1-L. [Campaña de aperturas, planificación y E1](research/fox_chunks/CAMPANA.md)

**Actualización del 29 de noviembre de 2026.** Kripta-Studios entrenó un Fox desde pesos aleatorios, publicó tres checkpoints y los evaluó en 16 partidas de Dolphin. El Fox propio perdió las 16, incluidas cuatro contra Faynt 10M Arena. El primer puesto en el ajuste local anterior corresponde a `neutral2`, construido sobre los pesos de Faynt. [Entrenamiento, pruebas y replays del Fox propio](research/own_fox/README.md) · [Clasificación local de neutral2](research/fox_neutral2/rating_plan/RESULT.md)

**Actualización del 28 de noviembre.** La granja WSL2 ya ejecuta las partidas. Fox ganó 64/64 contra gm sin demora adicional. A D=1, dar a Yoshi su último mando decidido mejoró su margen medio en 1,71 stocks en las primeras 48 semillas. En validación de Fox, el predictor lineal de desplazamiento obtuvo RMSE 2,809 frente a 2,831 al repetir el desplazamiento previo, incluidos los cambios de stock. La medición offline y las victorias corresponden a experimentos distintos. [Fox contra gm](research/fox_gm/README.md) · [Control de Yoshi](research/yoshi_delay/README.md) · [Validación del desplazamiento](research/fox_displacement/README.md)

Documento de traspaso. Dice qué existe, dónde está y cuánto se puede confiar en ello.
Lo que falta está en [`PENDIENTE.md`](PENDIENTE.md).

El predictor lineal de Fox redujo el error de posición durante las partidas. El cambio de margen frente al control con cola propia fue +0,021 stocks en el primer bloque de 48 y −0,063 en el segundo. Ambos intervalos incluyen cero. El evaluador focal ya integra las cabezas de acción y cadena de mandos del rival. [Partidas y resultados](research/yoshi_present/RESULT.md) · [Evaluador](pilot/e1/FOCAL_EVAL.md)

El historial público usa rutas relativas para reproducir el sello de las 822 partidas desde otro clon. Los sellos de ejecución conservan los identificadores de los commits locales usados en cada calibración. Los archivos `campaign_snapshot.tar` y sus manifiestos conservan el código exacto de esas ejecuciones. Los commits públicos que tienen un identificador distinto indican el original en `Original-local-commit`.

## Pregunta y respuesta actual

**Pregunta:** ¿aporta valor medible un modelo del mundo aprendido (JEPA / LeJEPA / LeWorldModel) a un agente de
Super Smash Bros. Melee, frente a imitación, RL sin dinámica explícita y búsqueda con el simulador exacto?

**Respuesta hoy:** no se sabe si mejora la fuerza de juego. Sí hay ya mediciones offline train/val de q, W0-S-AR y
W1-L en GPU local y RTX 4090, pero la campaña confirmatoria no está admitida: su proyección prudente es 77,535 h,
por encima del stop de 75 h. La decisión sigue siendo no construir todavía un planificador (MPC) con dinámica
aprendida y probar primero un **predictor del presente bajo demora**. Solo W1-L es "JEPA" de verdad.

## Límites que hay que tener presentes

- **Nada se ha ejecutado en el juego.** Sigue sin aportarse una ISO de Melee; no hay ni una partida jugada.
- La fase bibliográfica sale de fuentes fijadas; E0/E1 añade ejecuciones propias en CPU y GPU documentadas.
- Las primeras mediciones CPU del servidor compartido eran ruidosas; no describen las calibraciones GPU posteriores.
- Las cifras de papers y de autores de repos están atribuidas, no reproducidas.

## 1. Fase de investigación (cerrada)

| Qué | Dónde | Estado |
|---|---|---|
| Paquete de encargo original | `handoff/melee_swarm/` | Íntegro (SHA-256 verificado) |
| Informes de los 8 roles (plataforma, políticas, JEPA, dinámica, planificación, datos, sistemas, crítica) | `evidence/A1` … `evidence/A8` | Completos |
| Verificación del "simulador sombra" | `evidence/A8/G01_shadow_sim_check.md` | Completa (solo lectura de fuentes) |
| Brainstorming con tres posturas y decisión | `decision/` | Completo |
| Los ocho entregables consolidados | `deliverables/` | Completos |
| Revisiones exactas de todas las fuentes | `deliverables/sources.lock.json`, `ops/clone_inventory.txt` | 66 fuentes |
| Afirmaciones con evidencia | `deliverables/EVIDENCE.jsonl` | 240, válidas contra el esquema |

**Orden de lectura recomendado:** `deliverables/FINAL_RECOMMENDATION.md` → `decision/DECISION.md` →
`deliverables/CRITICAL_REVIEW.md` (§7 corrige errores de la decisión) → `deliverables/DESIGN.md` →
`deliverables/EXPERIMENT_PLAN.md`.

**Hallazgos que condicionan todo lo demás:**

- El benchmark (melee-llm) solo puntúa partidas en Dolphin, nunca en el simulador, y no impone plazo por frame.
- Un agente recibe el `GameState` con el mando actual del rival, pero no el estado del simulador (`World`). No hay
  punto de integración para un planificador; habría que modificar `sim/runner.py`.
- Ningún bot moderno publicado predice estados futuros al jugar. No hay pesos JEPA reutilizables para estado
  estructurado; de le-wm solo sirve el código pequeño (`SIGReg`, `ARPredictor`), con licencia MIT.
- El simulador exacto (melee-brute) acota por arriba a cualquier dinámica aprendida en modo simulador, a igual
  número de candidatos. Lo que el simulador no puede dar es el modelo del rival.
- Para dinámica solo sirve el `.slp` crudo: HAL MDS carece de velocidades, hitstun y contadores.
- Con 40 partidas por brazo solo se detectan diferencias de ~31 puntos. Hacen falta ~400 por brazo para 10 puntos.

## 2. Etapa E0 (datos reales, sin ISO ni GPU) — parcialmente hecha

### 2.1 Tubería de datos — hecha y verificada

Código en `pilot/e0/`, resultados en `evidence/E0/`, informe en `evidence/E0/E0_DATA_REPORT.md`.

- Lee en streaming los tarballs de `erickfm/melee-ranked-replays` (revisión `ef54ddc2`), filtra Fox contra Fox y
  convierte cada partida al esquema acordado (`pilot/e0/schema_a6.py`).
- **288 partidas, ~2,8 M de frames**, todas del tarball `FOX_diamond-diamond_a1`.
- Puerta del 95 %: pasa al 100 % (velocidades, hitstun y contador de frames de la acción presentes).
- Test de alineación: el mando del frame f actúa sobre el estado del mismo frame (98,3 % de 33.186 saltos). El
  objetivo de imitación sin fuga es el mando de f+1.
- 45,9 bytes por frame en npz comprimido. Sin duplicados. Splits por partida en `evidence/E0/splits.jsonl`.
- Rollback: `peppi-py` devuelve todas las copias de un frame; la tubería se queda con la última (3,41 % de frames).
- 11 tests en `pilot/e0/tests/`, todos pasan. Se reproduce con `bash pilot/e0/run_all.sh`.

**Los datos NO están en el repo** (1,7 GB en el servidor). Hay que regenerarlos; ver `PENDIENTE.md`.

### 2.2 Líneas base triviales y prueba de humo — histórico inicial, completado después

Código en `pilot/e0/models/`, informe en `evidence/E0/floors/FLOORS_REPORT.md`.

- Líneas base completas (persistencia, velocidad constante, mayoritaria condicionada) por campo y horizonte.
- En el servidor solo terminaron 3 de 6 ejecuciones (2 semillas de W0-S, 1 de q) por falta de memoria. Las tres
  semillas restantes se completaron después en el PC; el estado final de 3 semillas por modelo está en §3.
- Lectura provisional (12 partidas de validación; no decide ninguna puerta):
  - con mandos futuros reales, W0-S acierta la acción a 4 frames en 0,639 frente a 0,289 de la mejor línea base;
  - con la misma información que las líneas base, mejora solo un 4,9 % relativo (la puerta pide 10 %) y a 8 frames
    es peor;
  - el modelo del rival supera a la mejor línea base un 6–10 % a 7 y 13 frames, no a 1 frame.

### 2.3 Latencia y envoltorio de plazo — hecha a medias

Código en `pilot/e0_timing/`, informe en `evidence/E0/timing/TIMING_REPORT.md`.

- Envoltorio de plazo por frame (`rt_strict.py`) implementado, con 11 tests que pasan.
- Banco de latencia del predictor del presente con pesos aleatorios: **1 repetición, 1 hilo, servidor cargado.**
- Resultado provisional: **ninguna de las 46 configuraciones baja de 10 ms p99 en esa CPU.** La mejor (GRU, demora
  de 6 frames) da 13,0 ms de mediana y 19,5 ms p99; con 12 frames, 21–26 ms de mediana.
- La caché KV del transformer da la misma salida numérica que sin caché (test) y divide el paso entre 5 y 9.

## 3. Trabajo en GPU local y RTX 4090 (2026-11-21–22)

Máquina en `evidence/E1/hardware.json`: RTX 5070 Ti laptop de 12 GB, Ryzen 9 9955HX, 31 GiB y Windows 11. Datos en
`E0_DATA=D:/melee-data`.

| Qué | Dónde | Estado |
|---|---|---|
| Pilotos portables a Windows (`pilot/portable.py`, `pilot/timev.py`, `$PY`, `-X utf8`) | `pilot/` | Hecho; en Linux el comportamiento no cambia |
| Datos de E0 regenerados | `D:/melee-data` | **Idénticos byte a byte** al servidor (índice, splits y manifiesto); 21 tests OK |
| Semillas de humo que faltaban | `evidence/E0/floors/FLOORS_REPORT.md` §8 | **3 semillas por modelo**; sd entre semillas 0,002–0,007 |
| Mapa de predecibilidad (E0c) | `evidence/E0/predictability/PREDICTABILITY.md` | Hecho; ver abajo |
| Revisión de 4 papers de 2611 | `research/sota_2611/SYNTHESIS.md` | Hecho: 2 útiles (Fast-JEPA, SADL) y 2 marginales; ninguno cambia la decisión |
| Preregistro de E1 | `evidence/E1/PREREGISTRATION.md`, `preregistration.json`, `eval_schedule.csv`, `.sha256` | **Sellado**: el usuario aceptó los valores por defecto |
| Envoltorio de plazo a 60 Hz | `evidence/E0/timing/pc_probe/README.md` | Modo hilo medido: **excede el plazo 5–7 ms p99 con agentes lentos**. Corregido el arranque de proceso con `spawn` en Windows y pasan sus tests; queda pendiente medir hilo/proceso con la máquina descargada |
| Predictor directo (P1 de Fast-JEPA) en el banco | `pilot/e0_timing/`, `pc_probe/` | Su coste no depende de D; 2,3–7× más rápido que el rollout (solo coste) |
| Corpus para E1 | `evidence/E1/stream_manifest.jsonl` | 3.660 partidas parseadas. Caché completa de train/val verificada |
| Test confirmatorio independiente | [Sello de la cohorte](evidence/E1/independent_test_seal.json) | Los seis archivos del plan aportaron 822 partidas elegibles. Se cumple el mínimo de 600 para el régimen reducido. El test original de 1.128 partidas quedó retirado tras la lectura administrativa de metadatos |
| Código de entrenamiento de E1 | `pilot/e1/` | Humo de GPU ejecutado sobre 20 partidas de train y 6 de val |
| Coste medido en el portátil | [Calibraciones FP32 y pruebas BF16](evidence/E1/calibration/CAL01_W0_W1_BF16.md) | En FP32, con batch 1.024 y 2.000 pasos por modelo, W0 alcanzó 608 muestras/s y W1 alcanzó 1.274. El estudio reducido autorizado usa FP32 y cinco semillas por encoder |
| Calibración en la RTX 4090 | [Tiempos de los seis modelos](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) | Los seis brazos completaron 2.000 pasos de 1.024 muestras. Con el encoder base se midieron 54.485 muestras/s para q, 8.239 para W0 y 15.540 para W1. El pod se paró tras una sonda de coste de validación |
| Cierre 6/6 remoto + referencia local | [Resumen de calibración](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) | Completados los seis perfiles remotos y los seis perfiles locales emparejados (q/W0/W1 × dos encoders). El Pod está confirmado `EXITED`; no hay campaña activa |
| Comparación local de checkpoints pagados | [Seed 0, 24 partidas val](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | Los seis checkpoints remotos se evaluaron localmente sobre 6.144 anclas comunes. q y el error W1 favorecen descriptivamente al encoder base; W0 y `present_q` son inciertos. Es exploratorio: una seed, no selecciona arquitectura |
| Cobertura de las predicciones | [Riesgo y cobertura en 333 partidas](evidence/E1/predictability_reliability/RELIABILITY.md) | A 7 frames la tabla de estado alcanza el 98,52 % de acierto sobre el 15,86 % de los casos al exigir confianza de 0,95. Al exigir 0,99, acierta el 99,87 % sobre el 8,63 % |
| Admisión por cómputo | [Proyección prudente](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) | 77,535 h incluyendo observado, entrenamiento, validación prudente y reserva: supera el stop de 75 h, aunque queda bajo el tope absoluto de 80 h. La campaña de 125 runs permanece bloqueada |
| Encoders por bloques y de 16 frames con proyectiles | [Réplica de 12 corridas con código congelado](evidence/E1/encoder_comparison/replica_aaad20c/README.md) | En 6 partidas de val, la mejora del segundo encoder en dinámica directa fue de 0,74 y 0,78 puntos a 4 y 8 frames. Solo h=8 superó el criterio de intervalo individual. La comparación del mando del rival también quedó inconclusa |
| Suelos del corpus ampliado | [Resultados de validación](evidence/E1/floors_full_trval_summary.json) | 2.199 partidas de entrenamiento, 333 de validación y 805.808 anclas por puerto. La mayoría condicionada acierta el 27,94 % de las acciones en eventos a 4 frames y el 27,77 % a 8 |
| Panorama: repos de Mateo, leaderboard y competidores | `research/landscape_2611/` | [Síntesis e instantánea del leaderboard](research/landscape_2611/SYNTHESIS.md) |

Hallazgos nuevos:

- **Dos regímenes (E0c, REP).**
  - En los frames comprometidos (hitstun, lag, animaciones), el estado predice la acción ~99 % a cualquier horizonte
    y ningún mando añade nada. Son el 15 % del tiempo a 7 frames y el 8 % a 13.
  - Los mandos propios casi duplican el acierto en eventos; los del rival añaden ≤ 0,004.
  - La réplica en las 333 partidas de validación de E1 encuentra cobertura del 15,9 % a 7 frames y del 8,5 % a 13. A 7 frames la tabla acierta el 98,5 % dentro de la ventana y el 57,1 % fuera. La cobertura mide dónde esta tabla alcanza su umbral de confianza. [Réplica e intervalos por partida](evidence/E1/predictability/PREDICTABILITY.md)
- **La CPU de este portátil rindió 4–10× por debajo de lo normal** durante la sesión (probable perfil de energía). Los
  milisegundos absolutos medidos aquí no valen; las razones entre variantes, sí.
- **En GPU con K=4,** el predictor rollout es más lento que en CPU: está limitado por el lanzamiento de kernels.
- **En Windows,** el temporizador de 15,6 ms rompía el plazo. `rt_strict` usa ahora `timeBeginPeriod(1)`.

## 4. Repositorios externos usados

Clonados en `sources/` (no versionado). Para recrearlos con las mismas revisiones, ver `ops/clone_inventory.txt`
(`owner/repo` + SHA de HEAD) y `deliverables/sources.lock.json`.
