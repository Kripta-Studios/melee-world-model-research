# 06 · Cierre del contrato reducido, enmienda de G1-q y contrato de la fase 1 (BORRADOR)

**Decisión que permite tomar:** el usuario puede firmar, en este orden, (A) el cierre del contrato reducido como NO EJECUTADO, (B) una enmienda de G1-q que la ruta necesita pero que **no puede adoptarse tal como la redactó `RUTA_SOTA_TRABAJO.md`**, y (C) el contrato de la fase 1 offline (q y predictor del presente), sin tocar la reserva independiente. La enmienda (B) debe firmarse antes de lanzar ningún entrenamiento de la fase 1. Si se firma después, sus resultados de fase 1 dejan de valer como confirmatorios para esa enmienda.

**Orden respecto a la ruta (segunda pasada, RES-1).** La ejecución de (C) queda **condicionada al resultado de A1**: el presente exacto del simulador sin piezas aprendidas (`10_REVISION_CRITICA.md` §4). Si A1 no muestra efecto frente a `own=1`, la fase 1 no se lanza y (C) se archiva sin ejecutar. A y B pueden firmarse ya, porque no consumen GPU, y B tiene que estar sellada antes de cualquier entrenamiento de q, sea cual sea el orden. La **opción inversa**, fase 1 antes de A0/A1, se documenta en §4.0 como decisión del usuario: no exige ISO ni Linux, pero entrena q a 50 M sin saber si a Faynt le sirve el presente. La enmienda B se redacta sobre la **acción futura del rival predicha por q-act** frente a la tabla (RES-4, C-7), con V_a = 163 y V_b = 170 partidas, cifras medidas por R2.

> **TODO ESTE DOCUMENTO ES BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO.** No modifica ningún fichero existente y no crea ningún fichero en `evidence/`. Los textos entre bloques «TEXTO PROPUESTO» son lo que se copiaría a ficheros nuevos al aprobar (§5). Autor: rol R6 del swarm `ruta_sota`, 2026-11-22.

Etiquetas: **SOPORTADO** (fichero o código inspeccionado, o medición con artefacto), **INFERIDO**, **PENDIENTE**, **PROPUESTA**, **EST** (extrapolación, con su fórmula). Las comprobaciones aritméticas se hicieron con [`anexos/R6_check_cifras.py`](anexos/R6_check_cifras.py), que tarda segundos en CPU y solo lee JSON pequeños de `evidence/`. Su salida está en [`anexos/R6_check_cifras.out.txt`](anexos/R6_check_cifras.out.txt) (SHA-256 `85ffad82a88c8f5f7c3153a75afa6f9ea62b0ccd8a1dce82f96b9d3e99b046f9`).

---

## 1. Hechos verificados que condicionan los tres borradores

| # | Hecho | Fuente | Etiqueta |
|---|---|---|---|
| F1 | El contrato reducido **nunca se selló para la campaña principal**. `CONTRACT.md` dice «PROPUESTO, NO SELLADO, PROHIBIDO EJECUTAR GPU». `contract.json` tiene `"status": "PROPOSED_UNSEALED_DO_NOT_EXECUTE"`. No existe `evidence/E1/reduced_predictability/seal.json`. | [CONTRACT.md L3-5](../evidence/E1/reduced_predictability/CONTRACT.md), [contract.json](../evidence/E1/reduced_predictability/contract.json) `status`. `Test-Path seal.json` devolvió False | SOPORTADO |
| F2 | Solo existen dos sellos de fase. `seal_calibration.json` autoriza `calibration_only` (commit `752af011b9844051d60de95e0b11c84b27ca47e7`, 143 tests). `seal_runpod_profiling.json` autoriza `runpod_profiling` (commit `5552a3fdd0e187df92371457ae5fb72b4479a03c`, 148 tests). Ambos fijan el hash de `CONTRACT.md` en `511d15f0…faed` y el de `contract.json` en `9f991ab2…3274`, y los dos coinciden hoy con los ficheros del árbol. | [seal_calibration.json](../evidence/E1/reduced_predictability/seal_calibration.json), [seal_runpod_profiling.json](../evidence/E1/reduced_predictability/seal_runpod_profiling.json), `Get-FileHash` | SOPORTADO |
| F3 | `calibration.json` sigue en `"status": "awaiting_alternative_recalibration"` con `rates` vacío. No se escribió el agregado de calibración que exigía `IMPLEMENTATION_STATUS.md` (punto 4). | [calibration.json](../evidence/E1/reduced_predictability/calibration.json), [IMPLEMENTATION_STATUS.md](../evidence/E1/reduced_predictability/IMPLEMENTATION_STATUS.md) | SOPORTADO |
| F4 | La proyección prudente es **77,535 h**, igual a `5,458 observado + 19,535 entrenamiento + 44,541 validación + 8 reserva`. La puntual es **64,677 h**. El stop está en 75 h y el tope en 80 h, con `admitted=false`. | [VALIDATION_COST_PROJECTION.json](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.json) `gate`. Recalculado en el anexo §1 | SOPORTADO |
| F5 | El factor «prudente» 1,2510548 **no es una incertidumbre medida ni figura en `CONTRACT.md`**. Es `alternative_rate_slowdown_headroom_fraction` de `cost_viability.py`, el margen hasta 75 h dividido por las horas proxy de la arquitectura alternativa, calculado con tasas del portátil antes de recalibrar. `VALIDATION_COST_PROJECTION.md` lo llama «contract headroom». | [pilot/e1/cost_viability.py L164-166](../pilot/e1/cost_viability.py), [cost_viability.json](../evidence/E1/calibration/cost_viability.json) `alternative_rate_slowdown_headroom_fraction`, [VALIDATION_COST_PROJECTION.md L11](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) | SOPORTADO |
| F6 | La validación de W0-S-AR principal supone 23,953 h de las 35,603 h de validación puntual, es decir el 67,3 %. Si solo se quitara esa partida, la prudente bajaría a 47,568 h. | Anexo §1 | SOPORTADO (aritmética) / INFERIDO (escenario) |
| F7 | El ledger autoritativo `compute_log.jsonl` tiene 63 filas y suma 5,1454 h, pero **no contiene ni los procesos del pod 4090 ni la evaluación local exploratoria de 246,85 s**, aunque `CONTRACT.md` exige contar «todo proceso que ocupe GPU». Con ambos, el observado sube a 5,5271 h (EST: `5,4585 + 246,85/3600`). | [CONTRACT.md L123-125](../evidence/E1/reduced_predictability/CONTRACT.md), anexo §2 | SOPORTADO |
| F8 | El preregistro sigue intacto. Los blobs de `deliverables/EXPERIMENT_PLAN.md`, `evidence/E1/preregistration.json` y `evidence/E1/eval_schedule.csv` en HEAD `7202bf25b3d71a6fd68564e843d291297a453ec1` y en el commit de sellado `a68d52d9d430ca841664092be6f0a8b734df0071` coinciden con `preregistration.sha256`. | `git show <rev>:<ruta> \| sha256sum` | SOPORTADO |
| F9 | El sello de la reserva independiente coincide con su `.sha256` (`27ef4ed2…00e1`). | [independent_test_seal.json](../evidence/E1/independent_test_seal.json) | SOPORTADO |
| F10 | `q` tiene cabezas directas a h ∈ {1, 7, 13, 19} (`models.py` L424) y `H_Q = [1, 7, 13, 19]` (`e1common.py` L56), así que D = 18 (h = 19) ya está soportado. | [pilot/e1/models.py L424](../pilot/e1/models.py), [pilot/e1/e1common.py L56](../pilot/e1/e1common.py) | SOPORTADO |
| F11 | El evaluador del predictor directo **no admite `present_q`**: `eval_direct` filtra las variantes a `SYM_VARIANTS + ("unk_opp", "present_persist")`. | [pilot/e1/evaluate.py L356](../pilot/e1/evaluate.py), L36, L127 | SOPORTADO |
| F12 | `--data-frac` conserva las muestras vistas («mismas muestras vistas»), así que un q al 10 % o al 30 % cuesta lo mismo que uno al 100 %. | [preregistration.json](../evidence/E1/preregistration.json) `fracciones_10_30` (L234), [pilot/e1/README.md L75](../pilot/e1/README.md) | SOPORTADO |
| F13 | La apertura de la reserva es única: al primer acceso `final_eval.py` crea `independent_test_opening.json` y, desde entonces, `train.py` bloquea nuevos entrenamientos. | [pilot/e1/README.md L137-139](../pilot/e1/README.md) | SOPORTADO (documentado; no se ejecutó) |
| F14 | DECISION §3 fija como consecuencia de G1-q: «Si no: el predictor del presente no tiene nada que ofrecer; E3 no se ejecuta». | [decision/DECISION.md L89](../decision/DECISION.md) | SOPORTADO |
| F15 | La enmienda que estaba «propuesta en PENDIENTE.md» decía otra cosa: leer G1-q (ii) **sobre frames comprometidos**. No era una comparación de riesgo y cobertura con la tabla. E0c añadía: «debe hacerse antes de entrenar E1». | [PENDIENTE.md L22](../PENDIENTE.md), [evidence/E0/predictability/PREDICTABILITY.md L67-72](../evidence/E0/predictability/PREDICTABILITY.md) | SOPORTADO |

---

## 2. Borrador A: cierre del contrato reducido como NO EJECUTADO

### 2.1 Texto propuesto

> **TEXTO PROPUESTO (BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO)** para `evidence/E1/reduced_predictability/CLOSURE_NOT_EXECUTED.md`:
>
> # Cierre del contrato reducido de predictibilidad: NO EJECUTADO
>
> Estado: **CERRADO SIN EJECUTAR LA CAMPAÑA PRINCIPAL**. Fecha de cierre: `<fecha de firma>`. El contrato `CONTRACT.md` (SHA-256 `511d15f060ece23d960885318d12fc2fcd167bef12fe15be4549ae9a64ddfaed`) y `contract.json` (`9f991ab20057363d2e069b2471d951567e46e775006f1b632321fcf2d2d63274`) se conservan sin cambios. El contrato nunca llegó a activarse, porque no existe `seal.json` de campaña. Este cierre no altera el preregistro de E1.
>
> **Qué se ejecutó al amparo del contrato.**
> 1. Fase `calibration_only`, con el sello `seal_calibration.json` del commit `752af011`: tres recalibraciones locales `prereg16+items` (q, W0-S-AR y W1-L) con semilla 0, 2.000 pasos, FP32/MATH y solo train/val. El ledger de la fase suma 1,5447 h. W0 pasó por 86 °C con `sw_thermal_slowdown=Active`. No hubo NaN, OOM, reintentos ni acceso a test (`CALIBRATION_RESULTS_LOCAL.md`).
> 2. Fase `runpod_profiling`, con el sello `seal_runpod_profiling.json` del commit `5552a3fd`: seis humos de 5 pasos y seis perfiles de 2.000 pasos en una RTX 4090 (q, W0-S-AR y W1-L × dos encoders) y una sonda de coste de validación sobre 2 partidas de val fijadas por SHA-1 (4.179 anclas) que solo registró tiempos. El pod quedó `EXITED`. El alquiler se acota en 0,53–0,55 USD, sin contar el almacenamiento.
> 3. Fuera del contrato, con su propio protocolo previo (`CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md`): evaluación local exploratoria de los seis checkpoints de semilla 0 sobre 24 partidas de val y 6.144 anclas comunes, en 246,85 s de GPU local.
>
> **Qué no se ejecutó.** Ninguno de los 30 runs principales de 4.883 pasos (`main.json`), ninguna de las 60 cabezas congeladas (`heads.json`) y ninguno de los 35 controles (`controls.json`). Tampoco la evaluación de las 333 partidas de val, el bootstrap pareado, la permutación de signo ni Holm. `calibration.json` sigue sin tasas agregadas.
>
> **Por qué se detuvo.** Por la regla de cómputo de `CONTRACT.md` («si la proyección de finalización supera 75 h, la campaña no arranca»). La proyección prudente de `VALIDATION_COST_PROJECTION.json` es 77,535 h = 5,458 h observadas + 19,535 h de entrenamiento + 44,541 h de validación + 8 h de reserva. Supera el stop de 75 h y queda por debajo del tope de 80 h. La puntual es 64,677 h. Se aplicó la prudente, que es una sensibilidad con factor 1,2510548 heredado de `cost_viability.json` y no un intervalo estadístico. La validación de W0-S-AR (23,953 h puntuales) domina el exceso. Independientemente del coste, la admisión ya estaba bloqueada por «reduced contract is not sealed» y por la falta del agregado de recalibración. La parada no se decidió por ningún resultado de predicción.
>
> **Qué queda sellado e intacto.** El preregistro (`preregistration.sha256`), la reserva independiente de 822 partidas (`independent_test_seal.json`, SHA-256 `27ef4ed2c5d8a6db591c27cd8f288da45f91b90cf8a0aa3083a8eebe9d7100e1`) sin abrir, el test A6 original retirado y no utilizable, los dos sellos de fase y sus snapshots, los checkpoints de calibración con sus hashes (`cal_checkpoint_exploratory/input_manifest.json`) y la caché train/val (`index.json` `9100d565…17de6`).
>
> **Qué no se puede afirmar.** (a) Que un encoder sea mejor que otro: solo hay una semilla de 2.000 pasos y la evaluación es exploratoria. (b) Ningún veredicto de G1-dyn, G1-q, G1-jepa, G1-rep ni E1b. (c) Que la campaña costaría 77,535 h: es una sensibilidad con heads y controles EST y una validación extrapolada de 2 partidas. (d) Ninguna variabilidad entre semillas de E1. (e) Ninguna cifra independiente ni de test. (f) Que el ledger esté completo: le faltan los procesos del pod y la evaluación exploratoria (§2.3).
>
> **Decisión tomada a la vista de resultados exploratorios (C-16).** La parada por cómputo se apoya en una regla prefijada. En cambio, la decisión de **cerrar** la comparación de encoders en lugar de reproyectarla con una validación focal (que, según `VALIDATION_COST_PROJECTION.md` L69-74, podía caber), y la de **congelar el encoder base** para la ruta siguiente, se toman cuando ya se conoce la comparación exploratoria de semilla 0, que favorece descriptivamente al base en q y en W1. `PENDIENTE.md` L36 pedía no usar esa comparación «para seleccionar encoder ni alterar contrato». Este cierre lo declara: el motivo que se registra es el coste y el cambio de pregunta de la ruta, y no se afirma que el base sea mejor.
>
> **Efecto.** `main.json`, `heads.json` y `controls.json` quedan como inventario histórico no ejecutable. Reabrir esta comparación exigiría un contrato nuevo, una nueva proyección ≤ 75 h y un sello nuevo. Las 125 ejecuciones no se reinterpretan ni se recortan después de ver la comparación exploratoria.

### 2.2 Qué se ejecutó y qué no (inventario verificado)

| Bloque | Ejecuciones | Autorización | Evidencia | Estado |
|---|---:|---|---|---|
| Recalibración local alternativa | 3 | `seal_calibration.json` (`calibration_only`) | [CALIBRATION_RESULTS_LOCAL.md](../evidence/E1/reduced_predictability/CALIBRATION_RESULTS_LOCAL.md) | Hecho (SOPORTADO) |
| Humos 4090 (5 pasos) | 6 | `seal_runpod_profiling.json` | [RUNPOD_4090_CAL_SUMMARY.md](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) | Hecho |
| Perfiles 4090 (2.000 pasos) | 6 | ídem | ídem | Hecho |
| Sonda de coste de validación | 1 proceso, 2 partidas | ídem (diagnóstico) | [VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) | Hecho, sin métricas predictivas |
| Evaluación exploratoria local | 1 proceso, 6 ckpt × 24 partidas | protocolo propio previo | [cal_checkpoint_exploratory/README.md](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | Hecho, exploratorio |
| Runs principales | 0 de 30 | ninguna (`seal.json` ausente) | [main.json](../evidence/E1/reduced_predictability/main.json) | No ejecutado |
| Cabezas congeladas | 0 de 60 | ninguna | [heads.json](../evidence/E1/reduced_predictability/heads.json) | No ejecutado |
| Controles | 0 de 35 | ninguna | [controls.json](../evidence/E1/reduced_predictability/controls.json) | No ejecutado |

### 2.3 Matices que el cierre debe dejar escritos

- **Unidad «h-GPU» heterogénea (INFERIDO).** El tope de 80 h del preregistro se definió para la GPU del portátil (`preregistration.json` `computo.maquina`). La proyección suma 5,1454 h del portátil con horas futuras de una 4090, que en estos perfiles fue entre 6,58 y 13,54 veces más rápida. Sumar horas de reloj sin ponderar es conservador mientras la parte futura se ejecute en la GPU más rápida, pero el cierre debe declarar esa convención.
- **Ledger incompleto (SOPORTADO, F7).** Propuesta: no reescribir `compute_log.jsonl` y añadir una conciliación nueva (§5, fichero A-3) con las filas que faltan y su fuente.
- **Orden temporal (no verificable).** La sonda de coste, el cierre del pod y la evaluación exploratoria se publicaron en el mismo commit (`d7d544d`) y ningún JSON trae marca de tiempo. Que la parada precediera a la lectura de las métricas exploratorias no se puede demostrar con el repositorio, pero no importa para el cierre: la admisión ya fallaba por la falta de sello (`cost_viability.json` `admission.reasons`).

---

## 3. Borrador B: enmienda de la puerta G1-q

### 3.1 Texto vigente (citado literalmente)

`evidence/E1/PREREGISTRATION.md` L21:

> | **G1-q** | (i) NLL total del mando del rival frente a la marginal; (ii) acierto de la acción del rival en cambios de acción, W0-S + q | cuentan las 4: (i) y (ii) a h = 7 y 13 (D = 6, 12) | 5 % **[PROP]** | 5 |

`evidence/E1/preregistration.json` L365-L420 (extracto):

> `"definicion_DECISION": "q mejora la NLL del mando del rival sobre la marginal, y el acierto de acción del rival en frames de cambio a h = D+1 supera al mejor suelo para D = 6 y 12. Si no: E3 no se ejecuta."`
> `"parte_ii_accion_rival" → "metrica": "acierto de action del RIVAL en el subconjunto ev_action_change del rival a h = D+1, con W0-S (variante decisora) desplegado con u^yo reales y u^riv ~ q (K = 8)"`, comparación «frente al mejor suelo de dinámica para action del rival (majority en E0)», mínimo relativo 0,05, ruido `2·max(σ_semillas_E1, 0,0068)`, IC95 que excluya 0.
> `"pasa_si": "cuentan las 4 comparaciones (NLL a h = 7 y 13; acción del rival a h = 7 y 13) en I_full"`, `"si_falla": "E3 no se ejecuta; la ISO solo se justifica por E4 (DECISION §3)"`.

Más la regla general: las métricas de puerta se calculan solo en test, y val sirve para la selección y la calibración (`uso_de_splits`, L63-L68). La multiplicidad es por unión e intersección, con IC al 95 % (L72).

### 3.2 Por qué la redacción de la ruta no puede adoptarse literalmente

`RUTA_SOTA_TRABAJO.md` L43 propone: «A siete frames y con un riesgo del 1,48 %, q debe cubrir más que el 15,86 % de la tabla […]. En la zona de decisión debe asignar más probabilidad al mando real que la tabla». Hay cuatro defectos:

1. **Error de categoría (SOPORTADO).** La tabla predice la **acción** futura de cada puerto a partir de su propio estado ([RELIABILITY.md](../evidence/E1/predictability_reliability/RELIABILITY.md), «Probabilidad modal = frecuencia train de la acción futura modal»). q predice el **mando** del rival (`preregistration.json` L165). Sin un modelo que convierta mandos en acciones, la cobertura de q y la de la tabla no son comparables. Hay dos objetos comparables. El que se adopta como decisor (RES-4, C-7) es la **acción futura del rival predicha por la cabeza q-act** de `q_route` ([02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §3.2), una sola pasada a h ∈ {7, 13, 19}. El otro, secundario, es la acción del rival predicha por el predictor directo alimentado con K cadenas de q-seq: la lógica de la parte (ii) vigente con el predictor directo en lugar de W0-S-AR.
2. **Umbrales tomados de val completo (SOPORTADO).** 15,86 % y 1,48 % salen de las 333 partidas de val. Si el umbral de confianza del modelo se ajusta y se evalúa en ese mismo conjunto, la cobertura queda sesgada a favor. El umbral tiene que calibrarse en una mitad de val y la comparación hacerse en la otra, con la tabla recalculada en esa misma mitad y sobre las mismas anclas.
3. **Unidad de muestreo distinta (SOPORTADO).** La tabla se evaluó sobre todos los frames-puerto (`PREDICTABILITY.md`, «ponderación por frames»). Los modelos de E1 se evalúan en anclas con paso 4 (`preregistration.json` L141), y la ruta propone 256 anclas por partida. La comparación exige las mismas anclas para los dos.
4. **La consecuencia no encaja con DECISION (SOPORTADO, F14).** La ruta pretende jugar la fase 3 aunque la puerta falle, con b-exacto y b-oráculo, «que no dependen de q aprendido» (`RUTA_SOTA_TRABAJO.md` L45). Pero **b-exacto usa «los mandos del rival muestreados de q»** (`RUTA_SOTA_HALLAZGOS.md` L49), y DECISION fija que si G1-q falla, E3 no se ejecuta. Además, b-oráculo (dinámica exacta con los mandos reales del rival) es idéntico a d por construcción y solo sirve como prueba del arnés (RC-7, RES-3). Cambiar la consecuencia es parte de la enmienda y el usuario tiene que firmarlo explícitamente.

Además, la ruta abandona W0-S-AR. Si no se enmienda, la parte (ii) vigente se quedaría sin modelo que desplegar.

### 3.3 Cambio propuesto

> **TEXTO PROPUESTO (BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO)** para `evidence/E1/amendments/AMEND-01_G1q/AMENDMENT.md`:
>
> **AMEND-01 · G1-q.** Sustituye la parte (ii), el `pasa_si` y el `si_falla` de G1-q en `preregistration.json`. La parte (i), los mínimos y la regla de efecto no cambian. El texto anterior se conserva en `preregistration.json`, que no se edita. Esta enmienda prevalece sobre él a partir de la fecha de sellado.
>
> **(i) NLL.** NLL total del mando del rival en f+h, subconjunto `all`, frente a la marginal, a h = 7 y 13. Mínimo relativo 5 %, ruido `2·max(σ_semillas, 0,0062 / 0,0068)` e IC95 por partida que excluya 0. Se calcula con la cabeza q-ctrl del modelo `q_route`. **Desviación declarada:** las cabezas q-seq y q-act comparten tronco, así que ese q-ctrl no es el de `configs/q.json` sellado. Si el usuario exige el modelo sellado, se añaden 5 ejecuciones de `q.json` (opción F1-Q0, §4.4). Se añade h = 19 (D = 18) como **secundaria**.
>
> **(ii-a) Cobertura selectiva de la acción del rival.** Predictor decisor: la cabeza **q-act** de `q_route` (semilla i), en una sola pasada. Objetivo: la acción del rival en f+h, h ∈ {7, 13} (h = D+1 con D ∈ {6, 12}, convención RES-2), con la clase OTHER conservada. Confianza: max_a p(a). Umbral τ_h: el menor valor de una rejilla fija {0,50; 0,51; …; 0,99; 0,995; 0,999} tal que el riesgo de q-act en **V_a** (163 partidas, bucket val < 0,6515) no supere el riesgo de la tabla mecánica en V_a (umbral 0,95, n ≥ 20, recalculada sobre las mismas 256 anclas por partida). Estimando en **V_b** (170 partidas): Δcov_h = cobertura_q-act(τ_h) − cobertura_tabla(0,95). Cuenta si Δcov_h > 0, `|Δcov_h| > 2·max(σ_semillas, 0,005)`, el IC95 bootstrap por partida excluye 0 **y** el riesgo de q-act en V_b no supera el de la tabla en V_b en más de 0,005 (diferencia absoluta, cota superior del IC95).
>
> **(ii-b) Zona de decisión.** En las anclas de V_b que quedan fuera de la cobertura de la tabla (confianza < 0,95 o n < 20), el error de la acción del rival en f+h, h ∈ {7, 13}, de q-act (argmax) frente al mejor de {back-off de la tabla, mayoritaria condicionada}. Mínimo relativo 5 % de reducción del error, ruido `2·max(σ_semillas, 0,0068)` e IC95 que excluya 0.
>
> **Secundarias, sin efecto en el veredicto:** el mismo (ii-a)/(ii-b) con el predictor directo + K = 8 cadenas de q-seq (media de probabilidades, RNG 20261121); h = 19; NLL y ECE de la acción en la zona de decisión; el acierto en `ev_action_change` del rival (la métrica (ii) anterior).
>
> **Modelos del rival derivados de políticas publicadas (RC-9).** Faynt, MIMIC, slippi-ai/Phillip y HAL se entrenaron con volcados de ranked de la misma fuente que el corpus propio, así que no son independientes ni de val ni de la reserva. Ninguno se evalúa como independiente en G1-q ni en G-F1. Solo pueden aparecer como comparación descriptiva etiquetada «contaminación probable» ([02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §9.4). En la apertura de la reserva no se informa ninguna métrica de esos modelos como cifra independiente.
>
> **Pasa si** cuentan las seis comparaciones: (i) a h = 7 y 13, (ii-a) a h = 7 y 13 y (ii-b) a h = 7 y 13, en `I_full`. La multiplicidad es por unión e intersección, como en el original. `I_human` se publica como veredicto separado.
>
> **Dónde decide.** El veredicto **confirmatorio** de G1-q se calcula una sola vez, en la apertura única de la reserva independiente, con los checkpoints congelados, V_a como conjunto de calibración del umbral y la reserva en el papel de V_b. El mismo cálculo sobre V_b es el **cribado de la fase 1 (G-F1)**: decide si los brazos con q aprendido (b-directo, b-exacto-q) entran en la fase 3, pero no es G1-q.
>
> **Si falla (sustituye a «E3 no se ejecuta»).** Si el cribado G-F1 falla, b-directo y b-exacto con q aprendido no entran como brazos confirmatorios en la fase 3. La fase 3 solo puede ejecutar los brazos que no usan q aprendido: a, a′ (`own=1`), d, b-exacto-persist y b-exacto-imitación (RES-3, C-4), además de la prueba del arnés b-oráculo ≡ d. No se afirma nada sobre el valor de q. b-exacto-imitación usa una política publicada como rival hipotético. Eso no la hace independiente (RC-9), pero en E3 se mide en partidas y no en val. Si falla la confirmatoria, no se afirma que el predictor aporte por un modelo del rival.

### 3.4 Justificación

- **Mantiene la intención de DECISION §3** («q mejora la NLL sobre la marginal, y el acierto de acción del rival supera al mejor suelo»), con el suelo más fuerte que existe hoy: la tabla mecánica, que acierta el 98,52 % dentro del 15,86 % de cobertura a h = 7 ([RELIABILITY.md](../evidence/E1/predictability_reliability/RELIABILITY.md)). Es el contraste que ya reclamaba E0c: medir calibración y cobertura, no el acierto bruto, donde el rival está decidiendo ([E0 PREDICTABILITY.md L51-68](../evidence/E0/predictability/PREDICTABILITY.md)).
- **Separa la calibración de la evaluación** con la mitad de val por bucket < 0,6515, el mismo corte que el preregistro ya usa para el diagnóstico de residuo (`preregistration.json` L358).
- **Hace explícito el cambio de consecuencia**, que la ruta daba por hecho sin someterlo a firma.

### 3.5 Declaración de resultados conocidos al proponerla (obligatoria)

Al redactar este borrador, el proponente conocía estos resultados de train/val. El usuario los conoce también. Ninguno procede de la reserva.

| Resultado conocido | Fuente | Qué umbral o elección pudo influir |
|---|---|---|
| Tabla mecánica en las 333 partidas de val: h=7 con umbral 0,95, cobertura 15,86 % y riesgo 1,48 %; con 0,99, 8,63 % y 0,13 %. h=13 con 0,95: 8,46 % y 1,33 %. Acierto en la zona de decisión: 57,06 % (h=7) y 42,44 % (h=13) | [RELIABILITY.md](../evidence/E1/predictability_reliability/RELIABILITY.md), [PREDICTABILITY.md](../evidence/E1/predictability/PREDICTABILITY.md) | La elección de la tabla como suelo, el umbral 0,95 y el margen de riesgo de 0,005 (alrededor de un tercio del 1,48 %). **El margen de 0,005 es nuevo y se eligió conociendo el 1,48 %.** |
| q seed 0 a 2.000 pasos, NLL h7+h13 en 24 partidas: base 3,700 y alternativa 3,715 | [cal_checkpoint_exploratory/README.md](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | Que la fase 1 congele el encoder base (por coste, no por superioridad) |
| W0-S-AR `present_q` K=8, error de acción en eventos h4/h8: 41,30 % frente a 22,52 % con `oracle_u` | ídem | La prioridad de q sobre la dinámica. No fija ningún umbral |
| E0: q mejora a la marginal entre un 11 % y un 35 %, y a la mejor línea base entre un 6 % y un 10 % a h=7 y 13 | [FLOORS_REPORT.md](../evidence/E0/floors/FLOORS_REPORT.md), `preregistration.json` L377 | El mínimo del 5 % de (i), ya sellado antes |
| Cobertura de E0c en E0 (12 partidas de val): 15,5 % a k=7 | [E0 PREDICTABILITY.md](../evidence/E0/predictability/PREDICTABILITY.md) | Ninguno nuevo |
| Comparación exploratoria de encoders con semilla 0: el base favorecido descriptivamente en q y W1 | [cal_checkpoint_exploratory/README.md](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | **C-16:** cerrar el contrato reducido y congelar el encoder base son decisiones tomadas a la vista de este resultado, contra lo que pedía `PENDIENTE.md` L36. Se declara y se justifica por coste (§2.1) |
| Tamaños V_a = 163 y V_b = 170. De las 24 partidas exploratorias, 11 caen en V_a y 13 en V_b. Las midió R2 sobre `index.json`, solo val | [anexos/R2_comprobacion_val_fracciones_coste.txt](anexos/R2_comprobacion_val_fracciones_coste.txt) | Ninguno: el corte es el del preregistro |

No se conoce ninguna métrica de q-act, de q-seq ni del predictor directo con q, porque no existen (F11; [02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §3.2). Tampoco ninguna cobertura selectiva de un modelo aprendido ni ningún resultado de la reserva. La rejilla de τ y el corte V_a/V_b no se eligieron mirando datos: el corte reproduce el del preregistro. Las 13 partidas exploratorias de V_b se excluyen en una sensibilidad obligatoria (§4.6).

### 3.6 Qué no cambia

G1-dyn, G1-jepa, G1-rep, E1b, la regla de efecto, σ_ref, el tope de 80 h, D-3 y D-7 siguen como están. Como la fase 1 no entrena W0-S-AR, W1-L ni BC, esas puertas quedan **no ejecutadas**, según el criterio de parada del preregistro (`preregistration.json` L548: «las demás se reportan como 'no ejecutada'»). La ruta de fase 3 con Faynt en lugar de π0 se aparta de D-7 y requerirá una enmienda aparte (backlog B-6).

---

## 4. Borrador C: contrato de la fase 1 offline (q y predictor del presente)

> **TEXTO PROPUESTO (BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO)** para `evidence/E1/phase1_offline/CONTRACT.md` y `contract.json`. Estado del contrato: `PROPOSED_UNSEALED_DO_NOT_EXECUTE` hasta que exista `seal.json`.

### 4.0 Condición de arranque y opción inversa (RES-1)

- **Orden recomendado (PROPUESTA de R10 §4, adoptada por el coordinador).** A0 (línea base Faynt Fox con y sin `own=1`) → A1 (b-exacto-persist, b-exacto-Phillip-cola como prueba del arnés, b-exacto-imitación) → fase 1. El contrato se sella con una cláusula de arranque: `phase1_main` solo se autoriza si existe un informe de A1 sellado que muestre efecto de algún brazo b-exacto frente a `own=1`, según el criterio preregistrado de A1 (Fisher con Holm sobre las celdas). Si A1 no muestra efecto, la fase 1 se archiva sin ejecutar y no consume GPU.
- **Opción inversa (decisión del usuario).** Fase 1 antes de A0/A1. A favor: no necesita ISO, ni Linux, ni la granja (RC-4), y cuesta unos 15,8 h prudentes en la 4090 (§4.7). En contra: entrena q a 50 M sin saber si a Faynt le sirve el presente, y su resultado no puede cambiar la decisión de A1. Si se elige, B tiene que estar sellada antes, G-F1 sigue siendo un cribado de val y no hay que tocar nada más del contrato. El único cambio es que desaparece la cláusula de arranque.
- En los dos órdenes, el perfil F1-PROF puede ejecutarse antes como medida de coste, sin métricas, con su propio sello de fase.

### 4.1 Pregunta y alcance

Entrenar con el encoder base `prereg` y cinco semillas un q (`q_route`: q-ctrl, q-seq y q-act) y un predictor directo del presente, y medir en train/val: (1) la calibración de q frente a la marginal, (2) la cobertura selectiva y el acierto de la acción del rival frente a la tabla mecánica (G-F1, §3.3), y (3) de forma descriptiva, la curva de datos de q. Se congela el encoder base **por coste**: no se afirma que sea mejor. No se abre la reserva, no se juega ninguna partida y no se decide G1-q confirmatoria.

### 4.2 Datos

| Conjunto | Uso | Estado |
|---|---|---|
| Train de `e1_v1_trval` (2.199 partidas; `index.json` `9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6`; `vocab.json` `ff273845…9ddd4c`) | Todo entrenamiento, suelos y ajuste de la tabla | Se usa |
| **V_a**: val con bucket ∈ [0,606; 0,6515) | Selección de checkpoint por pérdida de val, calibración de τ y diagnósticos | Se usa: **163 partidas** (medido por R2, [anexo](anexos/R2_comprobacion_val_fracciones_coste.txt)) |
| **V_b**: val con bucket ∈ [0,6515; 0,697) | Solo estimandos de G-F1 y secundarias | **170 partidas**; se usa una vez por checkpoint congelado |
| Sidecar de proyectiles | Ninguno (encoder base) | No se lee |
| Reserva independiente (822 partidas) | Ninguno | **Sellada. No se abre, no se construye caché y no se leen sus metadatos** |
| Test A6 original (1.128 partidas) | Ninguno | Retirado y no utilizable |

El bucket es `int(sha256('A6-split-v1|' + sha1)[:8], 16) / 2^32` (`preregistration.json` L100). Los dos conjuntos se fijan en `val_halves.json` antes del sello, con la lista de SHA-1.

### 4.3 Fase cero (CPU, antes de cualquier GPU)

1. Evaluador focal reanudable, direccionado por checkpoint, que emita solo las métricas de §4.6.
2. Cabezas q-seq y q-act, configuraciones `q_route.json`, `q_route_f10.json` y `q_route_f30.json`, `eval_q_action`, `eval_q_chain`, `q_riskcov.py` y la variante `present_qseq` en `eval_direct` (u^riv con `q.sample_chains`, K=8, RNG 20261121, media de probabilidades), todo según [02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §7, con sus pruebas T1–T12. Hoy no existe nada de esto (F11). `configs/q.json` no se toca.
3. Restricción de la pérdida de val usada para el checkpoint a V_a, y prueba CPU de que ninguna fila de V_b entra en ella.
4. Cobertura selectiva: rejilla τ fija, calibración en V_a, recálculo de la tabla (`pilot/e1/predictability_reliability.py`) sobre las mismas anclas de V_b y bootstrap por partida.
5. Muestreo de anclas: 256 por partida, ordenadas por `SHA256("E1-F1-anchor-v1|" + sha1 + "|" + str(f))`, con historia H=16 y verdad hasta f+19. Comunes a modelos y suelos.
6. Snapshot nuevo con la corrección de dispositivo ([EVALUATION_DEVICE_FIX.md](../evidence/E1/EVALUATION_DEVICE_FIX.md)).
7. Pruebas CPU: causalidad del predictor (la cabeza h no depende de mandos posteriores a f+h, ya existe para `w0s_direct` en `test_prereg16.py` L300), invariancia a V_b, guarda anti-test intacta (`pilot/e0/models/common.py` sin cambios) y rechazo de cualquier ruta de la reserva.

Un fallo de soporte devuelve a la fase cero y exige un sello nuevo.

### 4.4 Inventario de ejecuciones (SUPUESTO sobre R2 y R3)

| ID | Familia | Configuración | Semillas | Pasos × batch | Muestras/run | Runs | Decide |
|---|---|---|---|---|---:|---:|---|
| F1-PROF-P | predictor directo | `--no-eval`, perfil | 0 | 2.000 × 1.024 | 2.048.000 | 1 | Reproyección (no se usa como resultado) |
| F1-PROF-Q | `q_route` | `--no-eval`, perfil. **Obligatorio**: la arquitectura cambia respecto al q perfilado (R2) | 0 | 2.000 × 1.024 | 2.048.000 | 1 | Reproyección (mide el sobrecoste x de las cabezas nuevas) |
| F1-Q | q | `configs/q_route.json` (copia de `q.json` + q-seq L = 19 + q-act h ∈ {7,13,19}, λ = 1; prereg, `regime mix p=0,5`), `--data-frac 1.0`, `--val-subset A` | 0–4 | 48.828 × 1.024 | 49.999.872 | 5 | G-F1 (i) con q-ctrl, (ii-a) y (ii-b) con q-act; proveedor de cadenas q-seq |
| F1-Q0 (opcional, decisión del usuario) | q sellado | `configs/q.json` tal cual | 0–4 | 48.828 × 1.024 | 49.999.872 | 0 o 5 | G-F1 (i) con el modelo sellado, sin desviación |
| F1-P | predictor directo del presente | `w0s_direct`, prereg, offsets {6,7,12,13,18,19} (h = D para el presente y h = D+1 para la acción del rival, RES-2), u^yo reales, u^riv = cadenas q-seq de q_i en evaluación | 0–4 | 48.828 × 1.024 (SUPUESTO R3) | 49.999.872 | 5 | Solo secundarias de §3.3 y entrada de b-directo en la fase 3 |
| F1-QC | q, curva de datos | `q_route_f10` y `q_route_f30`, mismas muestras vistas (F12) | 0–4 (alineado con R7) | 48.828 × 1.024 | 49.999.872 | 10 | Descriptivo (H5) |
| F1-EVAL | evaluación focal | un proceso por checkpoint congelado | — | — | 256 anclas × partida | 20 (25 con F1-Q0) | — |

Emparejamiento: el predictor i se evalúa con las cadenas de q_i. Se excluyen de este contrato W1-L, W0-S-AR, los encoders alternativos, BC/V̂ y las cabezas congeladas. W1-L solo puede entrar con una adenda sellada después de la sonda de colapso de la fase 0 y antes de ver ninguna métrica de la fase 1.

### 4.5 Semillas y generadores

Entrenamiento con semillas 0–4, también en F1-QC. Muestreo de q en la evaluación con RNG 20261121. Bootstrap con semilla 20261121 y 10.000 réplicas, por partida. Anclas con la cadena `E1-F1-anchor-v1`. Rejilla de τ fija (§3.3). No hay barrido de hiperparámetros: los de `preregistration.json` `hiperparametros_fijos` (FP32, TF32 apagado, SDPA MATH, AdamW con OneCycle y pico de 1e-3).

### 4.6 Estimandos de G-F1 y análisis

- Primarios: §3.3 (i), (ii-a) y (ii-b), a h = 7 y 13, en `I_full` y sobre V_b. Agregación: anclas dentro de la partida, después semillas y después partidas con igual peso. σ_semillas con ddof = 1 sobre las cinco semillas.
- Sensibilidad obligatoria: el mismo análisis excluyendo de V_b las 13 partidas de la evaluación exploratoria que caen en él (de 24; las otras 11 están en V_a) ([CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md](../evidence/E1/reduced_predictability/CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md) L23-46).
- Secundarias sin efecto en el veredicto: h = 19 (D = 18), ECE10 de q y del predictor, NLL por componente, acierto en `ev_action_change`, desglose comprometido/decisión, `I_human`, curva de datos de q (10/30/100 %) y coste de inferencia en CPU con dos hilos medido en el banco de latencia.
- La fase 1 no admite selección de semilla, horizonte, τ fuera de la regla, K ni variante.

### 4.7 Presupuesto (EST; cifras canónicas de R7, RES-10)

**Cifra canónica.** Se adopta la proyección de [07_EVALUADOR_Y_PRESUPUESTO.md](07_EVALUADOR_Y_PRESUPUESTO.md) §5.1 para la 4090 sin W1-L: **5,48 h puntuales y 15,79 h prudentes** (14,05 USD). A esa cifra hay que sumar el sobrecoste de las cabezas nuevas de `q_route`, que no está perfilado (x, R2): `+ (1,912 + 3,823) · x` h prudentes en F1-Q y F1-QC, y unos 0,03 h del perfil F1-PROF-Q. Si el usuario elige F1-Q0, se añaden 1,912 h prudentes. Ejemplo con x = 0,5: unas 18,7 h prudentes (EST).

**Por qué la primera versión de este documento daba 21,38 h (reconciliación).** La diferencia es de 5,59 h, y el anexo §3 recoge las fórmulas de las dos versiones.

| Partida | 06 primera pasada (prudente) | R7 (prudente) | Diferencia | Motivo |
|---|---:|---:|---:|---|
| Predictor directo, 5 × 50 M | 10,856 (tasa de W0-S-AR, `255,939 s/2k`, ×1,251) | 7,243 (cociente 2,26 frente a q del humo local, ×2, ×1,251) | +3,613 | Ninguna de las dos está medida. La de 06 es una cota heurística; la de R7, una inferencia con margen ×2 |
| Evaluación focal | 3,128 (`present_q` de W0-AR por checkpoint, ×1,251) | 0,374 (lazo cerrado del directo, 5 × 215 s, ×1,251) | +2,754 | 06 extrapoló el evaluador de W0-AR, que se abandona (C-10). R7 mide el evaluador nuevo |
| Curva de q | 2,294 (3 semillas) | 3,823 (5 semillas) | −1,529 | Se alinea con R7: 5 semillas |
| Perfiles | 0,188 | 0,026 | +0,162 | Redondeo conservador en 06 |
| Reservas | 3,000 (fallos y térmica) | 2,415 (un reintento del directo + tres sesiones de pod) | +0,585 | Convención distinta, mismo propósito |
| **Total** | **21,38** | **15,79** | **+5,59** | |

La versión de 06 queda como **escenario de estrés** (predictor al ritmo de W0-S-AR y evaluación al ritmo antiguo). Con la curva a 5 semillas sumaría unas 22,9 h y activaría el recorte S1. Las paradas no cambian.

**Umbral del perfil del predictor (EST, x = 0).** El coste prudente del predictor, contando su reintento, es `6 × t/2000 × 48.828,125/3600 × 1,2511 ≈ 0,0509 · t` h, con t = `total_seconds` del perfil de 2.000 pasos. Con S1 = 22 h y el resto de partidas en 7,10 h prudentes, el predictor cabe sin recortes si t ≤ **≈ 293 s**. Recortando F1-QC entero cabe si t ≤ **≈ 368 s**. Por encima, la fase no arranca. R7 fija su propio aviso de reproyección en unos 185 s.

**Paradas de cómputo (PROPUESTA; se mantienen tras RES-10).**
- (S1) Tras F1-PROF-P y F1-PROF-Q se reproyecta con las tasas medidas. Si la proyección prudente supera **22 h** de fase, se recorta en este orden fijado, antes de lanzar: F1-QC a las semillas 0–2 (6 runs), después F1-QC a la semilla 0 (2 runs) y después F1-QC entero. **Nunca bajan de 5 las semillas de F1-Q ni las de F1-P.** F1-Q0, si se elige, no se recorta. Si aun así se superan las 22 h, la fase no arranca.
- (S2) Tope duro de **25 h** de fase: no se lanza un proceso cuyo límite superior pueda cruzarlo.
- (S3) Global de E1: el ledger acumulado (5,5271 h EST tras la conciliación) más la fase no puede superar las **80 h** del preregistro. Las tasas medidas se aplican con `total_seconds`, contando calibraciones, abortos y reintentos.

**Paradas de coste (PROPUESTA).**
- Opción R (recomendada para estas paradas): 4090 alquilada a la tarifa observada de 0,89 USD/h. Tope de **25 USD** de GPU más almacenamiento (R7: unos 14 USD prudentes sin W1-L, más 3,5–10 USD/mes de volumen). Si la tarifa del volumen persistente no se conoce antes de lanzar, la opción R no se admite. Sin conversión a EUR declarada, el tope se expresa en USD.
- Opción L: GPU local, 0 €. R7 estima más de 40 h de reloj solo para q, la curva y el predictor (q 11,45 h; directo 24,4–39,2 h), así que **no cabe en S1 = 22 h**. Si el usuario elige L, tiene que firmar paradas locales propias (PROPUESTA: S1-L 60 h, S2-L 70 h, compatibles con S3 porque 5,53 + 70 < 80) y aceptar el riesgo térmico (86 °C con `sw_thermal_slowdown`, [CALIBRATION_RESULTS_LOCAL.md](../evidence/E1/reduced_predictability/CALIBRATION_RESULTS_LOCAL.md)).

### 4.8 Fallos, reintentos y ledger

Se permite un reintento idéntico por fallo técnico documentado, enlazado con `retry_of`. No hay reintentos por resultado. Ante un NaN o una divergencia (pérdida > 10× la inicial), rige `preregistration.json` L289: una repetición con lr/2 declarada y, si vuelve a fallar, la semilla siguiente. Con más de 2 semillas fallidas el brazo es inválido. Cada proceso escribe en `evidence/E1/phase1_offline/compute_log.jsonl` los campos de `contract.json` `ledger_required_fields` del contrato reducido. El sello reutiliza el esquema `E1-reduced-predictability-seal-v1`, renombrado a `E1-phase1-offline-seal-v1`, con `git_commit`, `code_sha256`, `sealed_utc`, `authorized_by`, `cpu_validation`, `files` y `snapshot`.

### 4.9 Interpretación permitida

G-F1 responde si, en esta cohorte train/val, q y el predictor cubren más frames que la tabla al mismo riesgo y aciertan más que ella donde el rival decide. No es G1-q confirmatoria, no es evidencia independiente, no mide fuerza de juego y no compara encoders. Una apertura de la reserva exige un plan propio, `frozen_models.sha256` y la regla de apertura única (F13). Como esa apertura bloquea los entrenamientos posteriores, debe ir después de cualquier ajuste de la fase 4 o usar una cohorte nueva.

---

## 5. Procedimiento de aprobación

Ninguno de estos ficheros se crea ahora. Cada paso es un commit propio del usuario, con autor único y sin líneas de atribución. Al firmar se añade una fila a `evidence/E1/approvals.jsonl` (fichero nuevo) con `{id, fecha_utc, decision, ficheros, sha256, authorized_by}`, donde `authorized_by` es la identidad git del usuario.

| Orden | Qué firma el usuario | Requisito previo | Ficheros nuevos al aprobar |
|---|---|---|---|
| 1 | **A**: cierre del contrato reducido como NO EJECUTADO (§2.1) y la convención de h-GPU sin ponderar | Ninguno | A-1 `evidence/E1/reduced_predictability/CLOSURE_NOT_EXECUTED.md`; A-2 `closure.json` (`status: "CLOSED_NOT_EXECUTED"` y hashes de `CONTRACT.md`, `contract.json`, `main.json` `674d4609…2f48`, `heads.json` `39661a3c…42ef`, `controls.json` `62f54e73…a116`, los dos sellos, `VALIDATION_COST_PROJECTION.json` `6fc0e7dd…e27b`, `calibration.json`); A-3 `evidence/E1/compute_ledger_reconciliation.json` (filas que faltan del pod y de la evaluación exploratoria, con su fuente); A-4 `closure.sha256` |
| 2 | **B**: AMEND-01 de G1-q (§3.3), con el margen de riesgo de 0,005 o la alternativa de margen 0, la nueva consecuencia de fallo y la declaración de §3.5 | A firmado. **Ningún entrenamiento de la fase 1 iniciado** | B-1 `evidence/E1/amendments/AMEND-01_G1q/AMENDMENT.md`; B-2 `amendment.json`; B-3 `AMEND-01.sha256`, generado con `sha256sum deliverables/EXPERIMENT_PLAN.md evidence/E1/preregistration.json evidence/E1/eval_schedule.csv evidence/E1/amendments/AMEND-01_G1q/AMENDMENT.md evidence/E1/amendments/AMEND-01_G1q/amendment.json > evidence/E1/amendments/AMEND-01_G1q/AMEND-01.sha256` (blobs LF, como `preregistration.sha256`) |
| 3 | **C**: contrato de la fase 1 con las cifras conciliadas de R2, R3 y R7: inventario, semillas, paradas, opción L o R y exclusión de W1-L | B sellado | C-1 `evidence/E1/phase1_offline/CONTRACT.md`; C-2 `contract.json`; C-3 `val_halves.json`; C-4 `gate_GF1.json` |
| 4 | Fase cero terminada: implementación, tests CPU y snapshot | C firmado | C-5 `IMPLEMENTATION_STATUS.md`; C-6 `snapshot_files.json`; C-7 `seal_profile.json` (`authorized_phases: ["phase1_profile"]`) |
| 5 | Reproyección tras F1-PROF y admisión | Perfil completado **y**, en el orden recomendado, informe de A1 sellado con efecto (§4.0); en la opción inversa, solo el perfil | C-8 `PROJECTION.md/.json`; C-9 `seal.json` (`authorized_phases: ["phase1_main"]`) y `main.json` |

Regla de bloqueo: si en la fase 1 se ejecuta algún proceso GPU, salvo F1-PROF, antes del paso 2, AMEND-01 solo podrá adoptarse como exploratoria para esos datos.

---

## 6. Supuestos sobre otros roles

- **R2 (especificación de q), resuelto en la segunda pasada:** se adopta `q_route` de [02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §3 (q-ctrl, q-seq L = 19 y q-act h ∈ {7,13,19}, λ = 1, encoder base, `--val-subset A`), junto con su protocolo de riesgo y cobertura (§6.2), que coincide con (ii-a). **SUPUESTO restante:** el sobrecoste x de las cabezas nuevas, sin perfilar.
- **SUPUESTO sobre R3 (predictor):** el predictor es `w0s_direct` en una sola pasada, con offsets {6,7,12,13,18,19}, 48.828 pasos, la cabeza de acción con OTHER conservado y u^riv dado por cadenas de q-seq. Tras RES-4 ya no decide G-F1, solo sus secundarias y la entrada de b-directo en la fase 3. Los ítems de b-directo (RES-5, C-5) son responsabilidad de R3 y no cambian este contrato salvo en el coste.
- **R7 (presupuesto), resuelto:** las cifras canónicas son las de 07 §5.1. Las paradas de 22/25/80 h y el tope de 25 USD son de este documento, y RES-10 los mantiene.

---
## 7. Correcciones y matices a `RUTA_SOTA_*.md`

| Afirmación | Problema | Fuente primaria |
|---|---|---|
| «Las decisiones 3 y 4 modifican documentos sellados» (TRABAJO L18). «Sellamos un estudio reducido» (TRABAJO_REALIZADO) | El contrato reducido nunca se selló para la campaña; solo se sellaron dos fases. El cierre no modifica nada sellado | F1, F2 |
| La parada se debe a «77,5 h frente a 75 h» | Es una sensibilidad con un factor heredado de un margen presupuestario (F5); la puntual es 64,677 h. Además, la admisión fallaba por la falta de sello | F4, F5, `cost_viability.json` |
| «q al 10 y al 30 %: coste menor que la fila anterior» (TRABAJO L37) | Falso: cuestan lo mismo que al 100 % | F12 |
| «b-exacto y b-oráculo no dependen de q aprendido» (TRABAJO L45) | b-exacto usa q (HALLAZGOS L49), y DECISION impide E3 si falla G1-q | F14 |
| Puerta de la fase 1 «q cubre más que el 15,86 % al 1,48 %» (TRABAJO L43, HALLAZGOS L60) | Error de categoría (mando frente a acción), umbrales de val completo y anclas distintas | §3.2 |
| «Enmienda ya propuesta en PENDIENTE.md» (HALLAZGOS L60) | La propuesta de PENDIENTE era otra (leer en frames comprometidos) y E0c exigía hacerla antes de entrenar E1. Ya hay 15 ejecuciones de calibración y perfilado | F15, §2.2 |
| «Abrir la reserva una sola vez para las cifras offline de q» (TRABAJO, fase 5) | La apertura bloquea los entrenamientos posteriores. Si la fase 4 entrena, el orden debe planificarse | F13 |
| Predictor directo con q | No existe en el evaluador | F11 |
| «57 min por semilla con el evaluador focal» (TRABAJO L28) | La aritmética es correcta (`246,85 × 333/24 = 3.425 s`), pero corresponde a seis checkpoints locales y la mayor parte es W0-AR `present_q` (214,307 de 246,85 s, el 86,8 %, en el brazo que se abandona; R10 C-10 da el 93 % contando también W0 oracle). No sirve para el inventario nuevo | Anexo §3 |
| Plan de reserva «b-exacto y b-oráculo» si q falla | b-oráculo ≡ d (prueba del arnés) y b-exacto usa q. El plan de reserva es b-exacto-persist o b-exacto-imitación | RC-7, RES-3, §3.3 |
| q «derivado de políticas publicadas» como alternativa | No es independiente de val ni de la reserva: misma fuente de ranked | RC-9, §3.3 |

---

## 8. Backlog derivado

| ID | Tarea | Depende de | Coste EST |
|---|---|---|---|
| B-1 | Firmar A y crear A-1…A-4 | Usuario | 1 h-persona, 0 GPU |
| B-2 | Conciliar el ledger (pod y evaluación exploratoria) | B-1 | 1 h-persona |
| B-3 | Firmar AMEND-01 (decidir margen de 0,005 o de 0, y q_route con desviación declarada frente a F1-Q0) | B-1 | 1 h-persona |
| B-4 | Fase cero (§4.3, puntos 1–7) | B-3 | 2–4 días-persona, CPU |
| B-5 | F1-PROF-P y F1-PROF-Q, y reproyección | B-4, sello de perfil | ≈ 0,06 h de GPU en la 4090 más una sesión de pod (0,32 h, R7) o ≈ 1–2 h en local (EST) |
| B-8 | Decidir el orden: A1 antes de la fase 1 (recomendado) u opción inversa | Usuario | 0 |
| B-6 | Enmienda de D-7 para la fase 3 con Faynt en lugar de π0 | Decisión de objetivo B | 2 h-persona |
| B-7 | Planificar la apertura única de la reserva respecto a la fase 4 | B-3 | 1 h-persona |

---

## Reconciliación con R10 y con otros roles

| Ítem | Estado | Dónde |
|---|---|---|
| RES-1 (orden A0 → A1 → fase 1) | Incorporada: la fase 1 queda condicionada a A1 y la opción inversa se documenta | Encabezado, §4.0, §5 paso 5 |
| RES-2 (convención de demora) | Incorporada: h = D para el presente y h = D+1 ∈ {7,13,19} para la acción del rival | §3.3 (ii-a), §4.4 F1-P |
| RES-3 (brazos; b-oráculo como prueba del arnés) | Incorporada en la consecuencia de fallo de AMEND-01 | §3.2 punto 4, §3.3 «Si falla» |
| RES-4 (q-act, `q_route`, V_a = 163 y V_b = 170) | Incorporada. (i) se calcula con el q-ctrl de `q_route`, con la desviación declarada y la opción F1-Q0 | §3.3, §4.2, §4.4 |
| RES-5 (ítems) | No aplica: es pieza de R3 | §6 |
| RES-6, RES-7, RES-8, RES-9 | No aplican a este documento (arnés, tamaños de E3, revisión de melee-llm, alcance) | — |
| RES-10 (presupuesto) | Incorporada: canónico 15,79 h de R7 + x; 21,38 h reconciliado como escenario de estrés; paradas mantenidas | §4.7 |
| RES-11 (idioma) | Cumplida | — |
| RC-7 | Incorporada | §3.2, §3.3 |
| RC-8 | Ya estaba (F12); la curva pasa a 5 semillas | F12, §4.4 |
| RC-9 | Incorporada: ninguna q derivada de políticas publicadas se evalúa como independiente | §3.3 |
| C-3, C-4 | Incorporadas en la consecuencia de fallo | §3.3 |
| C-7 | Incorporada: la enmienda decide con q-act | §3.2, §3.3 |
| C-10 | Incorporada en la fila de los 57 min (86,8 % medido aquí frente al 93 % de R10: R10 incluye la parte oracle de W0; no lo he recalculado) | §7 |
| C-11 | Coherente: este documento ya no argumenta que las puertas offline no quepan; la fase 1 cabe en unas 15,8–22 h | §4.7 |
| C-16 | Incorporada: cierre y congelación del encoder declarados como decisiones tomadas a la vista de resultados exploratorios | §2.1, §3.5 |
| C-1, C-2, C-5, C-6, C-8, C-9, C-12…C-15, C-17 | No aplican a este documento | — |

**Desacuerdo abierto (menor).** La cláusula de arranque de RES-1 condiciona la fase 1 a que A1 «muestre efecto», pero el criterio de A1 (Fisher con Holm sobre celdas) todavía no tiene preregistro propio ([10_REVISION_CRITICA.md](10_REVISION_CRITICA.md) §4). Hasta que exista, la cláusula no puede sellarse con un umbral concreto. Propongo que el contrato C cite el fichero de preregistro de A1 por su hash. No es un desacuerdo con el orden.
## Qué no se pudo verificar

- Los tamaños V_a = 163 y V_b = 170 los midió R2. Yo no he abierto `index.json`, que está fuera del repositorio.
- El orden temporal entre la sonda de coste, el cierre del pod y la evaluación exploratoria (mismo commit `d7d544d`, sin marcas de tiempo).
- Si `--no-eval` en los perfiles excluye también las comprobaciones periódicas de val-loss. Si las excluye, las horas de F1-Q y F1-P están infraestimadas.
- El coste real del predictor directo a batch 1.024 en cualquier GPU: no hay perfil.
- La tarifa de almacenamiento del volumen de Runpod.
- El sobrecoste x de `q_route` y la forma final del predictor de R3 con ítems.
- El criterio preregistrado de A1, que no tiene todavía fichero propio.

## Qué cambiaría esta conclusión

- Que R3 elija un predictor híbrido o autorregresivo: cambiarían (ii-a), el inventario y el presupuesto.
- Que el perfil F1-PROF-P supere unos 293 s por 2.000 pasos (obliga a recortar F1-QC) o unos 368 s (la fase no arranca), con x = 0 (EST, §4.7).
- Que A1 no muestre efecto: la fase 1 se archiva sin ejecutar, salvo que el usuario haya elegido la opción inversa.
- Que el usuario prefiera conservar «E3 no se ejecuta»: entonces la fase 3 de la ruta queda bloqueada si G-F1 falla, incluidos los brazos b-exacto-persist e imitación.
- Que aparezca un `seal.json` del contrato reducido fuera del árbol inspeccionado: el cierre pasaría a ser el de un contrato sellado y exigiría además revocar ese sello.
- Que alguien abra la reserva antes de terminar la fase 1: G1-q dejaría de poder confirmarse con ella.
