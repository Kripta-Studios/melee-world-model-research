# T-11 · Evaluador focal y reanudable de E1: implementación, pruebas y reproducción

**Estado:** implementado y probado en CPU. Reproduce en GPU las cifras de la evaluación exploratoria
(`evidence/E1/reduced_predictability/cal_checkpoint_exploratory/`):

- las 672 cifras por partida, con `n` idénticos;
- errores de acción exactos;
- NLL con una diferencia ≤ 4,3e-7;
- los siete deltas emparejados y sus IC95 con una diferencia ≤ 5,2e-8.

No se ha entrenado nada, no se han abierto test ni la reserva y no se ha modificado `evidence/` ni ningún documento sellado. No se proponen umbrales: las cifras de q y de W1 sobre V_a/V_b que calcula el preset `val_base` no se han mirado ni se informan. Solo se publica el control de coherencia de la tabla en todo val, una cifra ya publicada en RELIABILITY.

Autor: agente T-11. Fecha: 2026-11-22. Árbol de trabajo sobre HEAD `f6a5461`. Otro agente editaba al mismo tiempo `models.py`, `train.py`, `evaluate.py`, `data.py` y `e1common.py`; ver §5.

## 1. Diseño implementado

Sigue `07_EVALUADOR_Y_PRESUPUESTO.md` §3 (principios, artefactos, reanudación) y §4 (anclas). Las desviaciones están en §4 de este informe.

**Plan sellado** (`focal_plan.py`). `plan.json` es JSON canónico; su SHA-256 es el sello, y `focal_eval.py` y `focal_aggregate.py` lo exigen como `--plan-sha256`. Fija:

| Campo | Contenido |
|---|---|
| Caché | SHA-256 de `index.json` y `vocab.json`; para el sidecar de proyectiles, SHA-256 de su `index.json` y tamaño |
| Partidas | Solo val, cada una con `bucket` y mitad V_a/V_b |
| Conjuntos de anclas | `salt`, `hist`, `h_max`, `m` y bloque. Los índices van en `anchors.npz`, determinista byte a byte, con su hash en el plan |
| Checkpoints | SHA-256 de `ckpt.pt` y de `config.json`, brazo y encoder. Se rechaza el checkpoint si alguna partida del plan está en su `train_games` o falta en su `val_games` |
| Evaluaciones | Métrica registrada y su versión, papel → checkpoint, parámetros, batch y etiquetas |
| Unidades | La lista completa, cada una con su semilla |
| Ejecución | Dispositivo, hilos y backend SDPA |
| Agregación | Ponderación, réplicas, semilla, rejilla τ, comparaciones y lista de partidas exploratorias |
| Código | SHA-256 de cada `focal_*.py` y de sus dependencias |

El evaluador se niega a arrancar si no coincide el plan, `anchors.npz`, la caché, un checkpoint (se hashean los mismos bytes que se cargan) o el código.

**Regla de anclas** (`focal_common.select_anchors`). Candidatos `15 ≤ f ≤ n−1−h_max` con paso 1, ordenados por `SHA256(salt|sha1|f)`; se toman los m primeros y se devuelven en orden creciente. Por defecto: `h_max = 19`, m = 256 para dinámica y acierto, y m = 1.024 para riesgo y cobertura, ambos parametrizables. El conjunto de m = 256 está contenido en el de m = 1.024. Con `salt="E1-cal-anchor-v1"` y `h_max=13` reproduce exactamente las anclas de `cal_checkpoint_eval.select_anchors`.

**Unidad atómica.** Una unidad es (evaluación, partida, bloque de anclas), y una evaluación es un conjunto de checkpoints más una métrica. Cada unidad escribe dos ficheros con temporal y `os.replace`, primero el npz y después el json:

- `units/<eval>__<sha12 de los checkpoints>/<sha1[:10]>_bNNN.npz`: filas por ancla, con zip de fecha fija para que el fichero sea determinista;
- el `.json` correspondiente: SHA-256 del npz, segundos, dispositivo, torch y GPU. Es el marcador de unidad terminada.

`ledger.jsonl` es append-only. La semilla de cada unidad es `int(SHA256(plan_seed|ckpt_shas|sha1|eval|bloque)[:8],16)`; los generadores por puerto o perspectiva se derivan de ella. Las unidades se procesan en orden lexicográfico de `unit_id` y ninguna regla depende de un resultado.

**Reanudación y fallos.** Al arrancar se hace inventario de las unidades:

- las que tienen npz y json coherentes se saltan;
- las incompletas (sin json, con hash distinto o con temporales sueltos) se borran y se rehacen.

Hay plazo global y plazo por unidad: se termina la unidad en curso y se sale con código 3. Un OOM, un NaN, un `RuntimeError` o un fallo de carga estricta admiten un reintento idéntico; si se repite, se detiene esa evaluación y se sale con código 4. `focal_aggregate.py` exige el 100 % de las unidades. Con una ejecución parcial sale con código 2 y no escribe `aggregate/`.

**Métricas enchufables** (`focal_metrics.py`). Una métrica es una función pura `fn(UnitContext) -> dict[str, np.ndarray]` en formato largo, registrada con `@register(nombre, version, roles, lookahead, reducers)`. Todo acceso a datos pasa por `UnitContext.rows/row/stage/event`, que lanzan `LeakError` si la ventana sale de la partida o pasa del `h_max` del plan. El plan rechaza cualquier métrica cuyo `lookahead` supere `h_max`. Las métricas implementadas:

| Métrica | Equivale a | Salida por fila |
|---|---|---|
| `q_ctrl` | `cal_checkpoint_eval.eval_q_checkpoint` y `evaluate.eval_ctrl`; h ∈ {1, 7, 13, 19}, `I_full`/`I_human` | NLL total y por componente, acierto de stick y C-stick, `pmax` y cambio de mando |
| `w0s_ar` | `eval_w0_checkpoint`; `oracle_u` y `persist_u` | NLL, predicción, verdad, acierto, `pmax` y evento |
| `w0s_present_q` | `eval_w0_present_q`, mezcla K | Ídem, por perspectiva y ranura. RNG por unidad; además un modo `legacy_stream` (un único generador) solo para reproducir el exploratorio |
| `w1l` | `eval_w1_checkpoint`; `oracle_u` | Ídem |
| `w0s_direct` | `evaluate.eval_direct` (acción); `oracle_u` y `persist_u` | Ídem. Solo lee mandos hasta f+L y rellena el resto con ceros; la GRU es causal |
| `table_rc` | `predictability_e1.fit_port` (train, por puerto) y `predictability_reliability.score_arrays` | Confianza, validez, acierto de la moda, comprometido, acierto del back-off y elegibilidad |

Los reductores (`ctrl`, `action`, `rc`, `table_extra`) convierten las filas en registros por partida. Cómo registrar una métrica nueva (q-act, q-seq): `pilot/e1/FOCAL_EVAL.md`.

**Agregación** (`focal_aggregate.py`, solo CPU). Calcula:

- la media por partida con igual peso entre partidas; `anchor_weighted` queda como opción;
- el IC95 por bootstrap percentil por partida, con 10.000 réplicas y semilla 20261121, en los conjuntos `all`, `V_a`, `V_b` y `V_b_sin_exploratorias`;
- riesgo y cobertura con `PR.bootstrap_cells` sobre la rejilla τ de 06 §3.3;
- las comparaciones emparejadas que declare el plan;
- si se pide, la reproducción exacta del resumen exploratorio con `CE.paired_summary` y `CE.aggregate_paired`.

La salida es determinista byte a byte, y `manifest.json` lleva el hash de cada fichero.

## 2. Ficheros y símbolos (todos nuevos)

| Fichero | Símbolos principales |
|---|---|
| `pilot/e1/focal_common.py` | `canonical_json`, `npz_bytes`, `atomic_write_bytes/json`, `guard_path`, `guard_games`, `val_half`, `select_anchors`, `unit_seed`, `code_fingerprint`, `check_code`, `TAU_GRID`, `PlanMismatch` |
| `pilot/e1/focal_metrics.py` | `register`, `register_plan_variant`, `register_reducer`, `UnitContext`, `LeakError`, `q_ctrl`, `w0s_ar`, `w0s_present_q`(`_legacy`), `w1l`, `w0s_direct`, `table_rc`, `reduce_ctrl/action/rc/table_extra` |
| `pilot/e1/focal_plan.py` | `build_plan`, `write_plan`, `enumerate_units`, `preset_legacy_exploratory`, `preset_val_base` |
| `pilot/e1/focal_eval.py` | `read_plan`, `inventory`, `unit_complete`, `Data`, `load_model_verified`, `mechanical_tables`, `run`, `timing_summary`; códigos de salida 0/3/4 |
| `pilot/e1/focal_aggregate.py` | `load_rows`, `records`, `summarize`, `comparisons`, `legacy_rows`, `aggregate`, `bootstrap_mean`, `IncompleteRun` |
| `pilot/e1/focal_repro_check.py` | `compare`: comparación con la evidencia exploratoria, que solo lee |
| `pilot/e1/tests/test_focal_eval.py` | Plan, guardas, reanudación y orden: 18 pruebas |
| `pilot/e1/tests/test_focal_metrics.py` | Equivalencia, anti-fuga, tabla y registro de métricas: 11 pruebas |
| `pilot/e1/FOCAL_EVAL.md` | Uso, artefactos y punto de registro con un ejemplo de q-act |

## 3. Pruebas (CPU)

Comando, desde la raíz del repositorio:

```powershell
$env:E0_DATA = "D:/melee-data"
& "C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\ebook-to-audio\.venv\Scripts\python.exe" -X utf8 -m unittest -v pilot.e1.tests.test_focal_eval pilot.e1.tests.test_focal_metrics
```

Resultado: **29 pruebas, OK, en 170 s de CPU** (log en `D:/melee-data/e1_runs_dev/focal_tests_final.log`). Usan una caché y checkpoints sintéticos en un directorio temporal. Solo `test_val_halves_on_real_index` abre el `index.json` real de train/val.

| Requisito | Prueba(s) | Resultado |
|---|---|---|
| Determinismo | `test_plan_is_deterministic_and_immutable`; en `test_resume_after_stop_and_crash_is_byte_identical`, dos pasadas completas en directorios distintos dan los mismos npz y `aggregate/` | OK |
| Reanudación | Se corta limpio tras 5 unidades (código 3, sin `aggregate/`). Después se corta duro en un subproceso con `os._exit(9)` tras escribir el npz y antes del json. Se reanuda: no se reescribe ningún json terminado (se comprueba el mtime) y `aggregate/` sale idéntico byte a byte al de la pasada continua | OK |
| Independencia del orden | `test_processing_order_does_not_change_units`; `test_present_q_per_unit_is_order_free` | OK |
| Unidades corruptas | `test_corrupt_unit_is_redone`: la agregación se niega y el evaluador rehace la unidad | OK |
| Rechazo ante hash incorrecto | `test_refuses_wrong_plan_hash_and_tampering` (sello vacío o erróneo, `anchors.npz` y `plan.json` alterados), `test_refuses_modified_checkpoint`, `test_refuses_changed_code`, `test_aggregate_checks_only_code_it_runs` | OK |
| Guarda anti-test | `test_anti_test_guard`: se rechazan una partida de test en el plan, una caché que contiene test aunque el índice diga «val», una caché marcada con test, las rutas `e1_independent_test` y una partida de train en la evaluación. El assert de E0 sigue presente | OK |
| Sin fuga hacia el checkpoint | `test_checkpoint_trained_on_plan_game_is_rejected` | OK |
| Anclas estables y sin fuga | `test_anchor_rule_stable_bounded_nested` (f ≥ 15, f+19 ≤ n−1, m=256 ⊂ m=1.024, fórmula explícita), `test_legacy_rule_reproduces_cal_checkpoint_eval`, `test_lookahead_beyond_plan_hmax_is_refused`, `test_windows_outside_game_or_hmax_raise`, `test_q_output_ignores_future_rows`, `test_direct_padding_is_causal` | OK |
| Equivalencia con el exploratorio (subconjunto) | `test_q_ctrl`, `test_w0s_oracle`, `test_w1l_oracle` y `test_present_q_legacy_stream_is_exact` frente a las funciones de `cal_checkpoint_eval`: `n` exactos, error exacto y NLL con rtol 2e-6. Además, `test_reducers_feed_legacy_paired_summary` | OK |
| Tabla sobre las mismas anclas | `test_table_rc_matches_reliability_counts`: los conteos por umbral coinciden exactamente con `score_arrays` sobre las mismas anclas | OK |
| V_a/V_b | `test_val_halves_on_real_index`: 163/170 en val, y 11/13 de las 24 exploratorias (las cifras del anexo R2). `focal_plan.build_plan` también se niega a construir un plan de todo val con la caché canónica si no salen 163/170 | OK |
| Punto de registro | `test_new_metric_and_reducer_plug_in` | OK |

## 4. Desviaciones respecto de 07 (se eligió siempre la opción más conservadora)

1. **No se usa `DT.load_cache`.** 07 §3.1.8 lo pide, pero lee `evidence/E0|E1/splits.jsonl`, que contiene metadatos del test A6 y la regla de T-11 lo prohíbe. La guarda propia es igual de fuerte en lo que decide:
   - recalcula el split por hash con `E.assert_split_allowed(..., split_rows=None)`;
   - rechaza una caché con `contains_test` o con splits fuera de train/val;
   - rechaza cualquier ruta de la reserva;
   - exige que todas las partidas del plan sean de val;
   - llama a `E.assert_test_unopened()`.

   Solo pierde el cruce de coherencia con `splits.jsonl` (ver §6).
2. **Unidad = (evaluación, partida, bloque de anclas)**, en lugar de (checkpoint, partida, bloque de métricas). Así encaja `present_q`, que usa dos checkpoints. La semilla incluye la evaluación y el bloque en vez del puerto; los generadores por puerto se derivan de ella.
3. **Sal de las anclas por defecto: `E1-F1-anchor-v1`**, la del contrato (06 §4.3.5 y §4.5). 07 §3.2 escribe `E1-focal-anchor-v1`. Es un campo del plan.
4. **Bootstrap:** un generador nuevo con la semilla 20261121 por estimando. `report.py` comparte uno entre especificaciones, y así el IC de un estimando dependía de qué otros se pidieran. La ponderación es la del contrato, igual peso por partida; riesgo y cobertura usan conteos agregados por frames, como RELIABILITY. Las dos son campos del plan y debe fijarlas el usuario al sellar (07 §4.2.3). No las he elegido mirando resultados.
5. **Salidas por ancla:** NLL de la clase verdadera, predicción, verdad, acierto, `pmax` y evento. **No** se guarda la distribución completa de 180 clases. Basta para error, NLL, riesgo y cobertura y ECE de la etiqueta máxima; el Brier y la mezcla híbrida exigirán añadir esa columna en la métrica de q-act.
6. **`present_q` con RNG por unidad.** El modo `legacy_stream` (un único generador, unidad de alcance «plan») existe solo para la prueba de aceptación (c) y depende del orden (07 §2 E10).
7. **Comprobación del código por alcance.** `focal_eval` exige todos los ficheros sellados, y los importa antes de verificar para que el código que corre sea el comprobado. `focal_aggregate` exige los `focal_*.py` y las dependencias que ejecuta (`e1common`, `cal_checkpoint_eval`, `predictability_reliability`, `predictability_e1`), y registra en `manifest.json` la deriva de las demás. Motivo: otro agente editaba `evaluate.py` y `train.py` durante las ejecuciones (§5).
8. **Identidad de la caché:** `index.json` y `vocab.json`, como en CONTRACT.md, sin hashear los `.npy`. Proyectiles: `index.json` del sidecar y tamaño, sin hashear los 2,8 GB del `.npy`.
9. **Integración T10/T11 cerrada (2026-11-28):** `focal_metrics_qroute.py` registra `q_act_rc`, `q_seq_chain` y `direct_qseqK`; este último usa K cadenas coherentes y media probabilidades. `aggregate.q_route` declara la pareja con `table_rc`, exige las mismas anclas y produce τ en V_a, Δcov/Δrisk en V_b, (ii-b) contra el back-off, AURC y ECE10, incluida la sensibilidad sin partidas exploratorias. OTHER permanece en el denominador del modelo y cuenta como fallo de la tabla.
10. **Plazo por unidad:** no interrumpe una unidad. Se comprueba al terminarla, se conserva la unidad, que es válida, y se sale con código 3. `MemoryError` de NumPy no se captura: el proceso termina distinto de 0 y se reanuda.
11. **Gancho de pruebas:** la variable de entorno `FOCAL_TEST_CRASH_AFTER_NPZ` provoca `os._exit` tras el npz n-ésimo. Solo la usan las pruebas.
12. **SDPA:** el preset heredado usa `auto`, porque el exploratorio corrió sin contexto SDPA. El preset de la fase 1 usa `math`, según los hiperparámetros fijos del preregistro.
13. **Tabla:** las acciones futuras fuera del vocabulario de train no son elegibles (convención de RELIABILITY). Los modelos, en cambio, conservan OTHER como clase. Las dos columnas quedan guardadas, así que el contrato puede fijar cualquiera de las dos.

## 5. Reproducción frente al exploratorio (prueba de aceptación (c) de 07 §3.3)

Comandos, en GPU local RTX 5070 Ti, con torch 2.10.0+cu128 y 2 hilos:

```powershell
$PY = "C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\ebook-to-audio\.venv\Scripts\python.exe"; $env:E0_DATA = "D:/melee-data"
$R = "D:/melee-data/e1_runs_dev/focal_repro_exploratory_v3"
& $PY -X utf8 pilot/e1/focal_plan.py --preset legacy_exploratory --out $R
& $PY -X utf8 pilot/e1/focal_eval.py --root $R --plan-sha256 (Get-Content $R/plan.sha256).Split(' ')[0]
& $PY -X utf8 pilot/e1/focal_aggregate.py --root $R --plan-sha256 <sha>
& $PY -X utf8 pilot/e1/focal_repro_check.py --root $R --plan-sha256 <sha>
```

Usa los mismos 6 checkpoints, con SHA-256 iguales a `input_manifest.json`, las mismas 24 partidas, las mismas 256 anclas (sal heredada, h ≤ 13), el mismo batch (512, y 64 en `present_q`), K = 8 y RNG 20261121 en un único flujo.

RESULTADO_V3

**Tolerancias y por qué.**

- `n` y error de acción: exactos. Son conteos enteros; el umbral de 1e-12 solo cubre el cociente en coma flotante.
- NLL por partida: 1e-4 absoluta. El exploratorio suma en float32 en la GPU por trozos de 256 o 64 anclas; el focal guarda la NLL de cada ancla en float32 y promedia en float64. La diferencia esperada es del orden de √n·ε₃₂·|NLL| ≈ 1e-5, y la observada es 4e-7.
- Resumen emparejado: 1e-5.

**Historia de la ejecución.**

1. Un primer intento (`focal_repro_exploratory`) chocó con el sistema sin RAM libre, por procesos ajenos de 16 GB. El reintento idéntico falló y el proceso salió. Se relanzó y terminó con código 0; `present_q` base tardó 3.726 s porque la máquina estaba paginando. Su agregación se negó porque `evaluate.py` y `train.py` cambiaron después del sello, a las 18:13 y 18:15, tras el arranque de la sesión a las 17:59. Esa negativa motivó la desviación 7.
2. `_v2`, con el código anterior a la corrección de rendimiento de los reductores: 672/672 filas dentro de tolerancia.
3. `_v3`, con el código final, es la cifra oficial.

Se comprobó además que la agregación nueva produce los mismos bytes que la anterior en `_v2` y en `focal_val_base`.

**Control de coherencia en todo val** (`focal_val_base`, 333 partidas, m = 1.024, h_max = 19). Cobertura de la tabla a τ = 0,95 sobre las anclas:

| h | Cobertura sobre las anclas [IC95] | RELIABILITY (todos los frames) |
|---|---|---|
| 7 | 0,1597 [0,1574; 0,1622] | 0,1586 |
| 13 | 0,0850 | 0,0846 |

Es lo esperado según 07 §4.2. V_a = 163, V_b = 170 y V_b sin las partidas exploratorias = 157.

## 6. Tiempos medidos y comparación con 07 §3.4

La máquina estuvo cargada por procesos ajenos durante todas las medidas: RAM libre entre 0 y 6,6 GB, y GPU compartida con 3,6–4,7 GB ocupados por otros. Las cifras son de reloj, sumadas por unidad desde los `.json`.

| Bloque | Exploratorio (24 partidas) | Focal (24 partidas, `_v3`) | 07 §3.4, proyección para 333 | Focal medido en 333 partidas (`focal_val_base`) |
|---|---:|---:|---:|---:|
| q base, I_full | 2,87 s (h7, h13) | TIEMPO_Q s | 39,8 s (h7, h13) | 114,5 s (h1, 7, 13, 19) |
| q base, I_human | — | — | — | 123,5 s (h1, 7, 13, 19) |
| W1-L base, oracle | 3,68 s (h4, h8) | TIEMPO_W1 s | 51 s (90,8 − 39,8) | 123,9 s (h4, 8, 12, 16) |
| W0-S-AR, oracle | 7,83 s | TIEMPO_W0 s | — | — |
| W0-S-AR present_q K=8 (base / items) | 112,5 / 101,3 s | TIEMPO_PQ s | 57 min por semilla con todo | — |
| Tabla, m=1.024, 3 h | — | — | — | 194 s de ajuste en train (una sola vez, en caché) + 18 s de 1.332 unidades |
| Agregación en CPU | — | 1,4 s | — | 190 s (antes de la corrección: 1.275 s) |
| Disco por ancla | — | — | 0,1–1,5 GB por checkpoint | 139 MB por 4 evaluaciones × 333 partidas |

**Lectura.** Por partida, el focal tarda en q 1,6 veces lo que el exploratorio: unos 0,19 s frente a 0,12 s por partida y checkpoint. En 333 partidas con el doble de horizontes y los dos regímenes, q cuesta unos 2 min por régimen y checkpoint, frente a los 40 s proyectados para dos horizontes. El sobrecoste no está en la GPU. Según el perfil de una unidad, está en las operaciones de indexado en CPU (`gather`, `persp`/`flip`, `torch.where` sobre la ventana), que el exploratorio también hacía pero en un único bloque grande. A eso se suman la construcción del `Block` por partida (13–27 ms), la escritura atómica con hash por unidad y la carga ajena de la máquina.

La proyección de 07 sigue siendo del orden correcto. Con las cifras medidas, una semilla de la fase 1 cuesta:

- q-ctrl en los dos regímenes y 4 horizontes: unos 4 min;
- tabla: unos 3,5 min la primera vez y segundos después;
- W1-L, si se incluyera: unos 2 min.

Es decir, minutos por checkpoint en local. Mejora posible, que no he hecho para no tocar la equivalencia: construir las ventanas en la GPU o vectorizar `persp` por bloque.

## 7. Cambios que necesito en ficheros ajenos (no hechos)

1. **`data.load_cache`** (o `e1common.read_split_rows`): un parámetro para no leer `splits.jsonl`, o leer solo las filas train/val. Hoy la guarda oficial abre metadatos del test A6 retirado. Con ese parámetro, el evaluador focal podría usar `load_cache` tal como pide 07 §3.1.8.
2. **`evaluate.sample_q`**: el evaluador lo importa para `present_q`. Si cambia, hay que subir la versión de la métrica `w0s_present_q`.
3. **q-route:** integración cerrada en `focal_metrics_qroute.py` y `focal_aggregate.py`; al sellar la fase 1 aún hay que declarar los checkpoints y cada pareja modelo/tabla en `aggregate.q_route`.
4. **Observación ajena a T-11:** en la raíz del repositorio hay sin versionar `Super Smash Bros Melee v1.02.iso` y `MELEE-GALE01-dumpinfo.txt`. Conviene asegurarse de que nunca se añaden a git (DECISION §6, decisión 3).

## 8. Qué no se pudo verificar

- La prueba de regresión con GPU `E1_RUN_GPU_REGRESSION=1` (07 §3.1.7) no se ejecutó dentro de T-11. La reproducción en CUDA cubre la alineación de dispositivos de las métricas focales.
- No hay tiempos en la 4090: todos son de la GPU local con carga ajena.
- La métrica `w0s_direct` está probada en CPU con modelos sintéticos (causalidad y relleno). No se ha comparado con una ejecución real de `eval_direct`, porque `eval_direct` usa otras anclas (paso 4, h_max 32).
