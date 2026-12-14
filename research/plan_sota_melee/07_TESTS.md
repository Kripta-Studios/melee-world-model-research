# 07 · Catálogo de tests automatizados y puertas por capacidad

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y canon como en [00_INDICE](00_INDICE.md) §2, §5 y §6; valores únicos en [00](00_INDICE.md) §6.8. Todo es `pytest`. Los tests del arnés viven en `M/train/tests/` y `M/tests/` (venv de Faynt en WSL, árbol `G/melee-llm-dwm`); los de modelos, datos, supervisor, análisis y registros en `DWM/tests/` (fuente `DWM/` = `W/research/delay_world_model/`; se ejecutan desde la copia de código `$DWM = G/dwm-code`, y los registros se leen de `$DWM_REG`, [04](04_IMPLEMENTACION.md) §2). Los **node id** son literales y relativos al directorio de trabajo indicado en §0.

## 0. Marcadores, entorno y reglas

| Marcador | Requiere | Cuándo |
|---|---|---|
| (ninguno) | solo CPU, sin simulador ni pesos; datos sintéticos | en cada cambio; < 2 min |
| `sim` | melee-brute y sus datos (`MELEE_SIM`, `MSL_DATA_DIR`) | antes de cada campaña |
| `weights` | pesos de Faynt/Phillip y GPU | antes de cada campaña |
| `data` | caché `e1_v1_trval` (solo train y `V_a`; nunca `V_b` antes de STOP-B ni el contenido sellado) | antes de entrenar |
| `slow` | > 5 min | antes de F3a, F5, F6 |
| `dolphin` | Dolphin (WSLg) | solo F5-4 |
| `hist` | réplica histórica de una cifra publicada o de una ronda anterior; **no** valida candidatos nuevos y **no concede permiso de lectura**: cada test `hist` pasa por la misma guarda de acceso que cualquier otro | G-HIST-FARM en F0; G-HIST-REP tras STOP-B |

Los tests con marcador `sim`, `weights` o `slow` cuentan como **lanzamiento propio de la granja**: mientras el barrido siga vivo requieren STOP-0 ([10](10_ROADMAP_AGENTE.md) §0, regla 5).

```bash
source ~/melee-farm/dwm-code/scripts/env.sh     # define $PY, $G, $DWM, $DWM_REG y rutas; MELEE_LLM_LIVE=$G/melee-llm-dwm ([04](04_IMPLEMENTACION.md) §2.3)
cd ~/melee-farm/dwm-code      && $PY -m pytest tests -q -m "not sim and not weights and not data and not slow and not dolphin and not hist"
cd ~/melee-farm/melee-llm-dwm && $PY -m pytest tests/test_neutral2.py train/tests -q -m "not sim and not weights and not slow and not dolphin"
```

Reglas [P]:

1. Un test que usa la granja **nunca** escribe en `G/sweep_1812/` ni en `G/melee-llm/`, ni mata procesos; usa `tmp_path` y semillas del bloque de humo 20008–20015 ([00](00_INDICE.md) §6.5). Única excepción: T-REG-01 vuelve a jugar el bloque histórico 10000–10047.
2. Ningún test abre contenido sellado ni reservado: los tests de sellos y splits leen **metadatos** (inventarios, sha, marcadores de apertura). Ningún test lee filas de `V_b` antes de STOP-B, mide D ∈ {3, 8, 18} sobre datos reales antes de STOP-5 ni recorre el test retirado (tampoco a través de E0).
3. Ninguna aserción lleva un umbral sin definir. Cuando la cifra esperada es una medida propia (no una constante de diseño), el test la compara con una **línea base registrada** en `DWM/registry/baselines/<test>.json` (`$DWM_REG/baselines/`) junto al sha de la traza de entrada; crear o cambiar una línea base es una enmienda fechada.
4. Los tests parametrizados por brazo leen la lista de `DWM_ARMS` (variable de entorno, por defecto los brazos con checkpoint en `DWM/registry/arms.json`, es decir `$DWM_REG/arms.json`; ambos definidos en [04](04_IMPLEMENTACION.md) §5). Así una puerta temprana no depende de modelos que aún no existen: se verifica con fixtures y **se repite al integrar cada brazo**.
5. Un `skip` cuenta como **no superado** para las puertas de §14.

Fixtures comunes (las crea la tarea que implementa el primer test que las usa):

| Fixture | Contenido |
|---|---|
| `FX-SYNTH` | filas sintéticas `rows[f] = f`, mandos = índice de decisión; sin simulador (la crea T-F0-03) |
| `FX-SCRIPTED` | rival determinista `scripted:<nombre>` registrado en `M/train/farm/run.py` (hoy no existe ese tipo, `run.py:32,43-64` [H]) con tres guiones fijos (`M/train/farm/scripted.py`) |
| `FX-TRACE` | traza grabada de 2.000 frames lógicos × 2 partidas (BF, FD) con eventos Slippi, estados, mandos elegidos/enviados/aplicados y su sha en `DWM/registry/baselines/trace_v1.json` |
| `FX-SENTINEL` | política centinela cuya salida es una función conocida de **un** campo del `Game` (p. ej. `x` del rival cuantizada) |
| `FX-TOY` | modelos de juguete: dinámica identidad, dinámica «suma mando», encoder identidad |
| `FX-TAPE` | cinta de aleatoriedad indexada ([04](04_IMPLEMENTACION.md)) con clave fija |

## 1. Cola, demora y `own` — `M/train/tests/test_delay_queue.py`

| ID | Node id | Marc. | Aserción | Fixture |
|---|---|---|---|---|
| T-Q-01 | `train/tests/test_delay_queue.py::test_logical_vs_physical_index` | — | con mando = índice de decisión, en **ambos** caminos (demora de actuación y de observación) y sobre la misma traza: `u_j == a_{j−D−1}` para D ∈ {0, 1, 2, 6, 12, 18}; `u_j == NEUTRAL` para `j ≤ D`; en el arnés de observación el mando **emitido** en el frame físico `t` se aplica en `t+1` y corresponde a la decisión lógica `F = t − D` | FX-SYNTH |
| T-Q-02 | `…::test_own_reads_last_chosen` | — | con `own=1`, el `p0.controller` leído en F es `a_{F−1}`; en `reset`, NEUTRAL | FX-SYNTH |
| T-Q-03 | `…::test_without_own_reads_applied` | — | sin `own`, lee el mando aplicado por el juego | FX-SYNTH |
| T-Q-04 | `…::test_pending_queue_is_D_long` | — | `queued[i, 1:]` antes de insertar tiene forma `[D, 13]` y contiene `(a_{F−D}, …, a_{F−1})`; para D = 0 la cola es vacía y nadie la indexa | FX-SYNTH |
| T-Q-05 | `…::test_reset_clears_queue` | — | tras `fresh`, cola NEUTRAL y caché reiniciada | FX-SYNTH |
| T-Q-06 | `…::test_farm_and_live_bot_agree` | — | `FayntBrain.decide` y `bot_faynt.Bot.act` producen el mismo mando realimentado y aplicado en 1.364 frames × 11 demoras × `own` ∈ {0, 1} × 3 reinicios | FX-SYNTH |
| T-SPEC-01 | `…::test_unknown_spec_option_raises` | — | `faynt:10M-Arena,dealy=2` ⇒ `ValueError` | — |
| T-SPEC-02 | `…::test_dwm_campaign_rejects_shared_brain` | — | en una campaña DWM (`farm.run --dwm`, [04](04_IMPLEMENTACION.md) §2.3), `a.spec == b.spec` ⇒ `ValueError`; **sin** esa opción, `play(a, b)` conserva el comportamiento histórico (cerebro compartido) | — |

## 2. D = 0 — `M/train/tests/test_present_d0.py`

| ID | Node id | Marc. | Aserción | Fixture |
|---|---|---|---|---|
| T-D0-01 | `train/tests/test_present_d0.py::test_present_d0_equals_faynt_own` | `sim`, `weights` | para cada brazo de `DWM_ARMS` (nombres científicos del canon; conversión a spec en [04](04_IMPLEMENTACION.md) §3.3) que **comparte pesos y consumidor con `A0`** (`A`, `E-matched`, `Ea`, `Xp`, `S`, `S-geo`, `L0`, `L2-Z`, `H`; **no** `N2`, alumnos ni `P`), `present:10M-Arena,arm=<spec>,delay=0,own=1` da mandos **idénticos** a `faynt:10M-Arena,delay=0,own=1` en 3 partidas (BF, FD, FoD), `TapeStep`, misma cinta | FX-SCRIPTED, FX-TAPE |
| T-D0-02 | `…::test_own_vs_plain_at_d0_baseline` | `sim`, `weights` | sobre `FX-TRACE`: (a) fracción de frames en que difiere el **mando leído** con y sin `own=1` y (b) fracción en que difiere la **acción elegida** bajo la misma cinta; ambas iguales a la línea base registrada con el sha de la traza | FX-TRACE, FX-TAPE |
| T-D0-03 | `…::test_wm_bypassed_at_d0` | — | con D = 0 la identidad se resuelve **antes** de construir el predictor: una **factoría espía** de predictor registra cero construcciones y cero llamadas a `PresentModel.predict`, y nadie indexa `own_queue[-1]` | FX-TOY |
| T-D0-04 | `…::test_student_identity_at_init_only` | `weights` | un alumno o `P` **recién inicializado** (adaptadores a cero) da logits idénticos a Arena; no se exige identidad tras entrenar | — |

## 3. Paridades — `M/train/tests/test_present_parity.py`, `M/tests/test_present_bot.py`

| ID | Node id | Marc. | Aserción | Fixture |
|---|---|---|---|---|
| T-PAR-01 | `train/tests/test_present_parity.py::test_obs_ring_delivers_copies` | — | `ObsRing.delayed(D)` devuelve las filas empujadas D llamadas antes; son **copias** (mutar el array original después del `push` no cambia lo entregado; hoy `run.py:115-139` reutiliza vistas [H]); `active=False` durante los D primeros frames | FX-SYNTH |
| T-PAR-02 | `…::test_observation_delay_equals_actuation_delay` | `sim`, `weights`, `slow` | `present:…,arm=A,delay=D,own=1` y `faynt:…,delay=D,own=1`: dos niveles — (i) política determinista: entradas y logits iguales; (ii) misma cinta (`TapeStep`): mandos aplicados idénticos frame a frame y mismo `traj_hash`. D ∈ {1, 2, 6, 12}; D = 18 solo con `FX-SYNTH` (sin lectura competitiva). La equivalencia del backend con grafo **no** forma parte de este test (T-RNG-05, puerta opcional G-GRAFO) | FX-SCRIPTED, FX-TAPE |
| T-PAR-03 | `…::test_oracle_parity_reduced` | `sim`, `weights`, `slow` | `E-matched` a D ∈ {6, 12} produce mandos idénticos a un `A0` con **el mismo calentamiento impuesto**; cubierto en detalle por T-PAR-10 | FX-SCRIPTED, FX-TAPE |
| T-PAR-04 | `tests/test_present_bot.py::test_sim_vs_dolphin_inputs_parity` | `dolphin` | sobre un `.slp` de `bot_present` (`arm=A,delay=2`): reproducirlo por el cerebro de la granja **con la misma cinta** da los mismos campos leídos en todos los asientos-frame comparables (número exacto registrado) y los mismos mandos; E28 valida entradas de asiento, no igualdad de acciones estocásticas entre backends | — |
| T-DOL-01 | `tests/test_present_bot.py::test_no_double_delay_in_live_bot` | — | `bot_present` fuerza `cfg["delay"] = 0` en la clase base `bot_faynt.Bot`: con demora de observación D ∈ {1, 2, 6, 12}, el mando elegido tras leer F aterriza exactamente en `F+D+1` (ni antes ni después); con `cfg["delay"] != 0` heredado ⇒ `ValueError` | FX-SYNTH |
| T-PAR-05 | `train/tests/test_present_parity.py::test_checker_counts_and_validates_before_transform` | `sim`, `weights` | `--check` con `present:…,arm=A`: la comparación se hace sobre el estado **parseado original** del frame F frente a los eventos Slippi, **antes** de `own` y de la reconstrucción; `compared == expected_active_seat_frames`, `compared > 0`, `unexpected_differences == 0`; las transformaciones (`own`, presente) se validan en una segunda pasada con su lista blanca de campos alterados | FX-SCRIPTED |
| T-PAR-06 | `…::test_adapter_gamestate_row_roundtrip` | `sim` | `gamestate_to_row` → `present_game` sobre el `GameState` verdadero reproduce los campos que Faynt lee con las tolerancias de la tabla `ADAPTER_TOL` (constante de `M/train/farm/present.py`, [04](04_IMPLEMENTACION.md) §5; 0 en discretos; porcentaje truncado en el adaptador, no en `GameState`, `M/melee_llm/sim/state.py:118` [H]), con **máscaras de paridad declaradas** para OTHER, FoD y asignación de ítems; el `controller` propio sale de `controller_of(last_chosen13)` (igualdad exacta con el camino de `FayntBrain`, sin pasar por la conversión 13↔14) | FX-TRACE |
| T-PAR-07 | `…::test_graph_vs_eager_buttons_and_conditional_stick` | `weights` | logits de botones grafo↔eager con diferencia máxima < 0,05 (la prueba histórica `M/train/tests/test_farm.py::test_graph_step_matches_eager` solo cubre esto [H]) **y** logits de stick iguales con la misma tolerancia **condicionados a la misma categoría de botones forzada** | — |
| T-PAR-08 | `…::test_finished_lane_does_not_reappear` | `sim` | la observación de un carril terminado no reaparece D pasos después: máscara `active_delayed & active_now` y generación de partida | FX-SCRIPTED |
| T-PAR-09 | `…::test_cursor_wrap_1024_keeps_history` | `sim` | cruzar la frontera 1024 del cursor interno no altera el historial entregado (comparación con un anillo de referencia en Python) | FX-SCRIPTED |
| T-PAR-10 | `…::test_e_full_and_e_matched_match_their_references` | `sim`, `weights`, `slow` | `E-full` coincide con `A0` desde el **primer frame válido**; `E-matched` coincide con `A0w` (`A0` con el mismo calentamiento impuesto); ambos con el **parser verdadero** propio, que procesa **todos** los frames | FX-SCRIPTED, FX-TAPE |

## 4. Simulador sombra — `M/train/tests/test_shadow.py` (`sim`)

| ID | Node id | Aserción |
|---|---|---|
| T-SHADOW-01 | `train/tests/test_shadow.py::test_lagged_batch_is_deterministic_replica` | el lote retrasado alimentado con los inputs grabados tiene, D frames después, el mismo **estado nativo** (hash) **y** la misma **observación canónica** que tuvo el principal; incluye cursor, máscaras y `reset_cursor` |
| T-SHADOW-02 | `…::test_shadow_with_real_inputs_matches_truth` | `Es`: `rollout` con mandos reales de ambos ⇒ fila `obs` idéntica byte a byte; `es_mismatch_frames == 0` en 10.000 frames, D ∈ {1, 6, 12} (D = 18 con raíces sintéticas) |
| T-SHADOW-03 | `…::test_rollout_does_not_mutate_lagged` | hash nativo, buffers Python, cursor y vistas de observación del lote retrasado iguales antes y después de `rollout`; incluye carriles terminales y cruce de la frontera 1024 |
| T-SHADOW-04 | `…::test_shadow_reset_on_new_game` | tras `reset(lanes)`, primer `rollout` válido solo cuando el carril lleva ≥ D frames |
| T-SHADOW-05 | `…::test_shadow_memory_budget` | RSS con sombra − sin sombra ≤ 1,0 GB a 48 carriles |
| T-SHADOW-06 | `…::test_copy_matches_from_across_batches` | `copy_matches_from` (`MB/melee_sim/env_batch.py:372-391` [H]) entre dos `EnvBatch` conserva estado nativo **y** observación canónica; tras la copia, avanzar ambos con los mismos mandos da la misma trayectoria 600 frames |

## 5. Causalidad y fugas — `DWM/tests/test_causality.py`, `DWM/tests/test_leaks.py`

| ID | Node id | Aserción | Fixture |
|---|---|---|---|
| T-CAUS-01 | `tests/test_causality.py::test_truth_perturbation_does_not_change_causal_decision` | sobre `FX-TRACE`, sustituir el `OracleBatch` (estado en t y mandos del rival en F+1…t) por ruido deja idénticos el `Game` y los mandos de cada brazo causal de `DWM_ARMS`. Primero con `FX-TOY`; se repite al integrar cada brazo | FX-TRACE, FX-TOY |
| T-CAUS-02 | `…::test_sentinel_detects_known_perturbation` | perturbación de **efecto conocido** en el campo que lee `FX-SENTINEL`, aplicada solo a frames > F: (a) todo `CausalArm` da la misma decisión; (b) `E-matched` da la decisión que la centinela asigna al valor perturbado (control positivo). No se exige que `E` cambie ante cualquier perturbación | FX-SENTINEL |
| T-CAUS-03 | `…::test_interfaces_are_separate_and_non_interfering` | estático: `CausalArm.present(ctx)` no acepta `OracleBatch`; solo `OracleArm` y `Observer` lo aceptan. Dinámico: tras `Observer.observe`, los tensores de `ctx`, los generadores y las cachés de la política tienen el mismo hash; el observador no guarda referencias al entorno | FX-TOY |
| T-LEAK-01 | `tests/test_leaks.py::test_present_game_whitelist` | `present_game` solo copia de `s_F` los campos de la lista blanca; el `controller` del rival en el presente procede de la hipótesis; `lane`, semilla del simulador e identificadores de partida no entran en la entrada numérica del modelo | FX-SYNTH |
| T-LEAK-02 | `…::test_poison_only_unauthorized_future` | se construye primero la cola autorizada `Q_F`; después se envenenan con NaN **solo** el estado y los mandos del rival posteriores a F (las etiquetas y `Q_F` quedan fijas): salida de `sample_windows(oracle=False)` (sin `opp_seq_true`, objetivos limitados a `i ≤ D[b]`) y de `predict` sin NaN e idéntica. Con el predictor de juguete (`FX-TOY`) en F1; se repite al integrar cada modelo real | FX-SYNTH, FX-TOY |
| T-LEAK-03 | `…::test_encoder_ignores_controller_columns` | perturbar las columnas de controlador de ambos jugadores no cambia `enc(x)` en ninguna variante de encoder | FX-SYNTH |
| T-LEAK-04 | `…::test_stats_and_vocab_from_train_only` | `stats`/`vocab` del checkpoint = recalculados solo con train; `train_index_sha` coincide | `data` |
| T-LEAK-05 | `…::test_inverse_head_has_no_direct_controller_path` | (a) gradiente de la salida de la cabeza inversa respecto de las columnas de controlador de la **entrada** exactamente 0; (b) en datos sintéticos con acción independiente del estado, la exactitud queda dentro del intervalo binomial del 99 % de la marginal. (Se retira la regla del encoder aleatorio: un encoder aleatorio conserva información de las consecuencias, 96,78 % [H]) | FX-SYNTH |
| T-LEAK-06 | `…::test_future_labels_do_not_change_inputs` | modificar etiquetas futuras no cambia los tensores de entrada calculados | FX-SYNTH |
| T-LEAK-07 | `…::test_source_norm_independent_of_future_targets` | la salida del encoder de origen para una ventana no cambia al sustituir las ventanas **futuras** del mismo batch (sin BatchNorm compartida entre origen y objetivos) | FX-SYNTH |
| T-LEAK-08 | `…::test_telemetry_rate_does_not_change_decisions_or_weights` | cambiar la tasa de telemetría (0, 1/16, 1) deja idénticos mandos, cinta consumida y pesos tras 20 pasos | FX-TOY, FX-TAPE |

## 6. Datos y alineación — `DWM/tests/test_data.py`

| ID | Node id | Marc. | Aserción |
|---|---|---|---|
| T-ALIGN-01 | `tests/test_data.py::test_jump_edge_alignment_filters` | `data` | reproduce los **filtros exactos** del análisis de salto de E0 (mismo condicionamiento de estado) sobre (a) una fixture sintética con resultado conocido y (b) el **subconjunto permitido** de E0 (180 partidas de train + 10 de `V_a`), con línea base **propia** registrada. La cifra original (32.616/33.186, `W/evidence/E0/E0_DATA_REPORT.md:69-74`) se conserva como antecedente y no se reproduce: E0 contiene 14 partidas de `V_b` y 84 del test retirado, que el test no recorre (guarda de acceso) |
| T-ALIGN-02 | `…::test_window_alignment` | — | con `FX-SYNTH`: `own_queue == [F+1..F+D]`, `targets[i] == F+i`, mando objetivo `u_{F+D+1}`, formas `[D, 14]`, `history_mask`, `queue_mask` y `D[B]` correctos para lotes multidemora; coincide con `M/train/own/data.py:windows` para D ∈ {0, 2, 12} |
| T-ALIGN-03 | `…::test_state_horizon_is_D_not_D_plus_1` | — | el objetivo de estado final es `rows[F+D]`; `sample_chains` se recorta a los D primeros mandos |
| T-DATA-01 | `…::test_splits_disjoint_by_metadata` | `data` | intersección vacía de sha1 entre train, val y los **inventarios** (solo metadatos) del test retirado y de la cohorte independiente; sin sha1 repetidos |
| T-DATA-02 | `…::test_load_cache_rejects_test_without_flag` | — | `load_cache` sin `allow_test` rechaza partidas de test; ningún módulo de `dwm/` pasa `allow_test` (inspección estática) |
| T-DATA-03 | `…::test_anchor_margins` | — | ninguna ancla a < 120 frames de los extremos ni con `F + 19 ≥ T`; las anclas de evaluación son las de [03](03_DATOS.md) §4.4 (`default_rng(20261212)` sobre partidas ordenadas por sha; `V_a`-128 = primeras 128 partidas de `V_a` por sha, 16 anclas por partida) y son idénticas en dos ejecuciones |
| T-DATA-04 | `…::test_simlog_rejects_reserved_rivals` | — | `simlog` lanza si la spec del rival figura como `reserved` en `rivals.json` |
| T-DATA-05 | `…::test_simlog_schema_and_application_frame` | `sim` | un fragmento de SIM-TRAJ tiene el esquema de [03](03_DATOS.md) (`chosen13`, `chosen14`, `sent_raw`, `applied_raw`, `applied14`, `decision_id`, `application_frame`, `available_mask`…). Para cada emisión física `t` con aplicación observada, `applied_raw[t+1] == sent_raw[t]` y `applied14[t+1] == decode_raw(sent_raw[t])`. La relación entre `chosen13[F]` y `sent_raw[F+D]` se contrasta con **el mismo recorrido de generación del mando físico que usa el bot**. Se verifican `reset`, máscaras, decisiones sin aplicación por terminación (incluido el **último frame** de la partida, registrado por la etapa posterior al paso) y mandos elegidos no disponibles del rival remoto |
| T-DATA-08 | `…::test_second_perspective_rebuilds_own_queue` | `sim` | la perspectiva del segundo jugador solo se emite como muestra causal con su cola reconstruida a **su** demora real |
| T-DATA-09 | `…::test_nc33_plus_items_to_nc61` | `data` | la transformación NC33 + sidecar de proyectiles → NC61 coincide con `E1/data.py` en 1.000 ventanas; correspondencia del sidecar por sha de partida, longitud, comienzo y escenario |
| T-DATA-10 | `…::test_faynt_inputs_parity_by_field` | `data`, `sim` | las entradas de Faynt generadas por `dwm/data/faynt_inputs.py` desde los NPZ originales de train (rutas `D:/melee-data\…` traducidas respecto de `E0_DATA`) se comparan con las del parser real sobre `FX-TRACE`: la ficha por campo clasifica cada uno como **reproducible** (igualdad exacta), **aproximado** (tolerancia declarada) o **ausente**; FoD (plataformas `(0,0)` en la caché, `E1/adapter_faynt.py:466`) e identidad de proyectiles se informan aparte; una aproximación nunca se certifica como identidad mediante el *roundtrip* del propio adaptador |

## 7. Banco contrafactual y explotación — `DWM/tests/test_bank.py`, `DWM/tests/test_cross.py`

| ID | Node id | Marc. | Aserción |
|---|---|---|---|
| T-DATA-06 | `tests/test_bank.py::test_bank_families_are_crossed` | — | cada familia tiene 2 estados × 2 secuencias con **exactamente** el mismo multiconjunto de mandos (sin excepción), etiquetas que **se invierten** al cambiar de estado, todas sus raíces y ramas en la misma partición **por partida de origen**, y el orden de presentación de estados y secuencias aleatorizado (la posición no predice la etiqueta: frecuencia de «A primero» dentro del intervalo binomial del 99 % de 0,5) |
| T-DATA-07 | `…::test_bank_exact_replay` | `sim` | repetir una rama desde su raíz da el mismo hash final; en la modalidad reactiva, también el mismo estado interno y RNG de la política rival |
| T-BANK-01 | `…::test_cross_inverts_physical_oracle_preference` | `sim` | en las cuatro combinaciones de cada familia, el oráculo físico (`Es`) prefiere A en el estado 1 y B en el estado 2: signo de la interacción correcto en el 100 %; ninguna rama con L = 18 antes de STOP-5 |
| T-BANK-02 | `…::test_shortcut_controls_at_chance` | — | los controles **marginales** (solo estado, solo acciones, persistencia, etiquetas barajadas, posición de presentación) quedan dentro del intervalo binomial del 99 % de 0,5 en el banco balanceado. Los controles **conjuntos** estado + acción pueden aprender interacciones: se informan como competidores y no se les exige azar |
| T-MODEL-12 | `…::test_bank_evaluator_on_synthetic` | — | en datos sintéticos donde la interacción estado × orden determina el resultado, el evaluador da 100 % a la dinámica verdadera (`FX-TOY`) y azar al control de mandos barajados; un empate de predicción puntúa 0,5; los IC se agrupan por partida de origen |
| T-CROSS-01 | `tests/test_cross.py::test_cache_cross_true_true_equals_e_matched` | `sim`, `weights` | en el cruce 2×2 (presente × historia de la caché de Faynt), la celda verdadero/verdadero reproduce los mandos de `E-matched`; la celda predicho/predicha reproduce los del brazo completo |
| T-EXP-01 | `…::test_cross_optimism_zero_under_identical_alternatives` | — | con tres predictores **idénticos** (misma semilla) y las mismas alternativas, el exceso de optimismo cruzado `D_i` es exactamente 0; con uno perturbado, `D_i` tiene el signo esperado |

## 8. Modelos — `DWM/tests/test_models.py`, `DWM/tests/test_students.py`, `DWM/tests/test_gym.py`

| ID | Node id | Marc. | Aserción |
|---|---|---|---|
| T-MODEL-01 | `tests/test_models.py::test_shapes_and_budget_report` | — | formas de [04](04_IMPLEMENTACION.md); `latent_dim` (solo el residuo aprendido: `S` = 0, `H*` = 64, `L2-Z` = 128) y `rep_dim` declarados por checkpoint; `budget.json` por módulo (encoder, dinámica, cabezas, adaptadores; entrenables y congelados) **calculado por construcción real**; dinámica + cabezas de `S`, `H`, `L2-Z`, `H-RND` dentro de ±10 % entre sí |
| T-MODEL-02 | `…::test_copy_path_identity` | — | con la vía de copia **inicializada explícitamente** (α = 5, residuo continuo cero), las cabezas discretas devuelven el valor anterior también en caso de empate de logits y los continuos residuo 0 |
| T-MODEL-03 | `…::test_sparse_loss_ignores_omitted_steps` | — | en `sparse`, con despliegue autorregresivo **predicho** (sin *teacher forcing*) y las etiquetas de eventos admitidas construidas y congeladas antes de la perturbación: la pérdida directa de los pasos ∉ {1, 2, 4, 6, 12} es 0 (también las auxiliares) y modificar solo sus etiquetas deja **idéntica** la actualización de pesos; en `dense12`: ningún término de pérdida ni métrica de selección con paso > 12 |
| T-MODEL-04 | `…::test_streaming_equals_batched` | — | `predict` en streaming y en lote: mismos argmax discretos y `|Δ| ≤ 1e-4`; incluye secuencias de 17, 257 y 600 frames, expulsión de caché, `reset` e historias con *padding* |
| T-MODEL-05 | `…::test_rollout_uses_own_queue` | — | barajar la cola propia cambia la predicción |
| T-MODEL-06 | `…::test_l0_anchor_and_buffer` | — | `L0` usa ancla `r = (−D) mod 4`, dispone de hasta 19 frames observados, alinea `tacts` (`nb + n_future − 1` bloques, `E1/models.py:709-722`) y nunca consume mandos posteriores a `F+D` |
| T-MODEL-07 | `…::test_regularizers_and_targets` | — | el objetivo EMA no recibe gradiente; stop-gradient, EMA y regularizador son **opciones independientes**; VICReg con sus pesos de config; SIGReg da 1,09178 en el caso de `W/evidence/A3/checks/sigreg_checks_result.json` |
| T-MODEL-08 | `…::test_probe_reproduces_round2_table` | `hist` | **réplica histórica** (W1-L s1 11,96 ± 1 pp; aleatorio de arquitectura antigua 96,78 ± 1 pp sobre las 128 partidas val de R-PAR). El test **no lee filas**: compara los agregados de `$DWM_REG/baselines/rpar_hist_by_sha.json`, producidos por la pasada única de `V_b` (T-F2-09b); sin ese fichero falla con «requiere STOP-B». No valida encoders nuevos |
| T-MODEL-09 | `…::test_small_gru_reproduces_round2_table` | `hist` | **réplica histórica** de la GRU-128 de la ronda 2 a D = 6 y D = 12 (60,74 / 43,60 % ± 1,5 pp; persistencia ± 0,1 pp), leída del mismo fichero de agregados. La cifra de D = 18 (32,57 %) **se cita de su informe y no se remide** antes de STOP-5; después se añade a los agregados en la apertura de `D_HELD` |
| T-MODEL-10 | `…::test_checkpoint_load_guards` | — | `PresentModel.load` falla si falta `vocab`, `stats`, `latent_dim` o si el sha no coincide con el manifiesto de `$DWM_REG/frozen/` indicado bajo `--frozen` |
| T-MODEL-13 | `…::test_d_conditioning_is_continuous` | — | ningún módulo usa un embedding discreto por demora ni una cabeza por horizonte: la salida para D = 3 es función continua de D (misma red, entrada escalar) |
| T-MODEL-14 | `…::test_control_normalised_exactly_once` | — | la normalización de mandos (`ctrl14` → entrada del modelo) se aplica **una sola vez**, dentro de `PresentModel`: pasar un mando ya normalizado ⇒ error de esquema; streaming, lote y granja entregan el mismo tensor crudo para la misma traza |
| T-GEO-01a | `…::test_mirror_transform_is_involution` | — | aplicar dos veces la transformación geo-R (posiciones, velocidades horizontales, *facing*, ambos sticks, proyectiles y geometría del escenario; ejes centrados con cambio de signo, ejes normalizados a [0, 1] con `1 − x`) recupera los campos originales: igualdad en discretos y `|Δ| ≤ 1e-5` en continuos. No se exige equivariancia a una red sin esa restricción |
| T-GEO-01b | `train/tests/test_shadow.py::test_mirror_physics_by_stage` (M) | `sim` | correspondencia **física** de prefijos y transiciones reflejados en SIM, por escenario y condición; el resultado (dónde vale) se escribe en `$DWM_REG/baselines/geo01b.json` y el aumento de datos por reflexión queda desactivado donde falla |
| T-MODEL-15 | `…::test_l2z_has_no_structured_path` | — | en `L2-Z`, `ŷ₀ = decode(z_F)`: perturbar los campos estructurados observados en F **después** de calcular `z_F` no cambia ninguna salida de la transición latente (solo puede cambiar lo que el adaptador común copia de su lista blanca tras la predicción) |
| T-QLIM-01 | `…::test_qlim_chain_length_and_persistence` | — | `rival.chain(D)`: D = 0 ⇒ cadena vacía sin llamar a q; 1 ≤ D ≤ 12 ⇒ `sample_chains(D = D − 1)` y longitud D; D = 18 ⇒ `sample_chains(D = 11)` y los pasos 13…18 repiten el último mando (`repeat_last_to_length`); nunca se pide `L > 12` (`QSeqDecoder.sample` lo rechaza, `E1/models.py:530`) |
| T-MODEL-11 | `tests/test_students.py::test_student_load_preserves_arena_contract` | `weights` | alumno recién creado ≡ Faynt-Arena (logits) |
| T-CQ-01 | `…::test_cq_full_and_wm_same_causal_fields` | — | `CQ-full` y el WM reciben **exactamente** los mismos campos causales y máscaras (comparación de los inventarios declarados y de los tensores de un lote) |
| T-GYM-01 | `tests/test_gym.py::test_gym_reports_abs_and_rel_and_no_aggregate` | — | (a) sobre una fixture: el informe del gimnasio contiene sensibilidad **absoluta y relativa** por campo, los cinco ejes por separado y una entrada por distribución (`replays`, `simtraj`, `bank`) con estado `done` o `pending`; no existe ningún campo de puntuación agregada. (b) Si `DWM_GYM_JSON` está definida (cierre de G-ENCODER en T-F2-06), valida ese fichero y exige las **tres** distribuciones en `done` |
| T-PERM-01 | `…::test_perm_obs_reproducible` | — | M-PERM-obs sobre una fixture con un campo persistente y otro rápido devuelve las permanencias analíticas conocidas para Δ ∈ {1, 2, 4, 8, 16}, el signo de la métrica es «sonda aleatoria − sonda JEPA» y el resultado es idéntico en dos ejecuciones |
| T-PROBE-01 | `…::test_probe_evaluator_on_synthetic` | — | el evaluador de sondas recupera la exactitud conocida de unas codificaciones sintéticas; la selección `V_a`-128 es determinista y disjunta de `V_b` (metadatos) |

## 9. Supervisor, RNG y registros — `DWM/tests/test_supervisor.py`, `M/train/tests/test_rng_tape.py`, `DWM/tests/test_registry.py`

| ID | Node id | Marc. | Aserción |
|---|---|---|---|
| T-SUP-01 | `tests/test_supervisor.py::test_cell_needs_exact_distinct_seeds` | — | 49 filas con la misma semilla ⇒ incompleta |
| T-SUP-02 | `…::test_cell_checks_specs_stage_port` | — | spec, escenario o puerto incoherentes ⇒ inválida |
| T-SUP-03 | `…::test_malformed_line_invalidates` | — | línea JSON rota ⇒ celda inválida |
| T-SUP-04 | `…::test_failed_twice_marks_campaign_incomplete` | — | estado `FAILED`, salida ≠ 0, nunca «cola completa»; los intentos fallidos se conservan en el registro de intentos |
| T-SUP-05 | `…::test_d0_cells_have_own1` | — | toda celda nueva a D = 0 lleva `delay=0,own=1`, salvo las de F0a declaradas `own=0` |
| T-SUP-06 | `…::test_seed_ranges_enforced` | — | los rangos de [00](00_INDICE.md) §6.5 (incluido 31000–31431) se respetan; sin solapes |
| T-SUP-07 | `…::test_collect_excludes_partial_and_writes_last` | — | `collect` omite incompletas e incluye la última completada |
| T-SUP-08 | `…::test_cell_id_is_sha_of_canonical_contract` | — | `cell_id = sha256(JSON canónico del contrato completo)`; cambia con `code_rev`, pesos, semilla, orientación, hash del rival o configuración de RNG |
| T-SUP-09 | `…::test_supervisor_never_touches_foreign_dirs` | — | `root` bajo `sweep_1812` o `melee-llm` ⇒ error; solo señala PID con su `cell_dir` |
| T-SUP-10 | `…::test_status_hides_scores` | — | `status` no imprime resultados de celdas en curso |
| T-RNG-02 | `…::test_group_sizes_match_block_mode` | — | todos los brazos de una campaña tienen el tamaño de grupo que declara su modo: B48 (48 asientos), B96p (48 por orientación), `simtraj24` / `simtraj12` (24 / 12 partidas por demora y rival, `games == lanes`, seis escenarios y dos puertos balanceados; solo recogida) o `hist_e41` (64 partidas / 32 carriles, solo en la réplica histórica) |
| T-RES-01 | `…::test_reserved_resources_need_opening_line` | — | campaña con rival reservado (identificado por **sha del modelo**, no solo por nombre) o bloques 35000+/36000+/37000+/40000+/42000+ sin la línea de apertura correspondiente en `access_log.jsonl` ⇒ error antes de lanzar |
| T-RES-02 | `tests/test_registry.py::test_access_guard_blocks_reads_before_stop` | — | `dwm.registry.access.require` actúa **antes de cargar filas**: `load_split("val_b")`, `load_split("rpar_val")`, cualquier evaluación con D ∈ {3, 8, 18} sobre datos reales y la lectura de E0 fuera de su subconjunto permitido lanzan `AccessDenied` sin abrir ningún fichero de datos (espía de `open`/`np.load`) mientras falte la línea de STOP-B o STOP-5; con la línea presente, cada lectura añade su entrada a `access_log.jsonl`. `access check --expect-denied STOP-n` devuelve 0 solo ante la denegación esperada |
| T-CAMP-01 | `tests/test_supervisor.py::test_camp_script_stops_on_first_failure` | — | `scripts/camp.sh` con un supervisor de juguete: un `sha256sum -c` fallido, una puerta no registrada o un estado `failed` terminan el script con código ≠ 0 **sin ejecutar ningún paso posterior**; `--prepare` sobre un contrato sellado no lo regenera y falla si el contenido difiere; el contrato vive en `$DWM_EXP/ID/` |
| T-RNG-01 | `train/tests/test_rng_tape.py::test_tape_controls_policy_stream` | `weights` | misma clave de cinta ⇒ mismas cintas y mismos mandos; clave distinta ⇒ cintas distintas y fracción de mandos distintos > 0 sobre 2.000 frames (no se exige que cada mando difiera) |
| T-RNG-03 | `…::test_rival_stream_unchanged_by_observers` | `weights` | la aleatoriedad del rival es idéntica al activar telemetría, q o un observador adicional |
| T-RNG-04 | `…::test_lane_permutation_invariance` | `weights` | reordenar carriles y deshacer la permutación conserva las decisiones con cinta indexada |
| T-RNG-05 | `…::test_graph_backend_distributional_equivalence` | `sim`, `weights`, `slow` | (puerta **opcional** G-GRAFO; su fallo no bloquea la cinta) el backend con grafo se compara con `TapeStep` sobre **entradas fijas**: logits condicionados dentro de la tolerancia de T-PAR-07 y frecuencias de mando por cabeza en ≥ 200.000 decisiones dentro de los **márgenes de equivalencia** registrados en `DWM/registry/baselines/rng05.json` antes de medir (dos pruebas unilaterales). Un χ² no significativo **no** demuestra equivalencia |
| T-RIV-01 | `tests/test_registry.py::test_rivals_registry_delay` | `weights` | `rivals.json` coincide con la demora leída del agente (`gm`, `plat`, `fox_d18_*`) mediante el *handshake* ampliado de `RemoteBrain` |
| T-HELD-01 | `…::test_no_held_delays_in_reports_before_stop5` | — | ningún JSON de informe bajo `DWM/experiments/{F1,F2,F3a,F3b,F4*}` contiene resultados para D ∈ {3, 8, 18} (única excepción: los marcados `synthetic`; la etiqueta `hist` **no** exime) mientras `access_log.jsonl` no tenga la línea de STOP-5 |
| T-SEAL-01 | `…::test_second_tree_cannot_bypass_seal` | — | **antes** de importar y usar E1 se comprueba que `os.path.realpath` de `e1common.__file__` coincide con la autoridad `W/pilot/e1`; una segunda copia del árbol provoca un **error de arranque** (no resuelve nada automáticamente). La comprobación de sellos usa exclusivamente metadatos y, para las pruebas negativas, una autoridad de juguete en `tmp_path` |
| T-REG-03 | `…::test_frozen_models_unchanged` | — | sha de cada checkpoint usado en F3b, F5 y F6 = el del manifiesto de su fase (`frozen/candidates_stopB.sha256`, `frozen/f3b_students.sha256`, `frozen/core_stop5.sha256`, `frozen/replicas_<exp>.sha256`); `frozen write` se niega a sobrescribir un manifiesto existente |

## 10. Estadística — `DWM/tests/test_analysis.py`, `DWM/tests/test_power.py`

| ID | Node id | Aserción |
|---|---|---|
| T-SCORE-01 | `tests/test_analysis.py::test_score_with_draws_and_orientation` | `score == (W + 0,5·empates)/N`; al normalizar BA se invierten bot/rival, porcentajes y telemetría, **se conserva la orientación original** (`orientation` AB/BA) y se guarda aparte el puerto efectivo del bot (`bot_port`); Wilson solo sobre W/N binario |
| T-STAT-01 | `…::test_pairing_by_key_not_order` | barajar filas no cambia nada; el emparejamiento usa `pair_id = f"{pair_group}:{block}:{seed}"` y conserva escenario, puerto y rival; `A0` (`delay_D = 0`) se empareja con `A(D)` por `design_D` |
| T-STAT-02 | `…::test_rao_wu_unbiased` | reutiliza `W/pilot/e3/tests` vía el adaptador de esquema DWM |
| T-STAT-03 | `…::test_paired_bootstrap_coverage` | cobertura 93–97 % en 2.000 réplicas nulas con empates, correlación entre orientaciones de puerto (positiva y **negativa**), y estructura jerárquica semilla de entrenamiento → partida |
| T-STAT-04 | `…::test_joint_power_coprimary` | la potencia **conjunta** de H1 (score y margen coprimarios) calculada por simulación coincide con la del prerregistro (± 0,02). En F0 usa el prerregistro sintético de referencia (`tests/fixtures/prereg_f6_ref.json`); en T-F6-01 se repite con `DWM_PREREG` = el definitivo |
| T-STAT-05 | `…::test_confirmatory_floor_cells_are_retained` | una celda confirmatoria con control en el suelo **permanece** en el estimador; la saturación se informa como diagnóstico |
| T-STAT-06 | `…::test_per_game_and_per_trajectory_estimates` | el informe contiene el estimador por partida (**primario**, también en Dolphin) y la sensibilidad por trayectoria única, con la huella completa |
| T-STAT-07 | `…::test_no_decision_constants_in_code` | `analyze.py` no contiene umbrales; vienen de `prereg.json` |
| T-STAT-08 | `…::test_missing_stratum_never_rejects` | estrato ausente ⇒ `p = None` |
| T-STAT-09 | `…::test_h_sequence_false_positive_rate` | el procedimiento conjunto (0,025 unilateral para la secuencia H1 → H3 → H4 → H5; 0,025 con Holm para la familia de representación) se simula con **≥ 4.000 simulaciones por escenario**: nula global, **nulas parciales** (solo algunas hipótesis verdaderas) y la **frontera de no inferioridad** de H2z (efecto verdadero −5 pp). Se publica la estimación del error familiar con su intervalo Monte Carlo y el test falla solo si el **límite inferior unilateral del 95 %** supera 0,05. Además se verifica analíticamente el reparto de α (0,025 + 0,025 = 0,05) |
| T-STAT-10 | `…::test_four_verdicts` | veredictos asignados **en el orden** de [00](00_INDICE.md) §6.4: equivalencia (IC95 ⊂ [−5, +5] pp) → superioridad → inferioridad → inconcluso; un IC de [+1, +3] pp da «equivalencia» y deja constancia aparte de la dirección; un intervalo degenerado por saturación no acredita equivalencia («información insuficiente»); un empate puntual nunca produce «refutada» |
| T-STAT-11 | `…::test_fallback_games_kept` | las partidas terminadas con *fallback* causal se conservan en el análisis del sistema desplegado; la tasa de fallo va a la puerta de fiabilidad separada |
| T-POW-01 | `tests/test_power.py::test_power_sim_reproduces_binary_case` | la simulación de potencia da 0,80 ± 0,03 para 393 partidas por brazo, 10 pp alrededor del 50 %, binario independiente, bilateral al 5 % |

## 11. Determinismo, latencia y regresión

| ID | Node id | Marc. | Aserción |
|---|---|---|---|
| T-DET-01 | `tests/test_determinism.py::test_training_deterministic_cpu` (DWM) | — | dos entrenamientos de 20 pasos en CPU con la misma semilla dan pesos idénticos |
| T-DET-02 | `train/tests/test_regression.py::test_farm_eager_single_process_repeatable` | `sim`, `weights` | dos ejecuciones de 2 partidas, eager, 1 proceso, misma cinta: mismo `traj_hash` |
| T-DET-03 | `…::test_farm_graph_noise_reference` | `slow` | con grafo no se exige igualdad; se registra como línea base la variación de score entre dos repeticiones de un B48 (medición del ruido, separada de la igualdad determinista de T-DET-02) |
| T-LAT-01 | `tests/test_latency.py::test_predictor_latency_p99` (DWM) | — | **predictor + adaptador** de `S`/`H`/`L2-Z` a D = 12, lote 1, CPU 2 hilos: p99 ≤ 10 ms en 10.000 repeticiones; encoder, dinámica y adaptador desglosados; la política se mide y se informa aparte. Si `loadavg > 2`, resultado **`NO_EVALUABLE`** (skip con indicador de carga registrado; G-TIEMPO-REAL no pasa, lo que bloquea una afirmación de tiempo real pero no las partidas de SIM) |
| T-LAT-02 | `…::test_incremental_encoder_equals_sliding_window` (DWM) | — | el encoder incremental ≡ el de ventana deslizante **incluidos** el desplazamiento de `tpos` y la expulsión de claves antiguas; si no puede serlo, el test documenta que la caché incremental no se usa |
| T-REG-01 | `train/tests/test_regression.py::test_reproduce_mateo_p0` | `sim`, `weights`, `slow`, `hist` | `faynt:10M-Arena/YOSHI` vs `phillip:fox_d18_vs_yoshi_v3/FOX`, semillas 10000–10047 (único uso permitido de ese bloque histórico): 11 victorias, margen −1,3125 |
| T-REG-02 | `tests/test_neutral2.py::test_neutral2_gate_counts_on_fixed_trace` | `weights` | sobre `FX-TRACE`, el selector del árbol parcheado activa greedy **en los mismos frames** que el selector del árbol base (`G/melee-llm-base`, ejecutado en un subproceso); el recuento se guarda como línea base |
| T-REG-04 | `train/tests/test_regression.py::test_default_paths_canonical_identical` | `sim`, `weights` | sin opciones nuevas, la **representación canónica** de `results.jsonl` (sin `time.time()` ni telemetría añadida, ordenada por semilla) de un B48 de referencia es idéntica entre el árbol base (`G/melee-llm-base`) y el árbol parcheado (`G/melee-llm-dwm`) |
| T-N2-01 | `tests/test_neutral2.py::test_neutral2_select_boundaries` | — | test **nuevo** (no existe en el fork; el test real relacionado es `test_neutral2_gate_changes_only_eligible_low_confidence_disagreements`, `M/tests/test_neutral2.py:23`, que debe seguir en verde): exactamente 2,0 nats, valores no finitos y contexto no elegible |
| T-N2-02 | `tests/test_neutral2.py::test_neutral2_requires_T1` | — | `neutral2` con `temperature != 1` ⇒ `ValueError` |

## 12. RL — `M/train/tests/test_learner_critic.py` (solo F4f)

| ID | Node id | Aserción |
|---|---|---|
| T-RL-01 | `train/tests/test_learner_critic.py::test_critic_reads_applied_controller_synthetic` | contraejemplo sintético **completamente especificado**: acción `a ~ Bernoulli(σ(θ))` con θ = 0 (p = 0,5), recompensa `r = a_aplicada`, un paso, demora D ∈ {1, 2, 4, 12}. Con una línea base **independiente de la acción** (b = 0,5; `--critic-ctrl applied`, el crítico no ve la acción elegida todavía no aplicada) el gradiente esperado del logit es `E[(r − b)(a − p)] = 0,25` (se exige 0,25 ± 0,02 con 200.000 muestras); con una línea base que **observa la acción** (`chosen`: b = a) la ventaja es 0 y el gradiente se anula. No se exige esa magnitud al PPO completo |
| T-RL-02 | `…::test_buffers_keep_both_controllers` | el mando aplicado y el elegido se conservan en construcción de columnas, historia inicial, copia entre *rollouts*, cálculo de valores, *bootstrap* final, reset/terminal y desplazamiento de ventajas |
| T-RL-03 | `…::test_shift_credit_by_delay` | `learner.shift` asigna a la acción de F la ventaja de `F+D` y respeta `done` |
| T-RL-04 | `…::test_actor_learner_logp_agree` | `|Δ logp|` actor–aprendiz ≤ 1e-5 |
| T-RL-05 | `…::test_reference_policy_with_independent_cache` | la política de referencia da los mismos logits con una caché reconstruida de forma independiente sobre las mismas observaciones (hoy reutiliza *snapshots* de la caché del actor, `rl.py:292-304` [H]) |

## 13. Entorno y cumplimiento — `DWM/tests/test_env.py`

| ID | Node id | Aserción |
|---|---|---|
| T-ISO-01 | `tests/test_env.py::test_no_writes_outside_dwm_trees` | `LIVE` resuelve a `G/melee-llm-dwm`; ninguna ruta de salida configurada (datos, logs, ejecuciones, caché de Phillip por lotes) cae bajo `G/melee-llm/` ni `G/sweep_1812/`; una ejecución de humo en `tmp_path` no cambia el `mtime` de esos árboles |
| T-ISO-02 | `…::test_remote_subprocess_imports_dwm_tree` | con `DWM_EXTRA_PYTHONPATH` definido, el subproceso de `farm/remote.py` importa `farm.common` desde `G/melee-llm-dwm` (se comprueba `farm.common.__file__`) y su `LIVE` vale `G/melee-llm-dwm`; sin la variable, el `PYTHONPATH` del subproceso es el histórico |
| T-ENV-01 | `…::test_no_anthropic_key_or_sdk` | informa **solo presencia o ausencia** (nunca el valor) de `ANTHROPIC_API_KEY`; falla si está presente o si `anthropic`, `@anthropic-ai/sdk` o `@ai-sdk/anthropic` aparecen en imports, `requirements*.txt`, `pyproject.toml` o `package.json` de `DWM/` y `M/` |
| T-WATCH-01 | `…::test_pusht_watcher_is_read_only` | el vigilante de Push-T ([11](11_LECCIONES_JEPA_PUSHT.md) §6) abre los ficheros en modo lectura, escribe **un único fichero**, `DWM/registry/pusht_watch.jsonl` (`$DWM_REG/pusht_watch.jsonl`), y no crea, modifica ni bloquea nada bajo `J/` (comprobado sobre una copia de juguete con permisos de solo lectura) |
| T-LAUNCH-01 | `…::test_launch_bg_survives_session_and_rejects_duplicate` | `scripts/launch_bg.sh EXP JOBS` con un supervisor de juguete en `tmp_path`: el proceso sigue vivo tras cerrar la sesión que lo lanzó (`setsid`), escribe `supervisor.pid` y `supervisor.log`, y un segundo lanzamiento del mismo `EXP` termina con código distinto de 0 sin crear otro proceso |
| T-SYNC-01 | `…::test_sync_excludes_are_anchored` | `sync_wsl.sh` sobre un árbol de juguete en `tmp_path`: el destino contiene `dwm/registry/access.py` y **no** contiene `registry/` ni `experiments/` de la raíz (exclusiones ancladas `--exclude=/registry/ --exclude=/experiments/`); ambos destinos se validan con `realpath` antes de cualquier `rsync --delete` y un destino con artefactos aborta |
| T-ISO-03 | `…::test_phillip_conversion_is_offline` | con `UV_OFFLINE=1` y `FARM_PHILLIP_BATCHED` en `tmp_path`, la conversión ONNX de `farm/phillip.py` no intenta ninguna descarga: si faltan dependencias locales termina con un error que remite a STOP-12; `phillip.py` importa `os` y respeta el override de la caché |
| T-FX-01 | `train/tests/test_fixtures.py::test_scripted_rival_is_deterministic` (M; `sim`) | el rival `scripted:<nombre>` produce el mismo `traj_hash` en dos ejecuciones de la misma partida |
| T-FX-02 | `tests/test_fixtures.py::test_fixture_baselines_have_sha` (DWM) | toda fixture grabada (`FX-TRACE`, `FX-TAPE`) tiene su sha y su fecha en `registry/baselines/`, y el sha del árbol base (`m_base_tree.json`) está registrado |

## 14. Puertas por capacidad

Cada puerta es un conjunto de tests y **un comando literal**. Se ejecuta y registra con `cd "$DWM" && $PY -m dwm.registry.gates run G-X`, que lanza exactamente el comando de la tabla y añade una línea a `DWM/registry/test_gates.jsonl` (`gate`, fecha, `code_rev`, comando, resumen de pytest, `DWM_ARMS`). `DWM=~/melee-farm/dwm-code` y `MD=~/melee-farm/melee-llm-dwm` los exporta `env.sh` ([04](04_IMPLEMENTACION.md) §2.3); todos los comandos van tras `source ~/melee-farm/dwm-code/scripts/env.sh`. Una puerta **base** ejecuta los tests que existen en el momento en que se cierra (los crea la tarea que implementa cada capacidad); la puerta completa se ejecuta cuando existen todas sus dependencias ([10](10_ROADMAP_AGENTE.md) §0.2).

| Puerta | Tests | Comando |
|---|---|---|
| **G-ARNES-BASE** (T-F0-09) | T-Q-01…06, T-SPEC-01/02, T-D0-01 (brazo `A`), T-D0-02/03, T-PAR-01/02/05/07/08/09, T-N2-01/02, T-REG-02, T-ISO-01/02/03, T-ENV-01, T-SYNC-01, T-LAUNCH-01 | `cd $MD && DWM_ARMS=A $PY -m pytest train/tests/test_delay_queue.py train/tests/test_present_d0.py train/tests/test_present_parity.py tests/test_neutral2.py -q -k "not oracle and not e_full and not student and not adapter_gamestate" && cd $DWM && $PY -m pytest tests/test_env.py -q -k "not watcher"` |
| **G-ARNES** (T-F0-10) | las de G-ARNES-BASE + T-PAR-06 | `cd $MD && DWM_ARMS=A $PY -m pytest train/tests/test_delay_queue.py train/tests/test_present_d0.py train/tests/test_present_parity.py tests/test_neutral2.py -q -k "not oracle and not e_full and not student" && cd $DWM && $PY -m pytest tests/test_env.py -q -k "not watcher"` |
| **G-ORACULOS** | T-PAR-03, T-PAR-10, T-CAUS-01/02/03, T-LEAK-01, T-LEAK-08 | `cd $MD && $PY -m pytest train/tests/test_present_parity.py -q -k "oracle or e_full" && cd $DWM && $PY -m pytest tests/test_causality.py tests/test_leaks.py -q -k "truth_perturbation or sentinel or interfaces or whitelist or telemetry_rate"` |
| **G-SOMBRA** | T-SHADOW-01…06 | `cd $MD && $PY -m pytest train/tests/test_shadow.py -q -k "not mirror_physics"` |
| **G-RNG** | T-RNG-01/03/04, T-RNG-02, T-DET-02 | `cd $MD && $PY -m pytest train/tests/test_rng_tape.py train/tests/test_regression.py -q -k "tape_controls or rival_stream or lane_permutation or eager_single_process" && cd $DWM && $PY -m pytest tests/test_supervisor.py -q -k group_sizes` |
| **G-GRAFO** (opcional; no bloquea) | T-RNG-05 | `cd $MD && $PY -m pytest train/tests/test_rng_tape.py -q -k graph_backend` |
| **G-SUPERVISOR-BASE** (T-F0-05) | T-SUP-01…10, T-RNG-02, T-RES-01/02, T-CAMP-01, T-HELD-01, T-SEAL-01 | `cd $DWM && $PY -m pytest tests/test_supervisor.py tests/test_registry.py -q -k "not frozen and not rivals_registry_delay"` |
| **G-SUPERVISOR** (T-F0-07) | las de G-SUPERVISOR-BASE + T-RIV-01 | `cd $DWM && $PY -m pytest tests/test_supervisor.py tests/test_registry.py -q -k "not frozen"` |
| **G-ESTADISTICA** | T-SCORE-01, T-STAT-01…11, T-POW-01 | `cd $DWM && $PY -m pytest tests/test_analysis.py tests/test_power.py -q` |
| **G-DATOS-OFFLINE** (T-F1-01) | T-ALIGN-01…03, T-DATA-01…03, T-DATA-09, T-LEAK-02/04/06 | `cd $DWM && $PY -m pytest tests/test_data.py tests/test_leaks.py -q -k "not simlog and not second_perspective and not faynt_inputs and not encoder and not inverse and not source_norm and not telemetry_rate and not whitelist"` |
| **G-DATOS-SIM** (T-F0-13) | T-DATA-04/05/08 | `cd $DWM && $PY -m pytest tests/test_data.py -q -k "simlog or second_perspective"` |
| **G-ENCODER-BASE** (T-F1-03) | T-LEAK-03/05/07, T-MODEL-07, T-DET-01 | `cd $DWM && $PY -m pytest tests/test_leaks.py tests/test_models.py tests/test_determinism.py -q -k "encoder or inverse or source_norm or regularizers or deterministic"` |
| **G-ENCODER** (T-F2-06, con `DWM_GYM_JSON`) | las de G-ENCODER-BASE + T-GYM-01 (partes a y b), T-PERM-01, T-PROBE-01 | `cd $DWM && $PY -m pytest tests/test_leaks.py tests/test_models.py tests/test_gym.py tests/test_determinism.py -q -k "encoder or inverse or source_norm or regularizers or gym or deterministic"` |
| **G-DINAMICA-BASE** (T-F2-01, T-F2-03) | T-MODEL-01…06, T-MODEL-10, T-MODEL-13/14/15, T-GEO-01a, T-QLIM-01 (cuando exista), T-CAUS-01…03 | `cd $DWM && $PY -m pytest tests/test_models.py tests/test_causality.py -q -k "not probe and not small_gru and not regularizers"` |
| **G-DINAMICA** (T-F3-02) | las de G-DINAMICA-BASE + T-D0-01 y T-CAUS-01 con `DWM_ARMS` = brazos de modelo de la campaña | `cd $DWM && $PY -m pytest tests/test_models.py tests/test_causality.py -q -k "not probe and not small_gru and not regularizers" && cd $MD && $PY -m pytest train/tests/test_present_d0.py -q -k present_d0_equals` |
| **G-TIEMPO-REAL** (T-F2-08) | T-LAT-01/02 | `cd $DWM && $PY -m pytest tests/test_latency.py -q` |
| **G-BANCO** | T-DATA-06/07, T-BANK-01/02, T-MODEL-12 | `cd $DWM && $PY -m pytest tests/test_bank.py -q` |
| **G-ALUMNOS** | T-MODEL-11, T-CQ-01, T-D0-04, T-DATA-10 | `cd $DWM && $PY -m pytest tests/test_students.py tests/test_data.py -q -k "student or faynt_inputs" && cd $MD && $PY -m pytest train/tests/test_present_d0.py -q -k student_identity` |
| **G-CONSUMIDOR** (solo si se ejecuta la pista `P`) | T-CROSS-01, T-EXP-01 | `cd $DWM && $PY -m pytest tests/test_cross.py -q` |
| **G-RL** | T-RL-01…05 | `cd $MD && $PY -m pytest train/tests/test_learner_critic.py train/tests/test_learner.py -q` |
| **G-CONGELACION** | T-REG-03, T-HELD-01, T-RES-01/02, T-SEAL-01, T-MODEL-10 | `cd $DWM && $PY -m pytest tests/test_registry.py tests/test_supervisor.py tests/test_models.py -q -k "frozen or held_delays or reserved_resources or access_guard or second_tree or load_guards"` |
| **G-DOLPHIN** | T-PAR-04, T-DOL-01, T-STAT-06 | `cd $MD && $PY -m pytest tests/test_present_bot.py -q && cd $DWM && $PY -m pytest tests/test_analysis.py -q -k per_trajectory` |
| **G-HIST-FARM** (T-F0-14; una vez) | T-REG-01, T-REG-04, T-DET-03 | `cd $MD && $PY -m pytest train/tests/test_regression.py -q -k "reproduce_mateo or canonical_identical or graph_noise"` |
| **G-HIST-REP** (T-F2-09b; tras STOP-B) | T-MODEL-08, T-MODEL-09 (D = 6 y 12) | `cd $DWM && $PY -m pytest tests/test_models.py -q -k "probe_reproduces or small_gru"` |
| **G-VIGIA** | T-WATCH-01 | `cd $DWM && $PY -m pytest tests/test_env.py -q -k watcher` |

Tests fuera de puerta, ejecutados por la tarea que los crea: T-FX-01/02 (T-F0-04), T-GEO-01b (T-F2-01), T-QLIM-01 (T-F2-04, antes de entrar en G-DINAMICA-BASE).

Puertas exigidas por experimento del canon ([00](00_INDICE.md) §6.7); `dwm.registry.gates check --exp ID` las comprueba antes de lanzar:

| Experimento | Puertas |
|---|---|
| F0-smoke, F0-profile | G-ARNES, G-ORACULOS, G-SOMBRA, G-RNG, G-SUPERVISOR, G-ESTADISTICA |
| F0a, F0b, F0c (calibración) | G-ARNES, G-RNG, G-SUPERVISOR, G-ESTADISTICA, G-HIST-FARM |
| F1 (encoders, gimnasio, M-PERM-obs) | G-DATOS-OFFLINE, G-ENCODER-BASE (G-ENCODER completa en T-F2-06) |
| F2-1 (`S`, geometrías), F2-3 (dinámicas) | G-DATOS-OFFLINE, G-DINAMICA-BASE |
| SIM-TRAJ (F2-2) | G-ARNES, G-RNG, G-SUPERVISOR, G-DATOS-SIM |
| SIM-BANK-v2 (F2-6) | G-SOMBRA, G-BANCO |
| F3a, F3a-amp (mecanismo) | las de F0a + G-ORACULOS, G-SOMBRA |
| F3a-q | las de F3a + T-QLIM-01 en G-DINAMICA-BASE |
| F4a, F4b, F4c (alumnos, DAgger) | las de F0a + G-DATOS-OFFLINE, G-ALUMNOS |
| F4c-collect, F4d-collect (recogida de DAgger; datos de entrenamiento, no evaluación) | las de F4a + G-DATOS-SIM (y G-CONSUMIDOR en F4d-collect) |
| F3b, F3b-amp, F3b-alt (comparación cerrada) | las de F3a + G-DINAMICA, G-ALUMNOS (con `DWM_ARMS` = los brazos de F3b) + G-CONGELACION, G-HIST-REP |
| F4d (`P`), F4e (M-EXP) | las de F3b + G-CONSUMIDOR |
| F4f-eval (RL) | G-RL (además de las de F0a) |
| F5-1, F5-2, F5-3 | las de F3b y las de las pistas **ejecutadas** (G-CONSUMIDOR solo si se ejecutó `P`; nunca G-RL ni G-DOLPHIN) + **G-CONGELACION** con la línea de STOP-5 |
| F5-4 (Dolphin) | G-DOLPHIN + G-CONGELACION |
| F5-N2 | las de F5-1 (SIM); G-DOLPHIN para la parte de Dolphin |
| F5-Y | G-ARNES, G-RNG, G-SUPERVISOR, G-ESTADISTICA, G-DATOS-OFFLINE, G-ALUMNOS, G-DINAMICA-BASE (con vocabulario y estadísticas de Yoshi); G-RL para su PPO |
| F6-1, F6-2, F6-C, F6-R | las de F5-1 reejecutadas sobre `frozen/core_stop5.sha256` + G-CONGELACION con la línea de STOP-10 (STOP-11 para F6-R; `frozen/replicas_F6-R.sha256`) |
| relectura de Push-T | G-VIGIA |

G-RL **no** bloquea ningún experimento distinto de F4f. T-PAR-04 solo se exige si hay brazo en Dolphin. G-HIST-FARM y G-HIST-REP se validan por su registro en `test_gates.jsonl` y **no se vuelven a abrir** en F5 ni en F6.
