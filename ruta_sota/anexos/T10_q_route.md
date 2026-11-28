# T-10 · q_route: cabezas q-seq y q-act, métricas del rival y pruebas T1–T13

Fecha: 2026-11-22. Revisión de partida: `f6a5461` (árbol limpio al empezar; la reanudación tras el corte por límite
de uso encontró `pilot/e1` sin cambios a medias). Especificación: [02_MODELO_DEL_RIVAL_Q.md](../02_MODELO_DEL_RIVAL_Q.md)
§3–§6, §10 y §11, con 06 §3.3 (AMEND-01) y §4.3–4.6, y 03 §4.1–4.2. Sin commit ni push.

**Estado.** Implementado y probado en CPU: q-seq, q-act, `sample_chains`/`chain_logprob`/`action_probs`, la pérdida
de 02 §3.3, `configs/q_route*.json`, `--val-subset A`, la tabla mecánica por puerto con p_T, `present_qseq` y
`present_qhold` en el predictor directo, M2/M3 por ancla y el módulo de métricas puras `q_riskcov.py` (M4–M6,
H-GATE, (ii-a), (ii-b)). Las 39 pruebas nuevas pasan y la suite completa también (§4). El humo en GPU es **solo humo,
no confirmatorio** (§5).

## 1. Qué se implementó (ficheros y símbolos)

| Fichero | Símbolos | Cambio |
|---|---|---|
| `pilot/e1/models.py` | `QSeqDecoder`; `QModel(seq_h, act_h, n_act, seq_du)`, `QModel.forward_route`, `rival_u0`, `sample_chains`, `chain_logprob`, `action_probs`, `_ctrl`; `sample_ctrl`, `ctrl_step_nll`, `ctrl_classes`, `hide_rival_ctrl_rows`, `regime_hide` | Cabezas nuevas. `forward` produce las mismas operaciones que antes. Con `seq_h=0`, `act_h=()` no se crea ningún módulo |
| `pilot/e1/train.py` | flags `--q-seq-h`, `--q-act-h`, `--q-seq-w`, `--q-act-w`, `--q-seq-du`, `--val-subset`; `parse_hs`, `q_route_active`, `selection_anchors`, `Stepper.q_route_loss`; `build_model`, `Stepper.after`, `main` | Pérdida λ_seq/λ_act; selección de checkpoint en V_a; tabla por puerto y evaluación nueva solo si q_route está activo; `--q-run` también para `w0s_direct`; `load_q` reconstruye q_route desde `config.json` con carga estricta |
| `pilot/e1/evaluate.py` | `CommitTable(per_port, actions)`, `MechPortTable`, `action_index`; `q_action_records`, `eval_q_action`, `q_chain_records`, `eval_q_chain`, `guard_eval_games`, `save_records`, `load_records`; `eval_direct(q_model, q_hide)`, `direct_u_seq_with_rival`, `mix_action_probs`, `qseq_seed`, `_record_mix`; `eval_ctrl(collect)`, `_zone_masks`; `DIRECT_Q_VARIANTS`, `QSEQ_SEED` | Tabla por puerto idéntica a `fit_port` con conteos para p_T; M2 y M3 por ancla sobre las mismas anclas para q-act y la tabla; `present_qseq`/`present_qhold` |
| `pilot/e1/data.py` | `anchors_in_games`, `q_act_target` | Filtro de anclas por partida; objetivo de q-act |
| `pilot/e1/e1common.py` | `VAL_HALF_CUT = 0.6515`, `val_half` | V_a/V_b (solo val; otro split lanza `TestSplitAccess`) |
| `pilot/e1/q_riskcov.py` (nuevo) | `TAU_GRID`, `guard_sha1s`, `halves`, `selective_counts`, `risk_coverage`, `calibrate_tau`, `paired_delta`, `gate_ii_a`, `ii_b`, `risk_coverage_curve`, `aurc`, `aurc_bootstrap`, `ece`, `ece_bootstrap`, `ece_binary`, `brier`, `nll`, `hybrid_gate`, `zone_summary` | Métricas puras para el evaluador focal |
| `pilot/e1/q_codec.py` (nuevo) | `stick_cell`, `cstick_class`, `cell_map`, `project`, `other_distribution` | Códec común C* (02 §9.3, T13) |
| `pilot/e1/configs/` | `q_route.json`, `q_route_f10.json`, `q_route_f30.json` (nuevos) | Copia de `q.json` + §3.3 y `val_subset: "A"`. **`q.json` sin tocar** |
| `pilot/e1/Q_ROUTE.md` (nuevo) | — | Firmas de todas las funciones, uso típico y desviaciones |
| `pilot/e1/tests/test_q_route.py`, `test_q_route_integration.py` (nuevos) | T1–T13 | §3 |

No se tocó `pilot/e0/`, `evidence/`, `ops/`, ningún `focal_*`/`adapter_*` ni los documentos 01–12 de `ruta_sota/`.
La guarda anti-test queda intacta y las funciones nuevas la llaman (T11). En todo el trabajo solo se leyó
`index.json`/`vocab.json` y los campos de la caché `e1_v1_trval` (train y val). Ningún split de test ni la reserva
independiente.

## 2. Desviaciones respecto a 02 (también en `Q_ROUTE.md`)

1. **Gatillos analógicos a 0 en la entrada de q-seq en los pasos k ≥ 2.** q no los predice y en muestreo no podrían
   salir más que de u_f. Así el teacher forcing no da a la GRU una información que el muestreo no tiene. Las cadenas
   muestreadas copian los gatillos de u_f, como `sample_q`.
2. **`chain_logprob` devuelve NLL positiva**, como indica el comentario de 02 §4.1, aunque el nombre diga logprob.
3. **T2 tal como está escrito no se puede cumplir** («`nll[:, k]` no cambia al perturbar `u_true[:, k:]`»), porque
   `u_true[:, k]` es el objetivo del paso k. Se prueba la versión correcta: los logits del paso k no dependen de
   `u_true[:, k:]` y la NLL de los pasos < k no cambia.
4. **OTHER se conserva** en q-act y en la tabla (AMEND-01). Una verdad OTHER es un fallo de la tabla, con el mismo
   denominador para los dos. RELIABILITY excluía esos frames; `true_known` permite reproducirlo con `eligible`.
5. **p_T:** conteos condicionales de `fit_port`; p_marg = `smoothed_marginal` (α = 0,5) sobre vocabulario + OTHER, para
   que la NLL sea finita. Un contexto no visto en train da p_marg.
6. **Ponderación por defecto `game`** (06 §4.6: anclas dentro de la partida y partidas con igual peso). En el riesgo se
   excluyen las partidas sin seleccionados. `pooled` reproduce la ponderación de RELIABILITY. La media entre semillas
   la hace el llamador.
7. **(ii-b): el mejor de las líneas base se elige sobre el mismo conjunto evaluado**, lo más exigente para q. 06 no lo
   especifica.
8. **La pérdida de selección es la total** (q-ctrl + q-seq + q-act). `val_subset: "A"` va en `q_route.json` y no solo
   como flag (06 §4.4 lo pedía como flag).
9. **`present_qseq` solo registra h ≤ q_seq_h** (19). Con offsets mayores (p. ej. 32) los pasos sobrantes repiten el
   último mando y no afectan, por causalidad, a ninguna cabeza registrada. `present_qhold` sí registra todos.
10. **Semilla de muestreo por partida:** `qseq_seed(sha1, persp)` mezcla 20261121 con el sha1, no con el orden de la
    partida, para que la evaluación sea reanudable y no dependa de las anclas elegidas.
11. **`present_q` en un brazo directo** se interpreta como `present_qseq`, porque el `present_q` de W0-S es en bucle
    cerrado. La variante «rival UNK» del directo es `unk_opp`, que ya existía. Se comprueba de extremo a extremo en la
    integración.
12. **No implementado (fuera de alcance o posterior):** H-RES (requiere entrenar una cabeza residual sobre log p_T),
    Q-CLOSED para el directo, M7 (banco de latencia), `q_external.py` y el muestreo de 256 anclas por partida
    (evaluador focal). La evaluación integrada de `train.py` usa las anclas preregistradas con paso 4 sobre todo val y
    etiqueta cada ancla con `half` (A/B).

## 3. Pruebas

Comando de las pruebas nuevas:

```
"C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\ebook-to-audio\.venv\Scripts\python.exe" -X utf8 -m unittest discover -s pilot/e1/tests -p "test_q_route*.py" -v
```

Resultado: **39 pruebas, OK, 69 s en CPU** (la mayor parte son los tres `train.main` de la integración sobre una
caché sintética). La línea `usage: …` que aparece en la salida es el error de argparse que espera
`test_q_route_config_builds_heads`.

| ID | Prueba (fichero · clase) | Qué comprueba | Resultado |
|---|---|---|---|
| T1 | `test_q_route.T1Compat` (5) | Con `seq_h=0`, `act_h=()`: mismas claves de `state_dict`, número de parámetros, pesos y salidas (I_full e I_human) que `models.py` de `f6a5461`, cargado desde git, con la misma semilla. `forward_route` da la misma q-ctrl que `forward`. `q.json` es igual al de `f6a5461` y no activa la ruta. La rama q de `Stepper` da exactamente Σ_h `CtrlHeads.loss`. `q_route.json` crea las cabezas y los flags se rechazan con `--arm ≠ q` | OK |
| T2 | `T2Causality` (4) | Los logits del paso k de q-seq no cambian al perturbar `u_true[:, k:]` y sí los posteriores. La NLL de los pasos < k no cambia. El paso 1 solo ve u^riv_f. q-act, c_f y `sample_chains` no cambian al perturbar filas > f. En entrenamiento, perturbar filas > f no cambia c_f ni q-act (**no-fuga**) | OK |
| T3 | `T3IHuman` (1) | Con `I_human` (y residuo de copia activo), q-ctrl, q-act, q-seq (`chain_logprob`), `action_probs` y `sample_chains` no cambian al alterar los mandos del rival en las 16 filas. En `I_full` cambian al alterar f−3..f | OK |
| T4 | `T4ChainNLL` (1) | `nll` = bucle manual de BCE + CE por paso (tolerancia 1e-6); la media del lote coincide con `CtrlHeads.loss` | OK |
| T5 | `T5Sampling` (3) | Forma `[B·K, D+1, 14]`; reproducible con la misma semilla y distinta con otra; celdas en −80..80 y bits 0/1; gatillos copiados de u_f; D+1 > 19 se rechaza. OTHER conserva la celda previa (u_f en I_full, ceros en I_human). `sample_ctrl` hace los mismos sorteos que `sample_q` | OK |
| T6 | `T6ActTarget` (2) | Con la perspectiva cambiada, el objetivo de q-act es la acción de la ranura 1 en f+h; fuera de vocabulario → OTHER. `l_act`, `l_seq` y la pérdida total de `Stepper` coinciden con el cálculo manual sobre los puertos originales | OK |
| T7 | `test_q_route_integration` (3) | `direct_u_seq_with_rival`: ranura 0 = mandos reales, ranura 1 = cadena (vis 1), Q-HOLD mantiene un mando; la mezcla suma 1. Con K = 1 y la cadena real, el u_seq y las salidas del directo son idénticos a `oracle_u`. **De extremo a extremo**: `eval_direct` con una «q» que devuelve la cadena real reproduce todas las filas `_self`/`_opp` de oracle_u por la ruta asimétrica. Un `train.main` de `w0s_direct` con `--q-run` escribe `_present_qseq_{self,opp,mix,mix_self,mix_opp}` (h ≤ 19), `_present_qhold_*` (incluye h = 32), `_unk_opp_*` y `_oracle_u` | OK |
| T8 | `T8T9Table` (2) | `CommitTable(per_port=True)` reproduce `predictability_e1.fit_port` en datos sintéticos: claves comprometidas, validez, confianza, moda, `action_mode`, back-off y comprometido de `predict`. `per_port=False` mantiene la tabla conjunta | OK |
| T9 | `T8T9Table` (1) | Las filas de p_T suman 1 (1e-12); su NLL coincide con `metrics.cond_nll(α=1)` contada a mano; un contexto no visto da p_marg | OK |
| T10 | `T10RiskCov` (8) | Rejilla τ (52 valores). Riesgo y cobertura conocidos (0,30 y 1/30) y celdas vacías → `None`. τ elegido en V_a (0,81 exacto) y aplicado en V_b (Δcov = 0,10 y Δrisk = 1/40 − 1/30); V_b no influye en τ. τ inalcanzable. Sensibilidad que excluye partidas de V_b. Bootstrap reproducible con 20261121 y distinto con otra semilla. ECE = 0 en datos calibrados por construcción (10 y 15 bins), ECE corregido = 2·ECE − media(ECE*), ECE Bernoulli < 0,01. AURC, Brier, H-GATE y (ii-b) | OK |
| T11 | `T11AntiTest` (3) | `q_riskcov` lanza `TestSplitAccess` con partidas de test o de train y con `independent_test_opening.json`. `q_action_records`/`q_chain_records`/`eval_q_*` lanzan con una partida de test (etiquetada como test o escondida como val) y tras la apertura. `val_half` rechaza test. `assert_no_test` de E0 y `assert_split_allowed` siguen activos | OK |
| T12 | `test_q_route_integration` (1) | Con `--val-subset A`, ninguna fila (f−15..f+20) de la pérdida de selección cae en una partida de V_b; `all` conserva todas las anclas | OK |
| T13 | `T13Codec` (2) | Las 161² celdas 1/80 caen cada una en exactamente una celda de C* (y cubren las 289); C-stick en 5 clases. La proyección conserva la masa (1e-9), es determinista y una celda fina da una sola celda de C* | OK |
| — | `test_q_route_integration` (3) | `train.main` con `q_route.json` (caché sintética): entrena (`l_seq`, `l_act` en el log), guarda `ckpt.pt`/`ckpt_last.pt`, evalúa y escribe todas las filas nuevas (`_qact`, `_mech_table`, `_mech_backoff`, `_ptab`, `_hybrid_gate`, `_qseq`, `_qctrl_h1_tf`, más committed/decision en q-ctrl) y los dos `.npz`; `load_q` recarga en estricto. Con `q.json`, solo filas `q@…` con subconjuntos `all`/`change`, sin `.npz` ni claves nuevas en el checkpoint. **Mismas anclas:** en `q_act_anchors.npz`, tabla y q-act comparten (sha1, puerto, h, f) = anclas preregistradas, y la tabla reajustada de forma independiente da la misma confianza y el mismo «comprometido» en esas anclas | OK |

## 4. Suite completa

Comando (desde la raíz del repositorio; `CUDA_VISIBLE_DEVICES=""` para no tocar la GPU compartida):

```
CUDA_VISIBLE_DEVICES="" "C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\ebook-to-audio\.venv\Scripts\python.exe" -X utf8 -m unittest discover -s pilot/e1/tests -v
```

| Ejecución | Resultado |
|---|---|
| Línea base antes de tocar nada (`f6a5461`) | 166 pruebas, OK (1 omitida), 4,3 s |
| Tras la implementación, 18:48 | 251 pruebas, OK (3 omitidas), 224 s |
| Repetida al reanudar, 22:32 (con los ficheros que otros agentes añadieron entretanto) | **251 pruebas, OK (3 omitidas), 178 s** |

Las tres omitidas no son mías: `test_adapter_faynt…test_first_train_game_rows_and_controls` («sin caché local»),
`test_device_alignment…test_cross_device_port_mask_follows_rows` (CUDA opt-in) y
`test_focal_eval…test_val_halves_on_real_index` («sin caché train/val local»). Las 251 incluyen las 39 de q_route y las
pruebas nuevas de los otros agentes (`test_focal_*`, `test_adapter_faynt`).

Incidencia: en una ejecución intermedia (233 pruebas, 17:4x) falló `test_focal_eval…test_processing_order_does_not_change_units`
con `MemoryError` dentro de `focal_common.sha256_file`, código del otro agente, mientras la RAM estaba bajo presión.
Repetida sola pasa (33 s) y en las dos ejecuciones completas posteriores también pasa. No guarda relación con
q_route.

Nota: con `CUDA_VISIBLE_DEVICES=""`, `e1common.env_info` falla en `torch.backends.cudnn.version()` (no tiene que ver
con este trabajo). La integración de q_route sustituye `env_info` por un sustituto CPU durante sus `train.main` para no
depender de la GPU.

## 5. Humo en GPU (NO confirmatorio)

**Esto es un humo, no una ejecución confirmatoria ni un perfil F1-PROF-Q.** Salida en `D:/melee-data/e1_runs_dev/`,
no en `evidence/`. Script: `t10_smoke.sh` (en el scratchpad de la sesión; los tres comandos están abajo). Caché
`D:/melee-data/cache/e1_v1_trval` (train/val). Semilla 0.

**Estado de la máquina durante la medición (condiciona todas las cifras absolutas).** La RTX 5070 Ti Laptop estuvo
todo el tiempo en **P8, a 172–180 MHz de reloj SM y unos 21 W**, con el motivo de limitación activo `0x4` (tope de
potencia por software) y un 97–100 % de «utilización» atribuible a otros procesos. Ocupaban entre 1,5 y 8,2 GB de la
VRAM y había 2–3 procesos Python de otros agentes con la CPU al 68 %. Un primer intento de `q.json` con la caché
completa iba a 105 muestras/s (≈ 9,7 s por paso, unos 50 minutos para 300 pasos) y lo interrumpí. Una q base en esta
GPU sin limitación hace ≈ 0,19 s por paso (8,42 × los 22,5 ms de la 4090; 02 §12). Por eso las ejecuciones de coste
usan `--max-train-games 100` (solo acorta la carga; el coste por paso no depende del tamaño de train), 30 pasos,
`--no-eval` y `--val-every-frac 0`, una detrás de otra en el mismo estado de la GPU.

```
$PY -X utf8 pilot/e1/train.py --config pilot/e1/configs/q.json       $COMMON --name t10_smoke_cost_qjson  --max-steps 30 --no-eval --val-every-frac 0 --log-every 10
$PY -X utf8 pilot/e1/train.py --config pilot/e1/configs/q_route.json $COMMON --name t10_smoke_cost_qroute --max-steps 30 --no-eval --val-every-frac 0 --log-every 10
$PY -X utf8 pilot/e1/train.py --config pilot/e1/configs/q_route.json $COMMON --name t10_smoke_eval_qroute --max-steps 12 --max-val-games 2 --val-every-frac 0.5 --log-every 4
# COMMON = --cache D:/melee-data/cache/e1_v1_trval --runs-root D:/melee-data/e1_runs_dev --seed 0 --max-train-games 100 ; E0_DATA=D:/melee-data
```

| Medida (batch 1.024, FP32, SDPA MATH) | `q.json` | `q_route.json` | q_route / q |
|---|---:|---:|---:|
| Parámetros | 1.492.660 | 1.841.050 (q-seq 209.610; q-act 138.780) | 1,233 |
| FLOP por paso (`FlopCounterMode`, fwd + bwd) | 57,26 G | 67,22 G | **1,174** |
| ms por paso, p50 (pasos 10–29) | 7.168 | 19.039 | 2,66 |
| ms por paso, p90 | 11.129 | 22.087 | 1,98 |
| ms por paso, media de toda la ejecución | 7.794 | 16.580 | 2,13 |
| s por 2.000 pasos extrapolados (p50 × 2.000), **en P8** | 14.335 s (≈ 4,0 h) | 38.078 s (≈ 10,6 h) | 2,66 |
| VRAM pico asignada / reservada | 1.655 / 1.774 MB | 1.953 / 2.198 MB | 1,18 / 1,24 |
| RSS pico del proceso | 2.361 MB | 2.360 MB | 1,00 |

Lectura del coste (EST, para el contrato de la fase 1):

- **El sobrecoste en cómputo es x ≈ 0,17** (FLOP medidos), que no depende del estado de la GPU. Aplicado a los 45 s
  por 2.000 pasos de q base en la 4090 da ≈ 53 s por 2.000 pasos y ≈ 1.290 s por ejecución de 48.828 pasos (EST).
- **El sobrecoste en reloj medido aquí es ×2,0–2,7**, pero con la GPU limitada a 180 MHz y compartida. La GRU de
  q-seq recorre 19 pasos secuenciales, y el códec por paso añade kernels pequeños. En una GPU lenta o saturada esto
  pesa mucho más que los FLOP. No sé cuánto de ese ×2,7 sobrevive en una 4090 sin limitar. La cota prudente para el
  presupuesto es **x ∈ [0,17; 1,7]**: con x = 1,7, F1-Q + F1-QC (11 ejecuciones) pasan de 3,36 h a ≈ 9,1 h en la
  4090. Por eso **F1-PROF-Q sigue siendo obligatorio** y debe hacerse en la 4090 o en esta GPU fuera de P8.
- Las cifras absolutas de esta tabla (4,0 h y 10,6 h por 2.000 pasos) **no sirven para presupuestar**: son unas 38
  veces más lentas que el ritmo normal de esta máquina.

**Ejecución con evaluación** (`t10_smoke_eval_qroute_20261122-182934`; 12 pasos, 100 partidas de train, 2 de val:
una de V_a y otra de V_b): termina con código 0. Comprueba lo que se pedía al humo:

- **Entrena**: `l_seq` pasa de 15,49 a 12,73 y `l_act` de 15,43 a 13,58 en 12 pasos.
- **Selección en V_a y checkpoint**: pérdida de selección 60,99 en el paso 6 y 53,47 en el paso 12. Se elige el
  paso 12 y se escriben `ckpt.pt` y `ckpt_last.pt`.
- **Evaluación en val, I_full e I_human**: 530 filas en `metrics.csv` y 725 en `metrics_per_game.csv`. Aparecen todas
  las filas nuevas: `q_route@{I_full,I_human}` + `_qact`, `_mech_table`, `_mech_backoff`, `_ptab`, `_hybrid_gate`,
  `_qseq` y `_qctrl_h1_tf`. Las filas de q-act tienen h ∈ {7, 13, 19} y los subconjuntos `all`, `ev_action_change`,
  `committed`, `decision` y `ev_action_change_decision`. `q_act_anchors.npz` tiene 50.148 registros (las mismas
  anclas para q-act, la tabla, p_T y H-GATE; 23.832 de V_a y 26.316 de V_b) y `q_ctrl_anchors.npz` 66.864.
- **Coste de la evaluación en P8** (2 partidas): 535 s en I_full (q-ctrl 36 s, q-act 35 s, cadena 464 s) y 630 s en
  I_human. VRAM pico en evaluación: 905 MB. **La cadena domina el coste**: la NLL en TF de q-ctrl h=1 hace 19
  pasadas del encoder por ancla (el lazo abierto de q-seq hace una). Con 333 partidas y 256 anclas por partida
  (≈ 1/9 de las anclas con paso 4) eso son unas 11× las anclas de este humo, y en una GPU sin limitar sigue siendo
  un componente que vale la pena medir aparte. El evaluador focal puede desactivarlo con `tf_h1=False`.
- **Las funciones puras corren sobre el `.npz` real**: `gate_ii_a` devuelve `tau_no_alcanzable_en_V_a` a h = 7, 13 y
  19 (lo esperable en un modelo de 12 pasos). `ece_bootstrap`, `aurc`, `ii_b` y `zone_summary` producen cifras.
- **Las cifras de calidad de este humo no significan nada** (q-act acierta el 5 % tras 12 pasos) y no se usan para
  nada. Como comprobación de coherencia de la tabla, no como resultado: en esas 2 partidas, con una tabla ajustada en
  100 partidas de train, el subconjunto comprometido a h = 7 es el 15,9 % de los registros (1.329 de 8.358) y acierta
  el 97,4 %, del mismo orden que el 15,86 % y el 98,5 % de RELIABILITY.

## 6. Qué falta

- Sellar λ_seq = λ_act = 1, `q_route` como modelo de G1-q (i) (desviación de 02 §3.3) y la ponderación (`game`
  frente a `pooled`) antes de entrenar. Este trabajo no elige umbrales: τ se calibra en V_a con la rejilla fija y se
  evalúa en V_b.
- Perfil F1-PROF-Q de 2.000 pasos en una GPU sin limitación (la de esta máquina estaba en P8, §5).
- Integración con el evaluador focal (256 anclas por partida, `games_f`), H-RES, M7 en `bench_present.py`,
  `q_external.py` y su prueba con políticas publicadas.
- El predictor directo F1-P con offsets {6, 7, 12, 13, 18, 19} y `--q-run` sobre un q_route entrenado (aquí solo se
  probó en datos sintéticos).
