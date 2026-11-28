# q_route: q-seq, q-act y métricas del rival (T-10)

Implementación de [02_MODELO_DEL_RIVAL_Q.md](../../ruta_sota/02_MODELO_DEL_RIVAL_Q.md) §3–§6 y §10–§11. Todo es
**PROPUESTA** de la fase 1: nada de esto está sellado ni enmienda el preregistro. `configs/q.json` no cambia, y con
las cabezas nuevas desactivadas el código reproduce el `QModel` anterior bit a bit (prueba T1, que compara con
`models.py` de la revisión `f6a5461`).

## Configuraciones

| Fichero | Qué es |
|---|---|
| `configs/q_route.json` | Copia de `q.json` + `q_seq_h: 19`, `q_act_h: "7,13,19"`, `q_seq_w = q_act_w = 1.0`, `q_seq_du: 128`, `val_subset: "A"` |
| `configs/q_route_f10.json`, `q_route_f30.json` | Lo mismo con `data_frac` 0,1 y 0,3 y el mismo `max_steps` 48.828 (F1-QC) |

Flags nuevos de `train.py`: `--q-seq-h`, `--q-act-h`, `--q-seq-w`, `--q-act-w`, `--q-seq-du` y `--val-subset {all,A}`.
Solo valen con `--arm q`. `--q-run` también sirve ahora para `--arm w0s_direct`.

## Modelo (`models.py`)

| Símbolo | Firma | Notas |
|---|---|---|
| `QSeqDecoder(din, n_st, n_cs, L=19, du=128)` | `.logits(c, u_true, u0, vis0) -> (bits[B,L,8], st[B,L,n_st], cs[B,L,n_cs])`; `.nll(c, u_true[B,L,14], u0[B,14], vis0[B], V) -> [B,L]`; `.sample(c, K, gen, u0, vis0, V, L=None) -> [B·K, L, 14]` | GRU(du) con `h_0 = Linear(c_f)`. Paso k: entrada `Linear(ctrl_feat(u_{f+k-1}, vis))`. En k = 1, u^riv_f (o ceros con vis 0 en `I_human`). Mismo códec que q-ctrl. OTHER conserva la celda previa |
| `QModel(..., seq_h=0, act_h=(), n_act=None, seq_du=128)` | `forward` (sin cambios); `forward_route(win, stage, hide) -> dict(ctrl, c, act)` | `act` = logits `[B, len(act_h), n_act]`, con `n_act` = vocabulario de train + OTHER |
| `QModel.sample_chains(win, stage, regime, D, K, gen)` | `-> u_riv [B·K, D+1, 14]` crudo, ranura 1, K contiguas por muestra | Q-OPEN-SEQ (02 §4.1). `regime` ∈ {'I_full', 'I_human'}, bool o tensor [B]. Aplica el régimen por sí mismo |
| `QModel.chain_logprob(win, stage, regime, u_riv_true[B,L,14])` | `-> [B, L]` | **NLL** positiva por paso en teacher forcing (el nombre sigue a 02) |
| `QModel.action_probs(win, stage, regime, h)` | `-> [B, n_act]` | Softmax de q-act |
| `sample_ctrl`, `ctrl_step_nll`, `ctrl_classes`, `hide_rival_ctrl_rows`, `regime_hide` | utilidades | `sample_ctrl` usa el mismo orden de sorteos que `evaluate.sample_q` (prueba T5) |

Pérdida (`train.Stepper.q_route_loss`), solo si las cabezas están activas:
`L = Σ_h ℓ_ctrl(h) + λ_seq·mean_k ℓ_ctrl^seq(k) + λ_act·Σ_{h∈act_h} CE(q-act_h, a^riv_{f+h})`. El objetivo de q-act es
`data.q_act_target(fila f+h, V, slot=1)`: la acción de la ranura 1 tras la perspectiva, y OTHER si no está en el
vocabulario. Se registran `l_seq` y `l_act` en `train_log.jsonl`.

## Evaluación (`evaluate.py`)

Todas las funciones nuevas que recorren partidas llaman antes a `guard_eval_games` (`assert_test_unopened` +
`assert_split_allowed`; T11).

| Símbolo | Firma | Salida |
|---|---|---|
| `CommitTable(views, hs, per_port=True, actions=vocab["actions"])` | `.tables[(h, p)]` → `MechPortTable`; `.masks(v, p, f, h, ev)` | Una tabla por puerto, idéntica a `predictability_e1.fit_port` (la de RELIABILITY; T8). `per_port=False` (por defecto) conserva la tabla conjunta histórica |
| `MechPortTable` | `.lookup(ctx, cur=None)`, `.lookup_view(v, p, f)` → `valid, conf, mode, support, committed, backoff`; `.p_table(ctx, alpha=1)`, `.p_table_view(v, p, f)` → `[n, n_act+1]` | p_T(a\|c) = (n(c,a) + α·p_marg(a)) / (n(c) + α), α = 1 (T9) |
| `q_action_records(model, blk, V, regime, device, table=None, games_f=None, batch=4096, keep_probs=False, opening_path=None)` | lista de dicts por (partida, puerto rival, h) | Claves: `sha1, half, port, h, f, regime, true, true_known, conf, pred, correct, nll, brier, ev_action_change` y, con tabla, `table_valid, table_conf, table_support, table_pred, table_correct, table_committed, backoff_pred, backoff_correct, ptab_{conf,pred,correct,nll,brier}, hyb_{conf,pred,correct,nll,brier}`. **Las mismas anclas para todos los sujetos.** `games_f` = iterable (g, f) para pasar las 256 anclas por partida del evaluador focal |
| `eval_q_action(model, blk, V, rec, args, name, table=None, collect=None)` | filas M3 | `<name>_qact`, `_mech_table`, `_mech_backoff`, `_ptab`, `_hybrid_gate`; family `q_act`, field `action`; subconjuntos `all, ev_action_change, committed, decision, ev_action_change_decision` |
| `q_chain_records(model, blk, V, regime, device, Ds=(6,12,18), games_f=None, batch=4096, tf_h1=True)` | lista de dicts por (partida, puerto) | `seq_nll, seq_st_ok, tf_nll, tf_st_ok [n, L]`, L = max(D)+1 |
| `eval_q_chain(model, blk, V, rec, args, name, table=None, Ds=(6,12,18))` | filas M2 | `<name>_qseq` (lazo abierto) y `<name>_qctrl_h1_tf` (TF con estados reales); family `q_seq`, field `chain` (Σ_{k≤D+1} ℓ) y `chain_step` (÷(D+1)), h = D+1 |
| `eval_ctrl(..., collect=None)` | sin cambios para `q.json` | Con tabla en el `Recorder` añade `committed`/`decision`. `collect` recibe `p_bits, y_bits, st_conf, st_correct, cs_conf, …` por ancla, para M5 por componente |
| `eval_direct(model, blk, V, rec, args, name, q_model=None, q_hide=False)` | variantes nuevas `present_qseq` y `present_qhold` | u^yo reales, u^riv de q (K cadenas de q-seq, o una muestra de q-ctrl h=1 mantenida). Se registran `_self`, `_opp`, `_mix_self`, `_mix_opp` y `_mix`. `present_q` en `--eval-variants` de un brazo directo equivale a `present_qseq`. `unk_opp` es el rival UNK (ya existía) |
| `direct_u_seq_with_rival(u_oracle, riv, K)`, `mix_action_probs(logits, K)`, `qseq_seed(sha1, persp)` | utilidades puras | T7 |
| `save_records(path, records)`, `load_records(path)` | `.npz` | train.py escribe `q_act_anchors.npz` y `q_ctrl_anchors.npz` |

## Métricas puras (`q_riskcov.py`)

Todas trabajan sobre arrays por ancla (por ejemplo `load_records("q_act_anchors.npz")`). Las que reciben `sha1` llaman
a `guard_sha1s`, que solo admite partidas de val y nada después de abrir el test. Por defecto, bootstrap por partida
con 10.000 réplicas y semilla 20261121.

| Función | Firma | Qué calcula |
|---|---|---|
| `TAU_GRID` | 0,50; 0,51; …; 0,99; 0,995; 0,999 | rejilla fija de 06 §3.3 |
| `guard_sha1s(sha1s, opening_path=None)`, `halves(sha1s)`, `select(rec, mask)`, `concat(records)` | — | guarda, V_a/V_b por ancla y utilidades |
| `selective_counts(sha1s, conf, correct, taus, eligible=None)` | `-> (partidas, counts[G,T,3])` | formato de `predictability_reliability.bootstrap_cells` |
| `risk_coverage(sha1s, conf, correct, taus, eligible=None, weighting="game")` | `-> [{tau, coverage, risk, n_selected, n}]` | `None` en celdas vacías |
| `calibrate_tau(sha1s, conf, correct, ref_risk, taus, eligible=None, weighting="game")` | `-> τ o None` | el menor τ con riesgo ≤ r* (02 §6.2, paso 2) |
| `paired_delta(sha1s, sel_m, cor_m, sel_ref, cor_ref, eligible=None, weighting="game", reps, seed)` | `-> {point, ci95, …}` | Δcov y Δrisk con remuestreo emparejado por partida |
| `gate_ii_a(rec, h, port_mask=None, taus, table_tau=0.95, weighting="game", sigma_seeds=None, margin=0.005, noise_floor=0.005, exclude_games_b=(), reps, seed)` | `-> {r_star, tau, V_b, criteria, status}` | protocolo (ii-a) completo: τ en V_a, estimandos en V_b y criterios de 06 §3.3 como booleanos. `exclude_games_b` es la sensibilidad sin las 13 partidas exploratorias |
| `ii_b(sha1s, model_correct, baselines: dict, decision_mask, reps, seed)` | `-> {error_model, error_baselines, best_baseline, relative_reduction, ci95}` | (ii-b) frente a la mejor línea base |
| `risk_coverage_curve(conf, correct)`, `aurc(conf, correct)`, `aurc_bootstrap(sha1s, conf, correct)` | — | M4: curva completa y AURC con IC |
| `ece(conf, correct, n_bins=10)`, `ece_bootstrap(sha1s, conf, correct, n_bins, …)`, `ece_binary(p1, y, n_bins)` | — | M5: ECE10/15 puntual, IC percentil y corregido por sesgo `2·ECE − media(ECE*)`; versión Bernoulli por bit |
| `brier(probs, y)`, `nll(probs, y)` | `-> [n]` | M6 |
| `hybrid_gate(p_table, committed, p_net)` | `-> [n, C]` | H-GATE (02 §5). `p_net` puede ser q-act o la mezcla directo + q-seq |
| `zone_summary(rec, prefix="", h=None)` | `-> {all, committed, decision}` | M3 puntual por zona para `''`, `ptab_`, `hyb_`, `table_`, `backoff_` |

Uso típico (evaluador focal):

```python
recs = EV.q_action_records(q, blk_val, V, "I_full", "cuda", table=commit, games_f=anclas_256)
rec = RC.concat(recs)
out7 = RC.gate_ii_a(rec, 7, sigma_seeds=None)          # τ en V_a, Δcov/Δrisk en V_b
dec = ~rec["table_committed"] & (rec["h"] == 7) & (RC.halves(rec["sha1"]) == "B")
eceB = RC.ece_bootstrap(rec["sha1"][dec], rec["conf"][dec], rec["correct"][dec])
```

## Códec C* (`q_codec.py`, T13)

`stick_cell(x, y)` → rejilla 17×17; `cstick_class(x, y)` → 5 clases; `project(probs, vocab_cells, kind, other_dist)`
conserva la masa; `other_distribution(x, y, kind)`. Los adaptadores de políticas publicadas (`q_external.py`) son
trabajo posterior y no existen.

## Desviaciones y decisiones conservadoras respecto a 02

1. **Gatillos analógicos en la entrada de q-seq.** En los pasos k ≥ 2 se ponen a 0. q no los predice y en muestreo
   solo podrían copiarse de u_f. Así el teacher forcing no da a la GRU una información que el muestreo no tiene. En
   k = 1 se conservan (son reales). Las cadenas muestreadas copian los gatillos de u_f, como `sample_q`.
2. **`chain_logprob` devuelve NLL** (positiva), como dice el comentario de 02 §4.1, no log-probabilidad.
3. **T2, indexación.** «`nll[:, k]` no cambia al perturbar `u_true[:, k:]`» es imposible al pie de la letra, porque
   `u_true[:, k]` es el objetivo del paso k. Se prueba la forma correcta: los **logits** del paso k no dependen de
   `u_true[:, k:]`, y la NLL de los pasos < k no cambia.
4. **Clases de q-act y de la tabla.** Se conserva OTHER (AMEND-01). Una verdad OTHER cuenta como fallo de la tabla,
   y el denominador es el mismo para los dos (todas las anclas). RELIABILITY excluía esos frames. `true_known`
   permite reproducir esa exclusión con `eligible`.
5. **p_T.** Los conteos condicionales son los de `fit_port` (excluyen objetivos fuera de vocabulario). p_marg es
   `smoothed_marginal` (α = 0,5) sobre las n_act + 1 clases, OTHER incluida, para que una verdad OTHER tenga NLL
   finita. Un contexto sin soporte en train da p_marg.
6. **Ponderación.** El valor por defecto es `weighting="game"`: las anclas se agregan dentro de la partida y después
   las partidas pesan igual (06 §4.6). En el riesgo, una partida sin seleccionados queda fuera de la media.
   `weighting="pooled"` reproduce la ponderación por ancla de RELIABILITY. La agregación entre semillas (media por
   partida antes de remuestrear) la hace el llamador.
7. **(ii-b): «el mejor de las líneas base»** se elige sobre el mismo conjunto evaluado, que es lo más exigente para
   q. 06 no dice dónde elegirlo.
8. **Selección de checkpoint.** La pérdida de selección es la total (q-ctrl + λ_seq·q-seq + λ_act·q-act). Con
   `val_subset: "A"` en `q_route.json` se calcula solo en V_a (06 §4.4 lo pide como flag; aquí va además en la
   configuración para que el contrato no dependa de recordarlo).
9. **`present_qseq` con offsets > q_seq_h.** Solo se registran h ≤ L. Los pasos de la GRU posteriores a L repiten el
   último mando y, por causalidad, no afectan a ninguna cabeza registrada.
10. **Semilla de muestreo.** `qseq_seed(sha1, persp)` mezcla 20261121 con el sha1 de la partida (no con su orden), para
    que una evaluación reanudable o con otras anclas reproduzca las cadenas.
11. **No implementado:** H-RES (necesita entrenar una cabeza residual sobre log p_T), Q-CLOSED para el directo, M7
    (latencia en el banco), `q_external.py` y la elección de las 256 anclas por partida (corresponde al evaluador
    focal). La evaluación integrada de `train.py` usa las anclas preregistradas con paso 4 sobre todo val, y las
    etiquetas `half` permiten separar V_a y V_b.
12. **Evaluación de `train.py` para q_route.** Construye la tabla por puerto en train (h ∈ act_h), lo que añade unos
    segundos de CPU por (h, puerto). `q.json` no la construye y sus filas no cambian.
