# 02 · Modelo del rival q: especificación ejecutable

**Conclusión: el q que existe hoy (`QModel`, `pilot/e1/configs/q.json`) sirve para la parte (i) de G1-q, pero no basta para la ruta.** No puede alimentar un predictor directo del presente, porque solo sabe muestrear el frame siguiente sobre estados imaginados paso a paso. Tampoco puede compararse con la tabla mecánica, que predice acciones y no mandos. La fase 1 necesita dos cabezas nuevas sobre el mismo encoder: **q-seq**, una cadena del mando rival de f+1 a f+19 en lazo abierto, y **q-act**, la acción del rival en f+h. También necesita un evaluador de riesgo y cobertura contra la tabla recalculada sobre las mismas anclas. Con eso q cuesta unas 0,31 h por ejecución en la 4090 sin las cabezas nuevas (**EST**, falta perfilarlas) y no hace falta ISO. Ningún q extraído de políticas publicadas sirve como comparador limpio sobre nuestro corpus, porque Faynt, HAL y slippi-ai se entrenaron con los mismos volcados de ranked (RC-9).

**Orden (RES-1, PROPUESTA del coordinador, que comparto).** Entrenar q a 50 M queda **condicionado a que A1 muestre efecto**. A1 es el presente exacto del simulador sin piezas aprendidas (`10_REVISION_CRITICA.md` §4). Hasta entonces solo se hace la fase cero en CPU (§10-§11), que cuesta horas de trabajo y ninguna de GPU. En A1, el papel de q lo cubren dos sustitutos. Uno es la persistencia del último mando del rival (b-exacto-persist). El otro es la política publicada de imitación `fox_d18_imitation_v3` (b-exacto-imitación, §9.1), que es la línea base de q derivado de políticas publicadas. Ejecutar la fase 1 offline antes de A0/A1, porque no necesita ISO ni Linux, queda como opción del usuario.

**Convención temporal (RES-2).** Es la de la granja: el mando elegido tras leer el frame F llega en F+1+D, y el presente que se entrega a la política es s_{F+D}. En esa convención:

- El predictor necesita la cadena del rival u^riv_{F+1..F+D}: los D primeros pasos de q-seq.
- La cabeza de acción del rival para la puerta offline mira h = D+1 ∈ {7, 13, 19}, el frame en que aterriza nuestro mando.
- q-ctrl conserva h ∈ {1, 7, 13, 19} del preregistro.

Autor: R2. Fecha: 2026-11-22. Revisión del repositorio leída: `7202bf25b3d71a6fd68564e843d291297a453ec1` (`pilot/` sin cambios locales). Todo lo que no lleva una fuente es **PROPUESTA**. Claims: [claims/R2.jsonl](claims/R2.jsonl). Comprobación CPU: [anexos/R2_comprobacion.py](anexos/R2_comprobacion.py) → [anexos/R2_comprobacion_val_fracciones_coste.txt](anexos/R2_comprobacion_val_fracciones_coste.txt). El script lee solo `index.json` de la caché train/val, que no contiene test, y `result.json` de la evaluación exploratoria.

---

## 0. Resumen para decidir

| Pregunta | Respuesta | Etiqueta |
|---|---|---|
| ¿Qué predice q? | El mando del rival en f+h, h ∈ {1, 7, 13, 19}: 8 bits Bernoulli, stick top-512 + OTHER y C-stick top-64 + OTHER, más un residuo de copia del mando actual (`pilot/e1/models.py` L401-448) | SOPORTADO |
| ¿Cubre D = 6, 12 y 18? | Sí en las cabezas directas: h = D+1 = 7, 13 y 19 (`pilot/e1/e1common.py` L56-57). En la convención F+1+D (RES-2), h = D+1 es el frame en que aterriza nuestro mando. La cadena que necesita el predictor es f+1..f+D | SOPORTADO + PROPUESTA |
| ¿Cuándo se entrena? | Solo si A1 muestra efecto (RES-1). Antes, únicamente la fase cero en CPU | PROPUESTA |
| ¿Puede dar al predictor directo una cadena del rival de D frames? | **No.** El único muestreador usa la cabeza h=1 en bucle cerrado sobre estados de W0-S (`pilot/e1/evaluate.py` L259-273, L329-346). El banco de latencia midió el predictor directo con un único mando rival mantenido durante D+1 frames (`pilot/e0_timing/wm_models.py` L469-470) | SOPORTADO |
| ¿Puede compararse con la tabla mecánica? | **No directamente.** La tabla predice la acción futura de cada puerto (`pilot/e1/predictability_reliability.py` L36-77). q predice mandos. Hace falta componer q con la dinámica o añadir q-act | SOPORTADO |
| ¿Qué falta medir? | Todo q en `I_human`, la calibración (ECE), q en la zona de decisión, h = 19, la coherencia de cadenas, la curva de datos y q frente a la tabla | PENDIENTE |
| ¿Sirve un q de Faynt, MIMIC o Phillip? | Como **línea base**, sí. La principal es `fox_d18_imitation_v3` (imitación, Fox, D=18), que alimenta b-exacto-imitación en A1. Como comparador offline limpio, no: Faynt-Base se preentrenó sobre `erickfm/melee-ranked-replays`, la misma fuente de nuestro corpus, y slippi-ai y HAL salen de los mismos volcados de ranked (RC-9). Sus NLL sobre val y sobre la reserva serán optimistas | DOCUMENTADO POR EL AUTOR + INFERIDO |
| Coste de q en la fase 1 | 11 ejecuciones (5 al 100 %, 3 al 10 % y 3 al 30 %): 3,36 h en la 4090 al ritmo de q base, unos 3 USD, más el sobrecoste sin perfilar de las cabezas nuevas | EST |

---

## 1. Qué se sabe ya de q y qué no

| # | Hecho | Fuente | Etiqueta |
|---|---|---|---|
| K1 | Humo de E0 (MLP de 764.878 parámetros, 40 partidas, 2 épocas, 12 partidas de val): q mejora a la marginal en todos los componentes y horizontes. Bate al mejor suelo un 6–10 % de NLL en `all` a h = 7 y 13, con IC por partida que excluye 0 | [FLOORS_REPORT §4.1, punto 4](../evidence/E0/floors/FLOORS_REPORT.md) | SOPORTADO (humo, no decide) |
| K2 | En E0, q es peor que `cond_act_prev` a h = 1 (stick: NLL 1,915 frente a 1,726). No aprendió a copiar u_f, y de ahí viene el residuo de copia de E1 | ídem; `preregistration.json` L166; `models.py` L429-447 | SOPORTADO |
| K3 | En frames de cambio de mando, el acierto de q queda por debajo de la marginal (stick h = 7: 0,223 frente a 0,231), aunque la NLL es mejor | FLOORS_REPORT §4.1 | SOPORTADO |
| K4 | La desviación entre 3 semillas de humo es de 0,0015–0,0063 en NLL de q | [FLOORS_REPORT §8](../evidence/E0/floors/FLOORS_REPORT.md) | SOPORTADO |
| K5 | Suelo marginal de E1 en las 333 partidas de val: NLL total 5,0158 (h=7) y 5,0131 (h=13) | [floors_full_trval_summary.json](../evidence/E1/floors_full_trval_summary.json) | SOPORTADO |
| K6 | q de calibración (semilla 0, 2.000 pasos, unos 2,05 M de muestras, el 4 % de las 50 M), 24 partidas de val, 256 anclas por partida: NLL h7+h13 = 3,700 (encoder base) y 3,715 (alternativo) | [cal_checkpoint_exploratory/README.md](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | SOPORTADO (exploratorio) |
| K7 | Comparado con la marginal de K5, K6 supone una reducción relativa de ≈ 26 % (fórmula: (5,0145 − 3,700)/5,0145). Las anclas y las partidas son distintas | K5, K6 | EST, no comparable en sentido estricto |
| K8 | W0-S-AR con el rival muestreado de q (K=8, mezcla) yerra el 41,30 % de las acciones en eventos a h4+h8. Con mandos reales de ambos yerra el 22,52 %. **El error agrega los dos puertos**: la máscara recorre las dos ranuras (`pilot/e1/cal_checkpoint_eval.py` L253-291) | K6; código citado | SOPORTADO |
| K9 | Si el error del puerto propio con sus mandos reales fuese el de `oracle_u`, el del rival rondaría el 60 % (2·41,30 − 22,52), frente al 72,1 % de error de la mayoritaria en eventos (1 − media de 0,2794 y 0,2777) | K8, K5 | INFERIDO (supone igual número de eventos por puerto) |
| K10 | Sobre el corpus E0: los mandos del propio jugador casi duplican el acierto de su acción en eventos (0,249 → 0,455 a k=7). Los del otro jugador suman ≤ 0,004 | [E0 PREDICTABILITY.md](../evidence/E0/predictability/PREDICTABILITY.md) | SOPORTADO (12 partidas) |
| K11 | Tabla mecánica (per-puerto, todos los frames de val): a h=7 y umbral 0,95, cobertura 15,86 % y riesgo 1,48 %. Fuera, acierta el 57,06 %. A h=13: 8,46 % y 1,33 %. ECE10 de 0,00072–0,00075 | [RELIABILITY.md](../evidence/E1/predictability_reliability/RELIABILITY.md), [PREDICTABILITY.md](../evidence/E1/predictability/PREDICTABILITY.md) | SOPORTADO (train/val) |
| K12 | En E1 no hay ninguna métrica de q en `I_human`, ni ECE de q, ni q a h = 19, ni q en la zona de decisión, ni una curva de datos | inspección de `result.json` (sin claves `I_human`) y de `metrics_per_game.csv` | SOPORTADO (ausencia) |

**Lectura.** Sabemos que q aprende algo más que la marginal y que el rival es el cuello del presente predicho (K8). No sabemos si q está calibrado, si aporta algo fuera de la zona comprometida ni si sobrevive sin el mando actual del rival. Ninguna cifra procede de las 50 M de muestras ni de cinco semillas.

---

## 2. Regímenes de información

Los documentos del proyecto definen los regímenes con precisión suficiente. Los adopto sin cambios y añado solo lo que la demora obliga a precisar.

| Régimen | Definición sellada | Implementación real | Bajo demora D impuesta |
|---|---|---|---|
| `I_full` | «historia con el controller_state del rival en todos los frames ≤ f». Régimen primario: decide las puertas (`evidence/E1/preregistration.json` L56) | El encoder no ve mandos. Solo el tronco ve los mandos crudos del **último bloque de k = 4 frames** (`models.py` L280-291), más el residuo de copia de u^riv_f (L439-447). Lo prueba `test_q_ignores_controller_values_older_than_last_four_frames` (`pilot/e1/tests/test_prereg16.py` L352) | El agente recibe el `GameState` de f = t − D con u^riv_f ya aplicado, lo que el bench entrega a todo agente salvo bot-writer ([EXPERIMENT_PLAN §2](../deliverables/EXPERIMENT_PLAN.md)). Nunca recibe u^riv posteriores a f |
| `I_human` | «se filtran TODOS los mandos del rival de la historia» (patrón bot-writer). Veredicto aparte, no cambia decisiones (L57) | `DT.hide_rival_rows`/`apply_regime` ponen a 0 los mandos del rival en la ventana (`pilot/e1/data.py` L158-175), y `hide_slot1` pone a 0 su visibilidad, que hace de token de régimen (`models.py` L61-80) | Igual que sin demora. Es lo que usan slippi-ai (`slippi_ai/jax/embed.py` L461-463 en `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b`: «don't use opponent's controller») y, según DESIGN, Faynt y HAL |
| Entrenamiento | Un modelo por semilla con máscara p = 0,5 por muestra (L60, PROPUESTA ya sellada) | `Stepper.regime_mask` (`pilot/e1/train.py` L305-310); `q.json` fija `regime: "mix"` | — |
| `ORACLE` | Mandos futuros reales del rival: solo diagnóstico | Variantes `oracle_u` en `evaluate.py` L198-218 | Es el brazo b-oráculo |

Tres precisiones (**PROPUESTA**):

1. **Nombre preciso de `I_full`.** El texto sellado dice «todos los frames ≤ f», pero el modelo solo puede usar los 4 últimos. Propongo informar `I_full` como «mando del rival visible en f−3..f». No hace falta cambiar código: describe lo que ya hace, y ampliar la ventana sería otro modelo.
2. **`I_full` vale menos cuanto mayor es D.** El mando de f informa sobre f+1..f+D por persistencia. En E0, `cond_act_prev`, el suelo que usa u_f, es el mejor a h = 1 y 7 en botones y se degrada a h = 13 ([FLOORS_REPORT §3](../evidence/E0/floors/FLOORS_REPORT.md)). Hay que informar la diferencia `I_full − I_human` por h como resultado propio.
3. **Para afirmar algo «a igual demora» frente a Faynt, HAL o Phillip,** que no usan el mando del rival, el resultado en `I_human` es el que compara a igual información. `I_full` sigue decidiendo las puertas offline, como está sellado. La afirmación en partidas debe llevar los dos regímenes (SUPUESTO sobre el rol del protocolo de partidas). Queda una contradicción abierta: la ficha de Faynt dice que `game_state_t.p1` incluye «controller» del rival (ficha HF `frisson-labs/Faynt-10M-Base`, sha `c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee`, tabla de campos). No verifiqué si su parser lo usa.

---

## 3. Especificación de q para la fase 1

### 3.1 Entradas (sin cambios respecto a `QModel`)

- Ventana `win [B, 16, 2, NC=33]` en perspectiva, con la ranura 0 = yo y la ranura 1 = rival (`data.persp`, `data.py` L127-143). Contiene los campos de E0 por jugador: 12 continuos, acción, facing, airborne, saltos, stocks, hurtbox, hitstun_flag y 14 mandos (`e1common.py` L183-217).
- Encoder `prereg` (`models.py` L115-166): MLP por entidad, atención entre los 2 jugadores, transformer causal de 2 capas sobre los 4 frames de cada bloque y proyector a z ∈ R^128 por bloque. Las salidas se concatenan con los mandos del último bloque y un one-hot del escenario (`TaskBase.encode`, L280-291). El tronco es un MLP de 2×256 (`hid=256`, `train.py` L164-165).
- Régimen: visibilidad del rival = 0/1 (§2).
- Encoder congelado **por coste**, no por superioridad. Es la recomendación de la ruta. La comparación exploratoria de la semilla 0 (K6) no permite elegir encoder. **Declaración (C-16):** congelar el encoder y cerrar el contrato reducido son decisiones tomadas conociendo esos resultados exploratorios. `PENDIENTE.md` L36 pide no usarlos para seleccionar.
- El encoder base no ve ítems (proyectiles). q no los predice y no los necesita como salida. RES-5 (ítems para b-directo) corresponde al documento 03.

### 3.2 Cabezas

| Cabeza | Salida | Horizontes | Existe | Uso |
|---|---|---|---|---|
| **q-ctrl** (`CtrlHeads`) | logits de 8 bits, stick (n_st) y C-stick (n_cs) del rival en f+h, más el residuo de copia | h ∈ {1, 7, 13, 19} | Sí: `models.py` L401-448 | G1-q (i). La h = 1 alimenta el muestreo en bucle cerrado |
| **q-seq** (nueva) | Cadena autorregresiva del mando rival u^riv_{f+1..f+L}, L = 19, condicionada al tronco c_f. Paso k: GRU(128) con h_0 = Linear(c_f) y entrada Linear(ctrl_feat(u^riv_{f+k−1})). En k = 1 la entrada es u^riv_f si es visible, o ceros con visibilidad 0. La salida tiene el mismo códec que q-ctrl | k = 1..19. El predictor consume k = 1..D; el paso D+1 solo se usa en la métrica de cadena (M2) y para que la cadena llegue al frame en que aterriza nuestro mando | No | Proporciona K cadenas coherentes de D frames al predictor directo (`W0SDirect`, que consume `u_seq [B, h_max, 2, 15]`, `models.py` L388-398) sin dinámica paso a paso. Da la NLL de cadena |
| **q-act** (nueva) | logits sobre el vocabulario de acciones de train (+ OTHER) de la **acción del rival** en f+h | h ∈ {7, 13, 19} | No | Riesgo y cobertura frente a la tabla en una sola pasada. NLL y ECE de la acción en la zona de decisión. Componente de red del híbrido (§5) |

**Por qué basta el lazo abierto en q-seq (INFERIDO).** Contra un rival humano con reacción R_opp ≥ 12 frames (`evidence/A4/model_contract.json` L99), los mandos del rival en f+1..f+D+1 no pueden depender de lo que yo haga después de f mientras D+1 ≤ R_opp (DESIGN §2.3, «Lazo abierto»). Por eso q-seq no necesita la cola propia ni los estados imaginados para D = 6 y 12. A D = 18 el supuesto se rompe en parte: lo cubre la cadena en bucle cerrado de §4.2 como ablación.

Contra los bots de la fase 3 el razonamiento cambia:

- **Phillip** reacciona con 21 frames en `gm` y `plat` (RC-5) y sus próximos mandos ya están en su cola. El lazo abierto es exacto para D ≤ 20, pero lo que hay que modelar es esa cola. Sirven su propia política (q-copia) o la consulta directa de la cola en el brazo b-exacto-Phillip-cola de A1. Un q de humanos no sirve para eso.
- **`cpu:9`** reacciona a 0 frames, así que el lazo abierto no vale, y además solo existe en Dolphin, no en el simulador (RC-2).

La calibración de q sobre humanos no dice nada de su calibración contra esos rivales (`10_REVISION_CRITICA.md` §3.3).

### 3.3 Pérdida

Para cada muestra con régimen r ~ Bernoulli(0,5), sin cambios en `Stepper`:

```
L = Σ_{h∈{1,7,13,19}} ℓ_ctrl(h)                       # existente: train.py L352-358
  + λ_seq · (1/19) Σ_{k=1..19} ℓ_ctrl^seq(k)          # teacher forcing con u^riv reales
  + λ_act · Σ_{h∈{7,13,19}} CE(q-act_h, a^riv_{f+h})  # objetivo V.act(fila f+h, ranura 1, I_ACT)
ℓ_ctrl = Σ_8 BCE(bit) + CE(stick) + CE(cstick)          # CtrlHeads.loss, models.py L414-417
λ_seq = λ_act = 1 (PROPUESTA; se sellan antes de entrenar y no se barren)
```

- Muestras: 48.828 pasos × 1.024 = 49.999.872 (`q.json`, `max_steps`). Es el mismo número a cualquier fracción de datos (`preregistration.json` L234).
- Anclas de entrenamiento: todos los f con historia de 16 frames y f+19 dentro de la partida (`data.Block.train_anchors`, `data.py` L116-118; `Stepper.after = max(H_Q) = 19`, `train.py` L277-278).
- Checkpoint: la menor pérdida de val cada 10 % de los pasos (`q.json` `val_every_frac`). **PROPUESTA alineada con R6:** calcular esa pérdida solo en V_a (§6.0).
- Configuración: copia de `q.json` como `q_route.json`, con `q_seq_h: 19`, `q_act_h: "7,13,19"`, `q_seq_w: 1.0` y `q_act_w: 1.0`. **`q.json` no se toca.** Con las cabezas nuevas desactivadas, el código debe reproducir `q.json` exactamente (prueba T1).

**Decisión que hay que tomar.** Las cabezas nuevas comparten el tronco, así que el q-ctrl de `q_route` no es el de `q.json`. Recomiendo que la fase 1 entrene solo `q_route` (5 semillas) y calcule G1-q (i) con sus cabezas q-ctrl, declarando la desviación. Si el usuario quiere G1-q (i) con el modelo sellado tal cual, son 5 ejecuciones más de `q.json`: unas 1,53 h en la 4090 (**EST**: 5 × 1.100 s).

---

## 4. Interfaz con el predictor del presente

### 4.1 Contrato

```
q.sample_chains(win[B,16,2,NC], stage[B], regime, D, K, gen) -> u_riv[B·K, D+1, 14]   # crudo, ranura 1
q.chain_logprob(win, stage, regime, u_riv_true[B, L, 14]) -> [B, L]                     # NLL por paso (TF)
q.action_probs(win, stage, regime, h) -> [B, n_act+1]                                  # q-act
```

- `sample_chains` muestrea q-seq paso a paso. Una celda OTHER conserva la celda previa, igual que `sample_q` (`evaluate.py` L340-345). RNG `torch.Generator` en el dispositivo del modelo, semilla 20261121 (`evaluate.model_generator`, L324-326).
- El predictor directo recibe `u_seq = [u^yo reales | u^riv muestreados]` con visibilidad 1 y devuelve las cabezas a f+D y f+D+1. La agregación sobre K es la media de probabilidades, como en `present_q_mix` (`evaluate.py` L290-292). Nunca se promedian estados (DESIGN §2.3).

### 4.2 Variantes de muestreo que hay que medir (ablación)

| Variante | Cómo | Coste por decisión | Cuándo vale |
|---|---|---|---|
| Q-OPEN-SEQ (principal) | q-seq en lazo abierto, K cadenas | 1 encoder + K·(D+1) pasos de una GRU(128) | Rival humano, D+1 ≤ R_opp |
| Q-CLOSED | cabeza h=1 en bucle cerrado sobre W0-S-AR (código actual, `evaluate.py` L259-273) | K·(D+1) pasos de W0-S y de q | Diagnóstico. Fuera de plazo por el banco de latencia ([PC_TIMING_REPORT](../evidence/E0/timing/pc/PC_TIMING_REPORT.md) L14-15) |
| Q-HOLD | un muestreo de q-ctrl h=1 mantenido D+1 frames (lo que midió el banco, `wm_models.py` L469-470) | 1 pasada | Línea base degenerada. Solo sirve para separar el valor de la coherencia temporal |

**Hueco de latencia (SOPORTADO + PENDIENTE).** La ruta da por resuelto el plazo con «la predicción directa en CPU con dos hilos cumple». Esa medición usó Q-HOLD (`PC_TIMING_REPORT.md` L80: «una sola pasada y solo `q=open`»). Q-OPEN-SEQ añade K·(D+1) pasos de GRU. Con D = 18 y K = 4 son 76 pasos. Hay que medirlo en `pilot/e0_timing/bench_present.py` antes de afirmar que cabe en 10 ms p99.

---

## 5. Diseño híbrido tabla + red

Fundamento (SOPORTADO, K10–K11): la tabla acierta ~98,5 % en la zona comprometida, donde ningún mando añade nada. Fuera acierta el 57 % a h=7. El híbrido no debe gastar capacidad en repetir la tabla y sí ser honesto en la zona de decisión.

| Componente | Definición (PROPUESTA) |
|---|---|
| Tabla de referencia T_h | La de `RELIABILITY.md`: contexto (acción, bin de action_frame, airborne, hitlag>0, hitstun>0), **una tabla por puerto** ajustada en train (`predictability_reliability.run`, L313-326, que llama a `predictability_e1.fit_port`). Confianza = best_n/support; comprometido si ≥ 0,95 y n ≥ 20 |
| Tabla probabilística p_T | p_T(a\|c) = (n(c,a) + α·p_marg(a)) / (n(c) + α), con α = 1, el suavizado de los suelos de E0 ([FLOORS_REPORT §1](../evidence/E0/floors/FLOORS_REPORT.md)). Hoy `CommitTable` solo conserva las claves comprometidas (`evaluate.py` L109-115), así que hace falta guardar los conteos |
| H-GATE (principal) | p_H(a) = p_T(a\|c) si c ∈ K_h (comprometido); p_H(a) = p_net(a\|I) en otro caso. p_net es la mezcla del predictor directo con q-seq o, en una sola pasada, q-act |
| H-RES (ablación) | logits_net = log p_T(a\|c) + f_θ(I): la red aprende una corrección residual de la tabla, igual que el residuo de copia de q (`models.py` L429-447). Se entrena con q-act |
| Mandos en la zona comprometida | **No se sustituyen por la tabla.** En hitstun la acción está fijada, pero el stick (DI/SDI) sigue moviendo la posición. q-seq se muestrea en todos los frames y el híbrido actúa solo en el espacio de la acción |

Qué se informa: las curvas de riesgo y cobertura de T, p_net, H-GATE y H-RES sobre las mismas anclas; NLL y ECE de la acción del rival por zona; y el desglose de las ganancias en comprometido frente a decisión.

---

## 6. Métricas

### 6.0 Conjuntos y anclas

- **V_a / V_b:** val con bucket < 0,6515 o ≥ 0,6515, el mismo corte que el diagnóstico de residuo del preregistro (`preregistration.json` L358). **Medido:** V_a = 163 partidas y V_b = 170. De las 24 partidas de la evaluación exploratoria, 11 caen en V_a y 13 en V_b ([anexo](anexos/R2_comprobacion_val_fracciones_coste.txt)). Esto resuelve el «EST ≈ 166, PENDIENTE» de R6 (06 §4.2).
- Anclas: las 256 por partida de R6 (06 §4.3, punto 5), comunes a modelos, tabla y suelos. La tabla se **recalcula sobre esas anclas**: el 15,86 % de RELIABILITY se midió sobre todos los frames de val de los dos puertos (`predictability_reliability.evaluate_port`, L159-176), que no es el conjunto de anclas de los modelos (`e1common.anchors`, L66-67: f ≥ 15, f+32 dentro de la partida y paso 4).
- Puerto evaluado: el rival de cada perspectiva. Se informan las dos perspectivas.
- Unidad de inferencia: la partida. Bootstrap percentil por partida, 10.000 réplicas, semilla 20261121, como en el preregistro.

### 6.1 Tabla de métricas

| ID | Métrica | Fórmula | Sujeto | Subconjuntos | Uso |
|---|---|---|---|---|---|
| M1 | NLL total del mando a h = D+1 | ℓ_ctrl en f+h | q-ctrl; suelos marginal, persist, cond_act y cond_act_prev | `all`, `change`, comprometido y decisión | G1-q (i) a h = 7 y 13; h = 19 secundaria |
| M2 | NLL de cadena | NLL_seq(D) = Σ_{k=1}^{D+1} ℓ_ctrl^seq(k), también dividida por D+1 | q-seq (lazo abierto); q-ctrl h=1 y políticas publicadas en TF (§9.2) | `all`, decisión en f+D+1 | Coherencia temporal; comparación con Q-HOLD |
| M3 | Acción del rival a h | acierto, NLL y ECE | q-act; predictor directo + q-seq (K=8, mezcla); p_T; `majority` | `all`, comprometido, decisión, `ev_action_change`∩decisión | (ii-a)/(ii-b) de R6 y H2 de la ruta |
| M4 | Riesgo y cobertura | confianza = max_a p(a); curva completa y AURC; cobertura a riesgo igualado (protocolo §6.2) | los mismos de M3 | V_b | (ii-a) |
| M5 | ECE en la zona de decisión | ECE10 y ECE15 con bins de igual anchura sobre la confianza máxima (como `bootstrap_deciles`, `predictability_reliability.py` L126-156), más ECE corregido por sesgo: 2·ECE − media(ECE*) | M3; y por componente del mando: cada bit Bernoulli (10 bins) y el stick top-1 | decisión (fuera de K_h) | Secundaria. La exige E0c para la zona de decisión ([E0 PREDICTABILITY](../evidence/E0/predictability/PREDICTABILITY.md) L53-54) |
| M6 | Brier de la acción | Σ_a (p(a) − 1[a = a*])² | M3 | decisión | Secundaria. Separa calibración y resolución |
| M7 | Coste de inferencia | p50/p95/p99 en CPU con 2 hilos de `sample_chains` + predictor directo, por D y K | Q-OPEN-SEQ | — | Viabilidad en RT-strict |

**Por qué la corrección de sesgo del ECE (SOPORTADO).** En RELIABILITY, a h=13, el ECE10 puntual (0,00063) queda **fuera** de su propio IC percentil [0,00068; 0,00271]. El ECE remuestreado tiene sesgo positivo. Hay que informar el puntual, el corregido y el IC, y no leer el IC percentil como intervalo del puntual.

### 6.2 Protocolo de riesgo y cobertura (coincide con AMEND-01 (ii-a) de R6)

**Predictor decisor (RES-4):** q-act a h = D+1 ∈ {7, 13} sobre las mismas anclas que la tabla. h = 19 es secundaria. La composición «predictor directo + q-seq» y el híbrido de §5 se informan como secundarios con el mismo protocolo. Así la puerta no depende de que exista el predictor del documento 03.

1. Rejilla fija de umbrales τ ∈ {0,50; 0,51; …; 0,99; 0,995; 0,999} (06 §3.3).
2. En V_a: r*_h = riesgo de T_h a 0,95 sobre las anclas de V_a. τ_h = el menor umbral con riesgo_modelo(V_a) ≤ r*_h.
3. En V_b: Δcov_h = cov_modelo(τ_h) − cov_T(0,95) y Δrisk_h = riesgo_modelo(τ_h) − riesgo_T(0,95), con IC por partida.
4. Cuenta si Δcov_h > 0 con el IC excluyendo 0, |Δcov_h| > 2·max(σ_semillas, 0,005) y la cota superior del IC de Δrisk_h ≤ 0,005. El margen de 0,005 es de R6 y **se eligió conociendo el 1,48 %** (06 §3.5). Lo hago constar.
5. Sensibilidad obligatoria: V_b sin las 13 partidas exploratorias que caen en él.
6. Se informa también la curva completa de V_b. AURC con su IC.

**Expectativa honesta (INFERIDO).** Cubrir más al 1,5 % de riesgo exige acertar ≥ 98,5 % en frames de decisión, donde la misma tabla acierta el 57 %. La ganancia plausible viene de dos sitios. Uno es el mando del rival en f−3..f (`I_full`), que fija algunas continuaciones: escudo mantenido, dirección sostenida. El otro son hábitos casi deterministas que el contexto de la tabla no distingue. Por eso (ii-a) puede fallar con un q útil. La señal principal del valor de q es (ii-b), M3 y M5 en la zona de decisión. Si (ii-a) falla y (ii-b) pasa, q no sabe más que la mecánica donde ya hay certeza, pero sí reparte mejor la probabilidad donde el rival decide. Ese es el uso que tiene en el presente predicho.

---

## 7. Relación con el preregistro vigente y con la puerta G1-q

| Elemento sellado | Estado tras esta especificación |
|---|---|
| G1-q (i): NLL frente a la marginal a h=7 y 13, mínimo del 5 %, 2σ e IC95 (`preregistration.json` L367-388) | **Sin cambios.** Se calcula con q-ctrl. Si se usa `q_route`, se declara la desviación de §3.3 |
| G1-q (ii): acción del rival en `ev_action_change` con «W0-S (variante decisora)» + q, K=8 (L389-411) | **No ejecutable tal como está en la ruta.** La ruta abandona W0-S-AR, y `eval_direct` no tiene variante `present_q`: filtra las variantes en `evaluate.py` L356. R6 propone sustituir (ii) por (ii-a)/(ii-b) (AMEND-01, 06 §3.3). Por RES-4, la enmienda se redacta sobre la acción futura del rival según q-act frente a la tabla, en las mismas anclas, con el umbral fijado en V_a (163 partidas) y la evaluación en V_b (170). La composición con el predictor directo queda como secundaria |
| Secundarias de G1-q: NLL por componente, h=1 y 19, cambio de mando, ECE (L414-418) | Cubiertas por M1, M2 y M5 |
| `I_human` con veredicto separado (L419) | Se evalúa con el mismo modelo y el token a 0 (`q.json` `eval_regimes`) |
| Muestras por modelo 50 M; fracciones con las mismas muestras vistas (L231-234) | Se mantienen |
| Semillas de q: 0–4 (L246-252) | Se mantienen al 100 %. Al 10 y al 30 %, 0–2 (06 §4.4, F1-QC; el preregistro no fija semillas de q por fracción) |
| Uso de val: «selección… y diagnósticos de calibración; nunca métricas de puerta» (L65) | **Choque.** La fase 1 calcula G-F1 sobre V_b, que es val. R6 lo trata como cribado y deja la confirmatoria para la reserva (06 §3.3, «Dónde decide»). Me adhiero: nada de lo medido en V_b es G1-q |
| Enmienda «ya propuesta en PENDIENTE.md» (RUTA_SOTA_HALLAZGOS L60) | **Falsa.** PENDIENTE L22 propone leer G1-q (ii) sobre frames comprometidos, no riesgo y cobertura. R6 lo documenta como F15 |

---

## 8. Curva de datos al 10, 30 y 100 %

| Fracción | Partidas de train (medido) | Frames de train (medido) | Muestras vistas | Pasadas por frame (EST = 5·10^7 / frames) | Semillas |
|---|---:|---:|---:|---:|---|
| 10 % (bucket < 0,0606) | 216 | 2.120.781 | 49.999.872 | ≈ 23,6 | 0–2 |
| 30 % (bucket < 0,1818) | 613 | 5.991.770 | 49.999.872 | ≈ 8,3 | 0–2 |
| 100 % | 2.199 | 21.514.870 | 49.999.872 | ≈ 2,3 | 0–4 |

Fuente: [anexo](anexos/R2_comprobacion_val_fracciones_coste.txt). El subconjunto es el anidado del preregistro (`data.subset_train`, `data.py` L77-82; prueba existente `pilot/e1/tests/test_subset.py`).

- **El coste no baja con la fracción.** La ruta dice «menor que la fila anterior» (RUTA_SOTA_TRABAJO L37), pero el preregistro fija las mismas muestras vistas (L234). Con 23 pasadas al 10 % hay riesgo de sobreajuste. Lo contiene el checkpoint por pérdida en V_a, y por eso esa selección tiene que verse en el informe (paso elegido por fracción).
- **Métricas de la curva:** M1 (h = 7), M2 (D = 6) y M3-NLL en la zona de decisión (h = 7), en V_b e `I_full`, más las mismas en `I_human`.
- **Regla de lectura (PROPUESTA, descriptiva).** s1 = [M(10) − M(30)] / log10(613/216) y s2 = [M(30) − M(100)] / log10(2.199/613), en nats por década de partidas. «No se aplana» si s2 ≥ 0,5·s1 y el IC por partida de M(30) − M(100) excluye 0. EST de duplicar el corpus: ΔM ≈ s2·log10(2). Con tres puntos no se ajusta una ley de potencias de tres parámetros. No se extrapola más allá de ×2.
- Lo que no decide: esta curva es de q sobre humanos ranked, Fox ditto y 7 tarballs. No dice nada de fuerza de juego ni de un rival bot.

---

## 9. q derivado de políticas publicadas (línea base)

### 9.1 Candidatas

| Política | Pesos y licencia (DOCUMENTADO POR EL AUTOR) | Demora | Qué q ofrece | Extracción | Problemas |
|---|---|---|---|---|---|
| **Faynt-10M-Base** | HF `frisson-labs/Faynt-10M-Base` sha `c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee`, `license: mit`. La ficha añade: «**Offline use only.** Do not use or adapt Faynt for Slippi Online» (README L30). Es la etapa solo de imitación, sobre 839.942 replays ranked de `erickfm/melee-ranked-replays` (L68-79, L230) | 0 | q1 = p(u_{f+1} \| historia), modelo de humanos | Perspectiva cambiada (el rival como jugador controlado), historia real, ring cache de 256 frames. Logits de 728 (botones, gatillo y C-stick conjuntos) × 85 (stick principal condicionado) (L93, L186) | **Contaminación probable**: misma fuente que nuestro corpus y split propio de ~98/1/1 no publicado por partida (L79). Códec distinto |
| Faynt-10M-Expert / Arena | shas `2314a8c675503f8325653b6dc407b8d4ef6d62c4` / `96929127f522c3fe3fc4721bb6fd6f0236e06888`, MIT | 0 | El q de Faynt mismo, no de un humano: Expert se concentra en partidas ganadoras de rango alto y Arena sigue con RL (L230) | igual | Útil como **q-copia** solo cuando el rival en partidas es Faynt |
| MIMIC fox / fox-master | HF `erickfm/MIMIC` sha `992200ab91bd402894b0e9d5183304c956aaa15d`, MIT; transformer de 20 M sobre 180 frames, sin demora ([melee-llm docs/bots.md](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/bots.md), tabla «Bots») | 0 | q1 de humanos por rango | Ventana de 180 frames recalculada por frame | Mismo autor que el dataset: contaminación probable (INFERIDO). Códec sin verificar |
| **`fox_d18_imitation_v3`** (slippi-ai), **línea base principal** | Mismo repositorio HF. En `index-v1.json`: `agent_type: "IMITATION"`, `delay: 18`, Fox, `sha256` del ONNX `ce2ba072c88daa608b4a675979e866b95d9ddc7bda9240634b071d34277058f4`, publicado el 2026-10-09 | 18 | q de humanos Fox entrenado por imitación con 18 frames de demora. Su re-run da cadenas de 19 mandos desde los estados ≤ f; los D primeros sirven para D = 6, 12 y 18 | Re-run como en la fila siguiente. Es el rival muestreado del brazo **b-exacto-imitación** de A1 (`10_REVISION_CRITICA.md` §4) | Mismas dudas de ONNX, estado recurrente y frame skip. Contaminación por fuente común (RC-9). No es la política de los rivales RL (`fox_d18_ditto_v4`, `agent_type: "RL"`), sino su punto de partida por imitación (INFERIDO) |
| Phillip (slippi-ai) | HF `vladfi/phillip-models` sha `a5045c5347ec6788a0d6f0801cb8483b3e8d47ce`, MIT; código MIT `5ada33e9`. «Most models are RL-tuned»; demora integrada de 18–24 (bots.md). `gm` y `plat` = 21, no configurable (RC-5) | 18/21/24 | Una política entrenada por imitación con demora d **es** un q de humanos a h = d+1. El re-run desde h_{t−Ds} da «an exact sample of the delayed imitation policy's distribution over its next Ds + 1 actions … For the opponent this is precisely the model of the unknown queue we want» (`docs/plans/nash_policy_delay.md` L51-57) | Re-run del recurrente sobre los estados reales con la cadena real: la log-probabilidad de la cadena es la suma de las Ds+1 log-probabilidades por paso | Las ONNX publicadas son casi todas RL (no son modelos de humanos). Sin verificar: que la ONNX exponga el estado recurrente, el frame skip y la disponibilidad de checkpoints solo de imitación. Códec `axis_spacing=16` (`slippi_ai/jax/embed.py` L546-587) |
| HAL 250M | Pesos MIT, código sin licencia (bots.md) | 0 | Trozo de 4 acciones propias: q a h = 1..4 | — | Excluido mientras R9 no resuelva la licencia del código. 4 frames no llegan a D+1 ≥ 7 |

### 9.2 Cómo se extrae q de una política de un paso (Faynt, MIMIC, q-ctrl h=1)

- **NLL a un paso:** −log q1(u^riv_{f+1} | o^riv_{≤f}) en el códec común C*.
- **NLL de cadena en teacher forcing (TF):** NLL_TF(D) = −Σ_{k=1}^{D+1} log q1(u^riv_{f+k} | o^riv_{≤f+k−1}), con observaciones **reales**.
- **Interpretación (INFERIDO).** El motor de Melee es determinista dados los mandos y el RNG. Los estados reales f+1..f+k−1 son exactamente los que produciría el simulador con la cadena real del rival y la cola propia real. Así NLL_TF es la verosimilitud de la cadena real bajo «q1 ∘ dinámica exacta», salvo el RNG. Es el comparador offline del brazo b-exacto. Usa más información que q-seq, que no ve estados futuros. La diferencia NLL_seq(D) − NLL_TF(D) mide cuánto aporta el bucle cerrado. Para que la comparación sea simétrica, la misma TF se aplica a nuestra cabeza q-ctrl h=1.

### 9.3 Códec común C* (PROPUESTA)

Ocho bits digitales (A, B, X, Y, Z, L, R, D_UP), stick principal en la rejilla de 17×17 de slippi-ai (`axis_spacing=16` sobre [0, 1]) y C-stick en 5 clases (neutro y cuatro direcciones, con la zona muerta de `predictability.zone`, `pilot/e0/predictability.py` L35). Cada modelo proyecta su probabilidad sumando la masa de sus categorías finas en cada celda de C*. La masa OTHER de nuestro vocabulario (el top-512 cubre el 97,4 % del stick, [FLOORS_REPORT §1](../evidence/E0/floors/FLOORS_REPORT.md)) se reparte según la frecuencia en train de las celdas fuera del vocabulario dentro de cada celda de C*. Queda PENDIENTE verificar los centros de las 85 categorías de stick de Faynt (`controller_codec.py`, no leído) y su tratamiento del gatillo analógico.

### 9.3 bis Uso en A1 y q-copia

- **b-exacto-imitación (A1):** K = 4 cadenas de `fox_d18_imitation_v3` alimentan el simulador exacto. Es la línea base que un q aprendido debe batir en A2: b-directo o b-exacto con nuestro q frente a b-exacto-imitación, con los mismos rivales y celdas.
- **Offline, antes de A2:** NLL de cadena en teacher forcing (§9.2) y NLL de la acción del rival a h = D+1 de `fox_d18_imitation_v3` en V_b, frente a q-seq y q-act. Se etiqueta «contaminación probable» (RC-9).
- **q-copia:** contra un bot cuya política se conoce, como `fox_d18_ditto_v4` o `plat`, el modelo correcto del rival es esa política (`evidence/A4/model_contract.json` L97). Con Phillip, su cola es directamente observable en el simulador: es el brazo b-exacto-Phillip-cola, una prueba del arnés que debe igualar a d (RES-3).

### 9.4 Qué afirmaciones permite

Solo descriptivas: «q propio frente a q1 de Faynt-Base en C*, en V_b, con contaminación probable a favor de Faynt». Si nuestro q gana aun así, el resultado es robusto a la contaminación. Si pierde, no se puede separar la ventaja de escala (839.942 partidas frente a 2.199) de la memorización. Para limpiarlo haría falta la lista de partidas de train de cada política. Su existencia no está verificada. RC-9 vale también para la reserva independiente: la fuente común afecta igual a las 822 partidas selladas, así que ni siquiera la apertura única da una comparación limpia contra q publicados.

### 9.5 Licencias (SUPUESTO sobre R9)

Supongo lo siguiente:

- (a) Evaluar logits de Faynt, MIMIC y Phillip en local sobre replays y publicar métricas agregadas está permitido por MIT y no contradice el aviso «Offline use only», que veta Slippi Online. Por RC-6 ese aviso se trata como vinculante aunque esté en la ficha y no en el LICENSE.
- (b) El código de HAL no se ejecuta.
- (c) Descargar los pesos es una tarea posterior y no de esta tanda.

Si R9 concluye otra cosa, se retira la fila afectada de §9.1 y la conclusión principal no cambia.

---

## 10. Ficheros de `pilot/e1` que hay que tocar

Las líneas son de `7202bf25`. Nada de esto se ha implementado y todo es **PROPUESTA**. Para que la comparación con la ejecución sellada sea limpia, con las cabezas nuevas desactivadas cada cambio debe dejar `q.json` bit a bit igual.

| Fichero | Símbolo (líneas) | Cambio |
|---|---|---|
| `pilot/e1/models.py` | `CtrlHeads` (L401-417) | Sin cambios. Se reutiliza en q-seq |
| `pilot/e1/models.py` | nueva `QSeqDecoder` (tras L417) | GRU(128). `nll(c, u_true[B,L,14], u0, vis0) -> [B,L]` y `sample(c, K, gen, u0, vis0, V) -> [B·K, L, 14]`. OTHER conserva la celda previa |
| `pilot/e1/models.py` | `QModel.__init__` (L424-434) | Argumentos `seq_h=0`, `act_h=()` y `n_act=None`. Crea `self.seq` y `self.act_head = nn.Linear(hid, len(act_h)·(n_act+1))` solo si están activos |
| `pilot/e1/models.py` | `QModel.forward` (L436-448) | Devuelve lo mismo que hoy. Método nuevo `forward_route(win, stage, hide) -> dict(ctrl=…, c=trunk, act=…)` que reutiliza `self.encode` y `self.trunk` |
| `pilot/e1/train.py` | `build_parser` (L60-148) | `--q-seq-h`, `--q-act-h`, `--q-seq-w`, `--q-act-w` y `--val-subset {all,A}` (V_a para la pérdida de selección) |
| `pilot/e1/train.py` | `build_model` (L243-244) | Pasa los argumentos nuevos a `QModel` |
| `pilot/e1/train.py` | `Stepper.__call__`, rama `q` (L352-358) | Suma ℓ_seq (objetivo = filas H..H+18, ranura 1) y ℓ_act (objetivo `V.act` de la fila H−1+h, ranura 1), solo si están activos |
| `pilot/e1/train.py` | `main`, `val_loss` (L562-567 y siguientes) | Restringe `blk_va` a V_a cuando `--val-subset A` |
| `pilot/e1/train.py` | `load_q` (L703-715) | Reconstruye `QModel` con `seq_h`/`act_h` desde `config` y carga estricta |
| `pilot/e1/evaluate.py` | `eval_ctrl` (L406-456) | Añade los subconjuntos comprometido/decisión del puerto rival (`rec.commit.masks`) a las máscaras `all`/`change` (L444, L448, L453). Recoge la confianza para M5 |
| `pilot/e1/evaluate.py` | nueva `eval_q_chain` | M2 en lazo abierto (q-seq) y en TF (cabeza h=1 sobre ventanas reales desplazadas k frames) para D ∈ {6, 12, 18} |
| `pilot/e1/evaluate.py` | nueva `eval_q_action` | M3 con q-act a h ∈ {7, 13, 19}. Guarda por ancla (gid, puerto, h, confianza, acierto, NLL, comprometido) en un `.npz` para M4 y M5 |
| `pilot/e1/evaluate.py` | `eval_direct` (L351-401; filtro de variantes en L356) | Variante `present_qseq`: u^yo reales, u^riv de `q.sample_chains`, K = 8, mezcla de probabilidades, registro `_opp`/`_self`. Es la «variante `present_q` en `eval_direct`» que pide R6 (06 §4.3, punto 2) |
| `pilot/e1/evaluate.py` | `CommitTable` (L46-126) | Opción `per_port=True`, que reproduce `fit_port` de RELIABILITY, y conteos (contexto, acción) para p_T (§5). Hoy el ajuste junta los dos puertos (L82-95), a diferencia de RELIABILITY |
| `pilot/e1/q_riskcov.py` (nuevo) | — | M4 y M5 sobre el `.npz`: rejilla τ, V_a→V_b, Δcov/Δrisk, AURC, ECE10/15 corregido y Brier. Bootstrap por partida reutilizando `predictability_reliability.bootstrap_cells`/`bootstrap_deciles` (L92-156). Llama a `E.assert_split_allowed` y `E.assert_test_unopened` (`e1common.py` L111-115, L162-180) |
| `pilot/e1/q_external.py` (nuevo, posterior) | — | Adaptadores Faynt/MIMIC/Phillip → log-probabilidad en C* por ancla. Se ejecuta en el venv de cada política (patrón de `melee_llm/bots/server.py`). Lee solo train/val |
| `pilot/e1/configs/` | `q_route.json`, `q_route_f10.json`, `q_route_f30.json` (nuevos) | Copia de `q.json` + §3.3. `data_frac` 0,1 y 0,3. Mismo `max_steps` 48.828 |
| `pilot/e0/` | — | **Nada.** Se reutilizan `metrics.py`, `common.py` (incluido `assert_no_test`, L50-63) y `predictability.py` sin tocarlos |

---

## 11. Pruebas CPU necesarias

Van en `pilot/e1/tests/test_q_route.py`, con datos sintéticos (`synth_rows`, `small_models` de `test_e1.py` L39-71) y en segundos. Comando: `py -3 -X utf8 -m unittest discover -s pilot/e1/tests -v`.

| ID | Prueba | Criterio |
|---|---|---|
| T1 | Compatibilidad | `QModel` con `seq_h=0` y `act_h=()`: mismas claves de `state_dict`, mismo número de parámetros y salidas idénticas que el código actual con la misma semilla. Equivale a `test_q_head_input_dimension_matches_existing_prototype` (`test_prereg16.py` L147) |
| T2 | Causalidad temporal de q-seq | `nll(...)[:, k]` no cambia al perturbar `u_true[:, k:]`. Ninguna salida cambia al perturbar filas > f (como `test_q_bc_vhat_ignore_future`, `test_e1.py` L135-142) |
| T3 | `I_human` | Con `hide=True`, las salidas de q-ctrl, q-seq y q-act no cambian al alterar los mandos del rival en las 16 filas. Con `hide=False`, sí cambian al alterar f−3..f |
| T4 | NLL de cadena = suma de pasos | `nll` coincide con un bucle manual de CE por paso con tolerancia 1e-6 |
| T5 | Muestreo | Forma `[B·K, D+1, 14]`, reproducible con la misma semilla, OTHER conserva la celda previa, celdas decodificadas dentro de −80..80 |
| T6 | Objetivo de q-act | Con `persp` cambiada, el objetivo es la acción en f+h de la **ranura 1** (análogo a `test_q_target_is_f_plus_1_and_port_swap` de E0) |
| T7 | `present_qseq` | La ranura 0 usa los mandos reales. La ranura 1, los de la cadena. La mezcla suma 1. Con K=1 y una cadena igual a la real, coincide con `oracle_u` |
| T8 | `CommitTable(per_port=True)` | En datos sintéticos reproduce las claves y la confianza de `predictability_e1.fit_port` |
| T9 | p_T | Las filas suman 1. Su NLL coincide con `metrics.cond_nll` (`pilot/e0/models/metrics.py` L165) con α = 1 |
| T10 | `q_riskcov` | Confianzas sintéticas con riesgo y cobertura conocidos, τ elegido en A y aplicado en B, celdas vacías → `None`, bootstrap reproducible con semilla 20261121, ECE ≈ 0 en datos calibrados por construcción |
| T11 | Guarda anti-test | `q_riskcov` y `eval_q_*` lanzan `TestSplitAccess` con una partida de test o con `independent_test_opening.json`. El assert de E0 sigue presente (`test_e0_assert_still_present`, `test_e1.py` L221) |
| T12 | V_a | Con `--val-subset A`, ninguna fila de V_b entra en la pérdida de selección |
| T13 | Códec C* | La proyección conserva la masa (suma 1 ± 1e-9) y es determinista. Una celda 1/80 cae en una sola celda de C* |

---

## 12. Coste y orden de ejecución

| Paso | Recurso | Coste | Etiqueta |
|---|---|---|---|
| 0. Implementar §10 y pasar T1–T13 | CPU local | horas-persona; segundos de CPU | PROPUESTA |
| 1. Perfil de `q_route` (2.000 pasos, `--no-eval`) | 4090 o GPU local | 45 s ×(1+x) en la 4090; x = sobrecoste de las cabezas nuevas, sin medir | EST; **obligatorio** porque la arquitectura cambia (R6 lo marcaba como «0–1» ejecuciones) |
| 2. F1-Q: `q_route` al 100 %, semillas 0–4 | 4090 | 5 × 1.100 s = 1,53 h a ritmo de q base (fórmula: 45,064 s / 2.000 pasos × 48.828 pasos; [VALIDATION_COST_PROJECTION](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L17) | EST |
| 3. F1-QC: al 10 y al 30 %, semillas 0–2 | 4090 | 6 × 1.100 s = 1,83 h | EST |
| Total de q (pasos 2-3) | 4090 a 0,89 USD/h | 3,36 h ≈ 2,99 USD ×(1+x) | EST |
| Igual en la GPU local | RTX 5070 Ti | 3,36 h × 8,42 = 28,3 h (8,42× = aceleración de q base, [RUNPOD_4090_CAL_SUMMARY](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md)) | EST |
| 4. Evaluación de q (M1, M2, M3 con q-act) | GPU | 0,040 h por ejecución en val completo para el evaluador q actual (VALIDATION_COST_PROJECTION L28), menos con 256 anclas | EST; M2/M3 sin perfilar |
| 5. Predictor directo + q-seq (M3/M4 compuestos) | GPU | Sin perfilar: depende del brazo de predictor directo (R3) | PENDIENTE |
| 6. M7 en el banco de latencia | CPU con 2 hilos | minutos | PENDIENTE |
| 7. q de políticas publicadas | venvs propios y pesos (fuera de esta tanda) | Sin medir | PENDIENTE |

Dependencias: 0 → **[resultado de A1, RES-1]** → 1 → (2 ∥ 3) → 4. El paso 5 necesita 2 y el checkpoint del predictor directo. El 7 necesita la decisión del usuario de descargar pesos y la resolución de R9. La parte offline de `fox_d18_imitation_v3` del paso 7 puede adelantarse a A1, porque solo necesita el ONNX y CPU. Solo el paso 0 y esa evaluación son independientes de A1.

- **1.100 s es una cota conservadora.** Esa cifra cuenta el arranque en cada tramo de 2.000 pasos. Contándolo una sola vez salen ≈ 15,4 min por ejecución (`10_REVISION_CRITICA.md` §1.7).
- **El presupuesto canónico de la fase 1 es el de R7 (RES-10):** ≈ 5,5 h puntual y ≈ 15,8 h prudente. Las cifras de esta tabla son el componente q de ese presupuesto, más el sobrecoste x de las cabezas nuevas, que R7 debe añadir.

---

## 13. Afirmaciones de la ruta que hay que corregir o matizar

| # | Afirmación (fichero y línea) | Qué dice la fuente primaria |
|---|---|---|
| 1 | H2: «q supera la cobertura del 15,86 % … con un riesgo del 1,48 %» (RUTA_SOTA_HALLAZGOS L60; TRABAJO L43) | La tabla predice **acciones** (`predictability_reliability.py` L36-77) y q **mandos** (`models.py` L420-448). Hacen falta q-act o la composición con la dinámica. Además, 15,86 % y 1,48 % salen de todos los frames de val y de tablas por puerto, no de las anclas de los modelos (L159-176 frente a `e1common.py` L66-67) |
| 2 | «Requiere una enmienda de G1-q, ya propuesta en PENDIENTE.md» (HALLAZGOS L60) | PENDIENTE L22 propone otra cosa: leer (ii) sobre frames comprometidos |
| 3 | «q al 10 y al 30 % … Menor que la fila anterior» (TRABAJO L37) | `preregistration.json` L234: las fracciones usan las mismas muestras vistas. El coste es igual |
| 4 | «Los modelos nuevos predicen en una pasada a f+D … La predicción directa en CPU con dos hilos cumple» (HALLAZGOS L27) | El banco midió el directo con un único mando del rival mantenido D+1 frames (`wm_models.py` L469-470; PC_TIMING_REPORT L80). No hay medición de un q que genere cadenas |
| 5 | «Con los mandos del rival muestreados de q, el error de W0 es del 41,3 %. Con los reales, del 22,5 %» (HALLAZGOS L24) | Las cifras son correctas, pero mezclan el puerto propio y el del rival (`cal_checkpoint_eval.py` L253-291) y son de h = 4 y 8, no de D+1. El error del rival por separado no se midió (EST ≈ 60 %, K9) |
| 6 | «W0-S acierta el 64,2 % … Lo que falta es saber qué pulsará el rival» (HALLAZGOS L23) | `persist_u` congela también los mandos propios ([FLOORS_REPORT §4](../evidence/E0/floors/FLOORS_REPORT.md)). La caída de 64,2 a 32,4 no aísla al rival. La comparación que lo aísla es la del punto 5 |
| 7 | «Los pesos de Faynt tienen licencia MIT con la restricción «offline use only»» (HALLAZGOS L39) | La ficha declara `license: mit`. «Offline use only» es un aviso de uso en la ficha (README L30), no una cláusula del LICENSE, que es MIT. Por RC-6 se trata como vinculante |
| 8 | b-exacto «no depende de q aprendido» (TRABAJO L45) frente a «mandos del rival muestreados de q» (HALLAZGOS L49) | Contradicción interna (también la señala R6). Además, el q de la fase 1 modela **humanos**, y los rivales de la fase 3 son `cpu:9` y `phillip` (TRABAJO L59). Contra un bot, el q adecuado es la propia política del bot (q-copia, `model_contract.json` L97). Contra `cpu:9`, que reacciona a 0 frames, el lazo abierto no vale. Las puertas offline sobre humanos no validan q contra esos rivales |
| 9 | «C. Modelo del rival calibrado: Nadie lo publica» (HALLAZGOS L13) | Calibrado y medido, nadie. Pero slippi-ai ya muestrea la cola desconocida del rival con su política retrasada (`nash_policy_delay.md` L51-57). Es un q-seq de humanos, sin métricas de calibración publicadas |
| 10 | H5: «si la mejora no se aplana…» (HALLAZGOS L66) | Con tres puntos no hay ajuste posible. Hace falta una regla fijada antes de entrenar (§8) |
| 11 | «H2 falla y b-oráculo gana → … un q derivado de políticas publicadas» (HALLAZGOS L84) | b-oráculo ≡ d por construcción (RC-7, RES-3), así que la condición no informa. El q derivado de políticas publicadas pasa a línea base de A1 con `fox_d18_imitation_v3` (§9.1), no a remedio posterior |

Confirmado: los 18 minutos por ejecución de q son correctos como entrenamiento del q base (1.100 s; [anexo](anexos/R2_comprobacion_val_fracciones_coste.txt)). No incluyen las cabezas nuevas ni la evaluación compuesta.

---

## 14. Supuestos sobre otros roles

- **SUPUESTO sobre R6** (enmiendas y contrato): adopto AMEND-01 (ii-a)/(ii-b), la rejilla τ, V_a/V_b y el margen de 0,005. La discrepancia de la primera pasada queda resuelta por RES-4: el contrato debe referenciar `q_route` y no `configs/q.json`, y la enmienda debe usar q-act como predictor decisor. Añado los tamaños medidos: V_a = 163 y V_b = 170.
- **SUPUESTO sobre R3** (`03_PREDICTOR_DEL_PRESENTE.md`): el predictor directo es `W0SDirect` con `u_seq` de los dos jugadores y offsets que incluyen D y D+1. Consume K cadenas de `q.sample_chains` (sus D primeros pasos, RES-2) y agrega con la media de probabilidades. Los ítems (RES-5) son cosa suya.
- **SUPUESTO sobre R10 y el responsable de A1:** b-exacto-imitación muestrea `fox_d18_imitation_v3` con el re-run de §9.1. Si su ONNX no expone el estado recurrente, el re-run no se puede hacer y la cadena habría que sacarla de otra forma.
- **SUPUESTO sobre R9** (licencias): §9.5.
- **SUPUESTO sobre R7** (presupuesto): uso 0,89 USD/h y la aceleración 8,42× de q base. Las cabezas nuevas tienen un sobrecoste x sin medir.
- **SUPUESTO sobre el rol del protocolo de partidas:** cualquier afirmación en partidas se publica en `I_full` y en `I_human` (§2), y contra bots el q es q-copia o se declara el desajuste.

---

## Reconciliación con R10 y con otros roles

| Ítem | Estado en este documento |
|---|---|
| RC-1, RC-4 (E32 en Yoshi; la granja exige Linux y CUDA) | No aplica: el documento no usa cifras de E32 ni el arnés |
| RC-2 (`cpu:9` solo en Dolphin) | Incorporado en §3.2 |
| RC-3, C-17, RES-8 (revisión de melee-llm) | Incorporado: claim R2-023. Cito `docs/bots.md` en `f274f930`. Para el arnés vale `ef8ff4ac` (RES-8), que no afecta a lo citado aquí |
| RC-5, C-8 (Phillip 21 frames; solo 18/21/24) | Incorporado en §3.2 y §9.1 |
| RC-6 (aviso de Faynt vinculante) | Incorporado en §9.5 y §13 fila 7 |
| RC-7, C-7 (mando frente a acción; q sin secuencias) | Incorporado: q-act y q-seq (§3.2) y decisor q-act (§6.2) |
| RC-8 (fracciones igual de caras) | Incorporado en §8. **Desacuerdo con R10 T-18**, que califica de «C» «q al 10 y 30 %: menor coste»: el preregistro fija las mismas muestras vistas (`preregistration.json` L234). RC-8 ya lo resuelve en ese sentido |
| RC-9 (fuente común también para slippi-ai y HAL, y para la reserva) | Incorporado en §0, §9.1 y §9.4 |
| RES-1 (q condicionado a A1) | Incorporado en la cabecera y §12. **De acuerdo**, con un matiz: la fase cero en CPU y la evaluación offline de `fox_d18_imitation_v3` no dependen de A1 y conviene hacerlas antes. Así, si A1 da efecto, A2 arranca sin esperar código |
| RES-2 (convención F+1+D) | Incorporado en la cabecera, §0 y §3.2: cadena f+1..f+D, q-act h = D+1 |
| RES-3 (b-oráculo es prueba del arnés; reserva = persist o imitación) | Incorporado en §9.3 bis y §13 fila 11 |
| RES-4 (q_route canónico; enmienda sobre q-act; V_a 163 / V_b 170) | Incorporado en §6.2, §7 y §14 |
| RES-5 (ítems) | No aplica a q: corresponde a 03 (§3.1) |
| RES-10 (presupuesto canónico de R7) | Incorporado en §12 |
| R10 §3.3 (q de humanos frente a rivales bot) | Incorporado en §3.2 y §9.3 bis: b-exacto-imitación con `fox_d18_imitation_v3` como línea base y q-copia o la cola de Phillip contra bots |
| C-4 (plan de reserva) | Incorporado en §9.3 bis |
| C-5 (hipótesis conjuntas en b-directo) | Incorporado: q-seq y `sample_chains` (§3.2, §4). Los ítems quedan en 03 |
| C-13 (coste de K hipótesis con Faynt) | No aplica a q: es coste de la política. M7 mide solo q |
| C-15 (matices) | Incorporado en §13 filas 6 y 9 |
| C-16 (decisiones a la vista de lo exploratorio) | Incorporado en §3.1 |
| R10 §1.7 (15,4 min frente a 18) | Incorporado en §12 |
| C-1…C-3, C-6, C-9…C-12, C-14, RES-6, RES-7, RES-9, RES-11 | No aplican a esta pieza. RES-11 se cumple: documento y claims en español |

## Qué no se pudo verificar

- El sobrecoste de entrenamiento y de latencia de q-seq y q-act: no hay código ni perfil.
- Si las ONNX de `vladfi/phillip-models`, incluida `fox_d18_imitation_v3`, exponen el estado recurrente (necesario para el re-run) y qué frame skip usan. Sí está verificado que `fox_d18_imitation_v3` figura en `index-v1.json` como `IMITATION` y `delay: 18`.
- El códec de Faynt (centros de las 85 categorías de stick, gatillo analógico; `controller_codec.py` no leído), si Faynt usa el mando del rival que su ficha lista en `p1` y si publica su split por partida.
- El códec y los datos de entrenamiento de MIMIC. Su contaminación es una inferencia por autoría del dataset.
- El clon local de melee-llm está en `f274f930508af32498912d4583ed6040c7d196b9`, no en el `7e179081…` de `ops/clone_inventory.txt`. Cito lo leído en `f274f93`.
- Sin descargar pesos no se puede comprobar que el q de una política publicada mejore al nuestro en C*.
- El número de eventos por puerto en K9 (por eso queda como INFERIDO).

## Qué cambiaría esta conclusión

- Si el perfil de q-seq costara más que el predictor directo entero, o si M7 superara los 10 ms p99 con K = 4 y D = 18, habría que pasar a Q-HOLD o a K menor y medir cuánto se pierde con M2.
- Si Q-OPEN-SEQ y Q-CLOSED dieran la misma NLL de cadena a D = 6 y 12, el lazo abierto quedaría validado. Si la diferencia fuera grande, la cadena necesitaría estados imaginados y el predictor directo perdería su ventaja de latencia.
- Si q-act igualara a la composición «directo + q-seq» en M3 y M4, el cribado podría hacerse en una sola pasada y R3 dejaría de ser una dependencia de la puerta.
- Si Faynt publicara su lista de partidas de train, §9 pasaría de descriptivo a comparación limpia.
- Si R9 restringiera el uso local de Faynt o de Phillip, desaparecería la línea base publicada, pero la especificación propia no cambiaría.
- Si el usuario exigiera G1-q (i) con `q.json` estricto, harían falta 5 ejecuciones más (≈ 1,53 h EST).
- Si A1 no muestra efecto con b-exacto-persist ni con b-exacto-imitación, no se entrena q a 50 M (RES-1). Esta especificación queda como diseño archivado y la fase cero no se usa.
- Si b-exacto-imitación igualara a b-exacto-Phillip-cola, la línea base publicada ya bastaría contra Phillip. Un q propio solo se justificaría contra rivales humanos.
