# R10 · Revisión crítica de la ruta hacia el estado del arte

**Conclusión: el objetivo B (jugar con demora impuesta) sobrevive, pero la prueba central H1 tal como está escrita no.** Su premisa empírica (Faynt gana 48/48 sin demora, 0/48 con un frame y 0/48 desde cuatro con `own=1`) es una medición de un checkpoint **Yoshi** de RL no publicado (`yoshi-rl-1`, paso 1000) contra el Fox anti-Yoshi de Phillip, no de Faynt-10M-Arena en Fox contra Fox. El comportamiento de Faynt Fox bajo demora no lo ha medido nadie. A eso se suman tres defectos de diseño que hay que corregir antes de sellar nada: el brazo b-oráculo es idéntico a d por construcción, el plan de reserva «si falla q se juega con b-exacto» usa q, y el brazo b-directo con K hipótesis del rival no tiene mecanismo (q no genera secuencias conjuntas de D mandos y el encoder congelado no predice los láseres que Faynt lee). Las cifras de coste (57 min, 18 min) están bien calculadas, pero la de 57 min mide sobre todo un brazo que la propia ruta abandona.

Rol: R10, escéptico e independiente. No he leído los documentos 01…09 de `ruta_sota/`. Fuentes primarias: código y documentos de `sources/` en las revisiones indicadas, `evidence/`, `pilot/` y consultas web de solo lectura del 2026-11-22. Comprobaciones aritméticas: [anexos/R10_comprobaciones.py](anexos/R10_comprobaciones.py) → [anexos/R10_comprobaciones.out.txt](anexos/R10_comprobaciones.out.txt) (SHA-256 `db34fa9d29155a781a5b91c527cd8c7243620309a03555323365d2331701bede`, Python 3.14.2, `-X utf8 -I`, lee solo `result.json` de validación).

Revisiones citadas:

| Fuente | Revisión | Nota |
|---|---|---|
| mateo19182/melee-llm (clon local) | `f274f930508af32498912d4583ed6040c7d196b9` | `ops/clone_inventory.txt` dice `7e179081…`; el clon está en `f274f930`. HEAD remoto hoy: `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` (PR #114, 2026-11-22) |
| mateo19182/melee-brute | `9662ec973b9e077ff7b0ff89d6db950f53c11653` | |
| vladfi1/slippi-ai | `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` | |
| HF `vladfi/phillip-models` | `a5045c5347ec6788a0d6f0801cb8483b3e8d47ce` | `index-v1.json` |
| HF `frisson-labs/Faynt-10M-Arena` | `96929127f522c3fe3fc4721bb6fd6f0236e06888` | ficha `README.md` |
| ericyuegu/hal ramas `o65-*`, `o63-delay-posttrain` | `o63-delay-posttrain` = `2121c13da407a17986ca5cf97ea0771b2cbde4d0` | solo existencia de ramas, vía `gh api` |

Abreviaturas: **RSH** = [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md), **RST** = [RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md). `L` = línea del fichero.

---

## 1. Los siete puntos de especial cuidado

### 1.1 E32: cifras correctas, sujeto equivocado

`docs/experiments/E32-yoshi-rl.md` @ `f274f930`:

- L3: título «Faynt-style RL for a Yoshi». L21: el punto de partida es Faynt 10M Arena y L30 dice que el aprendiz juega **Yoshi**. L32: los rivales del entrenamiento son agentes de Phillip «at their own 18 frames of delay».
- L113: la demora la implementa `farm.faynt delay=N`: «the pad chosen after reading frame F lands on frame F + 1 + N». La medición se hizo en la granja del simulador, no en Dolphin ni en el bench.
- L115–120: «**Step 1000** against the **anti-Yoshi Fox**, 48 games per row»:

| Demora | 0 | 1 | 2 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| Tal cual | 48 | 0 | 0 | 0 | 0 | 0 |
| `own=1` | 48 | 42 | 20 | 0 | — (no medido) | 0 |

- L122: el Arena **publicado** (también como Yoshi) «fails the same way: 11 wins at no delay, 0 at 1 and at 10». Con `own=1` no se midió.
- El paso 1000 no es público: E32 L8 da `runs: yoshi-rl-1`, el README de experimentos (regla 4) dice que los runs están en `data/train/runs/` «not in git», y `GET https://huggingface.co/api/models?author=mateo19182` devuelve `[]` (consulta del 2026-11-22).

Rivales de E32 en Dolphin (L92–104): diez agentes, todos contra el **Yoshi**. Ninguna fila es un Fox ditto de Faynt.

Afines:

- **E16**: HAL como aMSa (Yoshi) con demora 3, 6 y 10 da 135, 87 y 176 Elo frente a 403, con 13–18 partidas por demora (L23–31).
- **E22**: la demora 10 le cuesta a HAL 13 de 30 victorias (23 → 10), y reponderar los desfases no recupera nada (8/30) (L63–74).
- **E23**: DIDA abandonado tras 167 de 288 partidas, sin entrenar (L46–50).
- **E24**: con demora 10 la granja da 20/192 y Dolphin 7/60 (L58).
- **E28**: Faynt en la granja con entradas idénticas a Dolphin; Fox Arena contra Expert 64/64 y 512/512 (L41–42). Usa GPU y grafo CUDA.
- **E29**: «Faynt Arena **Fox** vs Phillip gm 64/64 farm, 349/349 bench» (L43), **sin demora para Faynt**.
- **E31**: el simulador reproduce 406 de 411 partidas de Dolphin (L39).

**Lo que falta:** ningún documento mide Faynt-10M Fox, publicado, con demora y contra un Fox. E27 L61 lo dice: «Untested: delay (the Faynt wrapper has none)».

Novedad del 2026-11-22 (DOCUMENTADO POR EL AUTOR, cuerpo de los PR):

- [PR #112](https://github.com/mateo19182/melee-llm/pull/112) (`e8dc8a4090b5c7c90b8b7c940b63e496018b27cb`) añade `farm.rl --delay`.
- [PR #114](https://github.com/mateo19182/melee-llm/pull/114) (`ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`) recoge que `yoshi-rl-2-delay` «improved within each level (2 frames 0.66 → 0.78 wins, 4 frames 0.07 → 0.15) but won nothing from 6 frames on».

E33 está en marcha, aunque todavía no tiene fichero en `docs/experiments/`.

### 1.2 El modo simulador sí necesita la ISO

- `docs/simulator.md` L7 (melee-llm): «Its game data is extracted from our ISO and stays local». L116: `python -m melee_sim.extract_data --iso ~/melee.iso   # writes data/ (118 MB)`.
- melee-brute `README.md` L53–57 y `BRUTE.md` L13 («your own NTSC 1.02 ISO») y L19.
- `melee_llm/sim/runner.py` L31–51 construye un `World` a partir de `melee_sim`, que carga esos datos.

Conclusión: no hay partidas, ni en el simulador ni en Dolphin, sin la ISO (SOPORTADO).

Requisitos adicionales que la ruta omite:

- **Linux para take-back y búsqueda.** `BRUTE.md` L19 («The search calls need Linux») y L152 («Take-back and the search need Linux: they use page protection and `fork`»). `python -m melee_brute bench` cronometra «a frame, a checkpoint, a rollback» (BRUTE.md L57), así que en Windows no está claro que funcione (NO VERIFICADO).
- **Toolchain.** BRUTE.md L13 pide GCC, GNU Make y binutils.
- **GPU para la granja.** `train/farm/faynt.py` L224 carga el modelo con `.cuda()` y graba el paso con grafo CUDA (L70–166). Las rutas de la granja son de Linux (`/mnt/data/...`, `.venv/bin/python`, `docs/simulator.md` L80, L92).
- **Sin CPU del juego.** `melee_llm/sim/runner.py` L28 (`raise ValueError(f"port {p}: the simulator has no in-game CPU")`) y `docs/simulator.md` L33 y L68.

### 1.3 Qué consume realmente Faynt y si puede recibir un estado sintético

**Ruta del bench o de un partido** (`melee_llm/bots/agent.py`, `server.py`, `bot_faynt.py` @ `f274f930`):

- El agente del proceso padre **no pasa el `GameState`** al bot. `BotAgent.begin` (agent.py L135–144) reenvía los **bytes crudos de eventos Slippi** capturados por `ConsoleTap` (L25–56; en el simulador, el tap del `World`, L105–109).
- El hijo reconstruye el `GameState` con su propio libmelee (`server.py` L41–58, `Replayer.feed`).
- Además, agent.py L162–163 exige `reply["frame"] == gs.frame` y lanza `RuntimeError` si no coinciden.

Para inyectar un presente predicho hay dos opciones:

- (a) codificarlo como eventos Slippi, reutilizando el escritor `melee_llm/sim/slippi.py`;
- (b) un agente nuevo, en el mismo proceso, que llame a `Bot.act` con un `GameState` construido a mano y con `frame` igual al real.

En la **granja**, `FayntBrain.decide` (`train/farm/faynt.py` L237–253) recibe `states[lane]`, que son `GameState` de libmelee. Ese es el punto de inyección más simple, pero obliga a modificar código de la granja, que no es el `World` del bench.

**Qué lee Faynt** (`bot_faynt.py` L78–101, junto con slippi-ai `slippi_db/parse_libmelee.py` L37–162):

- De **cada jugador**: `percent, facing, x, y, action, invulnerable, character, jumps_left, shield_strength, on_ground`, la nana y el **mando** (`main_stick`, `c_stick`, `l_shoulder`, `processed_button`).
- También el **mando del rival** (L90–92 aplica `player()` a p0 y p1).
- `stage`, `randall` (calculado desde `game.frame` en Yoshi's Story) y `fod_platforms`.
- **15 ranuras de ítems** (`exists, type, state, x, y`), asignadas con **estado** por `spawn_id` (`ItemAssigner`, `parsing_utils.py` L60–86). Los láseres de Fox son ítems.

**Estado interno recurrente:**

- Faynt guarda una caché KV en anillo de 256 frames con posiciones RoPE (`bot_faynt.py` L108, L113–116; ficha HF L129–134).
- El `Parser` conserva la asignación de ranuras de ítems.
- `own=1` sustituye solo `p0.controller` por el último mando elegido (L110–111).

**Cabeza de mando.** La ficha HF, L116, dice «728 joint-controller categories, then 85 main-stick categories». Es decir, una salida en dos etapas condicionadas.

**Consecuencias** (INFERIDO a partir de lo anterior):

1. **Ítems.** El encoder base que la ruta congela no tiene ranuras de proyectiles. El alternativo las tiene solo en la historia, «no se realimentan ni se leen del futuro» (`W0_DIRECT_RESULT.md` L30). El presente predicho saldría sin láseres o con láseres envejecidos.
2. **Mando del rival.** Hace falta el mando del rival en f+D (lo da q) y el propio en f+D, que se conoce por la cola.
3. **K hipótesis.** Exigen K cachés KV independientes. Promediar probabilidades obliga a mezclar la etapa conjunta de 728 categorías y luego la condicional del stick, ponderada: p̄(c₁)=meanₖ pₖ(c₁) y p̄(c₂|c₁) ∝ meanₖ pₖ(c₁)·pₖ(c₂|c₁). Eso no sale de `model.step`, que devuelve un mando ya muestreado.
4. **Coste.** Faynt 10M en CPU con 8 hilos tarda 8,1/10,3/11,5 ms (p50/p95/p99) por frame (`docs/bots.md` L52). Con K=8 en CPU se sale del frame de 16,7 ms. En GPU por lotes no está medido para este uso.
5. **Campos que W0 no modela.** `invulnerable` (W0 tiene `hurtbox` con 3 clases, `pilot/e1/e1common.py` L185 y L196–197, y la correspondencia no está verificada). Además, la clase OTHER del vocabulario de 179 acciones habría que traducirla a una acción válida.

### 1.4 La demora de Phillip no es configurable en los pesos publicados

- `melee_llm/bots/bot_phillip.py` L37–42: `build_agent(..., console_delay=0)` y `self.delay = policy.delay`.
- slippi-ai `onnx_policies.py` L323: `self._delay = policy_config['delay']`, leído de los metadatos del ONNX.
- `eval_lib.py` L129–134: `self.delay = policy.delay - console_delay` y `ValueError` si `console_delay > policy.delay - batch_steps + 1`.

La **reacción total** es la demora con la que se entrenó el modelo. `console_delay` solo traslada una parte de esa cola al entorno; no la reduce.

Demoras publicadas (`index-v1.json` @ HF `a5045c53…`): solo 18, 21 y 24. Por modelo:

- `gm`, `plat`, `diamond`, `master`, `super-gm`, `gold`, `silver` y `bronze`: **21**;
- Fox específicos `fox_d18_ditto_v4`, `fox_d18_imitation_v3`: 18;
- `fox_d24_ditto_v4`: 24.

Entrenar otra demora es posible en código: la delay es un parámetro de entrenamiento (`docs/plans/q_function_delay.md`, `nash_policy_delay.md`). Pero exige datos y entrenamiento propios.

Consecuencias:

- «Igual demora» contra Phillip gm solo existe a D=21, que no está en la rejilla de la ruta (2, 4, 6, 12, 18).
- Contra Phillip, el futuro del rival hasta 21 frames **ya está decidido** y es legible en `DelayedAgent.peek_n` (`eval_lib.py` L165). Eso abarata un oráculo, pero también significa que q, entrenado con humanos, modela a un rival distinto del que tendrá delante.

### 1.5 El 84,9 % de error de W1-L

Fuente: `evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md` L26 y `CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md` L49–63.

Qué mide exactamente:

- error de `argmax` del **decodificador** sobre el latente **predicho** ẑ, desenrollado dos bloques de 4 frames;
- con mandos reales de ambos (`oracle_u`), en los frames de evento (cambio de acción);
- en h4 y h8, media por partida;
- **semilla 0, 2.000 pasos con lotes de 1.024**, 24 partidas de validación y 6.144 anclas (`result.json`: `seed 0`, `anchors_per_game 256`).

W0-S-AR obtiene 0,22516 en las mismas anclas y condición. La comparación «mismas condiciones» es legítima.

Lectura de la ruta (RSH L28): «apunta a colapso o a un decodificador sin entrenar». La segunda mitad es **falsa**:

- el decodificador se entrena conjuntamente con `dl` sumado a la pérdida, sobre `sg(z)` del encoder (`pilot/e1/train.py` L396–408; `models.py` L505–508);
- se entrena sobre z **verdadero** y se evalúa sobre ẑ **predicho** (`cal_checkpoint_eval.py` L311–319).

Otra lectura más simple que la ruta no considera: el predictor se parece a «copiar el último bloque». Si ẑ ≈ z del último bloque, el decodificador devuelve la acción actual, y en un evento la acción actual es error por definición. Una sonda de colapso (varianza, rango efectivo, coseno) **no detecta** ese modo.

Tampoco vale el «2.000 pasos» como explicación: W0-S-AR tuvo los mismos pasos y obtuvo un 22,5 %. Que el 84,9 % quede por debajo del suelo trivial de E0 (acierto 0,289, `FLOORS_REPORT.md` L295) es un indicio de fallo de tubería o de desajuste z/ẑ, no de un veredicto sobre JEPA. En eso la ruta acierta.

### 1.6 Los 57 minutos de validación

RST L28: 246,85 s × 333/24 = 57,1 min y × 5 = 4,76 h. La aritmética es correcta (anexo §2). Pero el desglose de `result.json` muestra a qué corresponde:

| Componente | s | % |
|---|---:|---:|
| W0-S-AR `present_q` K=8 | 213,80 | 86,6 |
| W0-S-AR `oracle_u` | 16,64 | 6,7 |
| W1-L | 7,66 | 3,1 |
| q | 5,67 | 2,3 |

- El 93 % es W0-S-AR, el brazo que la ruta abandona (RSH L71). Sin él, la misma medida da **3,8 min** para 333 partidas.
- La cifra **no** cubre el contrato nuevo: q en h19, régimen `I_human`, ECE, riesgo-cobertura, predictor directo con q, curva de datos.
- Usa 256 anclas por partida: 85.248 anclas, el 10,6 % de las 805.808 de la validación completa. La unidad sigue siendo la partida, pero crece la varianza dentro de cada partida.
- Se midió en la GPU del portátil, no en la 4090.
- La comparación con las 35,6 h anteriores (`VALIDATION_COST_PROJECTION.md` L86) mezcla tres cambios a la vez: 6 frente a 125 runs, 9,45 veces menos anclas y otro conjunto de métricas.

Veredicto: MATIZADA. Es una cota superior para un conjunto de métricas que ya no se quiere, y no una estimación del contrato nuevo.

### 1.7 Los 18 minutos por ejecución de q

RST L36: 50·10⁶/1.024 = 48.828 pasos; × 45,064 s/2.000 = 18,3 min; × 5 = 1,53 h. Es correcto.

- 45,064 s es `total_seconds` con arranque incluido (`RUNPOD_4090_CAL_SUMMARY.json` L63: `train_seconds` 37,588). Con el arranque contado una sola vez salen **15,4 min** (anexo §3). Los 18 min son conservadores.
- Excluye la evaluación.
- Equivale a 10 veces los 4.883 pasos del contrato reducido, así que exige un sello nuevo.
- En la GPU local, la medida comparable (CAL01_Q.md L19) fue de 2,15 h por ejecución, con estrangulamiento térmico (91 °C).

Veredicto: CONFIRMADA con matices.

---

## 2. Veredicto afirmación por afirmación

C = CONFIRMADA · M = MATIZADA · F = FALSA · NV = NO VERIFICABLE. Las PROPUESTAS sin contenido fáctico se valoran por su coherencia interna.

### 2.1 RUTA_SOTA_HALLAZGOS.md

| # | Ubicación | Afirmación | Veredicto | Fuente primaria y motivo |
|---|---|---|---|---|
| H-01 | L3 | El único SOTA disputable es Fox contra Fox con demora impuesta | M | Razonable (INFERIDO). Pero «igual demora» contra el titular solo existe a D=21 (§1.4) y el tablero no impone demora (API `/api/bench`, `standings.generated` = 1794914445 = 2026-11-17 11:20 UTC, consultada el 2026-11-22) |
| H-02 | L3, L12 | «El mejor bot sin demora se hunde» / «Faynt pierde todo a partir de 1 frame» | F para Fox | E32 L115–122: medido en Yoshi (paso 1000 no publicado y Arena 11→0) contra el Fox anti-Yoshi. Faynt Fox bajo demora no está medido (E27 L61) |
| H-03 | L3, L12 | Nadie ha comparado agentes a igual demora | M | El bench tiene Phillip gm contra Phillip plat, ambos a 21: 45/45 (E29 L42) y en la granja 64/64. Lo no medido es comparar familias distintas a igual demora en 6–18 (búsqueda no exhaustiva) |
| H-04 | L3 | Ningún competidor usa un modelo del rival | M | slippi-ai `nash_policy_delay.md` L52–57 (@`5ada33e`) muestrea las cadenas ocultas del rival con la política de imitación («For the opponent this is precisely the model of the unknown queue we want»), solo en entrenamiento (L58–61). El Phillip histórico usaba un predictor de estado ([CRITICAL_REVIEW.md](../deliverables/CRITICAL_REVIEW.md) §7 D-1). Válido para «para jugar en inferencia» |
| H-05 | L11 | Faynt 10M-Arena 370-0, Elo > 3326 | C | DOCUMENTADO POR EL AUTOR del tablero; [leaderboard.md](../research/landscape_2611/leaderboard.md) L62 |
| H-06 | L11 | Phillip gm queda a unos 780 Elo | M | 3326 − 2549 = 777 **como cota inferior** (leaderboard.md L62–63) |
| H-07 | L11 | Sin demora y viendo el mando actual del rival, el predictor no tiene nada que predecir | C | INFERIDO coherente: `bot_faynt.py` L90–92 lee el mando del rival. Queda el frame inherente F→F+1, para el que Faynt ya está entrenado |
| H-08 | L11 | Faynt: ~840.000 partidas de imitación, RL con 96 emuladores | C / NV | Ficha HF L104: 839.942 replays. Los «96 emuladores» proceden de [competitors.md](../research/landscape_2611/competitors.md) L38 y no los he comprobado en el paper |
| H-09 | L11 | Nuestro corpus tiene 3.660 partidas | C | [TRABAJO_REALIZADO.md](../TRABAJO_REALIZADO.md) L18 |
| H-10 | L12 | Phillip gm está diseñado para 18–24 frames | M | `index-v1.json`: gm = **21** (y plat 21). Solo existen 18/21/24 |
| H-11 | L13 | Nadie publica un modelo calibrado del rival; la tabla es la única referencia | M | slippi-ai publica políticas de imitación (`fox_d18_imitation_v3`) que son modelos del rival, aunque sin calibración publicada |
| H-12 | L13 | C es alcanzable sin ISO | C | Es entrenamiento y evaluación offline sobre la caché |
| H-13 | L17 | A solo se reabre por búsqueda con simulador exacto sobre Faynt (E4) | M | En [DECISION.md](../decision/DECISION.md) L83, E4 es S0-ceiling frente a P0-Q, no «sobre Faynt» |
| H-14 | L23 | W0-S 64,2 % con mandos reales, 32,4 % sin ellos, 28,9 % de línea base | C | [FLOORS_REPORT.md](../evidence/E0/floors/FLOORS_REPORT.md) L295–296 |
| H-15 | L23 | «Lo que falta es saber qué pulsará el rival» | M | `persist_u` quita los mandos futuros de **ambos** jugadores (`pilot/e1/evaluate.py` L5–6), así que E0 no aísla al rival. Lo aísla mejor E1 `present_q` (H-16) |
| H-16 | L24 | Error de W0 del 41,3 % con q frente al 22,5 % con mandos reales | C | cal_checkpoint README L22, L24. Es **W0-S-AR**, semilla 0, h4+h8 y eventos |
| H-17 | L24 | Parte de esos 19 puntos es irreducible | NV | INFERIDO plausible, sin medición que lo separe |
| H-18 | L25 | Los encoders difieren en menos de un punto y ninguno gana | M | W1-L: +1,44 pp con IC [+0,73; +2,17] que excluye el cero. NLL de q: +0,0145, IC que excluye el cero (README L21, L26). Ninguno gana de forma *confirmatoria*, pero «<1 punto» no es exacto |
| H-19 | L25 | No gastar la campaña de 125 en resolverlo | M | PROPUESTA legítima, pero usa resultados exploratorios para cambiar el contrato, que [PENDIENTE.md](../PENDIENTE.md) L36 desaconseja. Debe declararse como decisión tomada a la vista de lo exploratorio |
| H-20 | L26 | Tabla al 15,86 % de cobertura con 98,52 %; fuera, 57,1 % | C | [PREDICTABILITY.md](../evidence/E1/predictability/PREDICTABILITY.md) L7; [RELIABILITY.md](../evidence/E1/predictability_reliability/RELIABILITY.md) L15 |
| H-21 | L26 | El predictor debe ser híbrido: mecánica para lo comprometido | M | La tabla predice la **acción** del juego (HALLAZGOS L15), no el estado completo que Faynt lee (§1.3). La parte mecánica necesita el simulador o W0 para posiciones, ítems y escudo |
| H-22 | L27 | Todo despliegue paso a paso excede 10 ms en p99; el directo en CPU con 2 hilos cumple | C con matiz | [PC_TIMING_REPORT.md](../evidence/E0/timing/pc/PC_TIMING_REPORT.md) L14–17. Es un microbanco P1 sintético con `q=open` (L80) y sin la política en el bucle: Faynt solo ya consume 8–11,5 ms |
| H-23 | L27 | Se abandona el brazo AR | M | Es el único brazo con medida de incertidumbre del rival (`present_q`). El directo con q no tiene equivalente (§1.3, §3.2) |
| H-24 | L28 | W1-L erró el 84,9 % frente al 22,5 % de W0 en las mismas condiciones | C | README L22 y L26; mismas anclas y condición `oracle_u` |
| H-25 | L28 | «Apunta a colapso o a un decodificador sin entrenar» | F (segunda mitad) | Decodificador entrenado: `train.py` L396–408. Hipótesis omitida: desajuste z/ẑ o predictor casi copia (§1.5) |
| H-26 | L28 | Pasar la sonda de colapso antes de entrenar W1-L | M | Útil pero insuficiente; ver la corrección C-6 |
| H-27 | L29 | Faynt 48/48 sin demora, 0/48 con 1; `own=1` 42/48, 20/48 y 0/48 desde 4 | F (atribución) | E32 L115–120: paso 1000 **Yoshi** contra el Fox anti-Yoshi, en la granja. «Desde 4» solo está medido a 4 y a 10 |
| H-28 | L29 | Existe una política fuerte y **pública** cuyo fallo bajo demora es total | F | La medida corresponde a un checkpoint no publicado. Del Arena publicado solo hay 11→0 en Yoshi |
| H-29 | L29 | Cualquier mejora se ve con pocas partidas | NV | Depende de una línea base Fox desconocida |
| H-30 | L33 | H1 (Faynt con presente predicho recupera victorias con D ≥ 4) | PROPUESTA sin base empírica en Fox | Ver §3 |
| H-31 | L37 | Mide partidas | C | Es trivialmente cierto |
| H-32 | L38 | 8/48 frente a 0/48: Fisher bilateral p < 0,01 | C aritmética, M uso | p = 0,0057 (anexo §1). Con unos 60 contrastes de cribado, Bonferroni exige 11/48; con una tasa real del 15 % la potencia es 0,43. Supone `a′` = 0/48 en Fox, que no está medido |
| H-33 | L39 | Licencia MIT con «offline use only», que el uso local respeta | C | Ficha HF L2 y L33 |
| H-34 | L40 | Si b no supera `own=1` en 4–12, el predictor no aporta | M | Confunde fallo de q, de dinámica y de la política ante estados sintéticos |
| H-35 | L46–52 | Tabla de brazos | M / F | b-oráculo ≡ d por construcción (§3.1). b-exacto: «exige pasar el `World`» es C (`runner.py` L51); también lo exige b-oráculo. c: no existe política Fox con demora < 18 (§1.4) |
| H-36 | L54 | Desglose b-oráculo−d = coste irreducible de la demora, etc. | F | Con oráculo exacto, b-oráculo − d = 0. El coste de no conocer al rival es d − b-exacto |
| H-37 | L54 | Ese desglose no existe en ningún trabajo publicado | NV | La búsqueda no es exhaustiva (la propia RSH L90 lo reconoce) |
| H-38 | L56 | Consumir las K hipótesis promediando probabilidades | M | Cabeza en dos etapas y K cachés (§1.3). Hay que especificar la mezcla condicional |
| H-39 | L60 | H2: q cubre más que la tabla con el mismo error | F tal como está escrita | q predice **mandos** (`sample_q`, `evaluate.py` L329–347) y la tabla, la **acción** futura. Sin una cabeza de acción del rival, no son comparables |
| H-40 | L60 | La enmienda de G1-q ya está propuesta en PENDIENTE | M | PENDIENTE L22 propone «leerlo sobre frames comprometidos», no frente a la cobertura y el riesgo de la tabla |
| H-41 | L60 | Si H2 no pasa, H1 se juega solo con b-exacto y b-oráculo | F | b-exacto usa «mandos del rival muestreados de q» (RSH L49), y b-oráculo ≡ d |
| H-42 | L62 | H3: reetiquetado tipo DIDA y RL con KL «da los saltos grandes» | M | El RL sin demora sí da saltos (E27, E32). Con demora: E23 abandonado, E25 sobreajusta (0/64, [mateo_repos.md](../research/landscape_2611/mateo_repos.md) L134) y el PR #114 no gana nada desde 6 frames (Yoshi) |
| H-43 | L62 | Muerte si c gana a b por ≥ 10 puntos a igual cómputo | C | DECISION.md L82 |
| H-44 | L64 | H4 contra gm a su demora nativa con el protocolo HAL O65 | M | gm = 21 (§1.4). Las ramas `o65-*` existen (`gh api`), pero el contenido del protocolo procede de competitors.md L24 y L109 y no lo he comprobado en el código de HAL |
| H-45 | L66 | H5: curva de datos de q | PROPUESTA coherente | — |
| H-46 | L70 | La campaña de 125 solo responde «qué encoder» | M | El contrato reducido es un estudio de predecibilidad con dos encoders (TRABAJO_REALIZADO L20); también sostiene G1-q y G1-dyn |
| H-47 | L71 | W0-S-AR no cabe en el plazo; su validación eran 24 de 35,6 h | C | VALIDATION_COST_PROJECTION L83 (23,953 h) y L86 |
| H-48 | L72 | Congelar el encoder base por ser el más barato | C coste, M efecto | Más barato: RUNPOD_4090_CAL_SUMMARY L21–23 (+24,4/16,8/50,5 %). Pero no da ítems a Faynt (§1.3) |
| H-49 | L73 | JEPA como ablación condicionada; se mantiene la regla de nombre | PROPUESTA coherente | — |
| H-50 | L80 | «b-oráculo no supera a `own=1`» indica que el cuello está en la política | F | Con oráculo exacto es imposible salvo error de implementación (b-oráculo ≡ d ≥ `own=1` si d gana). Debe ser una prueba del arnés |
| H-51 | L83 | «Si Mateo publica E33…» | M | Ya está en marcha: PR #112 y #114 (2026-11-21/22), con resultado parcial negativo desde 6 frames |
| H-52 | L88 | Ninguna partida jugada; las cifras son de sus autores | C | — |
| H-53 | L89 | Las lecturas de q y W1-L parten de una semilla y 2.000 pasos | C | `result.json` `seed 0` |
| H-54 | L91 | Tablero congelado desde el 17-nov, sin demora | C | API consultada el 2026-11-22: `generated` 2026-11-17 11:20 UTC |

### 2.2 RUTA_SOTA_TRABAJO.md

| # | Ubicación | Afirmación | Veredicto | Fuente primaria y motivo |
|---|---|---|---|---|
| T-01 | L3 | Jugar lo bloquea una sola cosa: la ISO | F | También bloquean: Linux para take-back y la granja (BRUTE.md L19, L152; simulator.md L80, L92), código nuevo (envoltorio de demora en el bench, porque `bot_faynt.py` no tiene `delay`; agente del presente; paso del `World` o cambio en la granja), la descarga de pesos y un rival c inexistente |
| T-02 | L3 | Casi todo el coste de la campaña venía de un brazo que no cabe en tiempo real | C | VALIDATION_COST_PROJECTION L58–63 y L83 |
| T-03 | L5 | EST = extrapolación lineal; HIP de DECISION | C | — |
| T-04 | L11 | Decisión 1: las puertas offline no pueden confirmarse dentro del presupuesto | F (incoherente) | Con el evaluador focal y sin W0-AR, la propia ruta estima menos de 2 h de q y una validación de minutos (§1.6, §1.7) |
| T-05 | L12 | Decisión 2: objetivo B | PROPUESTA aceptable | — |
| T-06 | L13–14 | Decisiones 3 y 4: cerrar el contrato reducido y enmendar G1-q | M | Hay que declarar que se toman a la vista de lo exploratorio (PENDIENTE L36). La enmienda de G1-q debe arreglar el problema de los objetivos distintos (H-39) |
| T-07 | L15 | Decisión 5: el `World` solo hace falta para b-exacto | F | También para b-oráculo, salvo que se lea `peek_n` de Phillip. En la granja el cambio es en `train/farm`, no en `sim/runner.py` |
| T-08 | L18 | Las decisiones se sellan antes de entrenar | C | Regla de PENDIENTE L18 |
| T-09 | L22 | El snapshot sellado no valida W0/W1 con datos en CPU | C | VALIDATION_COST_PROJECTION L94–97; existe [EVALUATION_DEVICE_FIX.md](../evidence/E1/EVALUATION_DEVICE_FIX.md) |
| T-10 | L23 | La sonda de colapso decide W1-L sin entrenar | M | Insuficiente (§1.5) |
| T-11 | L24 | El modo hilo excede 5–7 ms; faltan 15 registros | C | PENDIENTE L15–16; PC_TIMING_REPORT L7–10 |
| T-12 | L25 | Evaluador focal con 256 anclas por partida | PROPUESTA, M | Correcta en la unidad, pero reduce anclas al 10,6 %. Debe preregistrarse el efecto sobre la potencia |
| T-13 | L26 | Repetir la búsqueda de competidores | C (necesaria) | Ya está desfasada: PR #112 y #114 |
| T-14 | L28 | 57 min y 4,8 h con el evaluador focal | M | §1.6: el 93 % es W0-S-AR, el contrato nuevo no está medido, y sin W0-AR salen 3,8 min |
| T-15 | L28 | La proyección anterior asignaba 35,6 h a la validación | C | VALIDATION_COST_PROJECTION L86 |
| T-16 | L36 | q con 50 M de muestras del preregistro | C | [PREREGISTRATION.md](../evidence/E1/PREREGISTRATION.md) L51; son 10 veces el contrato reducido |
| T-17 | L36 | 18 min por ejecución y 1,5 h las cinco semillas | C | §1.7 (conservador; 15,4 min) |
| T-18 | L37 | q al 10 y al 30 %: menor coste | C | Lineal en muestras si se fijan los pasos; si se fijan las épocas, no |
| T-19 | L38 | El predictor directo no está perfilado en la 4090 | C | Solo existe el piloto local de 300 pasos ([W0_DIRECT_RESULT.md](../evidence/E1/encoder_comparison/W0_DIRECT_RESULT.md) L8) |
| T-20 | L39 | W1-L 139,7 s por 2.000 pasos | C | VALIDATION_COST_PROJECTION L62 |
| T-21 | L41 | 0,89 USD/h; local entre 6,6 y 13,5 veces más lento | C | [RUNPOD_4090_CAL_SUMMARY.md](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) L9–14 y L32 |
| T-22 | L43 | Puerta de la fase 1: cobertura de q > 15,86 % al 1,48 % | F tal como está escrita | Objetivos distintos (H-39). También queda por fijar la unidad: frames-puerto de val agregados (RELIABILITY L38) |
| T-23 | L45 | Si la puerta falla, b-exacto y b-oráculo no dependen de q | F | H-41 |
| T-24 | L45 | La reserva no se abre en la fase 1 | C | Coherente con el sello |
| T-25 | L47 | Fase 2 «con ISO y solo CPU» | M | ISO: C (§1.2). «Solo CPU» vale para `--mode sim`, con Faynt a 8 ms/frame; la granja exige CUDA (`faynt.py` L224) |
| T-26 | L49 | Una sola revisión de melee-brute | C | PENDIENTE L178. Además el clon de melee-llm no coincide con el inventario |
| T-27 | L50 | Descargar Faynt Expert y Arena, phillip plat y gm, MIMIC fox | M | Viable (bots.md L48–50). Faltan los Fox a igual demora (`fox_d18_ditto_v4`, `fox_d18_imitation_v3`) |
| T-28 | L51 | Reproducir E32: deben salir 48/48, 0/48 y 42/48 | F | Esas cifras son del paso 1000 Yoshi. Con Faynt publicado no hay referencia salvo Arena Yoshi contra el Fox anti-Yoshi (11/48 y 0/48 a 1 y a 10) o E29 sin demora |
| T-29 | L52 | Implementar la demora como envoltorio del agente | C (necesario) | La demora existe solo en la granja (`faynt.py` L213–216, L228–229) |
| T-30 | L53 | Medir sim, Dolphin y `melee_brute bench` | M | `bench` incluye checkpoint y rollback, que exigen Linux |
| T-31 | L55 | Entregable: comando de pares con cambio de puerto | PROPUESTA | La granja ya alterna puertos (E24 L24); `runner.play(mode="sim")` no reenvía la semilla (mateo_repos.md L154) |
| T-32 | L59 | Rivales: `cpu:9` como cordura | F en simulador | `runner.py` L28; solo en Dolphin |
| T-33 | L63 | Cribado con 48 por celda, D 2–18, simulador sin plazo; 8/48 basta | M | H-32: multiplicidad y potencia |
| T-34 | L64 | Confirmación con 400 por brazo para sostener 10 puntos o declarar sin efecto | M | Potencia de equivalencia del 61 % ([CRITICAL_REVIEW.md](../deliverables/CRITICAL_REVIEW.md) §7 D-5); 525 para el 80 % |
| T-35 | L65 | Brazo c con 5 semillas de 200 | M | No hay política Fox con demora < 18. Habría que entrenarla, sin presupuesto. Asimetría D-7 |
| T-36 | L66 | Dolphin con plazo lento y estricto | M | b-exacto y b-oráculo no son posibles en Dolphin sin E5 (DECISION L84). El tiempo de b-directo con K y Faynt no está medido |
| T-37 | L68 | Coste HIP de 30–60 h-núcleo por demora | M | Procede de DECISION L82 para E3, que no tenía b-exacto. b-exacto añade K×D pasos de la política rival por frame: no está presupuestado |
| T-38 | L70 | Criterios de parada | F (el primero) | H-50 |
| T-39 | L74–80 | Fase 4: reetiquetado con Faynt, ajuste y RL con KL en liga | M | Hay evidencia del autor en contra con demora (E23, E25, PR #114). El presupuesto sin cifra se declara |
| T-40 | L84 | Contra gm a su demora nativa, ≥ 200 partidas por demora | M | La demora nativa es 21, fuera de la rejilla |
| T-41 | L85–87 | Pares, cota del margen, explotabilidad, una apertura de la reserva | PROPUESTA coherente | — |
| T-42 | L89–97 | Qué se reutiliza y qué se aparca | C | — |
| T-43 | L101 | melee-llm y melee-brute sin licencia; Faynt prohíbe Slippi Online | C | Sin `LICENSE` en ambos repositorios (comprobado en local y por API); ficha HF L33 |
| T-44 | L102 | Coste del volumen de Runpod desconocido | C | VALIDATION_COST_PROJECTION L121 |
| T-45 | L103 | Plataforma congelada; no esperar cambios de Mateo | F a 2026-11-22 | PR #112 y #114 cambian `train/farm/rl.py`. El bench sí sigue congelado |
| T-46 | L104 | E33 y HAL atacan el mismo problema | C, y más fuerte | PR #114 |

---

## 3. Los tres argumentos más fuertes contra la ruta

### 3.1 La prueba central se apoya en una medición de otro personaje y otro modelo

El argumento de H1 se apoya en dos cosas:

- el fallo es total y está publicado: `own=1` gana 0/48 desde cuatro frames;
- por eso bastan 48 partidas.

Ninguna de las dos está medida para Faynt-10M Fox contra Fox (§1.1).

Lo que hay es un Yoshi ajustado con RL frente a un Fox de Phillip con 18 frames de demora propia, dentro de la granja. Contra `phillip:plat` (21 frames de reacción), un Faynt Fox con `own=1` a D=4 podría seguir ganando con claridad: su ventaja sin demora es enorme (64/64 contra gm, E29 L43). Si eso pasa:

- el «8/48 frente a 0/48» se convierte en una comparación de dos tasas intermedias que exige cientos de partidas;
- la prueba de cordura de la fase 2 (T-28) falla con un arnés correcto, o se ajusta para que «salga».

Un revisor rechazaría el diseño hasta tener la línea base Fox medida.

### 3.2 Los brazos no identifican lo que dicen identificar y uno no tiene mecanismo

**b-oráculo es idéntico a d.** Con la demora definida como en la granja (el mando elegido tras leer F llega en F+1+D), dar a la política el presente verdadero s_{F+D} hace que su mando llegue en (F+D)+1. Es exactamente el contrato sin demora, con la misma historia desplazada y el mismo mando propio en `p0.controller`. Por tanto, b-oráculo − d = 0, y la descomposición de RSH L54, el criterio de parada de RST L70 y la fila 1 de RSH L80 carecen de contenido. Sirve como prueba del arnés: debe reproducir d dentro del ruido.

**b-exacto depende de q.** Así que el plan de reserva (RSH L60, RST L45) se queda sin brazos informativos.

**b-directo con K hipótesis no tiene mecanismo:**

- El predictor directo necesita los mandos del rival en f+1…f+D.
- q solo da marginales independientes en h ∈ {1, 7, 13, 19} (`e1common.py` L56).
- La única vía medida para generar hipótesis coherentes es `present_q`, que muestrea la cabeza h=1 sobre el estado imaginado del rollout AR (`evaluate.py` L259–264, L329–347). Ese rollout es justamente el que la ruta abandona por latencia.
- Además, el encoder congelado no predice ítems y Faynt sí los lee (§1.3).

**Fuera del simulador:** en Dolphin, b-exacto y b-oráculo no son posibles sin la sombra E5. Y K evaluaciones de Faynt por frame no están medidas en tiempo real.

### 3.3 El rival y el competidor no son los que se modelan ni existen

**El rival de q.** q se entrena con 3.660 partidas humanas de ranked, pero se juega contra bots:

- Phillip reacciona con 21 frames y sus próximos 21 mandos ya están en su cola (`eval_lib.py` L134, L165);
- `cpu:9` no existe en el simulador.

La calibración de q sobre humanos no dice nada de su calibración contra Phillip.

**El competidor real.** El brazo c, una política entrenada con demora y con su cola como entrada, no existe para Fox con D < 18. Las publicadas son de 18, 21 y 24 (§1.4). Entrenarlo es el coste de la fase 4, sin presupuesto. El único intento del autor a demora creciente (Yoshi, PR #114) no gana nada desde 6 frames.

**El tablero.** Sin c a la misma demora, «estado del arte en B» solo puede afirmarse frente a `own=1` y frente a Phillip, que juega con más demora (21) que el agente en toda la rejilla salvo D=18. Esa comparación favorece al agente por información, y un revisor la descartaría como asimétrica.

---

## 4. Ruta alternativa: medir primero con el simulador exacto y sin piezas aprendidas

Sí creo que hay un orden mejor. Usa la misma ISO y el mismo arnés, decide antes y no gasta GPU de entrenamiento hasta saber si el presente sirve a Faynt. Todo es PROPUESTA y todos los costes son EST con su fórmula.

**A0. Línea base Fox medida (decide si H1 es detectable con pocas partidas).**

- Granja (`train/farm`, Linux y GPU): Faynt-10M-Arena Fox, tal cual y con `own=1`, a D ∈ {0, 1, 2, 4, 6, 12, 18}.
- Rivales: `phillip:fox_d18_ditto_v4` (18), `phillip:plat` (21) y Faynt-10M-Expert Fox (0 frames, sin demora).
- 48 partidas por celda: 7 × 2 × 3 = 42 celdas y 2.016 partidas.
- Coste EST: 2.016 × ~10.000 frames ÷ ~1.000 frames/s ≈ 5,6 h de pared. Frames por partida inferidos de E24 L62 (256 partidas, unos 30 min, a 1.200–1.550 frames/s); velocidad con Phillip en CPU, de E29 L64 (650–3.700 frames/s).
- Criterio preregistrado: si `own=1` a D=4 gana ≥ 24/48 contra plat, el cribado de H1 pasa a 200 partidas por celda.

**A1. Presente exacto sin aprendizaje (decide si devolver el presente ayuda a Faynt).** Mismas celdas a D ∈ {4, 6, 12}. Brazos:

- **b-exacto-persist:** fork del simulador y D pasos con la cola propia real y el rival repitiendo su último mando. Coste ≈ D pasos de simulador por frame, unos 0,3 ms a 39.300 frames/s (E31 L48).
- **b-exacto-Phillip-cola:** solo contra Phillip con D ≤ 18. El rival usa sus mandos ya encolados (`peek_n`). Es un oráculo legítimo como cota y debe igualar a d; si no lo hace, el arnés está mal.
- **b-exacto-imitación:** el rival se muestrea con K=4 cadenas de `fox_d18_imitation_v3`. Es el «q derivado de políticas publicadas» de RSH L84. Coste ≈ K·D pasos de política por frame; perfilarlo antes de fijar celdas.
- **Kill criterion:** si b-exacto-persist y b-exacto-imitación no superan a `own=1` (Fisher con Holm sobre las celdas preregistradas), la dinámica aprendida no puede ayudar a una política congelada. La línea pasa directamente a H3 o se cierra, sin haber entrenado q a 50 M.

**A2. Solo si A1 muestra efecto:**

- entrenar q, y un predictor directo de secuencia conjunta del rival (cabeza autorregresiva sobre f+1…f+D) que incluya ítems;
- probar b-directo frente a b-exacto con los mismos rivales;
- la puerta offline de q se redefine sobre **acción futura del rival** (no sobre mandos) frente a la tabla.

Supuesto de A0/A1: existe una máquina Linux con GPU y la ISO. Si no existe, el coste de ingeniería de portar la granja a Windows es desconocido y pasa a ser el primer riesgo.

Por qué es mejor:

- A0 y A1 no dependen de ninguna pieza aprendida nuestra;
- aíslan la pregunta «¿a Faynt le sirve el presente?» del ruido de q y del encoder;
- y su coste está acotado por velocidades ya medidas por el autor.

---

## 5. Correcciones que deben incorporar los documentos de la ruta, por gravedad

| # | Gravedad | Corrección | ¿Invalida una pieza central? |
|---|---|---|---|
| C-1 | Crítica | Reatribuir las cifras de E32 al paso 1000 **Yoshi** (no público) contra el Fox anti-Yoshi en la granja (E32 L115–122). Eliminar «Faynt pierde todo a partir de 1 frame» y «política pública con fallo total». Medir la línea base Fox (A0) antes del cribado | **Sí: la justificación de H1** (detectabilidad con 48 partidas) y RSH L29, L38 |
| C-2 | Crítica | Sustituir la prueba de cordura de la fase 2 (RST L51) por una con referencia real (E29 sin demora; Arena Yoshi contra `fox_d18_vs_yoshi_v3`: 11/48 → 0/48) | Sí: el criterio de aceptación del arnés |
| C-3 | Crítica | Redefinir b-oráculo como prueba del arnés (≡ d). Rehacer la descomposición de RSH L54, el criterio de RST L70 y la fila de RSH L80 | Sí: la lógica interpretativa de la fase 3 |
| C-4 | Alta | Arreglar el plan de reserva: b-exacto usa q. Usar en su lugar b-exacto-persist o b-exacto con imitación publicada (§4) | Sí: el plan de reserva de H2 y de la fase 1 |
| C-5 | Alta | Especificar cómo genera b-directo hipótesis conjuntas del rival en f+1…f+D y cómo obtiene los ítems. El encoder base no los tiene | Pieza de b-directo |
| C-6 | Alta | W1-L: el decodificador sí se entrena. Añadir a la sonda la precisión del decodificador sobre z verdadero, el MSE ẑ–z frente a la copia del último bloque y la concordancia entre decode(ẑ) y decode(z_último) | No |
| C-7 | Alta | H2 y la puerta de la fase 1 comparan objetos distintos (mando frente a acción). Añadir una cabeza de acción futura del rival o mapear con dinámica, y redactar la enmienda de G1-q en consecuencia | Sí: la puerta de la fase 1 tal como está |
| C-8 | Alta | Phillip gm y plat = 21 frames, no configurables. El brazo c no existe para Fox con D < 18. Incluir `fox_d18_ditto_v4` como rival a igual demora en D=18 y presupuestar c | No, pero condiciona la afirmación de estado del arte |
| C-9 | Media | Requisitos: Linux para take-back y la granja, toolchain, CUDA para la granja, y `cpu:9` solo en Dolphin. T-01 «una sola cosa» es falso | No |
| C-10 | Media | Los 57 min: declarar que el 93 % es W0-S-AR, que se abandona, que el contrato nuevo no está medido y la caída al 10,6 % de las anclas | No |
| C-11 | Media | Corregir T-04: con los recortes de la propia ruta, las puertas offline sí caben en el presupuesto. Elegir un argumento coherente para pedir la ISO ya | No |
| C-12 | Media | Multiplicidad (unos 60 contrastes) y potencia (0,43 con una tasa real del 15 %) del cribado. 400 por brazo da el 61 % de potencia de equivalencia | No |
| C-13 | Media | Coste de K hipótesis con Faynt (K cachés; 8–11,5 ms por evaluación en CPU) y mezcla en dos etapas de la cabeza de 728 y 85 categorías | No |
| C-14 | Baja | Actualizar el panorama: PR #112 y #114 (RL con demora, sin victorias desde 6 frames en Yoshi). Plataforma no congelada en la granja | No |
| C-15 | Baja | Matices: «≥ 777 Elo»; «ningún modelo del rival en inferencia» (slippi-ai lo usa en entrenamiento); «igual demora» (Phillip contra Phillip a 21 sí está medido); 64,2→32,4 no aísla al rival; «<1 punto» no vale para W1-L | No |
| C-16 | Baja | Declarar que cerrar el contrato reducido y congelar el encoder son decisiones tomadas a la vista de resultados exploratorios (PENDIENTE L36) | No |
| C-17 | Baja | Inventario: el clon de melee-llm está en `f274f930`, no en `7e179081` como dice `ops/clone_inventory.txt` | No |

---

## Supuestos sobre otros roles

- SUPUESTO sobre el rol que actualiza el panorama externo: verificará en el código de HAL el contenido del protocolo O65 y los brazos de 16 frames; yo solo he comprobado que las ramas existen.
- SUPUESTO sobre el rol de potencia o estadística: recalculará el cribado con la multiplicidad real una vez fijadas las celdas.

## Qué no se pudo verificar

- Comportamiento de Faynt-10M Fox con demora: no medido por nadie; no he jugado partidas.
- Si melee-sim-light y melee-brute compilan y funcionan en Windows, y si `melee_brute bench` corre sin el rollback.
- La estructura exacta de la cabeza de Faynt más allá de la ficha HF (no he leído `modeling_faynt.py`), ni si `model.step` expone los logits condicionales.
- Los «96 emuladores» del paper de Faynt y el contenido del protocolo O65 de HAL.
- El significado de los `ratings` del índice de Phillip.
- Frames medios por partida de Fox ditto en la granja (A0 usa ~10.000, inferido de E24).
- La correspondencia `hurtbox` → `invulnerable` entre la caché propia y libmelee.

## Qué cambiaría esta conclusión

- Si una medición de Faynt Fox con `own=1` diera ≈ 0/48 contra plat y gm a D ≥ 4, H1 recuperaría su justificación de muestra pequeña, aunque C-3 a C-7 seguirían en pie.
- Si la ruta definiese la demora como observación envejecida con historia exacta, y no como mando que llega tarde, habría que rehacer el argumento b-oráculo ≡ d. Con la semántica de la granja y de stomped no cambia.
- Si se publicase una política Fox entrenada con demora 6–12 (E33 en Fox, HAL O63/O65 de 16 frames con pesos), el brazo c dejaría de ser un coste propio.
- Si existiera una máquina Linux con GPU y la ISO, A0 y A1 bajarían a horas y deberían ir antes que la fase 1.
