# 03 · Predictor del presente para una política congelada (Faynt)

**Decisión que permite tomar: el presente puede entregarse a Faynt congelado sustituyendo el `Game` que lee justo antes de cada paso, dentro de un `Brain` de la granja.** Antes de entrenar ningún predictor hay que medir los brazos de presente exacto sin piezas aprendidas (A1: b-exacto-persist, b-exacto-Phillip-cola y b-exacto-imitación). Este documento fija además cinco cosas:

- **Definición canónica de brazos.** Un diseño 2×2, dinámica exacta o aprendida × rival real o hipotético, más los brazos de A1. La celda «exacta + rival real» es la prueba del arnés y debe reproducir d.
- **Horizonte.** El predictor trabaja a h = D en la convención de la granja.
- **Consumo de las K hipótesis.**
  - **R1, primaria:** sortear una hipótesis y quedarse con el mando que Faynt muestrea en ella. Realiza exactamente la mezcla en dos etapas de la cabeza de Faynt con una sola evaluación y una sola caché.
  - **R2, secundaria:** voto por lotes K, con bifurcación y fusión de caché.
- **Ítems (láseres).** En b-directo se obtienen por persistencia balística, y esa limitación se mide.
- **Tiempo real.** En CPU no cabe ni una sola evaluación de Faynt junto al predictor. El cribado es en simulador sin plazo.

Rol R3, segunda pasada, 2026-11-22. Incorpora [_RESOLUCIONES_COORDINADOR.md](_RESOLUCIONES_COORDINADOR.md) (RC-1…RC-9, RES-1…RES-11) y las correcciones de [10_REVISION_CRITICA.md](10_REVISION_CRITICA.md) §5. La tabla de reconciliación está en §13.

Todo es **PROPUESTA** salvo que lleve otra etiqueta. Fuentes leídas en `sources/` sin hacer checkout:

| Repositorio | Revisión |
|---|---|
| melee-llm | `f274f930508af32498912d4583ed6040c7d196b9` (RC-3; véase §10) |
| melee-brute | `9662ec973b9e077ff7b0ff89d6db950f53c11653` |
| slippi-ai | `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` |

También se leyó la ficha de Hugging Face `frisson-labs/Faynt-10M-Arena@96929127f522c3fe3fc4721bb6fd6f0236e06888`, solo por web y sin descargar pesos. Comprobaciones propias: [anexos/R3_checks.py](anexos/R3_checks.py) → [anexos/R3_checks.out.txt](anexos/R3_checks.out.txt). Afirmaciones: [claims/R3.jsonl](claims/R3.jsonl).

---

## 1. Convención temporal (RES-2)

**SOPORTADO, código de la granja.** El mando elegido tras leer el frame F llega en F+1+D, y el modelo no lo sabe (`train/farm/faynt.py` L213-216). La cola es `queued [asiento, D+1, mando]`, con los elementos más antiguos primero. En cada `decide` se añade la acción nueva y se pulsa `queued[:, 0]` (L228-230 y L248-253).

**SOPORTADO, alineación del corpus.** La fila f es `PostFrame(f) + PreFrame(f)`. El mando de la fila f ya actuó sobre el estado de esa fila ([model_contract.json](../evidence/A4/model_contract.json), `time.row_alignment`).

| Símbolo | Definición | ¿Lo conoce la política tras leer F? |
|---|---|---|
| `s_F` | estado actual leído, con `u^opp_F` (régimen `I_full`) | sí |
| `u^self_{F+1..F+D}` | los D mandos propios ya encolados | sí, exactos: los elementos 1…D de `queued` antes de añadir el nuevo |
| `u^opp_{F+1..F+D}` | mandos del rival hasta el presente | no. Solo los brazos oráculo, y Phillip a través de su cola (§3) |
| **`s_{F+D}`** | **presente**: lo que Faynt sin demora leería para elegir el mando que llega en F+D+1 | objetivo del predictor |

**Horizontes, según RES-2:**

| Pieza | Horizonte | Motivo |
|---|---|---|
| predictor | h = D | el presente es `s_{F+D}` |
| `p0.controller` del presente | `u^self_{F+D}` | último mando encolado; subsume a `own=1` (`faynt.py` L245-246) |
| `p1.controller` del presente | `u^opp_{F+D}` | último paso de la cadena del rival, a h = D |
| cadena de mandos del rival | f+1…f+D | entra en la GRU de `W0SDirect` (`pilot/e1/models.py` L388-398) |
| cabeza de acción del rival de la puerta offline (R2) | h = D+1 ∈ {7, 13, 19} | es la acción simultánea a la llegada de nuestro mando |

Dos piezas del repositorio usan D+1 para el presente:

- El banco de latencia predice f+D+1 y repite el último mando (`pilot/e0_timing/wm_models.py` L453-455 y L504-519). Solo mide coste, así que el banco no queda invalidado, pero esto no debe copiarse.
- `q.json` predice en `h ∈ {1, 7, 13, 19}` (`models.py` L420-427).

`W0SDirect` ya tiene cabezas en h = 6, 12 y 18 (`pilot/e1/train.py` L41).

**Implementación alternativa, equivalente en información.** La política recibe `s_{t−D}` y su mando llega en t+1 ([docs/delay.md](../sources/mateo19182__melee-llm/docs/delay.md) L8). Solo hace falta para el control E-real contra un rival que no tenga cola consultable (por ejemplo, Faynt-Expert a 0 frames): exige guardar D frames de eventos o de checkpoints. Contra Phillip, el mismo control se obtiene sin ese búfer con su propia cola (b-exacto-Phillip-cola).

## 2. Qué recibe Faynt y dónde se inyecta el presente: reconciliación con R4

**SOPORTADO (melee-llm `f274f930`).** Qué lee Faynt y dónde se puede intervenir:

1. **Qué lee.** Del `Game` de slippi-ai, Faynt solo lee:
   - `CORE = (percent, facing, x, y, action, invulnerable, character, jumps_left, shield_strength, on_ground)`;
   - el `controller` de **ambos** jugadores y `nana`;
   - `stage`, `randall`, `fod_platforms`;
   - 15 ranuras de `items` con `exists, type, state, x, y`.

   Fuentes: `bot_faynt.py` L24-26 y L78-101, y `slippi_db/parse_libmelee.py` L45-64 y L97-104, donde las velocidades aparecen comentadas. **No lee velocidades, hitstun, hitlag ni `action_frame`.**
2. **Punto de inyección.** Entre el parseo y los tensores, `game` es una `namedtuple`:
   - en el bot: `bot_faynt.py` L109-112, con precedente `game._replace(...)` en L110-111;
   - en la granja: `train/farm/faynt.py` L244-247, donde el valor se guarda en `self.last_read[i]` antes del paso en lote (L248).

   Construir ese `Game` con los campos del presente basta para entregárselo a Faynt sin tocar el modelo. El mecanismo está SOPORTADO; que sea suficiente para jugar es INFERIDO, porque no se ha ejecutado.
3. **Caché de Faynt.** Es un anillo de 256 frames que «updates in place» (ficha de HF, DOCUMENTADO POR EL AUTOR). En la granja, la escritura in situ toca `keys`, `values`, `valid_length`, `write_position` y `next_position` (`faynt.py` L34-36 y L85-90). Lo que se inyecta queda en su historia.
4. **Cabeza de mando.** «a 728-way joint-control choice, followed by an 85-way main-stick choice conditioned on that choice», es decir, primero botones, gatillo y C-stick, luego stick (ficha de HF, DOCUMENTADO POR EL AUTOR). `step` devuelve el mando ya muestreado (`out.controller`, `bot_faynt.py` L117) y las etiquetas `out.labels.buttons` y `out.labels.main_stick` (`faynt.py` L106-107).

**Dónde se implementa, coherente con R4:**

| Vía | Veredicto de R4 ([04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §1) | Posición de R3 |
|---|---|---|
| **C. `Brain` de la granja** (`PresentBrain(FayntBrain)`) | Vía recomendada: única con demora existente; ve las filas del simulador | **De acuerdo, y es la vía canónica para A1, A2 y el cribado.** Todos los brazos comparten código. b-exacto necesita el entorno (`wants_env`, 04 §6). Requisitos (RC-4): Linux (`fcntl`), CUDA (`faynt.py` L224) e ISO |
| **B. `BotAgent`/`server.py`** | «No puede recibir un presente predicho sin un `op` nuevo en `protocol.py`, y no puede importar `melee_llm`» | **De acuerdo con matiz.** Si el presente se calcula en el padre, R4 tiene razón. Pero el hijo recibe **todos** los eventos frescos (`agent.py` L135-144) y conoce sus propios mandos. Un módulo nuevo `bot_faynt_present.py`, cargado por `server.py` L105, podría demorar por dentro, llevar la cola y construir el presente con el predictor, sin `op` nuevo y respondiendo al frame real (así no salta `agent.py` L162-163). Sería solo para b-directo y b-oráculo-L en Dolphin. Condiciones no verificadas: que el código del predictor (`pilot/e1/models.py` y `e1common.py`) cargue en el venv de Faynt sin `melee_llm`, y la ruta POSIX del venv (`bots/__init__.py` L64). **Solo para la confirmación en Dolphin; no es necesario para el cribado** |
| **A. `Agent` en proceso** | Solo si el agente carga torch en el venv principal | No se usa |

El `Parser` de slippi-ai tiene estado: asigna ranuras de ítems por `spawn_id` (`parse_libmelee.py` L109 y L143-145). Un `GameState` especulativo de b-exacto se parsea con `copy.deepcopy(parser)`, nunca con el parser del flujo principal.

**Interfaz que R3 entrega a R4** (responde al SUPUESTO de 04 L266). Se ejecuta en el venv de Faynt y depende solo de torch y numpy:

```
present.predict(gs_hist: list[melee.GameState] (≥16, el último es s_F),
                own_queue: float[D, 14],          # u^self_{F+1..F+D} crudos
                opp: "unk" | float[K, D, 14] | float[1, D, 14],   # U | q-seq | real
                D: int, K: int, gen) -> list[Game]  # K presentes s_{F+D} con pesos w_k
```

Necesita el adaptador `GameState` → fila A6, que hoy no existe en `pilot/` (§7, T1).

## 3. Brazos canónicos (RES-3)

| Brazo | Qué recibe Faynt como presente `s_{F+D}` | Dinámica | Mandos del rival en F+1…F+D | Dónde | Papel |
|---|---|---|---|---|---|
| **a** | `Game(s_F)` sin tocar | — | — | sim y Dolphin | suelo |
| **a′** | `Game(s_F)` con `p0.controller = u^self_{F+D}` (`own=1` de la granja) | — | — | sim y Dolphin | línea base (A0) |
| **b-exacto-persist** (A1) | simulador bifurcado en F y avanzado D frames | exacta | `u^opp_F` repetido | sim | contraste A1 |
| **b-exacto-Phillip-cola** (A1) | ídem | exacta | los reales, leídos de la cola de Phillip con `DelayedAgent.peek_n(D)` (`slippi_ai/eval_lib.py` L134-138 y L165-166), válido si D ≤ `policy.delay` | sim, solo contra Phillip | **prueba del arnés: debe reproducir d** |
| **b-exacto-imitación** (A1) | ídem | exacta | K cadenas de un Phillip de imitación (R10: `fox_d18_imitation_v3`) | sim | contraste A1; es el «q de políticas publicadas» |
| **b-exacto-q** (A2) | ídem | exacta | K cadenas de q-seq (R2) | sim | contraste A2 |
| **b-directo-q** (A2) | predictor directo, una pasada | aprendida (`W0SDirect`) | K cadenas de q-seq | sim y Dolphin | la propuesta |
| **b-directo-U** (A2) | predictor directo con el rival UNK (`riv_unk_p > 0`) | aprendida | marginalizados por el propio predictor | sim y Dolphin | variante sin q |
| **b-oráculo-L** (A2) | predictor directo con los mandos reales | aprendida | reales (cola de Phillip o búfer de §1) | sim y Dolphin contra Phillip | aísla el error de la dinámica aprendida |
| **E-real** | exacta con los reales | exacta | reales | sim | **= b-exacto-Phillip-cola contra Phillip**; contra otros rivales, implementación de §1 |
| **c** | política entrenada con demora | — | — | — | **no existe para Fox con D < 18** (RES-9); es el alumno de R8 |
| **d** | `Game(s_F)` sin demora | — | — | sim y Dolphin | techo |

**Prueba del arnés (RC-7, C-3).** Con dinámica exacta, el mismo RNG del simulador y los mandos reales, `s_{F+D}` es exacto. Su mando llega en (F+D)+1, que es exactamente el contrato sin demora. Por tanto E-real ≡ d. Que reproduzca d campo a campo y mando a mando es la prueba T2 (§7).

- **GPU:** con varios procesos compartiendo GPU, la aritmética de los modelos no es determinista (E31 L48). T2 se hace con un solo trabajador.
- **Dolphin:** E-real y todos los b-exacto existen solo en el simulador. No hay sombra E5.

**Contrastes, cada uno con un solo factor:**

| Diferencia | Mide | Fase |
|---|---|---|
| d − a′ | coste de la demora para Faynt con su último mando | A0 |
| b-exacto-persist − a′ | cuánto devuelve el presente con dinámica perfecta y el rival más simple posible | A1 |
| b-exacto-imitación − b-exacto-persist | cuánto aporta un modelo del rival publicado | A1 |
| d − b-exacto-X | coste de no conocer al rival con el modelo X, más la incertidumbre irreducible | A1, A2 |
| d − b-oráculo-L | coste de la dinámica aprendida con los mandos conocidos (d ≡ E-real) | A2 |
| b-exacto-q − b-directo-q | coste de la dinámica aprendida con el mismo q | A2 |
| b-directo-q − b-directo-U | si q-seq aporta sobre la marginal del propio predictor | A2 |

**Criterio de parada de A1 (de R10 §4).** Si ni b-exacto-persist ni b-exacto-imitación superan a a′ (Fisher con Holm sobre las celdas preregistradas en [05](05_PREREGISTRO_E3_BORRADOR.md)), no se entrena q ni el predictor para esta política congelada. **Matiz de R3:** la conclusión vale «con los modelos del rival disponibles». El techo de cualquier q es E-real = d. Un q mejor que la imitación podría, en principio, seguir ayudando, aunque sin indicio que lo motive. Debe redactarse así en el preregistro.

**Plan de reserva (RES-3, C-4):** si q falla la puerta, el plan es b-exacto-persist o b-exacto-imitación, no b-exacto-q.

**Detalles de A1 (INFERIDO; implementación de R4):**

- **Ensayo exacto (b-exacto-\*).**
  - Bifurcar el carril en F: `copy_matches_from` a un lote sombra, o `checkpoint`/`rollback` ([melee-brute API.md](../sources/mateo19182__melee-brute/API.md) L18-25 y L43-62).
  - Avanzar D frames con los mandos propios `queued[1..D]` y los del rival según el brazo.
  - Construir el `GameState` del último frame y parsearlo con un parser copiado.
  - Faynt lo lee tal cual; los ítems salen exactos.
- **Cola de Phillip.** `DelayedAgent` guarda una cola de `policy.delay − console_delay` salidas y expone `peek_n` (L134-138, L165-166). `AsyncDelayedAgent` no lo expone (L319 comentado). En la granja, Phillip corre en un proceso auxiliar (`farm/remote.py`, según R4), así que leer la cola exige ampliar su protocolo. Hay que comprobar en el código el orden dentro del frame: que tras la decisión de F la cola contenga F+1…F+D.
- **b-exacto-imitación.** R10 da un coste de ≈ K·D pasos de política por frame, ejecutando la política de imitación sobre el estado bifurcado.
  - **Alternativa de R3 (PROPUESTA):** K agentes sombra de imitación siguen la partida real desde el inicio, con semillas distintas. Como su demora es 18 ≥ D, sus colas en F ya contienen F+1…F+D, y el coste baja a K pasos por frame.
  - **Limitación:** su estado recurrente se alimenta de sus propios mandos, no de los del rival real. La divergencia no está medida.
  - El nombre `fox_d18_imitation_v3` es de R10 y no se ha verificado en el índice de pesos.

## 4. Especificación del predictor directo (A2)

### 4.1 Entrada y salida

| Elemento | Especificación |
|---|---|
| Historia | 16 filas A6 `s_{F−15..F}`, en perspectiva propia y régimen `I_full`. El encoder base se congela por coste, sin afirmar que sea mejor (RES-4/C-16: es una decisión tomada a la vista de resultados exploratorios) |
| Cola propia | `u^self_{F+1..F+D}` exacta |
| Rival | UNK (b-directo-U, `train.py` L296-303), K cadenas de q-seq (b-directo-q) o los reales (b-oráculo-L) |
| Modelo | `W0SDirect` (`models.py` L374-398), cabeza en el offset D |
| Salida por jugador | acción (179 de train + OTHER), discretos y 12 Δ continuos two-hot (`StateHeads`, L294-356) |
| Coste | una sola pasada en lote K, independiente de D (§6) |

### 4.2 Hipótesis conjuntas del rival (C-5, RES-4)

**Con q-seq (b-directo-q y b-exacto-q).** Se usa la especificación canónica de R2 ([02](02_MODELO_DEL_RIVAL_Q.md) §3-4):

- `q.sample_chains(win, stage, regime, D, K, gen) -> u_riv[B·K, D+1, 14]`, en lazo abierto (Q-OPEN-SEQ).
- El predictor consume los pasos 1…D como cadena del rival. El paso D da `p1.controller` del presente.
- Pesos `w_k = 1/K`, porque son muestras i.i.d.
- Con esto se resuelve la falta de muestreador secuencial de `q.json` (RC-7; `evaluate.py` L356 no tiene `present_q` para el modelo directo).
- **Limitación heredada de R2 (02 L80):** el lazo abierto vale contra un rival humano con D+1 ≤ R_opp. Contra Phillip, cuya cola ya está decidida, vale por la misma razón para D ≤ 18. Contra bots que reaccionan a 0 frames no vale.

**Sin q (b-directo-U).** Las cabezas son factorizadas por campo, así que muestrear cada campo por separado da estados incoherentes (`models.py` L294-311). Versión v0:

- **Estado propio:** moda o media de las cabezas, compartido entre hipótesis. E0c mide que cada jugador depende de sus propios mandos: el acierto en eventos sube de 0,25 a 0,46 a k = 7, y los mandos del otro añaden ≤ 0,004 ([E0c](../evidence/E0/predictability/PREDICTABILITY.md) L46-48).
- **Rival:** las K acciones más probables, sin reemplazo y con `w_k` renormalizados; el resto de campos, con la media two-hot.
- **`p1.controller`:** la persistencia `u^opp_F`, declarada como limitación.

Versión v1: cabezas del rival condicionadas a la acción muestreada (requiere reentrenar).

**Sustitución por la tabla mecánica.** En la zona comprometida de la tabla (P ≥ 0,95, n ≥ 20; `CommitTable`, `evaluate.py` L46), la acción de la tabla sustituye a la muestra. Se registra como variante, no como brazo.

### 4.3 Conversión a `Game` de Faynt y ítems (RES-5)

Se parte del `Game` parseado de `s_F` y se aplica `_replace`.

| Campo de Faynt | b-directo y b-oráculo-L | b-exacto y E-real |
|---|---|---|
| `x`, `y`, `percent` (uint16), `shield_strength` | predichos | simulador |
| `action` | predicha; si sale OTHER, la de `s_F`, y se registra la tasa (10 §1.3, consecuencia 5) | simulador |
| `facing`, `jumps_left`, `on_ground` = `not airborne` | predichos | simulador |
| `invulnerable` | `hurtbox != 0` (INFERIDO; se verifica en T1) | simulador |
| `p0.controller` | `u^self_{F+D}`, exacto | exacto |
| `p1.controller` | paso D de la cadena; persistencia en U | hipótesis o real |
| `items` | **política I1** (abajo) | exactos |
| `randall`, `fod_platforms` | `randall` recalculado con el frame F+D (`parse_libmelee.py` L128-132); `fod_platforms` de `s_F` | simulador |

**Ítems en b-directo (RES-5, C-5).** Ningún encoder predice proyectiles: la variante con ítems solo los usa en la historia (`W0_DIRECT_RESULT.md` L30), y `next_raw` los anula (`models.py` L352-355). Se preregistran tres políticas:

- **I0, ítems de `s_F`:** congelados D frames.
- **I1, persistencia balística (primaria):** cada ítem existente conserva su ranura y su `spawn_id` y avanza D frames con la velocidad estimada de sus dos últimas posiciones en la historia. No se crean ítems nuevos en F+1…F+D. Limitaciones declaradas:
  - no aparecen los láseres disparados dentro de la ventana, propios ni ajenos (los propios serían previsibles desde la cola, pero no se modelan en v0);
  - no se eliminan los que chocan;
  - que el láser de Fox vaya a velocidad constante es INFERIDO, no verificado.
- **I2, cabeza de ítems:** de A2, con reentrenamiento (R10 §4).

**Cómo se mide la limitación:**

- **Offline:** M2 de §8, con I0 frente a I1.
- **En el simulador:** la variante diagnóstica «b-oráculo-L con ítems exactos», que copia los ítems del simulador bifurcado. Si d − b-oráculo-L se reduce mucho con ítems exactos, la pérdida es de ítems y no de dinámica.

## 5. Cómo consume Faynt las K hipótesis (C-13)

### 5.1 Promediar probabilidades y muestrear no requiere K evaluaciones

**INFERIDO, comprobado numéricamente.** Con hipótesis i.i.d. y muestreo a temperatura 1, la acción se distribuye según `E_s[π(a|s)]` para cualquier K. Es decir, coincide con una sola hipótesis ([anexo](anexos/R3_checks.out.txt): K = 1, 4 y 8 dan `[0,44, 0,25, 0,31]`). «Media y argmax» sí cambia con K (`[0,82, 0,0, 0,18]` con K = 4). Además, el argmax por factor del banco (`wm_models.py` L405-416) rompe la correlación entre factores.

**Mezcla en dos etapas.** R10 (§1.3) señala que, con la cabeza de 728 categorías conjuntas seguida de 85 de stick condicionadas, promediar exige `p̄(c₁) = Σ_k w_k p_k(c₁)` y `p̄(c₂|c₁) ∝ Σ_k w_k p_k(c₁) p_k(c₂|c₁)`, y que eso «no sale de `model.step`». Es correcto si se quiere **calcular** la mezcla. Pero **muestrearla no lo requiere**: sortear `k* ~ w` y quedarse con el mando que Faynt muestrea en `x̂_{k*}` produce `P(c₁, c₂) = Σ_k w_k p_k(c₁) p_k(c₂|c₁)`. Esa es exactamente la mezcla conjunta en dos etapas, y sus dos marginales coinciden con las fórmulas de R10. La regla no necesita los logits de Faynt, ni K evaluaciones, ni K cachés.

### 5.2 Reglas que se preregistran

| Regla | Definición | Evaluaciones de Faynt por frame | Caché |
|---|---|---|---|
| **R1, primaria: mezcla por muestreo** | sortear `k*` con `w_k`, evaluar Faynt solo en `x̂_{k*}` y usar `out.controller` a su temperatura (1,0 por defecto, `bot_faynt.py` L57) | **1** | **1**: se escribe `x̂_{k*}` (C1) |
| **R2, secundaria: voto** | lote K. Se elige el par `(labels.buttons, labels.main_stick)` más frecuente; los empates se rompen por `w_k`; se aplica `out.controller` de la primera fila que lo realiza | K, en un lote | K filas con **bifurcación y fusión**: tras el paso, la fila `k*` se copia sobre las demás (`keys`, `values`, `valid_length`, `write_position`, `next_position`, `faynt.py` L85-90). No son K cachés independientes: se resincronizan cada frame |
| R0, diagnóstico | hipótesis modal, K = 1 | 1 | 1 |

- **Qué decide.** La regla primaria decide los criterios de paso. Las K de R2 (4 por defecto, 8 de sensibilidad) se sellan antes del cribado.
- **Brazos sin hipótesis.** b-exacto-persist y b-exacto-Phillip-cola tienen K = 1, así que R1 y R2 coinciden.
- **Rebobinado C2 (diagnóstico, sin plazo).** Una caché «verdadera» se alimenta con `s_F` real. Se clona cada frame y se le empujan los D presentes intermedios. Cuesta D+1 pasos de Faynt por frame y separa la pérdida debida a la historia contaminada por presentes predichos (confusor 14 de [CRITICAL_REVIEW](../deliverables/CRITICAL_REVIEW.md) §4).

### 5.3 Coste de K con Faynt (EST)

**Latencia de Faynt-10M, ida y vuelta en CPU con 8 hilos:** 8,1 / 10,3 / 11,5 ms de p50/p95/p99 (DOCUMENTADO POR EL AUTOR, otra máquina; [docs/bots.md](../sources/mateo19182__melee-llm/docs/bots.md) **L53**, no L52 como cita R10). En CUDA tarda unos 16 ms.

| Regla | CPU en serie, por frame | Por partida de ~10.000 frames (EST de R10 §4) |
|---|---:|---:|
| R1 | 8,1 ms | 1,35 min |
| R2, K = 4 | 4 × 8,1 = 32,4 ms | 5,4 min |
| R2, K = 8 | 64,8 ms | 10,8 min |

En la granja, con CUDA Graph y lotes, R2 multiplica por K las filas del lote: 64 carriles × K = 8 dan 512 filas. E28 midió hasta 128 filas por proceso (4 × 128: 5.465 frames/s, [E28](../sources/mateo19182__melee-llm/docs/experiments/E28-faynt-farm.md) L52-55). El rendimiento con 512 filas no está medido. **EST:** el rendimiento de R2 ≈ el de R1 / K si el paso domina.

## 6. Presupuesto de latencia

**Mediciones propias (campaña turbo, pesos aleatorios, sin Dolphin;** [PC_TIMING_REPORT](../evidence/E0/timing/pc/PC_TIMING_REPORT.md) y `evidence/E0/timing/pc/present_raw.jsonl`, `mode=direct`). El predictor del banco usa K = 4 y una π0 pequeña de 0,58–1,1 M parámetros. **No es Faynt.**

| Configuración (reps 1–2) | p99 total, ms | p50 por etapa (featurize / encode / directa / π0), ms |
|---|---:|---|
| CPU, `mlp fast`, 2 hilos | 3,58–5,69 (en las tres reps y las tres D) | 0,07 / 1,1–1,6 / 0,72–1,09 / 1,14–1,61 |
| CPU, `tx_kv fast`, 2 hilos | 4,45–6,43 | 0,07 / 1,5–1,9 / 0,72–0,99 / 1,3–1,6 |
| CUDA, `gru fast` | 6,15–7,96 | 0,24 / 2,05–2,2 / 1,42–1,53 / 1,87–2,07 |

Sin π0, la mediana del predictor ronda 1,9–2,8 ms (EST: suma de medianas de las etapas).

**Cifras ajenas (DOCUMENTADO POR EL AUTOR):**

- Faynt: los tiempos de §5.3.
- Dolphin, parseo y runner: unos 3,3 ms (CRITICAL_REVIEW fila 29).
- Reyn-26C con CUDA Graph: 1,7 ms; p99 de 2,4 ms en el viaje completo (`docs/bots.md` L143-145).
- melee-brute optimizado: 39.300 frames/s en un núcleo, unos 0,025 ms por frame ([E31](../sources/mateo19182__melee-llm/docs/experiments/E31-sim-faithful.md) L48).
- Construcción del `GameState`: 0,23 ms ([docs/simulator.md](../sources/mateo19182__melee-llm/docs/simulator.md) L65).

**Cuentas por decisión (EST; suma de p99 de máquinas distintas):**

| Escenario | Fórmula | Total | ¿≤ 10 ms? | ¿≤ 16,67 − 3,3 = 13,4 ms? |
|---|---|---:|---|---|
| R1 en CPU | 5,69 + 11,5 (p99 de Faynt) | 17,2 ms | **no** | **no** |
| R1 en CPU, en mediana | 5,69 + 8,1 | 13,8 ms | no | no |
| R2, K = 4, CPU en serie | 5,69 + 4 × 11,5 | 51,7 ms | no | no |
| R2, K = 4, Faynt con CUDA Graph en lote | 5,69 + t_graph(4), sin medir; con 2,4 ms tipo Reyn | ≈ 8 ms | solo INFERIDO | INFERIDO |
| b-exacto-persist, sim sin plazo | D·(0,025–0,12) + 0,23 + bifurcación | D = 12: 0,5–1,7 ms más la bifurcación | — | — |
| b-exacto con K cadenas | K·(D·(0,025–0,12) + 0,23) | K = 8, D = 18: 5,4–19,1 ms | — | — |

**Conclusión (INFERIDO).** En CPU, ni R1 cabe en un frame con Faynt. El tiempo real estricto solo es plausible con Faynt en CUDA Graph. La granja lo tiene en lote (`faynt.py` L70-166), pero el bot en vivo solo tiene `compile` (`bot_faynt.py` L53). Además, el envoltorio de plazo en modo hilo excede 5–7 ms en p99 ([PENDIENTE](../PENDIENTE.md) paso 2.3). Por tanto, A0, A1, A2 y el cribado se hacen en el simulador sin plazo, y cualquier celda `RT-strict` exige antes M5.

## 7. Pruebas de aceptación (antes de jugar ninguna celda)

| # | Prueba | Pasa si |
|---|---|---|
| T1 | Adaptador `GameState` → fila A6 → `Game`, frente al camino peppi en replays de validación | coinciden todos los campos que lee Faynt; tabla por campo, incluida `hurtbox → invulnerable`. **Hoy no hay ningún adaptador `GameState` → A6 en `pilot/`** |
| T2 | b-exacto-Phillip-cola (E-real) frente a d en el simulador; 3 partidas, D ∈ {6, 12}, **un solo trabajador** | `Game` idéntico en cada frame y mandos idénticos con las mismas semillas |
| T3 | a′ en `PresentBrain` frente a `FayntBrain(delay=D, own=1)` de Mateo | mandos idénticos frame a frame |
| T4 | Cortafuegos de información: se envenenan los datos posteriores a F que el brazo no debe ver | a, a′, b-exacto-persist, b-exacto-imitación, b-exacto-q, b-directo-U y b-directo-q no cambian; b-oráculo-L y b-exacto-Phillip-cola cambian solo por `u^opp` |
| T5 | D = 0 | todos los brazos coinciden con d |
| T6 | Inicio de partida | cola neutral (`faynt.py` L229 y L249), caché reiniciada en los carriles nuevos (`reset`), sin excepciones |
| T7 | Cordura de RES-6 (es de R4): E29 sin demora y Faynt Arena Yoshi contra `fox_d18_vs_yoshi_v3`, 11/48 → 0/48 | reproduce el orden de magnitud |

## 8. Qué falta por medir, en el orden de RES-1

| # | Medición | Fase | ¿Requiere ISO? | Coste EST | Depende de |
|---|---|---|---|---|---|
| M0 | Línea base A0: Faynt Fox, tal cual y con `own=1` | A0 | sí, Linux y CUDA | lo fija R10/R5 (≈ 5,6 h de pared) | R4 |
| M3 | T2–T7 | A0/A1 | sí | horas-persona | R4 |
| M6 | Coste de bifurcar y avanzar D frames, y de `peek_n` remoto | A1 | sí | minutos | R4 |
| M4 | Celdas A1 (b-exacto-persist, b-exacto-Phillip-cola, b-exacto-imitación), con los tamaños canónicos de [05](05_PREREGISTRO_E3_BORRADOR.md) (RES-7). Como referencia: frente a 0/48, 8/48 da p = 0,0057 y 6/48 da p = 0,026 (Fisher bilateral, anexo), sin corrección por multiplicidad (C-12 en 05) | A1 | sí | R5/R7 | M3, M6 |
| M5 | Latencia en esta máquina: Faynt en lote K ∈ {1, 4, 8}, en CPU y en GPU, eager y con CUDA Graph; predictor entrenado; el conjunto en el envoltorio en modo proceso | antes de `RT-strict` | no, para Faynt aislado | ~1 h de máquina | pesos de Faynt |
| M1 | Presente de `W0SDirect` a D ∈ {6, 12, 18} con `unk_opp`, `present_persist` y `oracle_u` (`evaluate.py` L351-401). Se mide por separado propio y rival, frames comprometidos y de decisión, con NLL y ECE. **No existe ninguna medición del modelo directo en condición de presente:** en `evidence/` no aparece `unk_opp` ni `present_persist`, y W0_DIRECT_RESULT solo midió `oracle_u` a h = 4 y 8 | A2 | no | entrenamiento: 2.000 × 1.024 muestras a unas 725 muestras/s locales, ≈ 47 min por semilla. EST: 300 × 128 muestras en 49,9–56,7 s ([W0_DIRECT_RESULT](../evidence/E1/encoder_comparison/W0_DIRECT_RESULT.md)) | contrato de R6, `--riv_unk_p` |
| M2 | **Acuerdo de Faynt offline.** Sobre partidas de validación, divergencia (TV/KL sobre las etiquetas de las dos etapas y acuerdo del par) entre Faynt con la historia verdadera y Faynt con la de cada brazo aprendido (a, a′, b-directo-U, b-oráculo-L, con ítems I0 e I1). Es la prueba barata de H1, del confusor 14 y de RES-5 | A2, o antes si el usuario elige el orden alternativo de RES-1 | no, pero exige **descargar los pesos de Faynt** | 24 partidas × ~10.000 frames × 4 brazos × 8,1 ms ≈ 2,2 h de CPU | T1, M1 |
| M7 | Sensibilidad de Faynt a `p1.controller` (persistido, muestreado o real) y a I0/I1 | A2 | parcialmente offline (M2) | dentro de M2 | M2 |

## 9. Relación con W0-S, W1-L y los resultados medidos

- **W0-S-AR con `present_q`.** Con los mandos propios reales, el rival muestreado de q en bucle cerrado, K = 8 y la media de probabilidades, el error de acción en eventos a h = 4+8 es 0,413. Con `oracle_u` es 0,225 (semilla 0, 2.000 pasos, 24 partidas; [cal_checkpoint_exploratory](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md); código en `cal_checkpoint_eval.py` L262-267).
  - Es la única medida que aísla al rival, porque en ambas condiciones los mandos propios son reales.
  - Limitaciones: es autorregresiva, a h = 4 y 8 y no a D, y exploratoria.
  - Promediar probabilidades es correcto **como métrica predictiva**: así lo usa también R2 (02 §4.1). Para que la política consuma las K hipótesis, la regla es R1 (§5).
- **Fila «64,2 % → 32,4 %» (C-15).** Usa `persist_u`, que congela los mandos de **ambos** jugadores ([FLOORS_REPORT](../evidence/E0/floors/FLOORS_REPORT.md) L142-147), así que no aísla al rival.
- **W0-S-direct.** Solo hay `oracle_u` en la réplica de 300 pasos (0,44 y 0,40 a h = 4 y 8).
- **Encoder.** El base se elige por coste. No se usa la comparación de la semilla 0.
- **W1-L.** No se usa como predictor del presente hasta que pase la sonda ampliada (C-6, que es de R6/R7).
- **Tabla mecánica.** Solo se usa como sustitución en la zona comprometida (§4.2). La comparación entre q y la tabla se hace sobre q-act frente a la tabla (RES-4, C-7, de R2/R6).
- **Dos regímenes.** El estado propio es casi determinista dada la cola, así que la ganancia del presente está en el estado del rival en frames de decisión. Ahí la medida honesta es la calibración ([E0c](../evidence/E0/predictability/PREDICTABILITY.md) L51-54). A1 acota esa ganancia con dinámica perfecta antes de aprender nada.

## 10. Matices a RUTA_SOTA

1. **E32 (RC-1).** Sus cifras son del Yoshi `yoshi-rl-1` en el paso 1000, contra el Fox anti-Yoshi en la granja: 48/48, 0/48, 42/48, 20/48 y 0/48; a 6 frames no se midió (E32 L113-125). Faynt Arena Yoshi pasa de 11 a 0 (L122). No hay ninguna cifra de Faynt Fox contra Fox con demora. Sin demora, Faynt Arena Fox gana 64/64 a `phillip:gm` en la granja (E29 L43).
2. **`cpu:9` no juega en el simulador** (RC-2; `sim/runner.py` L25-28).
3. **La descomposición de RUTA_SOTA (C-3).** «b-oráculo − d = coste irreducible» es falso; «b-exacto − b-oráculo» cambia dos factores. Se sustituye por §3.
4. **K hipótesis con media de probabilidades.** Se muestrea igual con una sola hipótesis (§5.1).
5. **«La predicción directa en CPU cumple».** Es cierto para el predictor con una π0 pequeña; no lo es con Faynt (§6).
6. **Pasar el `World` (decisión 5 de RUTA_SOTA_TRABAJO).** Confirmado: el agente solo recibe `world.controllers[p]` (`runner.py` L50-51). `World.step` publica eventos a los bots suscritos (`world.py` L104-110), así que la especulación necesita un lote sombra. En la vía canónica de la granja hace falta `wants_env` (04 §6).
7. **Revisión de melee-llm (RC-3, RES-8).** El clon está en `f274f930`, no en `7e179081`. Según R4 (04 L231), de `f274f930` a `ef8ff4ac` no cambian `bot_faynt.py`, `farm/faynt.py`, `sim/runner.py` ni `bots/agent.py`, de modo que las líneas citadas aquí deberían valer en la revisión fijada. No lo he verificado.
8. **Plataforma (RC-4, C-9).** La granja exige Linux y CUDA, y `BotAgent` usa rutas POSIX de venv (`bots/__init__.py` L20, L42, L64).
9. **Afirmación de estado del arte (RES-9).** Contra Phillip solo hay igualdad de demora en D = 18 (`fox_d18_*`). A D = 6 y 12 la comparación es asimétrica.

## 11. Supuestos sobre otros roles

- **SUPUESTO sobre R2.** `q.sample_chains` (Q-OPEN-SEQ) con la firma de 02 §4.1, en el venv de Faynt. Su coste por decisión es 1 encoder más K·(D+1) pasos de GRU(128), sin perfilar.
- **SUPUESTO sobre R4.**
  - `PresentBrain(FayntBrain)`, con `wants_env` y lote sombra, ampliación de `farm/remote.py` para `peek_n` y orden del frame comprobado;
  - pruebas T2–T7.
- **SUPUESTO sobre R10.** El nombre y la demora de `fox_d18_imitation_v3`, la fórmula de A0 y su criterio de 24/48.
- **SUPUESTO sobre R5.** Los tamaños y la corrección por multiplicidad son los de 05.

## 12. Backlog (orden de RES-1) y decisiones

| Tarea | Fase | Depende de | Coste EST |
|---|---|---|---|
| B0. `PresentBrain` con a, a′, d y T3, T5, T6 | A0 | ISO, Linux con CUDA (R4) | incluido en R4-5 (3–5 días, 04 L261) |
| B5. Ensayo exacto: lote sombra, `peek_n` remoto, b-exacto-persist, b-exacto-Phillip-cola (T2) y b-exacto-imitación; M6 | A1 | B0 | 8–14 h-persona |
| B6. M5, latencia con CUDA Graph | antes de `RT-strict` | pesos de Faynt | 4–8 h-persona |
| B1. Adaptador `GameState` ↔ A6 y T1 | A2 | volver a bajar unas decenas de `.slp` de validación (el corpus guarda `.npz`) | 6–10 h-persona |
| B2. `W0SDirect` con `riv_unk_p`, offsets {6, 12, 18} y 5 semillas; M1 | A2 | contrato de R6 | ≈ 4 h de GPU local más la evaluación focal |
| B3. `present.predict`, ítems I0/I1, R1/R2 con bifurcación y fusión; M2 | A2 | B1, B2, q-seq (R2), U2 | 10–15 h-persona más 2,2 h de CPU |

**Decisiones del usuario:**

- U1: adoptar los brazos canónicos de §3 y el criterio de A1 con el matiz de §3.
- U2: descargar los pesos de Faynt antes de la ISO, para M2 y M5.
- U3: R1 primaria, R2 secundaria, con K = 4 y K = 8.
- U4: I1 como política de ítems primaria en b-directo.
- U5: si se quiere el camino de Dolphin, autorizar `bot_faynt_present.py` en la vía B.

## 13. Reconciliación con R10 y con otros roles

| Ítem | Estado | Dónde, o motivo |
|---|---|---|
| RC-1 / C-1 | Incorporada | §10.1; no queda ninguna expectativa «48/0/42» |
| RC-2 | Incorporada | §10.2 |
| RC-3 / C-17 / RES-8 | Incorporada, con matiz | §10.7: las citas son de `f274f930`; su validez en `ef8ff4ac` descansa en R4 |
| RC-4 / C-9 | Incorporada | §2 (requisitos de la vía C) y §10.8 |
| RC-5 / RES-9 / C-8 | Incorporada | §3 (fila c) y §10.9 |
| RC-6 | No aplica | licencias, R9 |
| RC-7 / C-3 | Incorporada | §3 (prueba del arnés, contrastes) y §4.2 |
| RC-8, RC-9 | No aplica | R2, R6, R7 |
| RES-1 | Incorporada | §8 y §12 en el orden A0 → A1 → A2; M2 como opción del orden alternativo |
| RES-2 | Incorporada | §1. La demora de observación queda solo como implementación equivalente de E-real contra rivales sin cola |
| RES-3 / C-4 | Incorporada, con matiz | §3: brazos de A1 añadidos. Matiz sobre el criterio de parada: la conclusión vale «con los modelos del rival disponibles». Alternativa de coste K para b-exacto-imitación, con su limitación |
| RES-4 / C-7 | Incorporada | §4.2 con q-seq de 02; §9 |
| RES-5 / C-5 | Incorporada | §4.3: I0, I1 (primaria) e I2; medición en M2 y con la variante de ítems exactos |
| RES-6 / C-2 | Incorporada | T7 (§7) |
| RES-7 / C-12 | Incorporada | M4 remite a 05 |
| RES-10, RES-11 | No aplica / incorporada | presupuesto de R7; el documento está en español |
| C-6 | No aplica | sonda de W1-L (R6/R7); §9 solo condiciona su uso |
| C-13 | Incorporada, **con desacuerdo parcial** | §5. «K hipótesis exigen K cachés independientes» y «la mezcla no sale de `model.step`» solo valen si se calcula la mezcla. R1 la **muestrea** exactamente con 1 evaluación y 1 caché. R2 usa K filas resincronizadas, no K cachés independientes. La cita de latencia es `docs/bots.md` L53, no L52 |
| C-15, C-16 | Incorporada | §9 y §4.1 |
| R4 «la vía B no permite el presente predicho» | **Desacuerdo parcial** | §2. Coincido en que la vía C es la canónica. La vía B sería posible calculando el presente dentro del hijo, sin `op` nuevo, solo para la confirmación en Dolphin. Queda condicionada a que el predictor cargue en el venv de Faynt (no verificado) |
| R4, SUPUESTO sobre R3 (`predict(history, own_queue, K)`) | Incorporada | firma en §2 |
| R2 02 §4.1 «agregación = media de probabilidades» | Compatible | vale para las métricas M3; para la política rige R1/R2 (§9) |

## Qué no se pudo verificar

- **El código remoto de Faynt.** La estructura de la cabeza y el carácter in situ de la caché solo constan en la ficha de HF. No se sabe el tamaño de la caché ni el coste de copiar una fila, porque no se descargó nada.
- **El coste del paso de Faynt en lote K ≥ 4 y con CUDA Graph** en esta máquina.
- **`peek_n` en la granja.** No se ha comprobado que el Phillip de la granja use `DelayedAgent` y no `AsyncDelayedAgent` (`farm/phillip.py` no se leyó), ni el orden de la cola dentro del frame.
- **`fox_d18_imitation_v3`:** ni su existencia ni su demora.
- **Que `hurtbox != 0` ≡ `invulnerable`,** ni que el láser de Fox vaya a velocidad constante.
- **Que `pilot/e1/models.py` cargue en el venv de Faynt.**
- **Que las líneas citadas sigan válidas en `ef8ff4ac`.**
- **La duración típica de partida:** los 10.000 frames son EST de R10.

## Qué cambiaría esta conclusión

- **Si T2 falla de forma irreparable** (por ejemplo, porque no se puede reproducir el orden de entradas tras bifurcar), ningún brazo b-exacto es interpretable y A1 se cae. Quedarían A2 con b-directo frente a a′.
- **Si A1 da efecto nulo con b-exacto-persist y con b-exacto-imitación,** se cierra A2 para Faynt congelado. Con el matiz de §3.
- **Si M5 da Faynt con CUDA Graph por debajo de unos 3 ms en lote K = 4,** R2 en `RT-strict` pasa a ser realista.
- **Si M2 muestra que I1 frente a ítems exactos explica la mayor parte del desacuerdo de b-oráculo-L,** I2 (cabeza de ítems) pasa a ser obligatoria antes del cribado de A2.
- **Si el muestreo interno de Faynt no fuera a temperatura 1,** o la etapa de stick no estuviera condicionada como dice la ficha, R1 seguiría muestreando la mezcla. Lo único que cambiaría sería la relación entre R1 y R2.
