# 08 · Ajuste de la política bajo demora: reetiquetado tipo DIDA, RL con correa KL y liga

**Decisión que permite tomar:** la fase 4 de la ruta no es «ajustar Faynt», sino entrenar una política nueva con entrada de mandos pendientes (alumno tipo E25), primero por reetiquetado DIDA y después con PPO con correa KL.

- **Ese alumno es el brazo c (RES-9).** Para Fox con D < 18 no existe ninguna política publicada entrenada con demora: las de Phillip son de 18, 21 y 24 frames, y `gm` y `plat` de 21. A D = 18 el brazo c ya existe y es `phillip:fox_d18_ditto_v4`. A D = 6 y 12 hay que entrenarlo, y ese coste es el de este documento.
- **Calendario (RES-1).** El alumno con cola de mandos (S-cola) puede empezar tras A0, porque no depende de ninguna pieza aprendida nuestra. El alumno con presente predicho (S-presente) solo tiene sentido si A1 muestra efecto y A2 entrega q y el predictor.
- **Antes de entrenar.** Hay que medir el rendimiento de la granja del simulador y una docena de comprobaciones baratas (§7). Se hace con ISO, en una máquina **Linux con GPU**: la granja exige CUDA y `fcntl` (RC-4); WSL en el portátil está sin verificar. No hace falta alquilar nada.
- **Coste.** Con los rendimientos que hoy documentan los autores, una carrera del tamaño de E32 (131 M frames) cabe en entre 0,5 y 20 h de máquina (**EST**, §5). El alquiler de GPU solo se justifica si la medida queda por debajo de unos 2.000 frames/s.
- **Premisa de la ruta.** La cifra de Faynt bajo demora procede de un checkpoint Yoshi no publicado, no de un Fox ditto (§1, C1).
- **Competidor.** El único RL con demora del autor (PR #112 y #114, 21 y 22 de noviembre) no gana nada desde 6 frames.

Autor: R8. Fecha: 2026-11-22. Tanda de lectura: no se entrenó, no se jugó y no se alquiló nada. La única ejecución son operaciones aritméticas de segundos en CPU ([anexo](anexos/R8_comprobaciones.txt), script [R8_comprobaciones.py](anexos/R8_comprobaciones.py)). Etiquetas: **SOPORTADO** (código o documento inspeccionado), **DOCUMENTADO POR EL AUTOR** (cifra ajena, no reproducida), **INFERIDO**, **PROPUESTA**, **PENDIENTE** y **EST** (con fórmula).

Revisiones leídas:

| Fuente | Revisión | Cómo |
|---|---|---|
| vladfi1/slippi-ai `main` | `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` | clon local |
| vladfi1/slippi-ai `mamba` / `rl` | `59121895d86b3ee7a9e9dbc5c3edd2be4aaccdec` / `de37acf9f550f90b34fe2c09d55ce068fb17049a` | `git show` (refs locales iguales a las remotas, comprobado con `gh api` el 2026-11-22) |
| mateo19182/melee-llm `main` (árbol local) | `f274f930508af32498912d4583ed6040c7d196b9` | clon local. **Ojo:** `ops/clone_inventory.txt` declara `7e179081…`, pero el HEAD del clon es `f274f930` |
| mateo19182/melee-llm `main` remoto | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` (2026-11-22 10:25 UTC) | `gh api` (contenido de `train/farm/rl.py`, `docs/experiments/E32-yoshi-rl.md`, `README.md` y `status.md`) |
| mateo19182/melee-llm `student` (PR #99, abierto) | `963f3dda98f3b10967d871659133110d53654476` | `git show` y `gh api` |
| mateo19182/melee-brute | `9662ec973b9e077ff7b0ff89d6db950f53c11653` | clon local |
| kyhavlov/melee-sim-light `main` | `eea7b5fbcd0243baf4c1956d52f3e1d0f536edc4` (sin cambios desde 10-20); PR #102 abierto, cabeza `8e9879ed95a6fd6fce42f2da143b6f120a7fbb21` | `gh api` |
| mrcal17/melee-sim `main` | `a6fa8d6bcc3b6b246b6a86413963a31a4710f729` (2026-11-21) | `gh api` |
| ericyuegu/hal `o63-delay-posttrain` | `2121c13da407a17986ca5cf97ea0771b2cbde4d0` (2026-11-15) | `gh api` |

---

## 1. Qué hay que corregir o matizar en la ruta propuesta

| # | Afirmación de la ruta | Qué dice la fuente primaria | Consecuencia |
|---|---|---|---|
| **C1** | [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) L29 y L33, y [HALLAZGOS.md](../HALLAZGOS.md) L33: «Faynt gana 48/48 sin demora y 0/48 con un frame. Con su último mando propio recupera 42/48…». H1 se formula sobre «Faynt-10M, congelada» | Esas cifras son del **paso 1000 de `yoshi-rl-1`**, un checkpoint **no publicado** de un RL de Yoshi que parte de Faynt 10M Arena, jugando **como Yoshi contra `phillip:fox_d18_vs_yoshi_v3`** en la granja (`E32-yoshi-rl.md` L113-125 @ `ef8ff4ac`). El Arena publicado, también como Yoshi, da 11/48 sin demora y 0/48 a 1 y a 10 frames (L122). No hay ninguna medición publicada de Faynt **Fox contra Fox** bajo demora ni con `own=1` (SOPORTADO: no aparece en E27, E28 ni E32, ni en la tabla de experimentos `docs/experiments/README.md` @ `ef8ff4ac`; coincide con RC-1) | El banco de pruebas de H1 (Faynt Fox ditto) no tiene suelo medido. Hay que medirlo (A0 de R10, comprobación M1 de §7) antes de fijar el tamaño muestral del cribado. El argumento «8/48 frente a 0/48» supone un 0/48 que no está medido para Fox |
| **C2** | RUTA_SOTA_HALLAZGOS L83 y RUTA_SOTA_TRABAJO L26 y L104: vigilar si «Mateo publica E33 (RL con demora 10)» | E33 no tiene documento, pero **su código ya está en `main`**. El PR #112 (fusionado el 2026-11-21, `e8dc8a40`) añade `--delay N` o un currículo y `own` por defecto. El PR #114 (fusionado el 2026-11-22, `ef8ff4ac`) añade una escalera adaptativa. El cuerpo del #114 dice que, con el currículo fijo de 60 pasos por nivel, la carrera mejoró dentro de cada nivel (a 2 frames, de 0,66 a 0,78 victorias; a 4 frames, de 0,07 a 0,15) y no ganó nada desde 6 frames (DOCUMENTADO POR EL AUTOR, sin artefacto) | El competidor del brazo c existe en código y su primer resultado es negativo desde 6 frames. Eso **refuerza** el hueco B, pero no es un resultado publicado: falta el documento E33 |
| **C3** | RUTA_SOTA_TRABAJO, fase 4, paso 1: «reetiquetar cada frame con lo que haría Faynt viendo el presente» y «ajustar la política» | Faynt no tiene entrada de demora ni de mandos pendientes. `bot_faynt.py` L7-9 @ `f274f930` dice, en traducción, que Faynt no tiene entrada de demora y que leer un mando más viejo que el último lo rompe. El alumno DIDA de Mateo necesitó **otra arquitectura** (cabeza con los d mandos pendientes y d, `E25-student.md` L32-37 @ `963f3dd`) y ningún peso del maestro se carga en él (L37) | El ajuste es entrenar un alumno nuevo, iniciado o no desde el tronco de Faynt. Coste y riesgo son los de E25, no los de un ajuste fino. **Ese alumno es el brazo c para D < 18 (RES-9)** |
| **C4** | Fase 4, paso 3: «usar el protocolo de liga con rivales explotadores, porque el autojuego diverge en varios proyectos» | Ninguna liga con explotadores de Melee tiene resultado publicado. HAL O65: `exploiter-league-protocol.md` L3 declara el estado «preparado, no lanzado», y la ablación de colapso igual (L3). mrcal17 documenta flags de liga, no resultados. Las divergencias documentadas tienen otras causas: el crítico sesgado de slippi-ai (`mamba_rl.md` L97-109 @ `59121895`) y la explotación de un rival congelado único en E09 (L27-31). E32, la única carrera de RL de Melee con éxito documentado y transferencia a Dolphin, usó autojuego más rivales fijos de Phillip, sin explotadores | La liga es una PROPUESTA razonable sin evidencia en Melee. Debe ir con un control: el mismo presupuesto con el reparto de E32 (§4) |
| **C5** | RUTA_SOTA_TRABAJO L80 (E1b) y [EXPERIMENT_PLAN](../deliverables/EXPERIMENT_PLAN.md) L79 y L234: el criterio de E1b es «≥ 10× 6.337 frames/s» | 6.337 frames/s es la granja de Faynt de E28, ya superada por los propios autores: 15.025 (E25, alumno de 6,7 M), 28.898 (HAL O65), 55.000 (mrcal17 de extremo a extremo) y unos 70.000 (slippi-ai Mamba). Véase §5 | La referencia de E1b está obsoleta. Cambiarla es una enmienda declarada, no un ajuste a la vista de resultados propios. Hay que decidirla antes de medir (decisión U3) |
| **C6** | [DECISION.md](../decision/DECISION.md) §1 INF: «BC → PPO con correa KL es lo único con mejoras documentadas» | Sigue siendo cierto, y ahora hay una mejora documentada más con transferencia a Dolphin: E32, de 0/6 a 8/8 contra el Fox anti-Yoshi (L90-111). Todo es **sin demora**. Con demora, la única cifra de RL es la negativa de C2 | La receta está validada a 0 frames, no a 6–18 |
| **C7** | delay.md de Mateo L27 y su propio veredicto de E32 (L137: acreditar cada acción desde el frame en que aterriza) | El código fusionado hace lo contrario: las acciones conservan el crédito del frame en que se eligieron (`farm/rl.py` L21-23 @ `ef8ff4ac`). slippi-ai desplaza las ventajas Ds pasos (`jax/rl/learner.py` L609-630) | Si se reutiliza `farm/rl.py`, hay que corregir la asignación de crédito o declararla como diferencia de receta (§3.4) |

---

## 2. Reetiquetado tipo DIDA

### 2.1 Qué dice la literatura primaria

- **DIDA**: Liotet, Maran, Bisi y Restelli, «Delayed Reinforcement Learning by Imitation», ICML 2022, PMLR 162:13528-13556 (https://proceedings.mlr.press/v162/liotet22a.html). Según la página: imitación con agregación de datos (DAgger) donde el experto actúa en el entorno **sin demora** y el alumno en el **demorado**. El artículo da cotas entre la tarea demorada y la no demorada bajo condiciones de suavidad (DOCUMENTADO POR EL AUTOR; solo se leyó el resumen).
- La forma de la cota y el calendario no los he verificado en el PDF. Según el resumen de Mateo (`docs/delay.md` L29-30 @ `f274f930`), el hueco crece de forma lineal con d y con lo bruscamente que cambia la acción del experto con el estado. Primer lote del experto, los siguientes del alumno y todo etiquetado por el experto. Converge varias veces más rápido que RL con demora a 5 pasos, pero queda por debajo del experto en las tareas difíciles. **No verificado contra el PDF.**
- Equivalencia con la observación demorada y estado aumentado (Walsh et al. 2008; Katsikopoulos y Engelbrecht 2003): citado por Mateo (`delay.md` L8 y L14), no releído aquí.

**Lectura (INFERIDO).** DIDA aprende «lo que haría el experto promediado sobre los presentes compatibles con lo que veo», y su techo es el experto sin demora. Faynt es un experto que reacciona frame a frame (pierde todo con un frame de mando viejo, C1), así que la cota predice un hueco grande. El objetivo realista de DIDA es dar al RL un punto de partida mejor que la imitación humana con alineación de demora. No es superar a Phillip por sí solo.

### 2.2 Qué hay ya en los repos

| Pieza | Dónde | Estado |
|---|---|---|
| DIDA sobre el modelo de HAL (247 M) en Dolphin | melee-llm `train/haltrain/dida.py` L1-16 @ `963f3dd` (fusionado con E23) | **Abandonado** tras generar 167 de 288 partidas, sin entrenar (`E23-hal-dida-delay.md` L5-6 y L48-54). Generar partidas en Dolphin costaba unas 1,2 partidas por minuto con 3 Dolphins |
| Medida previa del hueco | E23 L34 | Con los pesos publicados, el alumno necesita 1,19 bits por frame para la acción del experto y el experto 1,04 para la suya: un hueco de 0,15 bits por frame a d = 10 (DOCUMENTADO POR EL AUTOR) |
| Reetiquetado en granja | `train/haltrain/relabel.py` L1-10 @ `963f3dd` | Una fila por frame con la acción **muestreada** del maestro viendo hasta f−1 sin nada pendiente. Las primeras 129 filas quedan a −1 |
| Alumno con mandos pendientes | `train/haltrain/student.py` y `E25-student.md` L32-55 | El tronco de HAL va sobre los frames y una cabeza de dos capas toma los d mandos pendientes y d. Una pasada entrena todas las demoras. Solo Yoshi |
| Mezcla de pérdidas | E25 L47-51 | Partidas sin demora, etiquetadas con la acción jugada y d ∈ {0, 9, 10, 11} (imitación con alineación de demora, como slippi-ai). Partidas con demora d, etiquetadas por el maestro a su d (DIDA). 64 + 64 ventanas por actualización, 20.000 actualizaciones, Muon y AdamW |
| Resultado | E25 L79-95 | **Todos los alumnos sobreajustan las partidas reetiquetadas**: 972 partidas y unos 6,5 M frames; mínimo a las 6.000–12.000 actualizaciones. El primer alumno (pesos finales sobreajustados) gana 0 de 64 contra el Fox Master de HAL a d = 10 y 4 de 64 sin demora, frente a 34 de 96 del maestro. El autor concluye que es un jugador mucho más débil que su maestro y que la causa no es la demora. La evaluación de los mejores checkpoints sigue en curso (DOCUMENTADO POR EL AUTOR) |
| Velocidad del alumno | E25 L67-77 | 15.025 frames/s con 1.024 partidas a la vez (6,7 M, 128 frames de memoria, d = 10, un hilo de simulador, pesos aleatorios, sin conversión de columnas). El 77 % del tiempo va al simulador (DOCUMENTADO POR EL AUTOR) |
| slippi-ai | — | No usa DIDA. Su etapa 1 es imitación humana con alineación de demora (`data.py` L267-327, `jax/policies.py` L155-167) |

### 2.3 Cómo se haría aquí con lo disponible: el brazo c (PROPUESTA)

Configuración Fox ditto en BF y FD. Los nombres de módulo son propuestas: no existen.

**Demoras y papel del alumno (RES-9 y C-8).**
- A D = 6 y 12 el alumno es el **único** brazo c posible: no hay política Fox publicada entrenada a esas demoras (R10 §1.4).
- A D = 18 el brazo c publicado es `phillip:fox_d18_ditto_v4`, y nuestro alumno sería un segundo c, opcional.
- Contra `phillip:gm` y `phillip:plat` (21 frames) toda celda con D < 21 es asimétrica a favor de nuestro agente, y así debe declararse.

**Convención (RES-2).** El mando elegido tras leer el frame F aterriza en F+1+D, y el presente es s_{F+D}. El maestro etiqueta con su distribución sobre la acción de F+D+1 viendo s_{≤F+D}. El alumno la predice viendo s_{≤F} y su cola a_{F+1..F+D}.

**Calendario (RES-1).**
- S-cola depende solo de A0 (línea base Fox medida), de la granja y del maestro.
- S-presente depende de A1 positivo y de A2 (q y el predictor directo con ítems; C-5 es de otro rol).
- Si A1 es negativo, S-presente se cancela. S-cola se conserva como brazo c para cualquier afirmación a D < 18.

1. **Maestro** π_T: Faynt-10M-Arena congelado a D = 0, con la caché por lotes y el grafo CUDA de E28 (`E28-faynt-farm.md` L22 y L48-58). Alternativa a declarar: Faynt-Expert, menos explotado por el RL.
2. **Alumno** π_S(a_{t+D+1} | s_{≤t}, a_{t+1..t+D}, D). Dos variantes a preregistrar:
   - **S-cola**: tronco de Faynt inicializado con sus pesos, más una cabeza nueva con los D mandos pendientes, como E25. Así se cumple el contrato de slippi-ai (`data.delayed_frames`) sin predictor.
   - **S-presente** (la apuesta del proyecto, H3): la política recibe el presente predicho por el predictor directo con K hipótesis de q, más la cola.

   Las dos tienen **la misma información**: el predictor es función de (s_{≤t}, cola), así que S-presente solo añade el sesgo inductivo y el prior humano de q (INFERIDO, coherente con [CRITICAL_REVIEW](../deliverables/CRITICAL_REVIEW.md) §4.15). Por eso S-cola es el control obligatorio de S-presente.
3. **Datos, iteración 0**: partidas del maestro jugando con demora D y `own=1` en la granja del simulador (melee-brute, con ISO), contra el pool de §4. **Iteraciones k ≥ 1**: partidas del alumno k−1 a demora D (DAgger), agregadas.
4. **Etiqueta**: la **distribución completa** de π_T sobre el estado verdadero s_{≤t+D}, por cabeza de mando. No una muestra, como hace `relabel.py` L5-7. La pérdida es la entropía cruzada blanda Σ_c KL(π_T(·|s_{≤t+D}) ‖ π_S(·|s_{≤t}, cola)). Es más informativa por frame y debería sobreajustar menos que una etiqueta muestreada (INFERIDO; es el punto débil medido en E25).
5. **Mezcla**: un 50 % de lotes de imitación humana con alineación de demora del corpus Fox, para no derivar (E23 L32 y E25 L48). Faynt se entrenó con los mismos volcados de ranked que el corpus propio (RC-9). Las etiquetas del maestro no son independientes de la validación ni de la reserva, así que el alumno solo se juzga en partidas, nunca por su NLL en la reserva.
6. **Validación**: una partida de cada diez reservada, por partida. NLL frente al maestro a D y a 0. Parada temprana en el mínimo reservado. Unidad estadística: la partida.
7. **Puerta de paso a RL**: el alumno a D gana a `own=1` a la misma D con IC por partida que excluye el cero, con 48 partidas por celda en cribado. El cálculo de Fisher para el 0/48 está en el [anexo](anexos/R8_comprobaciones.txt): hacen falta ≥ 6/48 para p < 0,05 y 8/48 para p < 0,01.

**Coste (EST).** Igualar el volumen de E25 (6,5 M frames reetiquetados) a F frames/s cuesta 6,5e6 / F s. A los 2.061 frames/s de un proceso de E28, unos 53 min por iteración DAgger; a 6.337, unos 17 min. Reetiquetar exige una pasada del maestro por frame, que añade del orden del coste de jugar. El entrenamiento de E25 tardó entre 46 y 108 min por alumno en una 3090. Tres iteraciones DAgger × 3 demoras caben en la GPU local si F ≥ 2.000 (INFERIDO: las fórmulas valen si la 5070 Ti portátil rinde como la 3090 de Mateo, que no está medido).

---

## 3. RL con demora y correa KL: la receta de slippi-ai

### 3.1 Convención de demora (SOPORTADO)

| Elemento | Código | Qué hace |
|---|---|---|
| Alineación | `slippi_ai/data.py` L267-327 (`delayed_frames`, `keep_prefix_rewards` en L270 y L317) | Con D frames y salto FS, Ds = D // FS. De un trozo de U + Ds + 1 pasos se quedan los estados [0, U], las acciones [Ds, U + Ds] y las recompensas [Ds, U + Ds − 1] (`docs/plans/q_function_delay.md` L50-69) |
| Política | `slippi_ai/jax/policies.py` L61-81 y L155-167 | `delay % frame_skip == 0` obligatorio (L70-71). La imitación usa `data.delayed_frames` |
| Agente en juego | `slippi_ai/eval_lib.py` L97-192 (`DelayedAgent`) y L271-404 (asíncrono) | Cola de `policy.delay − console_delay` mandos. Exige `console_delay ≤ delay − (batch_steps − 1)` (L129-132) |
| RL: trayectorias | `slippi_ai/jax/rl/learner.py` L80-96 y L150-230 (`FrameSkipConverter`) | Añade los D mandos en cola del actor a la secuencia de acciones |
| RL: realineado | `learner.py` L316-350 (`get_delayed_frames`) | Empareja el estado t con la acción t + Ds y comprueba `num_actions == num_states + skip_delay` |
| Maestro | `learner.py` L407-410 | Error si `teacher.delay != policy.delay`: el maestro de la correa se entrena **a la misma demora** |
| Crédito | `learner.py` L609-630 | El docstring dice que la política en el estado t predice la acción t + Ds + 1. Usa `advantages[skip_delay:]`: el crédito cuenta desde que la acción aterriza |
| Crítico | `q_function_delay.md` L41-47 | El valor se calcula sobre `get_frames`, sin los mandos en cola: ve el emparejamiento no demorado (presente verdadero) |
| KL | `learner.py` L658-687; versión TF `slippi_ai/rl/learner.py` L271-278 | KL directo `KL(π‖π_T)` (el comentario lo justifica porque incentiva a refinar lo que hacen los humanos en vez de imitar también sus errores), KL inverso opcional, KL del actor (β) y entropía. Objetivo PPO con recorte en el espacio logarítmico (`epsilon`) |
| Descuento | `slippi_ai/jax/rl_lib.py` L7-15 y `learner.py` L435-436 | Semivida de 8 s por defecto. γ_paso = 0,5^(1/(h/FS·60)), equivalente por frame a 0,5^(1/(60h)); verificado en el anexo (0,998557 por frame a 8 s) |
| Anulación de demora | `jax/rl/run_lib.py` L188 y L481-483 | `override_delay` reescribe la demora del estado RL y del maestro |
| RL en simulador | `jax/rl/run_lib.py` L67 y L589-601 | `use_sim_envs`, solo IA contra IA (sin CPU), y `agent.batch_steps ≤ policy.delay` |

**Juego de cadenas (Nash con demora).** `docs/plans/nash_policy_delay.md` L8-31: en el índice t cada jugador elige su cadena a_{t+1..t+Ds+1} sin conocer la cola del rival. Se resuelve un Nash sobre (N+1)² pares de cadenas muestreadas. Fases 1–4 implementadas (L3-4). El coste es unas 16× el del aprendiz a demora 0 con Ds = 2 y N = 8 (L304-310). Riesgos: aproximación de compromiso (L298-303) y evaluación fuera de distribución (L317-320). Es la formulación de información correcta para este proyecto (la cola propia es conocida y la del rival una distribución). Ningún resultado de juego está documentado (SOPORTADO: el plan solo valida con pruebas de juguete, L153-158 y L181-187).

### 3.2 Hiperparámetros documentados

| Parámetro | JAX por defecto (`jax/rl/learner.py` L30-58) | `launch_rl.py` (L32-83, L100-110) | `scripts/rl_example.sh` (TF, D = 18, Dolphin) | `mamba_rl.md` L33-46 (diverge) | melee-llm `farm/rl.py` L329-355 (E32, «leash» de Faynt) |
|---|---|---|---|---|---|
| Tasa de aprendizaje | 1e-4 | 3e-5 | 3e-5 | 1e-5 | 1e-4 (Adam) |
| Peso del gradiente de política | 1 | 3 | 5 | (3) | 3 |
| KL al maestro, directo / inverso | 0,1 / 0 | 1e-2 / 1e-2 (`--kl_weight`) | 3e-3 / 0 | 1e-2 / 1e-2 | 0,003 / 0,003 |
| β (KL del actor) | 0 | 0,3 | 0,3 | 0,3 | 0,3 |
| Recorte ε (logarítmico) | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 0,01 |
| Épocas / lotes PPO | 1 / 1 | 2 / 1 | 2 / 16 | 2 / 1 | 2 / — |
| Guarda de KL del actor | `max_mean_actor_kl` 1e-4 | 1e-4 | — | 3e-3 | `--guard` 0,005: deshace el paso (L308-315) |
| Coste del valor | 0,5 | 1 | 1 | 1 | red separada; 20 pasos solo de valor (L344) |
| Semivida de la recompensa | 8 s | 8 s | 4 s | 8 s | 8 s |
| λ (valor / ventaja) | 0 / 1,0 | igual | — | — | sin GAE explícito; retornos con arranque (L257-267) |
| Recompensa | `RewardConfig.default`: daño 0,01, cornisa 0,02 (`reward.py` L113-126) | igual | daño 0,01, cornisa 0,02 | igual | la de suma cero de slippi-ai (E32 L27) |
| Rival | CPU | autojuego entrenado | autojuego entrenado | autojuego | 32 carriles de autojuego y 32 de Phillip con su demora de 18 (E32 L30-32) |
| Entornos / despliegue | 1 / 64 | 2.048 en simulador / 80 | 96 en Dolphin / 240 | 256 en simulador / 3.600 | 64 / 128, 2.048 frames por carril y paso |
| Demora | del maestro | del maestro; si es 0, `num_env_steps = batch_steps = 0` (L157-160) | 18 | 21 | `--delay`, currículo o escalera (L16-23) |
| Calentamiento | 1 época de optimizador y 1 de valor | 8 y 8; 5 pasos tras reinicio | 128 y 128; reinicio cada 512 | 8 de valor | 20 de valor y 3 de medida a tasa 0 |

Fuentes: `scripts/rl_example.sh` L1-53; `slippi_ai/jax/rl/scripts/launch_rl.py` @ `5ada33e`; `docs/experiments/mamba_rl.md` @ `59121895`; melee-llm `train/farm/rl.py` @ `ef8ff4ac`, que según su docstring (L1 y L10) toma los valores de la «Table 2, appendix E.6» del artículo de Faynt (arXiv 2610.02144). No los he cotejado con el artículo. Todos son SOPORTADO como código y DOCUMENTADO POR EL AUTOR como receta que funciona.

**Lectura (INFERIDO).** El KL al maestro abarca 1,5 órdenes de magnitud entre recetas (de 0,003 a 0,1). E32 creció de forma estable a +0,02 de KL a Arena por cada 100 pasos hasta 0,178 (L63-72). La carrera Mamba divergió con 0,01 por el sesgo del crítico, no por la correa. La correa no es el control de estabilidad principal: lo son la guarda de KL, el calentamiento del valor y que las ventajas medias estén centradas.

### 3.3 RL con demora en melee-llm (E33 en curso)

- PR #112 (`e8dc8a40`, fusionado el 2026-11-21): `--delay N` o `STEP:N,…`. Con demora, el modelo lee su último mando elegido (`own`). `rl_eval` juega a la demora final. La comprobación `--check` da una diferencia media |log p del actor − log p del aprendiz| ≈ 1e-6 en cada demora (cuerpo del PR, DOCUMENTADO POR EL AUTOR).
- PR #114 (`ef8ff4ac`, fusionado el 2026-11-22): escalera `--advance W` sobre una ventana de 20 pasos (`farm/rl.py` L16-23 y L69-81). Su motivo: con 60 pasos por nivel, 2 frames pasó de 0,66 a 0,78, 4 frames de 0,07 a 0,15, y nada desde 6. **No hay documento E33 ni resultado de la escalera** (SOPORTADO: `docs/experiments/` @ `ef8ff4ac` termina en E32, y `status.md` L60 anuncia como siguiente paso el mismo RL a demora 10, E33).
- La plataforma de la granja **no está congelada**: recibió cambios el 21 y el 22 de noviembre (C-14). Hay que fijar melee-llm en `ef8ff4ac` o en una posterior registrada (RES-8). `--delay` y `own` no existen en `7e179081`.
- Faynt se juega con `own` y **sin cola de mandos como entrada**. El modelo no ve sus d mandos pendientes, solo el último. Esto difiere del contrato de slippi-ai y del alumno E25 (INFERIDO a partir de `farm/rl.py` L130-173: `Seats.pads` guarda los mandos, pero la entrada es el más nuevo).

### 3.4 Receta propuesta para la fase 4 (PROPUESTA)

1. Política inicial y maestro de la correa: el alumno DIDA a demora D de §2.3, **a la misma D** (regla de `learner.py` L407-410).
2. Crédito desplazado D frames (como slippi-ai `advantages[skip_delay:]`). La razón de Mateo para no hacerlo es que γ^D ≈ 0,986 a D = 10 ([anexo](anexos/R8_comprobaciones.txt)). Eso solo cubre el sesgo del descuento: las recompensas de [t, t+D) no dependen de la acción y añaden varianza (INFERIDO). Preregistrar `shift` frente a `no-shift` como ablación si hay presupuesto.
3. Crítico con el presente verdadero (s_{≤t+D}), privilegiado solo en entrenamiento (`q_function_delay.md` L41-47; `delay.md` L28).
4. Hiperparámetros de partida: los de E32 (columna derecha), por ser la única receta con transferencia a Dolphin documentada, con la guarda de 0,005.
5. Demoras fijas por brazo (6, 12 y 18), sin currículo en la primera tanda: el currículo de Mateo es justo lo que no funcionó desde 6 (C2).

---

## 4. Liga con rivales explotadores

| Proyecto | Mecanismo | Parámetros | Estado |
|---|---|---|---|
| HAL O65 (`experiments/o65/exploiter-league-protocol.md` @ `2121c13d`, L5-68; estado en L3: preparado, no lanzado) | Cada fragmento de 64 carriles: 16 de autojuego y 12 por ranura (π_ref, explotador A, explotador B y una extracción PFSP del banco). Una instantánea del alumno al banco cada 64 actualizaciones. A empieza en u32 y B en u96 desde π_ref, con 8 actualizaciones de crítico. Optimizador propio a 1e-5. Tras ≥ 16 actualizaciones, una cuota de stocks (EMA) ≥ 0,7 lo manda al banco y lo reinicia; a las 192 se reinicia igualmente y entra al banco solo con ≥ 0,55 | regla de colapso preregistrada: proporción de smash > 2 o divergencia JS entre histogramas de estados de acción > 0,1 nats durante 64 actualizaciones (L36-49). 640 actualizaciones en una RTX PRO 6000, 16–18 USD previstos (L64) | **«prepared; not launched»** (L3). Hay brazos de demora 16 en código (commits `3d43e777` y `2121c13d`), sin resultado |
| HAL O65, ablación de colapso (`collapse-ablation-protocol.md` L1-30) | La carrera con GAE λ = 1 derivó a abusar de los smash en la actualización 576 mientras subía al 70 % contra π_ref. Se cambia un ajuste por brazo: rivales, recompensa, crítico y escala de ventaja | — | «prepared; not launched» |
| mrcal17/melee-sim (`rl/README.md` L198-216 @ `a6fa8d6b`) | `train4`: el principal más 2 explotadores (copias del principal), instantáneas y «ancestros». Autojuego al 50 %, PFSP con suelo de 0,02, una instantánea cada 30 M frames, pool de 40 como máximo. El explotador sale con un 70 % de victorias en una ventana de 300 o por tiempo a los 150 M frames | PPO: lr 3e-4, γ 0,9933, λ 0,966, recorte 0,2, 4 épocas. Regularizador: entropía o KL al prior inicial, sin maestro BC | Sin resultado publicado (README L61-67: código de investigación) |
| slippi-ai | `OpponentType` CPU / SELF / OTHER (`jax/rl/run_lib.py` L140-154). `train_many` hace juego cruzado de todos contra todos entre agentes entrenados a la vez (`train_many_lib.py` L1-13). Rama `rl`: base de datos de evaluación con ratings | — | Sin explotadores |
| melee-llm | E09: 30 % maestro congelado, 40 % copia reciente y 30 % preentrenado multipersonaje. Ganó el 77 % al maestro y luego colapsó; sin transferencia a Dolphin (`E09-rl-yoshi-1.md` L19-31). E10: degradación sostenida (L27-31). E32: autojuego más rivales fijos de Phillip, con éxito (L30-32 y L74-111) | — | Datos de primera mano de que un rival congelado único se explota |
| AlphaStar (Vinyals et al. 2019, Nature 575, doi:10.1038/s41586-019-1724-z) | Origen de los explotadores principales y de liga y de PFSP | — | No releído en esta tanda: atribución de memoria, **no verificada** |

**Diseño propuesto (PROPUESTA, preregistrable).**

- **Principal**: el alumno a demora D.
- **Pool**: el maestro a D con `own=1` (congelado); Phillip `fox_d18_ditto_v4` (18 frames, igual demora solo en D = 18) y `phillip:plat` (21 frames, no configurable: asimetría que se declara en toda celda con D < 21, C-8); Faynt-Arena a D; instantáneas del principal cada 64 actualizaciones.
- **Explotadores**: dos, como en HAL, **a la misma demora D**, porque un explotador sin demora mide otra cosa. Se reinician a π_ref al alcanzar una cuota EMA ≥ 0,7 tras ≥ 16 actualizaciones o a las 192, y entran al banco con ≥ 0,55.
- **Reparto**: 25 % autojuego, 25 % por ranura (pool PFSP, explotador A y explotador B), con pesos PFSP (1−p)² y suelo 0,02.
- **Control obligatorio**: el reparto de E32 (50 % autojuego y 50 % rivales fijos) con el mismo presupuesto de frames. Sin él, una liga «que funciona» no dice si los explotadores aportan (la objeción de HAL en `exploiter-league-protocol.md` L9-11).
- **Monitores de colapso** fijados antes del lanzamiento: la regla de HAL (smash > 2 o JS > 0,1 durante 64 actualizaciones), entropía < 0,3 durante 20 pasos (umbral de E10 L19) y KL a π_ref. Son monitores, no criterios de éxito.
- **Selección**: solo por juego contra rivales fuera del pool de entrenamiento (contaminación de selección: [CRITICAL_REVIEW](../deliverables/CRITICAL_REVIEW.md) §4.1).
- **Sonda de explotabilidad final**: un explotador nuevo entrenado N actualizaciones contra el principal congelado; se reporta su cuota.

---

## 5. Rendimiento del simulador documentado por cada autor

Todas las cifras son DOCUMENTADO POR EL AUTOR. No son rendimiento esperado en esta máquina (AMD Ryzen 9 9955HX de 16 núcleos y RTX 5070 Ti portátil de 12 GB, `evidence/E1/hardware.json`).

| Sistema | Qué se mide | Cifra | Hardware y condiciones | Fuente (URL @ SHA, ubicación) |
|---|---|---|---|---|
| melee-sim-light | solo simulador, cintas de entradas grabadas | 124.142 match-frames/s por núcleo (lote de 256); 120.607 (512) | Ryzen 9 9950X3D, CPU 0 en el CCD con V-cache, GCC 13.3, gobernador de rendimiento, medianas de 8 ejecuciones con 508 grabaciones humanas, sin política | https://github.com/kyhavlov/melee-sim-light @ `eea7b5fbcd0243baf4c1956d52f3e1d0f536edc4` README L26-29; misma tabla en melee-brute `agent_docs/performance/BASELINE.md` L3-27 @ `9662ec97…` |
| melee-brute | búsqueda y paso desde Python | 12–15 µs por frame dentro de la búsqueda; 17 µs por frame desde Python con observación; puntos de control y retroceso de 4,4 / 4,5 µs; savestate de unos 4.500 µs. Unos 16,5–18 µs por posición con LTO o PGO | Ryzen 9 5950X ocupado, con carga de 15 a 35 | https://github.com/mateo19182/melee-brute @ `9662ec973b9e077ff7b0ff89d6db950f53c11653` `BRUTE.md` L84-110 |
| melee-llm, simulador solo | un juego, un hilo | unos 17.500 frames/s; el Dolphin sin interfaz da unos 170 | máquina del autor con carga media de 45 | melee-llm `docs/simulator.md` L16-22 @ `f274f930…` |
| melee-llm, compilación optimizada | un núcleo | 39.300 frames/s (frente a 7.600 con `-O0`), con frames idénticos bit a bit | no declarado | `E31-sim-faithful.md` L48 @ `f274f930` |
| Granja de HAL (247 M) | 64 carriles | 1.700–1.900 frames/s; el simulador solo, 21.600 con 64 carriles en un núcleo cargado | no declarado (3090 según E23 y E25) | `E24-sim-farm.md` L6 y L46 |
| Granja de Faynt | 8 procesos × 64 partidas, grafo CUDA | **6.337** frames/s; la liga de Dolphin daba unos 107 | no declarado en E28; la 3090 local según E32 L19 | `E28-faynt-farm.md` L6 y L48-58 |
| Granja con Phillip y HAL | 2–4 trabajadores | 650–3.700 frames/s | — | `E29-farm-phillip-hal.md` L64 |
| RL de Faynt como Yoshi (E32) | carrera completa | unos 1.850 frames/s sola y unos 1.200 con la máquina compartida; 131 M frames en 25,5 h | 3090 local | `E32-yoshi-rl.md` L55-57 @ `ef8ff4ac…` |
| Alumno E25 | granja, d = 10, un hilo de simulador | 9.757 (256 partidas) a **15.025** (1.024) frames/s; el modelo solo permitiría 45.000–65.000 | 3090; pesos aleatorios, sin conversión de columnas | `E25-student.md` L67-77 @ `963f3dda…` |
| slippi-ai, simulador (Mamba2, Samus) | despliegue de autojuego | **unos 70.000** fps de entorno con 256 entornos y despliegues de 3.600; 20 s de despliegue y 32–38 s por paso | hardware **no declarado** | https://github.com/vladfi1/slippi-ai @ `59121895d86b3ee7a9e9dbc5c3edd2be4aaccdec` `docs/experiments/mamba_rl.md` L50-51 |
| slippi-ai, Dolphin | bucle real a 1× | 59,94 fps; agente de 1,2 / 1,8 ms (media / p99) en CPU asíncrona | la misma máquina del autor, no identificada | `docs/plans/windows_install.md` L186-204 @ `5ada33e…` |
| slippi-ai, Dolphin RL | configuración de ejemplo | 96 entornos, unos 40 MB por entorno; sin cifra de fps | i7-11700K, RTX 3080 Ti, 64 GB | `scripts/rl_example.sh` L3-8 @ `5ada33e…` |
| HAL O65 | actualización completa, política proxy de 17 M | 14.184 / 22.941 / **28.898** match-frames/s con 256 / 1.024 / 2.048 partidas activas; 4,6 / 11,4 / 18,1 s por actualización | RTX PRO 6000 Blackwell, Torch 2.11 + cu130, 16 fragmentos nativos | https://github.com/ericyuegu/hal @ `2121c13da407a17986ca5cf97ea0771b2cbde4d0` `experiments/o65/performance.md` L3-27 |
| mrcal17/melee-sim | motor exacto sin render / RL de extremo a extremo | **225.000** frames/s en 32 procesos / **55.000** frames/s en el entrenamiento de autojuego. Un hilo: 80 µs por frame en BF y 100 en FoD en una máquina tranquila. Una GPU portada daría unos 36.000 (0,16× la CPU) | RTX 5070 Ti de 16 GB; CPU no identificada (≥ 32 procesos); WSL | https://github.com/mrcal17/melee-sim @ `a6fa8d6bcc3b6b246b6a86413963a31a4710f729` `docs/gpu-payoff.md` L3-35 y L135-138 |

**Qué fija esto para el presupuesto (EST).** Horas = frames necesarios / (frames/s · 3.600). Para el volumen de E32 (131 M frames): 19,7 h a 1.850; 5,7 h a 6.337; 2,4 h a 15.025; 1,3 h a 28.898; 0,5 h a 70.000 ([anexo](anexos/R8_comprobaciones.txt)). Una política del tamaño de Faynt hace que el cuello sea la inferencia por partida en Python (E28 L62; E25 L30). Con un alumno de 6,7 M el cuello pasa a ser el simulador en un núcleo (E25 L77). La CPU local de 16 núcleos admite varios trabajadores; el cociente real hay que medirlo (M2).

---

## 6. Causas conocidas de divergencia

### 6.1 Simulador frente al juego real

| Causa | Efecto | Fuente |
|---|---|---|
| El flujo de RNG del simulador no es el de Dolphin; la API pública no acepta semilla por frame | Las partidas no son comparables una a una, solo las tasas. `parity.py` sigue sincronizado hasta la primera elección aleatoria distinta: 15 de 40 partidas no divergieron | [G01_shadow_sim_check.md](../evidence/A8/G01_shadow_sim_check.md) §3 (`batch.c` L324-326, `parity.py` L4-6); `simulator.md` L53 y L72 |
| Con RNG y entradas grabadas | 406/411 partidas de bots y 36/40 partidas humanas ranked exactas hasta el final. 2 divergencias reales sin explicar (Peach en Yoshi's Story en la entrada, y un knockback de Fox contra Yoshi en el frame 1.040) | `E31-sim-faithful.md` L6 y L39-46 |
| Ajustes UCF de la admisión | Con todos los arreglos UCF activos solo pasan 9/40 humanas; con los correctos, 36/40 | E31 L46; `tools/validation/admission.py` L129-136 |
| Admisión de capturas | Rechaza Stadium sin congelar, ajustes no soportados, aritmética sin procedencia, historial incompleto (frame inicial distinto de −123 o huecos), entradas grabadas que faltan y transformación sin inicializar | `admission.py` L120-217 @ `9662ec97` |
| Límites de la reproducción de replays | Redondeos históricos, entradas crudas que faltan y bytes grabados sin inicializar; el C-stick crudo solo existe desde 3.17 | melee-brute README L26-28; G01 §1 |
| Daño del magnificador fuera de pantalla | 1 % de daño desfasado un frame en algunos casos | README L21-24 |
| **Dolphin estaba mal, no el simulador** | La build ExiAI leía los gatillos analógicos por debajo del máximo como 0: no había escudos analógicos ni airdodges en resultados anteriores de Dolphin | `E30` L6-7 |
| Campos ausentes en el `GameState` del simulador | Sin ECB ni powershield; `hitstun_frames_left` = 0 fuera de hitstun; otros a 0 en los eventos (último ataque, contador de combo…) | `simulator.md` L53, L59 y L67-71 |
| Sin CPU del juego ni muerte súbita | `play` rechaza la CPU; los tiempos agotados se puntúan por stocks y luego porcentaje | `simulator.md` L33 y L67-73 |
| Fallo de slippi-ai en el simulador | Busca jugadores por `present`, que el simulador borra al eliminado: toda partida que acaba por stocks se cuelga sin el parche | `simulator.md` L32 |
| Motores distintos entre revisiones | El pin `090e54b0` frente a la HEAD `9662ec97`, con layout de observación distinto | [CRITICAL_REVIEW](../deliverables/CRITICAL_REVIEW.md) §4.8 |
| No determinismo de la GPU | Con 8 procesos compartiendo GPU, los totales difieren entre ejecuciones de la misma build | E31 L48 |
| Caché frente a ventana | Pasada la memoria, la inferencia con caché difiere (0,11 sobre salidas de 0,8) | E25 L65 |
| Acuerdo de tasas granja–Dolphin | 10 % frente a 12 % a d = 10 con el mismo orden por rival; 9 de 11 emparejamientos con Phillip y HAL (los 2 desacuerdos los explicó el fallo de E30) | E24 L66; E29 L68 |

### 6.2 Entrenamiento con RL

| Causa | Síntoma | Fuente |
|---|---|---|
| Ventajas sesgadas por un crítico desalineado (recompensa o descuento del valor frente a los del aprendiz, valor entrenado con datos humanos) | En el paso 0, `ppo_objective` = −0,053 en autojuego de suma cero; entropía arriba y deriva respecto del maestro; diverge en unos 50 pasos; bajar la tasa solo lo retrasa | `mamba_rl.md` L75-118 @ `59121895` |
| Reinicios a mitad del despliegue ignorados en el unroll | Picos de KL del actor de 9–16 nats | `mamba_rl.md` L53-65 |
| Deriva fp16 entre paso del actor y unroll del aprendiz | KL del actor de 1,3e-4 antes de actualizar, por encima de la guarda de 1e-4 | `mamba_rl.md` L67-73 |
| Gradientes correlacionados tras reiniciar entornos | Pico de `teacher_kl` tras cada reinicio; se arregla con burnin | `slippi_ai/rl/run_lib.py` L41-46 |
| Explotar un único rival congelado | 77 % en el simulador, peor en Dolphin; colapso de entropía y pérdida no finita en la iteración 262 | `E09` L27-31; `E10` L27-31 |
| Abuso de smash con GAE λ = 1 | 70 % contra π_ref con juego degenerado en la actualización 576 | HAL `collapse-ablation-protocol.md` L5-7 |
| Currículo de demora demasiado rápido | Mejora dentro de cada nivel y 0 desde 6 frames | PR #114 de melee-llm (cuerpo) |
| Crédito sin desplazar bajo demora | Varianza añadida (INFERIDO) | §3.4; `farm/rl.py` L21-23 |
| Memoria | Carrera matada por falta de memoria en el paso 406 | E32 L59 |
| Puntuar cadenas fuera de distribución (Nash) | Hay que vigilar la dispersión epistémica | `nash_policy_delay.md` L317-320 |
| Crítico con varianza explicada negativa | MIMIC lo retira | según `research/landscape_2611/competitors.md` L25; no verificado en la fuente por R8 |

---

## 7. Qué medir antes de alquilar GPU

Todo con ISO y coste de alquiler cero. Cada fila da un criterio de paso **fijado antes de medir**.

**Plataforma.** La granja (`train/farm`) exige CUDA y Linux (`fcntl`, RC-4). En el portátil de Windows (CPU de 16 núcleos y 5070 Ti) hay dos vías, y ninguna está verificada: WSL2 con CUDA, que es lo que usa mrcal17, o una máquina Linux propia. Si no hay ninguna, portar la granja es el primer riesgo, con coste desconocido.

| # | Comprobación | Cómo | Criterio de paso | Si falla |
|---|---|---|---|---|
| M0 | Revisiones fijadas | melee-llm en `ef8ff4ac` o en una posterior registrada en un lockfile (RES-8; nunca `7e179081`, que no tiene `--delay` ni `own`; el clon local está en `f274f930`). Una sola revisión de melee-brute para granja y validador, y el SHA de slippi-ai | Todos los SHA en un manifiesto antes de M1 | No seguir |
| M1 | **Suelo de Faynt en Fox ditto bajo demora**: es la A0 de R10 (corrige C1) | `farm.faynt` con `delay=N` y `own` 0/1 (`E32` L113; `farm/rl.py` L16-21). Faynt-10M-Arena Fox a D ∈ {0, 1, 2, 4, 6, 12, 18} contra `phillip:fox_d18_ditto_v4` (18), `phillip:plat` (21) y Faynt-10M-Expert Fox (0), 48 partidas por celda (R10 §4) | Criterio canónico de RES-7 y R10: si `own=1` a D = 4 gana ≥ 24/48 contra plat, el cribado de H1 pasa a 200 partidas por celda. Para el alumno, la tabla fija el listón que S-cola debe superar a cada D | Recalcular la potencia de H1 y del alumno |
| M2 | **Rendimiento de la granja en la máquina Linux con GPU disponible** | La configuración de E28 (grafo CUDA, procesos × partidas) y la del alumno de E25 con pesos aleatorios, 1, 4 y 8 procesos | Si F ≥ 2.000 frames/s con Faynt, la fase 4 empieza en local (131 M frames ≤ 18,2 h, EST). El alquiler solo entra si F < 2.000 o si la proyección de §2.3 y §3.4 supera el techo que fije el usuario | Considerar la 4090 a 0,89 USD/h ([calibración](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) L32) |
| M3 | `python -m melee_brute bench` | `BRUTE.md` L57 y L108 | Se registran frames, punto de control y retroceso; sin criterio, porque es otra máquina | — |
| M4 | Igualdad actor–aprendiz | `farm/rl.py --check` con unos pocos `--steps` y D ∈ {0, 6, 12, 18} | Diferencia media de log p ≤ 1e-5 (Mateo: 1e-6 y 7e-7) | Error de alineación: no entrenar |
| M5 | Semántica de la demora | Traza de una partida: el mando elegido tras leer F aterriza en F+1+D (`E32` L113) y la cola del alumno coincide con la del entorno; equivalente local de `tests/delayed_frames_test.py` y `frame_skip_converter_test.py` de slippi-ai | 0 discrepancias | No entrenar |
| M6 | Ventaja media en el paso 0 | Un despliegue de autojuego sin actualizar | \|media\| ≤ 0,1 · desviación (la lección de `mamba_rl.md` L97-101) | Alinear la recompensa y el descuento del valor; centrar |
| M7 | Coherencia de la recompensa y del descuento | Comparar la configuración del valor con la del aprendiz (semivida, daño, cornisa) | Iguales | Corregir |
| M8 | Demora del maestro igual a la de la política | Lo comprueba `learner.py` L407-410 en slippi-ai; replicar la comprobación si se usa `farm/rl.py` | Igualdad | Error |
| M9 | Dolphin con los gatillos corregidos | Una partida con escudo analógico en el Dolphin sin interfaz (E30) | Gatillo analógico ≠ 0 en la traza | Ningún resultado de Dolphin vale |
| M10 | Acuerdo granja–Dolphin a demora D | El método de E24: 2 emparejamientos × 32 partidas en la granja y en Dolphin | Tasa de la granja dentro del IC95 de Dolphin y mismo orden | La granja no sirve para seleccionar |
| M11 | Hueco DIDA medible | NLL del alumno inicial frente al maestro a D y a 0, en unas 50 partidas (el método de E23 L34) | Hueco > 0 a D y ≈ 0 a D = 0 | El etiquetado está desalineado |
| M12 | Monitores de colapso escritos | Regla de HAL, umbral de entropía y KL a π_ref, en el preregistro | Hechos antes de M13 | — |
| M13 | Humo de 20 pasos de RL en local | Receta de §3.4 con 4–8 carriles | KL del paso ≤ guarda en ≥ 90 % de los pasos, sin pérdidas no finitas y memoria residente estable | Diagnosticar antes de escalar |
| M14 | Memoria por carril | RSS de la granja con 64 y 256 carriles | Proyección de la carrera ≤ 80 % de los 31,2 GB de RAM | Menos carriles (E32 L59) |
| M15 | Proyección de coste | (frames por paso × pasos) / F medido | Cumplir el techo del usuario | Reducir el alcance o alquilar |

M0, M5, M7, M8 y M12 no necesitan ISO. Las demás necesitan ISO y una máquina Linux con CUDA (RC-4), y ninguna necesita GPU alquilada.

---

## 8. Supuestos sobre otras piezas

- **Coherente con RES-9 (ya no es un supuesto):** el brazo c («política entrenada con demora y con sus mandos pendientes») es, para D < 18, el alumno S-cola de §2.3 o su versión tras RL de §3.4. A D = 18 es `phillip:fox_d18_ditto_v4`. A igual cómputo hay que contar las partidas de reetiquetado y de RL.
- **SUPUESTO sobre R10 y RES-1:** A0 es mi M1. S-presente solo se entrena si A1 da efecto y A2 entrega q y el predictor.
- **SUPUESTO sobre el rol del arnés de juego (fase 2):** la granja del simulador de melee-llm (`train/farm/`) se usa como generador de partidas, y Dolphin solo para juzgar (el veredicto de E24 L6).
- **SUPUESTO sobre el rol del predictor directo y de q:** el predictor se ejecuta en lote en GPU dentro de la granja; su coste por frame entra en M2.
- **SUPUESTO sobre el rol de presupuesto:** las horas de §5 y §7 son de máquina local; el coste en USD solo aplica si M2 falla.

## 9. Decisiones del usuario y backlog

| # | Decisión o tarea | Depende de | Coste (EST) |
|---|---|---|---|
| U1 | Aceptar que la fase 4 entrena un alumno nuevo (S-cola y S-presente) en vez de ajustar Faynt, y que S-cola es el brazo c a D < 18 (RES-9) | A0 | — |
| U4 | Si se mantiene la afirmación de estado del arte a D = 6 y 12 (que exige presupuestar c, B4a y B5) o se limita a D = 18 frente a `fox_d18_ditto_v4` | A0 | B4a + B5 frente a 0 |
| U2 | Techo de horas locales y de USD para la fase 4 | M2 y M15 | — |
| U3 | Enmendar la referencia de E1b (6.337 frames/s): propuesta, sustituirla por el F local medido en M2 y por el criterio M15. Se declara como enmienda | antes de M2 | 0 |
| B1 | M0, M5, M7, M8 y M12 (sin ISO) | — | 1–2 días-persona, 0 USD |
| B2 | M1, la A0 de R10 (suelo de Faynt Fox bajo demora) | ISO, Linux con CUDA y B1 | 42 celdas × 48 = 2.016 partidas; unas 5,6 h de pared con la fórmula de R10 §4 (2.016 × ~10.000 frames ÷ ~1.000 frames/s, EST) |
| B3 | M2–M4, M9–M11, M13 y M14 | ISO y B1 | 2–4 días-persona, 0 USD |
| B4a | DIDA del brazo c: S-cola, 3 iteraciones × D ∈ {6, 12} (más D = 18 opcional) | B3 y A0 | 6–9 iteraciones × (≤ 1 h de generación y reetiquetado + 1–2 h de entrenamiento), unas 12–27 h de máquina (EST a partir de E25). Es el presupuesto de c que pide C-8 |
| B4b | DIDA de S-presente con las mismas demoras | A1 positivo y A2 (RES-1) | lo mismo que B4a más el coste del predictor en la granja (medirlo en M2) |
| B5 | RL con correa y liga, con el control de E32 | B4a o B4b con la puerta pasada | 2 recetas × 2 demoras × 131 M frames / F; a F = 6.337, unas 23 h (EST: 4 × 131e6 / 6.337 / 3.600) |
| B6 | Pedir a Mateo o vigilar el documento E33 y el resultado de la escalera | — | 0 |

## Reconciliación con R10 y con otros roles

| Punto | Estado en este documento |
|---|---|
| RC-1 / C-1 (E32 es Yoshi, `yoshi-rl-1` no publicado) | Incorporada en §1 C1 y en el claim R8-001 |
| RC-3 / RES-8 / C-17 (revisión de melee-llm) | Incorporada en la tabla de revisiones, §3.3 y M0 |
| RC-4 / C-9 (Linux y CUDA para la granja) | Incorporada en el encabezado, §7 (plataforma, M2) y B2 |
| RC-5 / C-8 (Phillip a 21 frames; c no existe a D < 18; rival a igual demora solo en D = 18; presupuestar c) | Incorporada en §2.3, §4 (pool), §9 (B4a, B5 y U4) |
| RC-6 (licencia de Faynt) | No aplica: todo es uso local, sin Slippi Online |
| RC-9 (fuente común de datos) | Incorporada en §2.3, paso 5 |
| RES-1 (orden A0 → A1 → A2) | Incorporada en el encabezado, §2.3 y §9: S-cola tras A0, S-presente tras A1 y A2 |
| RES-2 (convención F+1+D, presente s_{F+D}) | Incorporada en §2.3 |
| RES-3, RES-4, RES-5 (brazos, q, ítems) | No aplica directamente; S-presente hereda C-5 del rol del predictor |
| RES-6 / C-2 (cordura con 11/48 → 0/48) | Incorporada de forma indirecta: M1 usa la rejilla de A0, y la cordura del arnés es de otro rol |
| RES-7 (tamaños de cribado; criterio ≥ 24/48 → 200 por celda) | Incorporada en M1 y en «Qué cambiaría» |
| RES-9 (alcance; el alumno es c) | Incorporada en el encabezado, §1 C3, §2.3, §8 y U1 |
| RES-10 (presupuesto de la fase 1) | No aplica |
| RES-11 (idioma) | Incorporada: citas traducidas al español; solo se conservan el título del artículo DIDA y los nombres de código |
| C-14 (PR #112/#114; plataforma no congelada) | Incorporada en §1 C2 y §3.3 |
| C-3, C-4, C-5, C-6, C-7, C-10, C-11, C-12, C-13, C-15, C-16 | No aplican a esta pieza |
| Desacuerdo | Ninguno con las resoluciones. Una precisión: R10 §3.3 dice que el brazo c «no existe para Fox con D < 18». A D = 18, `fox_d18_ditto_v4` es c solo si se acepta como «política entrenada con demora con su cola como entrada». slippi-ai la recibe por memoria recurrente y solo pasa la última acción encolada (`data.py` L267-327, resumido en melee-llm `delay.md` L43). Lo trato como c válido |

## Qué no se pudo verificar

- El PDF de DIDA (forma de la cota y calendario): solo se leyó el resumen de PMLR; el resto viene del resumen de Mateo.
- Los hiperparámetros del artículo de Faynt (Table 2 y apéndice E.6), cotejados solo a través de `farm/rl.py`. AlphaStar no se ha releído.
- El hardware de las cifras de slippi-ai Mamba (70.000 fps) y de E28 (6.337).
- Los resultados de la escalera de demora de Mateo y de los «best checkpoints» de E25 (en curso). Las cifras del PR #114 no tienen artefacto.
- Que HAL haya lanzado algo con explotadores o con demora 16 después de `2121c13d` (solo se consultó esa rama).
- Que los flags de `scripts/rl_example.sh` (`optimizer_burnin_steps`, `value_burnin_steps`) existan en la configuración TF actual.
- El rendimiento en esta máquina: no hay ISO, así que no hubo ninguna medida.
- Las fracciones de MIMIC: tomadas del panorama interno, no de su repositorio.

## Qué cambiaría esta conclusión

- **M1 (A0) da `own=1` ≥ 24/48 a D = 4 contra plat:** el suelo de H1 es alto, el cribado pasa a 200 partidas por celda (RES-7) y la ventaja esperable de DIDA y RL se reduce.
- **A1 sale negativo:** se cancela S-presente; S-cola sigue solo si el usuario mantiene la afirmación de estado del arte a D < 18.
- **Aparece una política Fox publicada entrenada a 6 o 12 frames:** sustituye a S-cola como brazo c en esa demora.
- **Mateo publica E33 con victorias claras a 10 frames:** el brazo c ya existe como competidor fuerte; la fase 4 debe superarlo y no solo a `own=1`.
- **M2 da F < 1.000 frames/s:** el RL de la fase 4 no cabe en local y el alquiler vuelve a la ruta (con la proyección M15).
- **HAL publica el resultado de su liga con explotadores:** se adopta o se descarta la liga según ese resultado y no según el diseño.
- **S-presente no supera a S-cola tras DIDA:** el predictor no aporta ni como sesgo inductivo, y la fase 4 queda en RL sin modelo, la vía que Mateo ya sigue.
