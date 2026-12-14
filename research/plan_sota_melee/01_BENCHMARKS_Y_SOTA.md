# 01 · Benchmarks y definición operativa de «batir el SOTA y a Mateo»

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y **canon** (brazos, demoras, rivales, hipótesis, semillas, reservas, fases) como en [00_INDICE](00_INDICE.md) §2 y §6, con los valores únicos de [00](00_INDICE.md) §6.8; el registro de STOP está en [10](10_ROADMAP_AGENTE.md) §1. Este documento fija **qué se mide, contra quién, con cuántas partidas y qué umbral permite escribir «ganamos»**. Los umbrales son propuestas [P] que se congelan en el prerregistro correspondiente; hasta entonces son provisionales y solo pueden endurecerse.

## 0. Resumen: ocho benchmarks, siete afirmaciones

| ID | Benchmark | Motor | D propia | ¿Interviene el world model? | Papel |
|---|---|---|---|---|---|
| B1 | Melee Bench oficial (Elo BT, `cpu:9 = 1500`) | Dolphin | 0 | **no** (a D = 0 el predictor es la identidad) | SOTA público; pista `N2` |
| B2 | Curva de demora 0–18 (Fox) | SIM | 0…18 | sí | **central** |
| B3 | Protocolo Yoshi de Mateo (E32, E33, E37, E38, E41, E44) | SIM + Dolphin | 0, 1, 2, 4, 10, 12 | sí | «batir a Mateo» |
| B4 | Concordancia SIM↔Dolphin | ambos | 0, 2, 12, 18 | — | validez |
| B5 | stomped.dev | servicio externo | `lead − 1` medido | sí | demostración |
| B6 | Netplay Direct Connect contra humanos | Dolphin netplay | red real | sí | demostración |
| B7 | Rating BT local (overlay) | Dolphin/SIM | varios | — | puente a B1 |
| B8 | Offline: presente predicho, SIM-BANK-v2, gimnasio | sin partidas | 1…12 (18 tras congelar) | sí | diagnóstico y cribado, **nunca victoria** |

«Batir el SOTA» se descompone en siete afirmaciones verificables e independientes. Ninguna implica otra; cada informe dice cuáles se han conseguido, cuáles se han refutado y cuáles quedan inconclusas. **Cada afirmación se limita a los contrastes efectivamente jugados** (columna «Alcance»).

| ID | Afirmación | Evidencia necesaria | Dónde se decide | Alcance |
|---|---|---|---|---|
| **S1** | recuperamos rendimiento perdido por la demora | mejora frente a `A(D)` contra rivales comunes | B2 · H1 (tesis T1) | R(D) solo donde existe una referencia `A0` comparable (F3a y curvas); F6-1 no la proporciona |
| **S2** | la dinámica predictiva aporta | `S > A`, o un WM aprendido supera al control directo correspondiente | B2 · F3b, F6-1 | `S − A` es apoyo **exploratorio**; el contraste confirmatorio de T1 es `W* − A` |
| **S3** | el residuo latente aprendido aporta información útil | `H > S` (valor incremental del residuo); `L2-Z` frente a `S` (sustitución) | B2 · H2, H2z (tesis T2) | `H − S` evidencia el valor incremental del **residuo**. Atribuirlo **específicamente al objetivo JEPA** exige los controles frente a `H-RND` y `H-SUP` en el dominio de la afirmación: en juego solo si H2b se firmó (F6-2); `H-SUP` solo offline |
| **S4** | generalizamos mejor a demoras y rivales nuevos | pesos compartidos congelados, `D_HELD = {3, 8, 18}`, rivales reservados | B2 · H3, H4, H5 (tesis T3) | frente a `C*` y, si difiere, también frente a `C_info` |
| **S5** | superamos los resultados publicados por Mateo | protocolo Yoshi reproducido, panel completo, comparación estadística | B3 | cada celda frente a su referencia |
| **S6** | primer puesto oficial | rango 1 **publicado** en Melee Bench | B1 | lo decide el tablero de Mateo |
| **S7** | nuestro mejor agente Fox supera a **nuestros controles** a lo largo de la curva y frente a las referencias públicas entrenadas con demora que se han jugado | curva y celdas contra `fox_d18_ditto_v4`, `fox_d18_imitation_v3` (D = 18) y `gm` (D = 21 prevista) | B2 · F5-3, F6-1, F6-C | superar el AUC de los controles propios **no prueba** ser el mejor Fox público a igualdad de demora: la curva contra `gm` llega a D = 18 y su demora prevista es 21; la igualdad estricta solo existe a D = 18 frente a los `fox_d18_*`. Si el campeón es `C*`, no se le exige superar su propio AUC |

Ganar un duelo contra `A(D)` no basta para S7; ser el campeón competitivo (que puede ser `C*`) no decide S2–S4: F5 elige campeón, F6-1 conserva los contrastes científicos sea cual sea ([05](05_EXPERIMENTOS.md)).

## B1 · Melee Bench oficial

### Cómo funciona [H]

Fuentes: `M/docs/bench.md`, `M/melee_llm/bench/{entrants,scheduler,ratings,game}.py`, `W/research/landscape_2611/leaderboard.md`.

- Partida única: **Fox contra Fox**, 4 stocks, 8 minutos, **Battlefield o Final Destination** (`scheduler.STAGES`), **solo Dolphin headless**.
- «Demora cero» describe a **nuestro entrante y al protocolo, que no añade retraso**; Phillip conserva su demora interna (18 o 21 frames). Se registra siempre la D propia y la D efectiva del rival.
- Sin semillas ni número fijo de partidas: `Scheduler.pick` elige el emparejamiento de máxima reducción de varianza por coste y equilibra escenario y puerto. Un emparejamiento que un lado ha ganado siempre en ≥ 8 partidas no se repite (`decided_pairs(n=8)`).
- Rating: Bradley-Terry MAP, prior gaussiano, **ancla `cpu:9 = 1500`**; empate = media victoria. Los extremos públicos `elo_lo/elo_hi` proceden del **bootstrap**; la semianchura que decide la convergencia (objetivo ±125) usa el **máximo** entre bootstrap y Laplace (`ratings.py:173-203`).
- Modo de partida: `game_mode` elige `realtime` cuando **algún** participante depende del reloj de pared y `fast` en los demás casos (`bench/entrants.py:179-194`). La marca `slow` (< 50 fps) se aplica a `realtime`, no a `fast`.
- **Límite externo de 25 minutos** por partida también en `fast` (`scheduler.py:51`, `TIMEOUT = {"fast": 25*60, …}`). A 16,4 f/s una partida de reloj completo necesita ≈ 29,4 min: el benchmark puede **censurar sistemáticamente las partidas largas** de un entrante lento. Hace falta ≈ 19,3 f/s de media para caber, sin margen de carga y cierre.
- `rated_games` usa toda partida terminada entre dos entrantes no retirados (`ratings.py:41-45`): **`group="experiment"` no crea una liga aparte**.
- Añadir un bot: un `Entrant(...)` en `entrants.py:registry()`; nuestro cambio local ya añade `Entrant("neutral2", …)`.
- Los resultados viven en el servidor de Mateo; la API pública es la única fuente oficial.

### Estado del arte [H]

**Vigencia comprobada el 14-dic-2026 a las 09:53:45 UTC.** La [API pública de Melee Bench](https://melee.m19182.dev/api/bench) sigue publicando la clasificación generada el 17-nov-2026 a las 11:20:45 UTC. Los 70 jugadores, sus resultados agregados, la fecha, el ancla y el método coinciden exactamente con la [instantánea distribuida](../landscape_2611/leaderboard_snapshot.json). `faynt` conserva el puesto 1 con 370 victorias en 370 partidas, con Elo expresado como cota inferior. `neutral2` no figura entre esos 70 jugadores. Se conservan los agregados del [13 de diciembre](../delay_world_model/experiments/F0/B1_public_538ba774008239fe.json) y del [14 de diciembre](../delay_world_model/experiments/F0/B1_public_51313e3e0c0dabf6.json). Se desconoce la actividad actual del planificador.

| # | Entrante | Elo [IC95] | n (V-D) |
|---|---|---|---|
| 1 | `faynt` (10M-Arena) | > 3326 (cota inferior; puntual 3403) | 370–0 |
| 2 | `phillip:gm` | 2549 [2470–2654] | 154–370 |
| 3 | `coach_jev` | 2403 | 48–30 |
| 7 | `hal:MASTER` | 2300 | 114–84 |
| — | `cpu:9` | 1500 (ancla) | — |

Antecedente competitivo a D = 0: el trabajo publicado de Faynt informa de 240/244 frente a especialistas y políticas multipersonaje (citado por Astra; su protocolo no sustituye a ningún benchmark de demora).

### Qué tenemos [H]

| Evidencia de `N2` (Faynt-Arena + selector en neutral) | Cifra | Fuente |
|---|---|---|
| SIM Fox BF/FD, confirmación previa | 141–50–1 en 192 (score 0,737); 92/192 timeouts internos; ≈ 23.694 frames/partida | `W/research/fox_neutral2/confirm192/README.md` |
| SIM, réplica del barrido (D = 0, sin `own`) | 34–13–1 (score 0,719); control 28–20–0 | [00](00_INDICE.md) §7.2 |
| Agregado SIM | 175–63–2 en 240 (score 0,733) | suma de las dos |
| Con demora | 0-48-0 a D = 1; 2-46-0 a D = 2; 0 victorias desde D = 4 | ídem |
| Yoshi | 3/48 frente a 11/48 del control (descriptivo) | ídem |
| Overlay BT local | +175 Elo [+63, +309]; con un voto por trayectoria única ≈ +102 [−69, +264] | `W/research/fox_neutral2/rating_plan/RESULT.md` |
| Dolphin histórico | 32 lanzamientos, 3 cortes, 29 terminadas: 24–5; solo 15 trayectorias únicas: 12–3 | `W/research/fox_neutral2/faynt32_dolphin/README.md` |

Consecuencia [I]: `N2` se desarrolla para **Fox D = 0**; con demora solo se permiten los dos diagnósticos del canon (F0b y F5-N2, [00](00_INDICE.md) §6.1). La deuda de evidencia de la candidatura oficial es Dolphin con diversidad de trayectorias, no más SIM.

### Tres condiciones distintas [P]

Un entrante puede satisfacer una sin las demás; se informan por separado.

| Nivel | Criterio | Partidas |
|---|---|---|
| B1-duelo «gana el cruce directo» | score directo contra `faynt` ≥ 0,60 con límite inferior del IC95 > 0,50, en Dolphin. **Estimador primario por partida** (con la aleatoriedad corregida en origen); un voto por trayectoria única es análisis de sensibilidad. Se mantiene el requisito de diversidad de trayectorias | ≥ 100 partidas directas válidas, de las que ≥ 64 trayectorias únicas |
| B1-local «supera a Faynt en rating» | overlay BT local: Δ Elo frente a `faynt` con IC95 > 0, calculado con y sin agrupar trayectorias repetidas | ≥ 64 trayectorias únicas contra `faynt`, ≥ 16 contra `phillip:gm`, ≥ 8 contra `cpu:9` |
| B1-oficial «rango 1» (= **S6**) | el tablero público muestra nuestro entrante en el puesto 1 | lo decide el planificador de Mateo |

### Campaña F5-N2 y envío [P]

1. Verificar la equivalencia entre la implementación presentada y la evaluada (`W/deliverables/neutral2_upstream/…/real_weight_equivalence.json`).
2. Usar el runner con el arreglo de gatillos de E30.
3. Variar explícitamente la semilla de política (el bot de Dolphin usa `seed`, no `pseed`: `bot_faynt.py:76`; [06](06_EVALUACION_Y_ESTADISTICA.md)).
4. Balancear BF/FD y puerto; medir la tasa de trayectorias repetidas.
5. **Piloto de compatibilidad con el límite de 25 min**: percentil 5 de f/s por partida con el entrante real; si no cabe, se documenta y se propone a Mateo, no se «arregla» recortando el reloj. Localmente se usa un límite de 40–45 min, siempre distinguido del oficial.
6. Registrar todos los cortes externos; resultados separados contra `faynt`, `gm` y `cpu:9`.
7. PR a `mateo19182/melee-llm` con el entrante `neutral2`, documentación y tests. **STOP-7**: el PR lo abre el humano.
8. Pista con demora en el tablero: exige **almacenamiento de partidas, selección de emparejamientos y ajuste BT propios** (no basta `group`). Se propone como liga separada; mientras no exista, la demora se mide solo en B2/B3 y en el overlay aparte de B7.

### Honradez

- La identidad a D = 0 vale **solo** entre brazos con los mismos pesos, el mismo `own`, el mismo consumidor y sin `N2`. El entrante oficial `faynt` no usa necesariamente `own=1`; F0a mide ese efecto. Un alumno ajustado o un consumidor `P` no son idénticos a Arena a D = 0.
- Lo que puede subir en B1 es `N2`, una cabeza adaptada o una política entrenada por RL; **nunca** se atribuye al world model.
- Los ratings oficiales son anteriores al arreglo de gatillos de E30 y Mateo puede no ejecutar entrantes nuevos ([09](09_RIESGOS_Y_CASUISTICAS.md)).

## B2 · Curva de demora 0–18 (benchmark central)

### Definición [P]

Fox contra Fox en la granja SIM, protocolo de [06](06_EVALUACION_Y_ESTADISTICA.md). Para cada agente `T`, rival `r` y demora `D` se mide `S_T(D, r)` (score) y el margen. Tres formatos que **se informan siempre por separado**; ninguno sustituye a otro, tampoco cuando uno satura:

| Formato | Rival ([00](00_INDICE.md) §6.3) | Qué responde | Límite |
|---|---|---|---|
| **Estrés** | `faynt:10M-Arena/FOX` sin demora | ¿cuánto del nivel sin demora se conserva? Mayor hueco aparente: `A0` 58,3 % frente a `A` 6,3 % (D = 1), 2,1 % (D = 2), 0 % (D ≥ 4) [H], cifras aún confundidas con `own` y con la agrupación de cerebros. **Formato principal de diagnóstico del mecanismo (F3a)**, donde el hueco se remide; R(D) solo se interpreta si el límite inferior del IC95 de `A0 − A` es ≥ 10 pp | no distingue entre brazos que no despegan del suelo |
| **Igual demora** | `faynt:10M-Base,delay=D,own=1/FOX` | capacidad relativa bajo la misma restricción temporal, frente a **otra** política | dos políticas hundidas pueden empatar al 50 %: no mide juego conservado |
| **Rival fijo con demora natural** | `phillip:plat` (desarrollo), `phillip:gm` (ya observado), `fox_d18_ditto_v4` y `fox_d18_imitation_v3` (**reservados**) | fuerza absoluta frente a una referencia externa; comparable con Mateo; S7 | igualdad estricta solo a D = 18 (o D = 21 frente a `gm`/`plat`, extensión opcional) |

Una curva completa se mide **contra un rival fijo**: cambiar de rival con D no aísla el efecto de D.

Demoras: `D_TRAIN = {0, 1, 2, 4, 6, 12}`, `D_HELD = {3, 8, 18}` ([00](00_INDICE.md) §6.2).

### La curva completa [P]

Es el entregable central y **se publica también si el resultado principal es negativo**.

| Elemento | F5-3 (tras STOP-5) | F6-C (**obligatoria**; tras cerrar y registrar el análisis de F6-1) |
|---|---|---|
| Rival fijo | `phillip:gm/FOX` (referencia ya observada) | `phillip:fox_d18_ditto_v4/FOX` (**reservado**: por eso va después de la confirmación) |
| Demoras | los 19 enteros 0…18 | ídem |
| Agentes | `A`, `C*`, `W*` (opcional `S`: +912) | `A`, `C*`, `W*`, con idénticos checkpoints y sin selección adicional |
| Partidas | 48 por agente y D ⇒ **2.736** | **2.736** |
| Semillas | 36000–36911; la demora D usa el bloque que comienza en `36000 + 48·D` | 37000–37911; bloque que comienza en `37000 + 48·D` |
| Uso | curvas descriptivas y contrastes agregados prerregistrados | ídem |

Métricas, todas con IC emparejado y **sin imponer monotonicidad**:

- `AUC_{1:18} = (1/18)·Σ_{D=1..18} S(D)`, y por tramos `AUC_1_4` (demoras pequeñas), `AUC_5_12` (intermedias), `AUC_13_18` (largas).
- `S(1) − S(0)` (coste de un único frame) y `S(18)`.
- `D50` = mayor D con `S(D) ≥ 0,5`; **`D50_sostenida`** = mayor D tal que `S(d) ≥ 0,5` para todo `d ≤ D`. Se listan todos los cruces de 0,5: un `D50` puede deberse a una sola fluctuación.
- `R_T(D)` contra el mismo rival y protocolo ([00](00_INDICE.md) §5.2): las curvas incluyen la celda D = 0 y por tanto su denominador; solo se interpreta si el límite inferior del IC95 de `S_A0 − S_A(D)` es ≥ 10 pp.
- Margen de stocks y daño final; curva de frecuencia de timeouts; diferencias frente a `A` y frente a `C*`.

Los contrastes confirmatorios por demora individual se reservan a las demoras de F6-1; el resto de la curva es descriptivo o usa bandas simultáneas.

### Estado del arte [H]

**No hemos localizado una curva pública Fox comparable D = 0…18 con este protocolo.** Existen antecedentes de agentes con demora y predicción en Melee (Firoiu et al., *At Human Speed*, arXiv:1810.07286; slippi-ai/Phillip, entrenado con 18–21 frames; ExPhil). Lo más cercano en nuestro montaje:

| Evidencia | Cifra |
|---|---|
| Barrido, Fox control vs Arena sin demora (48 por celda, W-L-D; D = 0 sin `own`) | 28-20-0, 3-45-0, 1-47-0 a D = 0, 1, 2; 0 victorias desde D = 4 ([00](00_INDICE.md) §7.2) |
| Ídem con `N2` | 34-13-1; 0-48-0; 2-46-0; 0 victorias desde D = 4 |
| Cordura | Arena Fox vs `phillip:gm` 64/64 a D = 0 (`W/ruta_sota/04_ARNES_DE_JUEGO_Y_DEMORA.md`) |

El salto D0 → D1 (−52 pp) está confundido con `own` y con la agrupación de cerebros; lo aísla **F0a** (288 partidas).

### Definición de victoria [P]

Una única tabla de hipótesis, la de [00](00_INDICE.md) §6.4; aquí solo se nombra el nivel que concede cada una. Confirmación en **F6-1**: brazos `A, S, H, L2-Z, C*` —y `C_info` como sexto brazo **obligatorio** si difiere de `C*`—, D ∈ {6, 12, 18}, los dos rivales reservados, B96p ⇒ 576 partidas por brazo (2.880) + bloques extra a D = 18 para `W*` y `C*` (768) = **3.648** (**4.224** con seis brazos). Presupuesto familiar α = 0,05: 0,025 unilateral para la secuencia H1 → H3 → H4 → H5 y 0,025 con Holm para la familia de representación.

| Nivel | Afirmación | Hipótesis | Criterio |
|---|---|---|---|
| B2-a | S1 | H1 | `W* − A`: límites inferiores del IC95 emparejado > 0 **en score y en margen** (coprimarias) **y** diferencias puntuales ≥ +10 pp y ≥ +0,5 stocks |
| B2-b | S3 | H2, H2z, H2b | `H − S` superioridad; `L2-Z − S` no inferior (−5 pp); `H − H-RND` superioridad **solo** si H2b se firmó antes de F6-1 (F6-2); en otro caso «no evaluado» y S3 se limita al valor incremental del residuo |
| B2-c | S4 | H3 → H4 → H5 | H3: `W* − C*` (y `W* − C_info` si difiere) con límite inferior > 0 y puntual ≥ +10 pp. H4: límite inferior > 0 a D = 18 con pesos sin ajuste a 18, **sin** requisito adicional de +10 pp. H5: superioridad **individual** frente a cada rival reservado (regla conjunta de intersección-unión) |
| B2-d | S7 | descriptivo + F6-1 | `AUC_{1:18}` de nuestro mejor agente > la de `A` (y la de `C*`, si el mejor agente no es `C*`) con IC95 de la diferencia > 0, y celdas D = 18 frente a los dos Phillip reservados. Alcance: el de la fila S7 de §0 |
| B2-receta | estabilidad de `W* − C*` como **método** | F6-R (STOP-11) | F6-R permite una afirmación de estabilidad de la ventaja `W* − C*` a D12 y D18, sobre los dos rivales reservados y las semillas de entrenamiento estudiadas (5–7). **No replica H1, H2 ni la totalidad de S1–S4**: la certificación de otras hipótesis como método requiere incluir sus controles y condiciones. Tres semillas solo son un estudio de estabilidad (F5-2) |

`C*` y `C_info` se fijan por regla determinista antes de STOP-5 ([00](00_INDICE.md) §6.1); `C18` queda fuera de estos contrastes. No se excluye ninguna celda confirmatoria por el score observado del control: la saturación se informa como diagnóstico. Veredictos posibles por contraste, asignados en este orden: equivalencia (IC95 dentro de ±5 pp), superioridad, inferioridad, inconcluso; los umbrales de relevancia se comprueban aparte ([06](06_EVALUACION_Y_ESTADISTICA.md) §5.5).

## B3 · Protocolo Yoshi de Mateo

### Qué publica [H]

Granja SIM, siempre Yoshi; Mateo llama `wins` a la suma de scores. **Dos recetas distintas**: la evaluación periódica `rl_eval.py` (`games=48, lanes=48, seed=10_000`; `M/train/farm/rl_eval.py:56`) y las evaluaciones finales por script (`eval-rl-d2.sh`: `--games 64 --lanes 32`, semilla por defecto 0, `M/train/farm/run.py:255-258`). No existe un único checkpoint de Mateo que produzca todas las filas: cada referencia va en su fila.

| Punto | Referencia | Configuración | Resultado | Fuente |
|---|---|---|---|---|
| M-0 | Faynt-Arena Yoshi (público) | D0, 48 | anti-Yoshi Fox 11, Marth 6, Yoshi 8, Arena Yoshi 23 | `S18/MATEO_YOSHI_BASELINE.md` §2 |
| M-1 | E32 `yoshi-rl-1`@1000 | D0, 48 | 48/48 frente a cada uno de los cuatro rivales | `E/E32-yoshi-rl.md:113-127` |
| M-2 | E32 con `own=1` | D = 1 / 2 / 4 / 10, anti-Yoshi Fox, 48 | 42, 20, 0, 0 (sin `own`: 0 desde D = 1) | ídem |
| M-3 | E33 ladder, paso 1600 | D10, 48 | Phillip Fox 0, Marth 0, Phillip Yoshi 3, Arena Yoshi 4 | `E/E33-delay-rl.md:53-61` |
| M-4 | E37 final, paso 1000 | D12 | Gold 29/32, Platinum 20/32, Diamond Marth 19/32, Arena Fox sin demora 0/32; Dolphin 539 Elo (144 partidas) | `E/E37-own-rl-12.md:66-89` |
| M-5p | E38 periódico, paso 1500 | D12, 48 | Diamond Fox 29, Master Fox 8, Arena Yoshi 11, Phillip Yoshi 1, anti-Yoshi Fox 0 | `E/E38-own-rl-12-tiers.md:58-65` |
| **M-5** | **E38 final**, paso 1500 | D12 | Gold 29/32, **Platinum 23/32**, Diamond Fox 23/32, Diamond Marth 24/32, **Master Fox 8/32**; Dolphin 552 Elo (143 partidas), Platinum Fox 19/23 | ídem `:69-71` |
| **M-6** | **E41 referencia**: `yoshi-rl-2-delay`@125 | **D2**, 64 partidas, 32 carriles, semilla 0 | anti-Yoshi Fox **51/64**, Phillip Yoshi **59/64**, Master Fox **60/64**; Dolphin 14/16, 14/16, 16/16; **1.391 Elo** | `E/E41-own-rl-d2.md:86-111`, `M/train/own/eval-rl-d2.sh` |
| M-7 | E44, paso 2000, nombre 37 | D2, 64 | Phillip Yoshi 62/64; contra la línea Faynt D2 de Mateo 2/64 | `E/E44-own-rl-0.md:44-54` |
| M-8 | E45, paso 150 | D2, 48 periódicas por rival | anti-Yoshi Fox 39, Phillip Yoshi 45, Master Fox 46, línea Faynt D2 de Mateo 32. Dolphin 1.259 Elo en 80 partidas | [E45 público](https://github.com/mateo19182/melee-llm/blob/ad90304efeb48e5d0b52a0fed23ceb0515957e99/docs/experiments/E45-own-rl-0-d2.md) |
| M-9p | E47, paso 1100, en curso | D0, 48 periódicas por rival | yoshi-rl-1@1000, Arena Fox, E44@2000 y anti-Yoshi Fox 46/48 cada uno. Phillip Yoshi 48/48 | [E47 público](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E47-own-rl-2.md) |

- Sus pesos **no están publicados**: la comparación es protocolar (mismo motor, revisión del simulador, receta, rivales), nunca «mismo bot».
- E41 muestra que la línea Faynt con RL (M-6) vence 63/64 al mejor checkpoint de la línea propia de Mateo a D = 2: la referencia a batir es M-6, no los ceros de M-2.
- **Enmienda T-F0-18 del 13 de diciembre de 2026.** La revisión pública verificada es `ad90304`. [E47](https://github.com/mateo19182/melee-llm/blob/ad90304efeb48e5d0b52a0fed23ceb0515957e99/docs/experiments/E47-own-rl-2.md) sigue en curso y documenta un ciclo de E44 a D0. Los pasos 1900 y 2000 obtienen 41/64 y 9/64 contra `yoshi-rl-1`@1000. El paso 2000 vence al 1900 por 55/64. En E45 el resultado de 32/48 cae a 17/48 en el paso 170. Se mantiene la selección por panel congelado con versiones anteriores de la política. M-6 conserva su bloque final de 64 partidas y la liga de su fecha. M-8 usa otro protocolo y una liga posterior. Véase [la verificación](../delay_world_model/experiments/F0/MATEO_UPSTREAM.md).
- **Seguimiento T-F0-18 del 14 de diciembre de 2026.** La revisión `505346a` publica doce cortes de E47 hasta el paso 1100. [E48](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E48-own-rl-2-d2.md) inicia la adaptación a D2 desde ese paso. Su sección de resultados sigue vacía. M-9p describe el simulador a D0. Se conservan M-6 como referencia D2, los paneles y la separación de ligas. [Cotejo y evidencias](../delay_world_model/experiments/F0/MATEO_UPSTREAM.md).

### Qué reproducimos ya [H]

P0 del barrido: 11/48 y margen −1,3125, idéntico a M-0. Con demora, nuestro control Yoshi da 4/48 a D = 1 y 0 desde D = 2; con `N2`, 3/48 a D = 0 y 0 desde D = 1 (`N2` no se usa en esta pista).

### Panel y niveles de victoria [P]

Panel mínimo (cada celda frente a **su** referencia): D0 anti-Yoshi (48/48); D1 anti-Yoshi (42/48); **D2 anti-Yoshi (51/64), Phillip Yoshi (59/64), Master Fox (60/64)**; D4 anti-Yoshi (0/48); D10 anti-Yoshi (0/48), Phillip Yoshi (3/48), Arena Yoshi (4/48); **D12 Platinum (23/32), Diamond Fox (23/32), Master Fox (8/32)**, Phillip Yoshi (1/48 periódico). Se registra la **demora efectiva de cada rival** (leída del agente): el panel incluye modelos distintos y no comparte universalmente D18. D0 y D1 se juegan con `faynt:10M-Arena/YOSHI` sin ajuste (referencia, no candidato); D4 y D10 solo como transferencia declarada de un generalista; réplica histórica, transferencia y evaluación nueva se informan por separado ([05](05_EXPERIMENTOS.md) F5-Y).

| Nivel | Criterio |
|---|---|
| **Y-1 · réplica competitiva** | igualar o superar el recuento publicado **bajo la receta histórica** (E41: 64 partidas, 32 carriles, semilla 0, bloque 0–63; excepción documentada a la regla `lanes == games`) **y** mantener rendimiento relevante en un bloque nuevo B96p balanceado (semillas 34000+, `lanes == games`): en D2 anti-Yoshi, ≥ 72/96 (Wilson inferior > 65 %) |
| **Y-2 · superación de la referencia publicada** (= S5) | intervalo de la **diferencia** frente a la proporción publicada, comunicando la incertidumbre histórica (51/64 = 79,7 %, Wilson ≈ [68,3, 87,7]). Orientación en 96 partidas binarias independientes: Wilson inferior > 79,7 % exige ≈ 85/96; Fisher bilateral < 0,05 frente a 51/64 ≈ 88/96, frente a 59/64 ≈ 95/96, frente a 60/64 = 96/96 |
| **Y-3 · victoria directa** | duelo contra los pesos reales a igual demora. **Imposible** mientras Mateo no los comparta |

Reglas: los umbrales exactos se recalculan en el prerregistro de F5-Y con el estimador de [06](06_EVALUACION_Y_ESTADISTICA.md) (la prueba exacta no se aplica mecánicamente si hay medios puntos o dependencia entre partidas). Superar un cero histórico (p. ej. ≥ 12/48 a D = 4 o 10: Fisher frente a 0/48, p ≈ 0,0002) se presenta como **mejora en un régimen difícil**, con las mejores políticas posteriores de Mateo en la misma tabla, y no como Y-2. Frente a 59/64 y 60/64 la superación estadística es prácticamente inalcanzable: el objetivo realista en esas celdas es Y-1.

### Estrategia y requisitos [P]

- Ruta con más probabilidad de acercarse a M-6: política Faynt-Arena Yoshi → adaptación supervisada o destilación con demora → PPO corto con referencia fuerte (STOP-4) → `S`/WM como módulos adicionales → pool con versiones anteriores y rivales difíciles → selección por panel. Las GPU-h genéricas de R1 no bastan para reproducir toda la trayectoria de entrenamiento de Mateo: **S5 es incierta y probablemente queda fuera del presupuesto inicial** ([08](08_INFRA_Y_COMPUTO.md)).
- Una victoria con datos **exclusivamente simulados** es defendible si se declara: los pesos iniciales de Faynt ya incorporan aprendizaje multipersonaje; el entrenamiento posterior usa SIM; el protocolo de evaluación se reproduce por separado; las partidas contra rivales usados en entrenamiento se identifican (el Fox anti-Yoshi ocupó 8 de 64 carriles del entrenamiento de E32, `E/E32-yoshi-rl.md:28-33` [H]); la transferencia se comprueba después en Dolphin.
- Nuestro corpus de replays es solo Fox–Fox; HAL-MDS (≈ 173 GB) no cabe ([03](03_DATOS.md) §1). La pista usa SIM-TRAJ Yoshi con vocabulario propio.
- B3 es la fase **F5-Y**, posterior a decidir la tesis en Fox. Si el presupuesto obliga a elegir, B2 va primero.

## B4 · Concordancia SIM↔Dolphin

- [H] La SIM reproduce Dolphin frame a frame con el RNG grabado: 406/411 partidas de bots y 36/40 humanas (E31). Sin RNG grabado solo son comparables las tasas (E24, E29).
- [H] Dolphin local en WSLg: ≈ 16,4 f/s en una instancia; tres instancias simultáneas a ≈ 19,9 f/s cada una (`W/research/fox_bench/DOLPHIN.md:162-195`). Hay que reperfilar con los modelos actuales y el predictor en el bucle, y mirar el percentil inferior por partida.
- [P] **Criterio**: un IC que contiene cero **no** demuestra concordancia. Se usa la diferencia de efectos entre motores, con las mismas reglas, escenarios y rivales:

```text
Δ_transferencia = (S_T − S_A)_SIM − (S_T − S_A)_Dolphin
```

  Equivalencia si su IC95 cae dentro de **±10 pp** (margen y potencia fijados en el prerregistro antes de jugar). Con 16–24 partidas por brazo solo se detectan incompatibilidades gruesas; con 64 puede seguir siendo insuficiente para una equivalencia estrecha: en ese caso la evidencia Dolphin se declara **exploratoria**.
- [P] Orden de inversión (F5-4; STOP-6, y STOP-1 si hicieran falta paquetes): (1) validación técnica de entradas y mandos; (2) `N2` contra Faynt a D = 0; (3) mejor candidato con demora frente a controles a D = 2 y 12; (4) D = 18 frente a `fox_d18_ditto_v4` **tras STOP-6 y el cierre de F6-1** (el rival es reservado: exige además STOP-10). Estimador primario por partida; trayectorias únicas como sensibilidad. Los oráculos y `X` no existen en Dolphin.

## B5 · stomped.dev

- [H] `M/train/meleebot/stomped.py` programa la orden enviada desde `F` para `F + lead`: en la convención del plan **`D = lead − 1`**. Aplicar además la cola artificial duplicaría la demora: la rama de stomped recibe la observación disponible, usa los mandos ya enviados y predice el presente para el *lead* efectivo ([04](04_IMPLEMENTACION.md)).
- [H] E08 (clon propio, desde el servidor de Mateo, `lead 11`): 8 de 36 terminadas y 26 desconexiones. E41: un host en AWS Virginia juega 1–2 frames por detrás. **Los dos entornos no son comparables**: no hay un D fijo de stomped, sino una distribución de aterrizaje que depende de la red.
- [P] Protocolo: registrar región y fecha, RTT mediano y percentiles, *lead* solicitado, demora efectiva de aterrizaje, mandos tardíos y descartados, frames repetidos, distribución de oponentes, desconexiones, partidas completadas y latencia del sistema completo. Objetivo de demostración: tasa de victoria superior a la de E08 con ≥ 36 partidas válidas y < 10 % de desconexiones, a la demora medida.
- **STOP-8** antes de **cualquier** contacto con el servicio, incluida la medición de RTT. No se envía ningún dato personal ni del proyecto.

## B6 · Netplay Direct Connect

- [H] `M/docs/netplay.md`: solo Direct Connect con personas que aceptan jugar contra un bot; nunca Ranked/Unranked; cuenta Slippi propia del bot; `user.json` contiene un `playKey` secreto.
- [P] Demostración cualitativa. **STOP-9**: lo prepara el humano; el agente nunca abre ese fichero.

## B7 · Rating BT local

- [H] `W/research/fox_neutral2/rating_plan/fit_manifest.py` reconstruye los 70 ratings públicos y añade aristas locales.
- [P] Toda partida Dolphin nuestra con Fox en BF/FD a D = 0 entra en el overlay, que se calcula **con y sin** agrupar trayectorias repetidas. Las partidas con demora van a un overlay aparte por pista `delay=D`, con almacenamiento y ajuste propios, nunca mezcladas con el tablero D0.

## B8 · Benchmarks offline (diagnóstico y cribado)

**Regla normativa** ([11](11_LECCIONES_JEPA_PUSHT.md)): ninguna variante se selecciona solo por R² latente, error de reconstrucción, rango efectivo, varianza global, NLL de imitación o recuperación inversa de mandos. Prioridad de decisión: (1) fiabilidad operativa y causalidad; (2) capacidad de distinguir consecuencias de acciones (B8-4); (3) calidad del presente respecto a las decisiones de Faynt (B8-3); (4) rendimiento cerrado en el panel de desarrollo; (5) generalización con pesos congelados. La elección de `W-cand` se registra **al cierre de F2, antes de STOP-B y de leer `V_b`** (T-F2-09a), después de entrenar la dinámica pequeña y pasar el banco, no en F1.

| ID | Métrica | Referencias [H] | Uso [P] |
|---|---|---|---|
| B8-1 | sondas del estado **actual** (lineal y MLP): animación, `action_frame`, hitlag/hitstun, facing, saltos, escudo, posiciones, velocidades | W1-L 12–18 % en animación; aleatorio 96,78 % **en la arquitectura anterior**: el control aleatorio se remide para cada arquitectura nueva | selección nueva sobre `V_a`-128 ([03](03_DATOS.md) §3.2); la réplica histórica sobre las 128 partidas val de R-PAR (que incluyen 68 de `V_b`) se hace en la pasada única de STOP-B. Diagnóstico |
| B8-2 | presente predicho a D ∈ {1, 2, 4, 6, 12} (D ∈ {3, 8, 18} **solo tras STOP-5**): animación propia y rival, error de posición, F1 de eventos | persistencia rival 59,86 / 40,92 / 29,59 % a D = 6/12/18; GRU-S 60,74 / 43,60 / 32,57 % (cifras históricas de la ronda 2, no del candidato nuevo; **la de D = 18 se cita y no se remide antes de STOP-5**) | diagnóstico; el control directo debe poder extrapolar por diseño (D como entrada continua) |
| B8-3 | **concordancia con Faynt** con el cruce 2×2 de cachés (presente verdadero/predicho × historia verdadera/predicha): antes de F3b, sobre las trazas val de SIM-TRAJ (`A`); después, sobre trazas de `A`, `S`, `W-cand`, `CQ-full` y `P` | por medir | separa error instantáneo del predictor y efecto de la historia sintética |
| B8-4 | **SIM-BANK-v2** cruzado estado × orden ([03](03_DATOS.md) §6) | Push-T: banco natural 83,17 %, cruzado 49,84 %, signo de la interacción 43,68 %; y el 86,90 % de fase 15.000 cae a 49,66 % al intercambiar tonos (`JC/TONOS.md`): un banco resuelto puede depender de convenciones perceptivas frágiles | puerta de desarrollo ([03](03_DATOS.md) §6.7): acierto individual balanceado ≥ 60 %, límite inferior del IC95 de la ventaja sobre los controles triviales > 0 y límite inferior del IC95 del signo de la interacción > 50 %. El «+5 pp frente a sin inversa» pertenece **solo** al experimento de la inversa |
| B8-5 | gimnasio: cinco ejes × tres distribuciones (replays, trayectorias cerradas con demora, estados de SIM-BANK-v2), sensibilidad absoluta y relativa | — | informe obligatorio; sin puntuación agregada; no decide |
| B8-6 | latencia p50/p95/p99 por módulo (encoder, dinámica, adaptador, política) | directo CPU 2 hilos 3,95–4,36 ms; AR > 10 ms (`W/evidence/E0/timing/pc/PC_TIMING_REPORT.md`) | p99 ≤ 10 ms de **predictor + adaptador** para aspirar a tiempo real (la política se mide aparte); máquina cargada ⇒ `NO_EVALUABLE`, no `xfail`: bloquea la afirmación de tiempo real, no las partidas de SIM |

Advertencia [H]: en Push-T subir el R² latente a H32 de 0,859 a 0,887 **bajó** el control de 82 a 64/120 (`J4/VARIANTES.md`).

## 9. Presupuesto de partidas y tiempo

Fórmula: `horas = partidas × frames_medios / (3600 × f/s agregados)`. **Duración observada en Fox espejo: ≈ 23.694 frames/partida** (4.549.215 frames en 192 partidas [H]), no los 10.000 de R1. Contra Phillip y con predictor o sombra en el bucle el perfil cambia: se mide en F0 (perfilado con un B48 completo) antes de comprometer horas. Columnas: 393 f/s (medido, un proceso) y 700 f/s (objetivo agregado por validar).

| Bloque | Partidas | h a 393 f/s | h a 700 f/s |
|---|---:|---:|---:|
| una celda B48 | 48 | 0,8 | 0,45 |
| F0a + F0b + F0c | 624 | 10,4 | 5,9 |
| **Campaña 1 (tamaño base)** (hasta STOP-C) | 3.072 | 51,45 | 28,88 |
| ampliaciones reservadas de la Campaña 1 | hasta 960 | 16,08 | 9,03 |
| F5-1 (demoras reservadas) | 1.440 | 24,1 | 13,5 |
| F5-2 (tres semillas) | 1.728 | 28,9 | 16,2 |
| curva D0–18, un rival, tres agentes (F5-3; F6-C, obligatoria) | 2.736 cada una | 45,8 | 25,7 |
| **F6-1** (cinco brazos / seis) | 3.648 / 4.224 | 61,1 / 70,7 | 34,3 / 39,7 |
| F6-2 (`H-RND`; solo si H2b se firmó) | 384 | 6,4 | 3,6 |
| B3 bloque Y-1 (D2, tres rivales, 64 + 96) | 480 | ≥ 8 (contra Phillip: 118–290 f/s) | — |

Escenarios completos (núcleo Fox 16.416; tabla Fox completa 17.136, o 17.232 con F5-N2; ampliado 23.792, o 24.752 con las ampliaciones de la Campaña 1): [05](05_EXPERIMENTOS.md) «Presupuesto».

Dolphin (≈ 28.900 frames con preparativos): 29,4 min/partida a 16,4 f/s ⇒ 16 partidas 7,8 h, 64 partidas 31,4 h, 100 partidas 49 h secuenciales; la paralelización (tres instancias medidas) reduce el tiempo de pared.

Potencia orientativa (contraste bilateral al 5 %, proporciones independientes cerca del 50 %, 10 pp): 48 por brazo ⇒ 16,5 %; 96 ⇒ 28,3 %; 192 ⇒ 50 %; 393 ⇒ 80 %; 576 ⇒ 92 %. Los tamaños de cribado (48 por celda) **no permiten refutaciones definitivas**; la potencia del diseño emparejado definitivo se obtiene por simulación ([06](06_EVALUACION_Y_ESTADISTICA.md)).
