# 06 · Evaluación y estadística

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Protocolo único de partidas y análisis para todas las fases de [05_EXPERIMENTOS](05_EXPERIMENTOS.md). Rutas, etiquetas y canon en [00_INDICE](00_INDICE.md) §2 y §5–§6: los brazos, rivales, hipótesis, semillas y reservas de este documento **son los del canon**; si hubiera discrepancia, manda [00](00_INDICE.md) (valores únicos en [00](00_INDICE.md) §6.8).

## 1. Unidad experimental y fila por partida

La unidad es la **partida**. La unidad de remuestreo es el **bloque de semilla**: las partidas de una misma semilla de partida, en sus dos orientaciones de puerto (si el diseño es B96p), para todos los brazos, demoras y rivales que compartan esa semilla (§5.2).

Cada partida produce una fila JSONL con el **esquema DWM versionado** (`schema: "dwm-row/1"`, validador estricto que rechaza campos desconocidos). No se reutiliza tal cual el esquema de `W/pilot/e3/schema.py` [H]: su `pair_id` y sus niveles no cubren los brazos, pares y niveles jerárquicos nuevos. Se entrega un **adaptador explícito** `dwm-row/1 → e3` con pruebas de equivalencia para poder ejecutar el análisis antiguo sobre los casos que ambos cubren.

| Campo | Tipo | Nota |
|---|---|---|
| `schema`, `exp_id`, `label` | str | `label` ∈ `exploratorio`/`desarrollo`/`confirmatorio` |
| `pair_group`, `campaign_seed` | str, int | grupo de emparejamiento (por defecto igual a `exp_id`; **común** a los experimentos que se analizan juntos: `F0ab` para F0a y F0b, `F6` para F6-1 y F6-2) y semilla de campaña de la cinta, común a los brazos comparados |
| `cell_id` | str | SHA-256 del **JSON canónico** (claves ordenadas, sin espacios) del contrato completo de la celda (§8); única definición |
| `arm` | enum | **nombre científico** del canon ([00](00_INDICE.md) §6.1), nunca el de la spec: `A0, A0w, A, E-full, E-matched, Ea, Es, Xp, Xq, Xz, S, S-geo, L0, L2-Z, H, H-RND, H-SUP, C0, CD<d>, CM, CQ-pad, CQ-full, CDAG, CQ-full-DAG, C18, P, R-fix, R-orig, N2` (`A0w` = `A0` con el calentamiento impuesto de `E-matched`; conversión única a la spec `arm=` en [04](04_IMPLEMENTACION.md) §3.3) |
| `base_arm`, `consumer`, `encoder`, `opponent_model`, `selector` | str | descomposición del brazo: predictor base; consumidor (`faynt-frozen`, `P`, alumno); encoder; modelo del rival (`none`, `persist`, `q-lim`, `neutral`, `truth`); selector de acción |
| `training_seed`, `ckpt_sha`, `ckpt_id` | int, str | semilla de entrenamiento y sha de pesos de cada módulo |
| `delay_D`, `design_D`, `rival_delay`, `rival_id` | int, int, int, str | `delay_D`: D propia **efectiva** (0…18; 21 solo en la extensión). `design_D`: D de la celda del diseño a la que pertenece la fila (difiere de `delay_D` en las réplicas de `A0`: `delay_D = 0`, `design_D` ∈ {2, 12}). `rival_delay`: D efectiva del rival **leída del agente** (§3). `rival_id`: identificador canónico del rival **sin su demora** (`arena`, `base`, `plat`, `gm`, `ditto_v4`, `imitation_v3`…), para que el duelo a igual demora se empareje entre demoras |
| `a`, `b`, `a_char`, `b_char`, `rival_sha` | str | specs completas y hash de los pesos del rival |
| `stage`, `seed`, `block`, `a_port` | — | `M/train/farm/run.py:150-153` [H] |
| `orientation`, `bot_port` | `AB`/`BA`, 1/2 | §2.3 |
| `pair_id` | str | `f"{pair_group}:{block}:{seed}"`; igual en `AB` y `BA`, para todos los brazos y para todos los experimentos del mismo `pair_group` |
| `score` | 1 / 0,5 / 0 | punto de vista del bot evaluado |
| `stocks_bot`, `stocks_rival`, `stock_margin`, `pct_bot`, `pct_rival` | num | stocks y **porcentajes finales** |
| `frames`, `timeout`, `logical_frames`, `physical_frames` | int, bool | reloj interno de 8 min; recuentos en índice lógico y físico ([00](00_INDICE.md) §5.1) |
| `status`, `attempt_id` | enum, int | §6; cada relanzamiento de la celda incrementa `attempt_id` y **se conserva** |
| `exec_mode` | str | `sim-tape` (eager con cinta de aleatoriedad: **obligatorio en toda campaña emparejada**), `sim-graph`, `sim-eager`, `dolphin-fast`, `dolphin-realtime` |
| `fallback_frames`, `fallback_action`, `wm_fail` | int, str, int | uso del *fallback* causal (`game_F`) y fallos del predictor |
| `rng_sig` | str | firma de la cinta de aleatoriedad consumida por rol (§2.6) |
| `es_mismatch_frames` | int | solo `Es` (§9) |
| `code_rev`, `adapter_rev`, `sim_rev`, `data_sha`, `env` | str | revisiones y hashes de datos, entorno, escenarios, UCF |
| `workers`, `lanes`, `jobs_concurrent` | int | concurrencia real |
| `traj_hash` | str | sha256 de los mandos aplicados de ambos jugadores |
| `telemetry` | objeto | §9 |

## 2. Diseño de bloques, semillas, escenarios y puertos

### 2.1 Reglas heredadas de la granja [H] y excepción histórica

- 4 stocks, 8 minutos, sin ítems, UCF; 6 escenarios legales que ciclan (`M/train/farm/run.py:29-31`); `stage_of(game) = stages[(game // 2) % 6]`; el primer argumento ocupa el puerto 1 en carriles pares; semilla de partida = `seed + game`.
- **[P] `--lanes == --games` es obligatorio** en todas las celdas nuevas: una partida por carril, sin reasignación. La igualdad «puerto en función del índice» solo se garantiza así y con la configuración de proceso fijada.
- **Excepción documentada**: la **réplica histórica de E41** se juega con la receta original `--games 64 --lanes 32`, semilla 0 (`M/train/own/eval-rl-d2.sh:9-22` [H]), conservando su reasignación de carriles. Lleva `exp_id` y protocolo propios, `label = exploratorio`, y nunca se mezcla con bloques B48/B96p. La comparación nueva y balanceada usa otro bloque (34000+) y `lanes == games`.
- En campañas DWM el supervisor rechaza cerebros compartidos (specs idénticas en un espejo); los usos históricos de `play` conservan su comportamiento.

### 2.2 Bloque B48

48 partidas, semillas `s0…s0+47`, 8 por escenario, 24 por puerto. Es la celda de Mateo (`rl_eval.py`, semilla 10000 [H]) y la de cribado.

**Modos de recogida (no son celdas de inferencia).** `SIMTRAJ24` y `SIMTRAJ12`: 24 partidas train y 12 val por demora y rival, con `games == lanes`, seis escenarios y dos puertos balanceados (4 y 2 partidas por escenario); los usa solo la recogida de SIM-TRAJ ([03](03_DATOS.md) §2.3) y el supervisor los valida con su propio contrato. `hist_e41` (64 partidas, 32 carriles) es el de la réplica histórica de §2.1. Ningún score de estos modos entra en un contraste.

### 2.3 B96p y normalización de la orientación

En B48 la semilla y el puerto están confundidos. En B96p cada bloque se juega dos veces:

```text
AB:  farm.run  BOT   RIVAL --games 48 --lanes 48 --seed s0     # BOT puerto 1 en semillas pares
BA:  farm.run  RIVAL BOT   --games 48 --lanes 48 --seed s0     # BOT puerto 2 en semillas pares
```

La fila `BA` se normaliza al punto de vista del bot invirtiendo **todo**: `score ← 1 − score`, stocks y porcentajes, campos bot/rival (`a`/`b`, personajes, hashes), `bot_port`, y las estadísticas de telemetría por jugador. Antecedente [H]: el N16 de neutral2 cambió de signo con la orientación (2–6 frente a 8–0).

### 2.4 Registro de semillas

La tabla **única** de rangos, usos y condiciones de apertura es [00](00_INDICE.md) §6.5; este documento no la copia. Se materializa en `DWM/registry/seeds.json` (y en `SEED_RANGES` de `dwm/contract.py`, con un test que compara ambos con la tabla). Reglas:

- Ningún bloque se reutiliza entre desarrollo y confirmación, ni entre dos experimentos salvo que compartan `pair_group` (F0a/F0b; F6-1/F6-2).
- Los rangos **históricos** ya gastados (0–63 de E41; 10000–10199; 20000–20003 del humo del barrido; 30000–30031 de su prueba de escala; 16000–16295 de neutral2 D0 [H]) se anotan como `historical` y no se usan en celdas nuevas; la única excepción es la réplica T-REG-01 (10000–10047, G-HIST-FARM).
- Las semillas de **recogida** (SIM-TRAJ 31000–31431, DAgger 31432–31999) y las de **entornos de entrenamiento** de RL (1000000+) nunca son de evaluación.
- En las curvas, la demora D usa el bloque que comienza en `base + 48·D` (base 36000 en F5-3 y 37000 en F6-C), común a todos los brazos.

### 2.5 Emparejamiento entre brazos

Todos los brazos de un experimento juegan los mismos bloques contra el mismo rival. Las filas se emparejan por la clave `(pair_group, block, seed, stage, bot_port, rival_id, design_D)`, **nunca por orden de escritura** ni por `exp_id` (F0a y F0b tienen `exp_id` distinto y se analizan conjuntamente por `pair_group`). Con esa clave las dos réplicas de `A0` en F3a (una por bloque) se emparejan con los brazos de su `design_D`, y el rival de duelo (`rival_id = base`, con demora variable) no rompe el emparejamiento. El emparejamiento iguala el inicio, no la trayectoria; su valor se estima con la varianza de las diferencias entre pares completos (§5.3), que puede resultar **mayor** que bajo independencia: la correlación entre brazos puede ser negativa.

### 2.6 Contrato de aleatoriedad

Semillas explícitas (`pseed`) **no** garantizan independencia ni paridad bajo CUDA Graph: `GraphStep` usa `torch.cuda.manual_seed` y el generador global (`M/train/farm/faynt.py:72-115` [H]); dos cerebros en un proceso consumen el mismo flujo. Contrato:

1. **Cinta de aleatoriedad** indexada por `(campaign_seed, game_seed, logical_frame, policy_role, sampling_head, sampling_index)` ([04](04_IMPLEMENTACION.md) §3.9). La identidad del brazo no altera los números comunes; flujos separados para política, rival, q y telemetría.
2. `rng_sig` (hash de la cinta consumida por rol) se escribe en cada fila; dos brazos del mismo bloque deben compartir la firma del rival mientras sus entradas coincidan.
3. **Toda comparación emparejada de DWM emplea `TapeStep` eager** para los cerebros Faynt controlados, con `campaign_seed` común a los brazos comparados (`exec_mode = sim-tape`). No hay elección de modo en F0-D. El backend con grafo queda para rendimiento y su equivalencia distributiva con la cinta es una comprobación **opcional** (G-GRAFO, T-RNG-05) que no bloquea ninguna campaña. Los rivales remotos (Phillip) no consumen la cinta: su aleatoriedad se registra con su semilla y no se afirma paridad de trayectorias contra ellos.
4. Specs de espejo textualmente distintas y lote de 48 asientos por modelo en todos los brazos de un experimento; `workers = 1`; `JOBS` fijo por experimento y anotado.

## 3. Rivales y sus demoras ([00](00_INDICE.md) §6.3)

| Rival | D del rival | Papel | Estado |
|---|---:|---|---|
| `faynt:10M-Arena/FOX` | 0 | formato de **estrés** | desarrollo |
| `faynt:10M-Base,delay=D,own=1/FOX` | D | **duelo a igual demora** | desarrollo |
| `phillip:plat/FOX` | 21 (verificar) | rival fijo con demora natural | desarrollo |
| `phillip:gm/FOX` | 21 (verificar) | rival fuerte fijo; curva | **referencia ya observada** (P4 del barrido), no rival nuevo |
| `phillip:fox_d18_ditto_v4/FOX` | 18 | referencia externa principal | **reservado** hasta STOP-10 |
| `phillip:fox_d18_imitation_v3/FOX` | 18 | segundo reservado | **reservado** hasta STOP-10 |
| `phillip:fox_d18_vs_yoshi_v3/FOX` y resto del panel Yoshi ([01](01_BENCHMARKS_Y_SOTA.md)) | por modelo (18 en los `fox_d18_*`; los demás, la que devuelva el agente: el panel no comparte universalmente D18) | pista Yoshi | usados |

`rival_delay` sale de `DWM/registry/rivals.json`, rellenado leyendo la demora del propio agente (hoy `RemoteBrain` no la devuelve: cliente `M/train/farm/remote.py:61-64`, servidor `:105-110` [H]; se añade al protocolo de inicio y `tools/inspect_rival.py` la inspecciona aparte). Leer esos **metadatos** de los rivales reservados está permitido desde F0; jugar contra ellos, no. Los informes nunca dicen «Phillip 18» de forma genérica. Los tres formatos se informan **por separado** y ninguno sustituye a otro. **Reservado**: ninguna decisión de diseño, hiperparámetro, entrenamiento de q o de alumnos, ni parada temprana puede usar partidas contra ese rival antes de STOP-10.

## 4. Métricas

| Métrica | Definición | Papel |
|---|---|---|
| `score` | `(W + 0,5·empates) / N` | **primaria** |
| `stock_margin` | media de `stocks_bot − stocks_rival` | **coprimaria** en H1 (se exige evidencia en ambas y se calcula la potencia conjunta) |
| timeouts, score condicionado a timeout | — | descriptivas obligatorias (Fox: 92/192 timeouts en confirm192 [H]) |
| daño final, autodestrucciones, recuperaciones, cambios de stick | telemetría §9 | diagnóstico |

Mateo publica `wins` = suma de scores; al comparar se usa `N·score` y se dice. Cantidades derivadas, **contra el mismo rival y el mismo protocolo**:

```text
L(D)   = S_A(D) − S_A0               coste de la demora en el control
G_T(D) = S_T(D) − S_A(D)             aportación del tratamiento
R_T(D) = G_T(D) / (S_A0 − S_A(D))    recuperación; se informa con el IC del cociente (bootstrap) y con el IC del denominador
```

`R` **solo se interpreta** si el límite inferior del IC95 del denominador `S_A0 − S_A(D)` es ≥ 0,10 **y** existe una referencia `A0` comparable (mismo rival, mismos bloques, `own=1`): F3a y las curvas con celda D = 0. En otro caso hay abstención: la referencia no deja un hueco estable. **F6-1 no incluye `A0` y no proporciona R(D).** Curvas ([05](05_EXPERIMENTOS.md) F5-3 y F6-C): `AUC_{1:18} = (1/18)·Σ S(D)`, `AUC_1_4`, `AUC_5_12`, `AUC_13_18`, `S(1) − S(0)`, `S(18)`, D50 (mayor D con score ≥ 0,5) y **D50 sostenida** (mayor D tal que el score es ≥ 0,5 en ella y en todas las anteriores), con IC de la curva sin imponer monotonicidad.

## 5. Inferencia

### 5.1 Estimador (principal: emparejado)

Sea `Y_{a,d,r,s,p,i}` el score del brazo `a`, demora `d`, rival `r`, escenario `s`, puerto `p`, semilla `i`. Primero se promedian las dos orientaciones de cada semilla (`Ȳ_{a,drsi}`); después se toma la diferencia entre tratamiento y control dentro del mismo bloque:

```text
Δ̂ = 1/(|D||R||S|) · Σ_{d,r,s}  (1/n_drs) · Σ_i ( Ȳ_{T,drsi} − Ȳ_{C,drsi} )
```

Ponderación **fija e igual** por demora × rival × escenario (y por puerto vía el promedio de orientaciones), declarada en el prerregistro. Un estrato ausente en un brazo hace el contraste «no evaluable», nunca un rechazo. En bloques B48 (sin `BA`) el promedio de orientaciones se omite y el puerto queda como factor del estrato.

### 5.2 Remuestreo

- **Emparejado y conjunto**: cada réplica remuestrea bloques de semilla dentro de estrato y conserva juntos (a) las dos orientaciones de puerto, (b) todos los brazos comparados, (c) las demoras que compartan semillas, (d) los rivales que compartan el mismo bloque y (e) el checkpoint cuando se evalúa una receta. La estadística se recalcula con la misma estructura de §5.1.
- Esquema de Rao-Wu por estrato (`m − 1` de `m` con peso `m/(m−1)`), 10.000 réplicas, semilla fija en el prerregistro (patrón de `W/pilot/e3/prereg_config.json` [H]).
- **El análisis independiente por brazo es solo sensibilidad** (no es siempre conservador). Se informan ambos.
- Por celda aislada: **Wilson únicamente sobre W/N binario** (victorias estrictas); para el score con empates, IC bootstrap por semilla (o el intervalo exacto multinomial W/E/D). Nunca Wilson sobre «victorias fraccionarias redondeadas». Referencia: 0/48 ⇒ límite superior 7,4 %; 28/48 ⇒ 44,3–71,2 %; 3/48 ⇒ 2,1–16,8 %.

### 5.3 Tamaño y potencia

Tabla orientativa (diferencia de proporciones cerca del 50 %, bilateral al 5 %, brazos independientes):

| Partidas por brazo | 48 | 96 | 144 | 192 | 384 | 393 | 432 | 576 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Potencia para 10 pp | 16,5 % | 28,3 % | 39,6 % | 50,0 % | 79,1 % | 80,1 % | 83,6 % | 92,4 % |

Reglas:

1. El tamaño del diseño emparejado se calcula con la varianza de las diferencias entre **pares completos**, estimada en desarrollo: `n_pares ≈ (z_{1−α/2} + z_{1−β})² · Var(Δ_par) / δ²`. Distingue la correlación entre orientaciones de una semilla y la correlación entre tratamientos.
2. **Simulación de potencia del diseño definitivo** antes de firmar F6 (`$PY -m dwm.eval.power_sim --design $DWM_EXP/F6-1/prereg.json …`): empates, correlaciones estimadas, parejas de puertos, coprimarias de H1, secuencia fija a 0,025 unilateral y familia Holm a 0,025, y nivel jerárquico de semillas. Incluye una simulación nula del **procedimiento completo** (T-STAT-09): al menos 4.000 simulaciones por escenario (nulo global, nulos parciales y saturación); la prueba falla si el límite inferior unilateral del 95 % de la tasa de error familiar supera 0,05.
3. El tamaño de un bloque confirmatorio se **fija antes** de observar sus resultados. No hay ampliación dependiente del score en F6; en desarrollo solo las ampliaciones escritas en el prerregistro.
4. Detectar una diferencia cuando el efecto real es +10 pp no equivale a demostrar que supera +10 pp: exigir a la vez estimación ≥ 10 pp e IC > 0 baja la probabilidad de pasar si el efecto está justo en la frontera. Los criterios de [00](00_INDICE.md) §6.4 ya lo asumen.
5. **48 por celda criba**: promociona o deja inconcluso. Una refutación exige el tamaño de F6 y el límite del intervalo (§5.5).
6. **Ninguna celda confirmatoria se excluye por el score observado** del control ni de ningún brazo. Suelo y techo (score < 0,10 o > 0,90) se **informan como diagnóstico de saturación** junto al contraste, que conserva todas las celdas prefijadas (T-STAT-05 `test_confirmatory_floor_cells_are_retained`).

### 5.4 Checkpoint frente a receta

F6-1 certifica **checkpoints**. Para una receta, la unidad superior es la semilla de entrenamiento: bootstrap jerárquico checkpoints → bloques y `t` sobre las diferencias por entrenamiento. Ilustración (σ entre diferencias de checkpoints = 5 pp, **supuesto de sensibilidad aún sin estimar**; `Var(Δ̂_i) ≈ 0,05² + 0,5/n`):

| Entrenamientos | Partidas por brazo y entrenamiento | Potencia para 10 pp |
|---:|---:|---:|
| 3 | 131 | 24,6 % |
| 3 | 393 | 35,5 % |
| 3 | 576 | 38,5 % |
| 5 | 393 | 77,6 % |
| 5 | 576 | 81,7 % |
| 7 | 192 | 86,7 % |

Con 3 semillas la potencia no pasa de ≈ 47 % ni con infinitas partidas. Por eso F5-2 (3 semillas) es un **estudio de estabilidad** que estima σ_seed y F6-R (5–7 semillas, STOP-11) es la única que sostiene una afirmación sobre la receta.

### 5.5 Familias, veredictos y refutación ([00](00_INDICE.md) §6.4)

- **Presupuesto familiar total α = 0,05**, repartido: **0,025 unilateral** para la **secuencia fija** H1 → H3 → H4 → H5 (se detiene en el primer incumplimiento y los escalones siguientes se informan como descriptivos) y **0,025** para la **familia de representación** —H2, H2z de no inferioridad (margen −5 pp) y, cuando se pretenda afirmar, H2z de superioridad y H2b— mediante **Holm**. T2 se evalúa en su familia aunque falle H1. Se informan siempre los IC95 nominales y, aparte, las decisiones corregidas por multiplicidad.
- **H1** exige las dos coprimarias (score y margen); **H3** exige además superioridad frente a `C_info` cuando difiere de `C*`; **H4** exige límite inferior > 0 a D = 18 sin requisito adicional de +10 pp; **H5** es una prueba de **intersección-unión**: superioridad individual frente a cada uno de los dos rivales reservados. **H2b** solo pertenece a la familia si se firmó antes de F6-1; en otro caso se informa «no evaluado».
- Todo lo demás (F0–F5, métricas offline, curvas, contrastes por demora no prefijados) es selección o descripción: sin corrección y nunca presentado como confirmatorio; las curvas usan bandas simultáneas si se comparan demora a demora.
- **Efecto mínimo de interés (SESOI)**: 10 pp de score. **Margen de equivalencia**: ±5 pp.

El informe distingue **dirección estadística**, **equivalencia práctica** y **cumplimiento de la hipótesis**. El resumen de cuatro estados se asigna **en este orden**:

| Orden | Veredicto | Condición sobre el IC95 emparejado de Δ |
|---:|---|---|
| 1 | **equivalencia** | IC95 completo dentro de [−5, +5] pp |
| 2 | **superioridad** | límite inferior > 0 |
| 3 | **inferioridad** | límite superior < 0 |
| 4 | **inconcluso** | cualquier otro caso |

Los umbrales de relevancia de cada hipótesis (p. ej. ≥ +10 pp) se comprueban **por separado** del resumen. Un intervalo **degenerado por saturación** (todos los scores iguales) no acredita equivalencia: se exige un intervalo conservador válido en la frontera o se declara información insuficiente. La no inferioridad de H2z demuestra únicamente sustitución dentro del margen admitido. Una hipótesis no superada queda **inconclusa** salvo que se cumpla su criterio explícito de refutación.

Refutación en este montaje ([00](00_INDICE.md) §6.4): **T1** si el límite superior del IC95 de `W* − A` < +10 pp; **T2** si los límites superiores de `H − S` y de `L2-Z − S` < +5 pp **y** no se ha cumplido ni H2 ni la superioridad de H2z (si H2 se cumple con un intervalo dentro de ±5 pp se informa «aporta de forma detectable, por debajo del umbral de relevancia»); **T3** si `C* − W*` tiene límite inferior > 0 o el límite superior de `W* − C*` < +5 pp. `S − A` apoya de forma **exploratoria** la predicción estructurada; el contraste confirmatorio de T1 sigue siendo `W* − A`. `H − H-RND` sin superioridad deja la especificidad del objetivo JEPA sin demostrar; no refuta. Un empate puntual o un IC que «contiene cero» **no** refuta ni valida nada. Todo veredicto se limita a la arquitectura, datos, presupuesto y consumidor evaluados.

## 6. Partidas anómalas y fallos operativos

| Caso | `status` | Tratamiento |
|---|---|---|
| Reloj interno de 8 min | `ok`, `timeout=true` | cuenta; score por stocks y luego porcentaje |
| Empate exacto | `ok`, `score=0,5` | medio punto |
| **Predictor falla (excepción, NaN) y actúa el *fallback* causal `game_F`** | `ok`, `fallback_frames > 0`, `wm_fail += 1` | **la partida se conserva** en el análisis del agente desplegado; la caché del consumidor sigue siendo sintética y se registra el contexto acumulado |
| Proceso muerto / celda incompleta | `error` | la celda entera se repite con el mismo bloque y `attempt_id + 1`; el intento parcial **se conserva** en el registro de intentos; nunca se analizan celdas parciales |
| Fila duplicada o semilla fuera del bloque | `void` | celda inválida ⇒ repetir |
| Dolphin: corte externo (25 min de `fast`, u otro) | `cut`, `score=null` | dato ausente; se informa la tasa por brazo y sensibilidad «todas ganadas / todas perdidas»; el resultado interno del juego se separa de la censura externa |
| Dolphin `realtime` con media < 50 fps | `slow` | no puntúa (regla del bench, `M/melee_llm/bench/game.py:107-113` [H]). **No se aplica al modo `fast`** |
| SIM anormalmente lenta | `ok` | cuenta; se anota f/s |

**Regla de fallos operativos.** Una partida terminada por el motor se conserva en el análisis del agente desplegado, incluso cuando haya utilizado el *fallback* previsto: no se excluyen de forma favorable los fallos del predictor. Los fallos se contabilizan como **resultado operativo separado**: la **puerta de fiabilidad** (umbral prerregistrado: `wm_fail` en ≤ 2 % de las partidas y `fallback_frames` ≤ 0,1 % de los frames por brazo) invalida, si se incumple, la afirmación de fiabilidad del brazo, no sus partidas. Los cortes externos, errores de lanzamiento y fallos de integridad se conservan en el registro de intentos y se someten a los análisis de sensibilidad especificados.

Sesgo de supervivencia: las partidas rápidas llegan antes. **Prohibido mirar resultados parciales para decidir**; el supervisor enseña solo el número de partidas terminadas.

## 7. Dolphin

Estado [H]: WSLg **ya ejecutó** partidas (tres instancias simultáneas a ≈ 19,9 f/s cada una, `W/research/fox_bench/DOLPHIN.md:162-195`); Xvfb solo se instala si el piloto lo exige (STOP-1). El modo `fast` tiene un **límite externo de 25 min** (`M/melee_llm/bench/scheduler.py:51`): una partida completa necesita ≈ 19,3 f/s de media; a 16,4 f/s tarda ≈ 29 min y se censuraría.

Protocolo [P] (alcance y orden en [05](05_EXPERIMENTOS.md) F5-4; STOP-6):

1. **Piloto técnico**: percentil inferior de f/s por partida con los modelos actuales y el predictor; tasa de cortes. Para medir validez científica local se admite un *timeout* local de 40–45 min, siempre diferenciado del oficial.
2. **Paridad previa** SIM ↔ Dolphin del bot con demora: reproducir el `.slp` con el mismo flujo de muestreo y comparar los campos disponibles; el bot de Dolphin reutiliza la lógica de cola **sin** aplicar una segunda demora.
3. **Semilla de política**: el bot de Dolphin usa `seed`, no `pseed` (`bot_faynt.py:76` [H]); se implementa una **traducción verificable** `pseed → seed` (con test) y se varía por partida (38000 + i). Antecedente: 29 partidas → 15 trayectorias únicas.
4. Estimador **principal: por partida**, con la aleatoriedad corregida en origen. **Un voto por trayectoria única (`traj_hash`) es solo sensibilidad** (altera el estimando); se informan ambos con la huella completa.
5. **Concordancia SIM ↔ Dolphin** por **diferencia de efectos**, mismas reglas, escenarios y rivales:

```text
Δ_transferencia = (S_T − S_A)_SIM − (S_T − S_A)_Dolphin
```

   Equivalencia solo si el IC95 de `Δ_transferencia` cae dentro de **±10 pp** (margen fijado antes de la campaña, con su cálculo de potencia). Un IC que contiene cero no demuestra concordancia. Con 16–24 partidas por brazo solo se detectan incompatibilidades gruesas, y con 64 aún puede no bastar: en ese caso la evidencia Dolphin se declara **exploratoria**.
6. Ningún Elo Dolphin con n < 30 se presenta sin su IC (regla 3 de `M/docs/experiments/README.md` [H]). Cortes y partidas lentas siguen §6.
7. stomped.dev: `D = lead − 1`; no se aplica cola artificial adicional; STOP-8 precede a **cualquier** medición de RTT que contacte con el servicio.

## 8. Integridad de celdas (supervisor nuevo)

Sustituye a `S18/farm_scripts/sweep.py` para todo lo nuevo (el barrido en curso no se toca; su `collect` reescribe `results.csv`, así que durante el barrido solo se hacen lecturas).

1. **Contrato de celda** (JSON canónico): `exp_id`, `pair_group`, `campaign_seed`, brazo y su descomposición, specs completas de ambos, `seed0`, `games`, `lanes`, modo de bloque, `orientation`, `design_D`, `rival_id`, `code_rev`, `adapter_rev`, shas de pesos de todos los módulos y del rival, `sim_rev`, `exec_mode`, configuración de RNG, escenarios, UCF. `cell_id = sha256(JSON canónico)`. Cambiar cualquier campo crea otra celda. El contrato de la campaña (`$DWM_EXP/<id>/contract.json`) se sella con `camp.sh --prepare` y **nunca se regenera** ([10](10_ROADMAP_AGENTE.md) §0.1).
2. Celda **completa** ⇔ exactamente `games` filas parseables, semillas distintas e iguales a `seed0…seed0+games−1`, specs iguales al contrato, `stage == stage_of(seed − seed0)`, puerto esperado, ninguna línea malformada y resumen cuyo recuento coincide. La réplica E41 tiene su validador propio (64 partidas, 32 carriles).
3. Una celda que falla dos veces queda `FAILED` y la campaña termina con código ≠ 0 y `campaña incompleta`.
4. `collect` excluye celdas incompletas, escribe **después** de la última celda y nunca borra intentos parciales (se conservan manifiesto y huellas).
5. Manifiesto por celda: contrato, hora, host, `JOBS`, resumen de `nvidia-smi`, `attempt_id`.
6. Nada de `pkill`: solo se señalan los PID que el supervisor lanzó y que conservan su `cell_dir` en `/proc/PID/cmdline`.
7. El supervisor rechaza: bloques fuera del rango abierto para la fase (§2.4), rivales reservados sin la línea de STOP-10 en `access_log.jsonl`, `delay` ∈ `D_HELD` sin la de STOP-5, y raíces dentro de `G/sweep_1812/` o `G/melee-llm/`. Además, la **guarda de acceso previa a la lectura** (`dwm.registry.access.require`, T-RES-02) impide que el análisis cargue filas de `V_b`, `D_HELD`, bloques o rivales reservados sin su línea de STOP.

## 9. Telemetría por partida (diagnóstico; nunca decide)

| Clave | Qué mide | Disponible en |
|---|---|---|
| `anim_acc_self/opp`, `pos_rmse_self/opp`, `event_f1` | error del presente predicho frente al verdadero, en las trayectorias visitadas | brazos con predictor |
| `cmd_agree_d0` | coincidencia del mando elegido con el de Faynt alimentado con el presente verdadero (misma cinta) | todos |
| `stick_change_rate`, `sd_count`, `recoveries_ok/fail` | conducta | todos |
| `fallback_frames`, `wm_fail`, `wm_ms_p50/p99`, `shadow_ms_p50/p99` | fiabilidad y latencia | brazos con predictor / sombra |
| `es_mismatch_frames` | frames en que la sombra con mandos reales difiere del estado verdadero (único nombre del contador) | **`Es`** (debe ser 0). `E-full`/`E-matched` usan la verdad directa y no llevan este contador |
| `gate_*` | contadores de neutral2 | `N2` |

La telemetría es **observacional**: mezcla errores con cambios en la distribución de estados visitados, así que no separa predictor de consumidor; para eso está el cruce de cachés de F2-5. La que usa el estado verdadero es **privilegiada**: la calcula un `Observer` **después** de finalizar la decisión, sin compartir tensores mutables, generadores, cachés ni referencias al entorno con la política; cambiar su tasa de muestreo no altera decisiones ni pesos (T-LEAK-08).

## 10. Informes

Cada experimento entrega en `$DWM_EXP/<exp_id>/` (= `DWM/experiments/<exp_id>/`): `PREREG.md` + `prereg.json` + `PREREG.sha256` + `contract.json` + `contract.sha256` (antes de jugar), `rows.jsonl`, `attempts.jsonl`, `manifest.json`, `analysis.json`, `REPORT.md`.

`REPORT.md` contiene siempre: tabla por celda (W-L-E, score, Wilson de W/N, IC de score, margen, timeouts, f/s, saturación); contrastes con IC emparejado (principal) e independiente (sensibilidad); varianza de diferencias entre pares; veredicto por hipótesis (§5.5); puerta de fiabilidad; resultados **por formato de rival**; desviaciones del prerregistro; y «qué no demuestra».

Reproducción desde las filas: `$PY -m dwm.eval.analyze --rows $DWM_EXP/<id>/rows.jsonl --prereg $DWM_EXP/<id>/prereg.json --out $DWM_EXP/<id>/analysis.json` (análisis conjunto de un `pair_group`: varias rutas en `--rows` y `--pair-group`, [04](04_IMPLEMENTACION.md) §7).

## 11. Reservas (registro único en [00](00_INDICE.md) §6.6)

Este documento no define reservas propias. Resumen operativo: test independiente E1 (822 partidas) **cerrado todo el ciclo**, sin tarea que lo abra, y los tests comprueban su estado **por metadatos permitidos**, sin abrir contenido; test retirado de 1.128 partidas sin uso (incluidas sus 84 partidas presentes en E0); `V_b` con **una única pasada conjunta en STOP-B, después de registrar por sha la elección de candidatos** (las réplicas históricas sobre las 128 partidas val de R-PAR esperan a esa pasada); `D_HELD = {3, 8, 18}` hasta STOP-5 (la etiqueta `hist` no concede permiso); rivales reservados y bloques 40000+ hasta STOP-10 (37000+ además hasta el cierre registrado de F6-1); 42000+ hasta STOP-11. Cada apertura añade una línea a `DWM/registry/access_log.jsonl` (fecha, comando, sha del prerregistro, motivo), con autoridad única en `W/`.

## 12. Referencias de Mateo: qué exige «superar» una proporción publicada

51/64 = 79,69 % (Wilson 68,29–87,73 %). En un bloque nuevo de 96 partidas binarias independientes y sin empates:

| Objetivo | Victorias mínimas (aprox.) |
|---|---:|
| Wilson inferior > 65 % (réplica competitiva) | 72/96 |
| Wilson inferior > 79,69 % | 85/96 |
| Fisher bilateral < 0,05 frente a 51/64 | 88/96 |
| ídem frente a 59/64 | 95/96 |
| ídem frente a 60/64 | 96/96 |

Frente a ceros históricos: 12/48 contra 0/48 da p ≈ 0,00022; 10/64 contra 0/64, p ≈ 0,0013. La prueba exacta no se aplica mecánicamente si lo publicado incorpora medios puntos o si hay dependencia entre partidas. Por eso [01](01_BENCHMARKS_Y_SOTA.md) y [05](05_EXPERIMENTOS.md) F5-Y distinguen tres niveles: **réplica competitiva**, **superación de la referencia publicada** (IC sobre la diferencia, con la incertidumbre histórica) y **victoria directa** (requiere los pesos de Mateo).
