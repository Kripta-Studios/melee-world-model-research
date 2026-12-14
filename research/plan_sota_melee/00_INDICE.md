# Plan SOTA Melee · 00 · Índice, visión, canon y estado de partida

Versión **R3** (2026-12-13). Autor: Claude Fable 5.2 (arquitecto). Revisión crítica: GPT-6.3 Astra ([REVISION_ASTRA_R1](REVISION_ASTRA_R1.md), [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)); respuestas en [RESPUESTA_FABLE_R1](RESPUESTA_FABLE_R1.md) y [CIERRE_FABLE_R2](CIERRE_FABLE_R2.md) (17 parches de cierre, P01–P17).
Este directorio (`melee-world-model-research/research/plan_sota_melee/`) es **autocontenido**: un agente de código debe poder implementar todo leyendo los ficheros `00`–`11` y las rutas que citan. Las revisiones y las respuestas son historia, no norma: **si algo de ellas contradice a `00`–`11`, mandan `00`–`11`**. Cada umbral, semilla, dimensión, comando y contador tiene **un único valor normativo**, el de la tabla de contratos únicos de §6.8, que indica además qué documento manda. Dentro del plan, el **canon de §6** y el **registro de STOP de [10](10_ROADMAP_AGENTE.md) §1** mandan sobre cualquier otra sección.

## 1. Visión

1. **Objetivo competitivo.** Construir bots de Melee que batan el estado del arte medible en varios benchmarks ([01](01_BENCHMARKS_Y_SOTA.md)): la curva de demora D = 0…18 en Fox, los resultados publicados por Mateo en Yoshi con demora, y el Melee Bench oficial a D = 0.
2. **Objetivo científico.** Poner a prueba, **pudiendo refutarla**, la tesis del investigador principal: *un world model con imaginación latente, que reconstruye el presente `s_{F+D}` desde la observación retrasada y la cola de mandos propios ya comprometidos, tapa la demora D = 0…18 y generaliza a demoras y rivales no vistos mejor que adaptar la política*. La tesis se descompone en tres afirmaciones separables (§6.4): **T1** predecir el presente recupera el juego perdido; **T2** la parte *latente aprendida* aporta sobre una dinámica estructurada; **T3** generaliza.
3. **Estado honrado de la evidencia.** La tesis no se ha probado en juego. El JEPA actual (W1-L) pierde la información rápida (animación actual 12–18 % frente a 97 % de un encoder aleatorio) y afinarlo desde sus pesos empeora frente a entrenar desde cero. Una GRU pequeña sobre estado estructurado sí supera a la persistencia hasta D = 18. Un solo frame de demora hunde a Faynt-Fox del 58 % al 6 % contra su igual sin demora (§7.2). Existen antecedentes publicados de agentes con demora (Firoiu et al. 2018, slippi-ai/Phillip, ExPhil); el punto cuantitativo más cercano en nuestro protocolo es el Yoshi D = 2 de Mateo (51/64). La investigación paralela en Push-T ([11](11_LECCIONES_JEPA_PUSHT.md)) muestra que una representación puede ser informativa y predecible y aun así no anticipar qué acción cambia el resultado.
4. **Diseño.** Un único arnés con demora de observación, oráculos y simulador sombra; brazos con **inventarios de información separados** (§6.1): los contrastes científicos se hacen a igualdad de información, datos y cómputo declarados; los oráculos y los diagnósticos de simulación no compiten. Los adversarios de la tesis están dentro del plan: `S` (dinámica sin JEPA), `H-RND`/`H-SUP` (residuo sin objetivo JEPA), `CQ-full` (política directa con la misma información).
5. **Orden de inversión (cambia respecto a R1).** Primero lo barato y decisivo: réplica homogénea D0–D1–D2, oráculos de presente verdadero, `S` y la política directa; el rescate del encoder JEPA avanza en paralelo, no delante. La **Campaña 1** compromete 3.072 partidas de SIM como **tamaño base** (§6.7; excluye humo, perfilado, réplicas históricas, tests de integración y las ampliaciones reservadas) y termina en un STOP.
6. **Resultado garantizado.** Lo garantizado es una **evaluación reproducible, con intervalos y un veredicto prerregistrado** (superioridad, equivalencia, inferioridad o inconcluso) para T1–T3. Obtener un agente superior al control es una hipótesis experimental, no una promesa.

## 2. Convenciones

| Símbolo | Significado |
|---|---|
| `W/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\melee-world-model-research\` |
| `M/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\melee-llm-neutral2-pr\` (fork de `mateo19182/melee-llm`, HEAD local `b35e35e` + cambios sin commit) |
| `P/` | `W/research/plan_sota_melee/` (este plan) |
| `DWM/` | `W/research/delay_world_model/` (**nuevo**, lo crea el agente; [04](04_IMPLEMENTACION.md)) |
| `S18/` | `W/research/delay_sweep_1812/` (barrido del 12–13 de diciembre); `A/` = `S18/discusion_astra/` |
| `E1/` | `W/pilot/e1/` (código del JEPA y del sello E1) |
| `E/` | `M/docs/experiments/` (E01–E46 de Mateo en el fork local) |
| `MB/` | `W/sources/mateo19182__melee-brute/` |
| `G/` | `~/melee-farm/` en WSL Ubuntu-24.04, usuario `alvaro` (granja SIM) |
| `J/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\investigacion-encoder-jepa-pusht\` (Push-T, **solo lectura**); `J4/` = `J/jepa_pura/ronda4/`; `JC/` = `J/continuacion_12dic/` |
| **[H]** | hecho verificado; lleva ruta o comando |
| **[I]** | inferencia nuestra a partir de hechos |
| **[P]** | propuesta de este plan (decisión de diseño, umbral, estimación) |

## 3. Cómo debe usar este plan un agente implementador

1. Lee en este orden: `00` → `10` (roadmap y STOP) → `04` (código) → `07` (tests) → `06` (evaluación) → `11` (lecciones Push-T) → el resto según la tarea.
2. Trabaja **tarea a tarea** de [10](10_ROADMAP_AGENTE.md). Cada tarea tiene ID, dependencias, ficheros, comando de verificación literal, criterio de aceptación, estimación y STOP. No empieces una tarea con dependencias sin cerrar.
3. Párate en los **STOP** y pide validación humana. Sin excepciones.
4. **Reglas duras** (incumplirlas invalida el trabajo):
   - **Nunca** la API de pago por uso de Anthropic, ni SDKs de Anthropic (`@anthropic-ai/sdk`, `anthropic`, `@ai-sdk/anthropic`), ni la variable `ANTHROPIC_API_KEY` (si aparece en el entorno, se informa de su **presencia** sin imprimir su valor y se para). Todos los modelos del plan son locales (PyTorch). Si una pieza necesitara un LLM, se hace en una sesión de suscripción, nunca desde código.
   - **Hardware real**: PC con WSL (RTX de 12 GB, 15 GB de RAM en WSL), Mac mini (ocupado por Push-T; no cuenta como capacidad) y RunPod solo tras STOP-3. Ninguna estimación supone otra cosa ([08](08_INFRA_Y_COMPUTO.md)).
   - **Sello E1**: el test independiente de 822 partidas **permanece cerrado durante todo este ciclo** (§6.6). Tampoco se copia `E1/` de forma que cambie la autoridad del sello.
   - **No** tocar el barrido en curso: nada de `pkill`, nada de `S18/farm_scripts/10_collect.sh` (reescribe `results.csv`), no escribir en `G/sweep_1812/` ni en `G/melee-llm/`. Lectura permitida: `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- cat ~/melee-farm/sweep_1812/results.csv`.
   - **No** tocar ficheros ni procesos de `J/` (Push-T). Solo lectura, con el protocolo de [11](11_LECCIONES_JEPA_PUSHT.md) §6.
   - **No** abrir demoras, rivales ni bloques de semillas reservados antes de su STOP (§6.5, §6.6).
   - **No** cambiar un umbral después de ver resultados. Los cambios se escriben como enmienda fechada antes de jugar.
   - **No** commits ni push sin que el humano lo pida. Datos, pesos e ISO nunca entran en el repositorio.
   - **No** abrir ficheros de secretos (`user.json` de Slippi, tokens de HF/RunPod).
5. Todo resultado se etiqueta `exploratorio`, `desarrollo` o `confirmatorio`. Son confirmatorios F6-1 y las extensiones expresamente prerregistradas antes de acceder a sus resultados (F6-2 si H2b se firmó antes de F6-1; F6-R con protocolo propio).

## 4. Orden de lectura y contenido

| Fichero | Contenido | Lo necesita |
|---|---|---|
| [00_INDICE](00_INDICE.md) | visión, **canon** (brazos, demoras, rivales, hipótesis, semillas, reservas, fases), estado de partida | todos |
| [01_BENCHMARKS_Y_SOTA](01_BENCHMARKS_Y_SOTA.md) | qué significa «batir el SOTA y a Mateo»: siete afirmaciones separadas, benchmark a benchmark | diseño, F5–F6 |
| [02_ARQUITECTURAS](02_ARQUITECTURAS.md) | encoders, dinámicas `S`/`S-geo`/`L2-Z`/`H`, rival q, consumidor, políticas directas, RL | F1–F4 |
| [03_DATOS](03_DATOS.md) | corpus, splits, alineación temporal, anti-fugas, SIM-TRAJ, SIM-BANK-v2 | F1–F2 |
| [04_IMPLEMENTACION](04_IMPLEMENTACION.md) | módulos, arnés, oráculos, sombra, cinta de aleatoriedad, CLI | F0–F4 |
| [05_EXPERIMENTOS](05_EXPERIMENTOS.md) | programa F0–F6 con hipótesis, puertas y criterios de parada | todos |
| [06_EVALUACION_Y_ESTADISTICA](06_EVALUACION_Y_ESTADISTICA.md) | protocolo de partidas, estimador emparejado, potencia, veredictos | F0, F3–F6 |
| [07_TESTS](07_TESTS.md) | catálogo de tests y puertas por capacidad | F0 en adelante |
| [08_INFRA_Y_COMPUTO](08_INFRA_Y_COMPUTO.md) | WSL/Mac/RunPod, aislamiento, memoria, disco, presupuestos | F0 |
| [09_RIESGOS_Y_CASUISTICAS](09_RIESGOS_Y_CASUISTICAS.md) | matriz de riesgos y árbol de decisión | decisiones |
| [10_ROADMAP_AGENTE](10_ROADMAP_AGENTE.md) | tareas atómicas, dependencias, comandos y **registro normativo de STOP** | implementación |
| [11_LECCIONES_JEPA_PUSHT](11_LECCIONES_JEPA_PUSHT.md) | qué demostró Push-T, qué se transfiere, dependencias de veredictos pendientes, protocolo de relectura | antes de cerrar F1/F2; relectura periódica |

## 5. Glosario y convención temporal

### 5.1 Convención temporal única [H/P]

| Símbolo | Definición |
|---|---|
| `F` | índice **lógico** de la observación que recibe el agente al decidir |
| `t = F + D` | instante **físico** en que se ejecuta esa decisión |
| `a_F` | mando **elegido** tras observar `s_F` |
| `u_j` | mando **aplicado** en la transición que produce `s_j` |

Identidades (compatibles con `M/train/farm/faynt.py:275-298` y `M/train/own/data.py:57-66` [H]):

```text
u_j   = a_{j-D-1}
Q_F   = (a_{F-D}, …, a_{F-1}) = (u_{F+1}, …, u_{F+D})      # cola propia: D mandos elegidos y aún no reflejados en s_F
a_F  →  u_{F+D+1}                                          # el mando elegido ahora actúa en F+D+1
```

La imaginación reconstruye `s_{F+D}` (**presente**); la política elige el mando que actuará en `F+D+1`, igual que una política sin demora que ve `s_t` y cuyo mando se aplica en `t+1`. Con demora de observación, los mandos de la cola **ya han actuado físicamente** cuando se consulta al predictor aunque pertenezcan al futuro de su observación: los registros llevan siempre los dos índices (`logical_frame`, `physical_frame`). En stomped.dev `D = lead − 1`; aplicar además una cola artificial duplicaría la demora.

### 5.2 Términos

| Término | Definición operativa |
|---|---|
| **D** | demora en frames, 0…18 (D = 21 solo como extensión frente a Phillip `gm`/`plat`) |
| **cola propia** | `Q_F`. En la granja: `self.queued[i, 1:]` antes de insertar la decisión nueva |
| **`own=1`** | la política lee como `p0.controller` el **último mando que eligió**, no el que el juego aplicó. Se usa **también a D = 0** en todas las celdas nuevas (el barrido en curso lo omite a D = 0) |
| **demora de observación / de actuación** | dos implementaciones equivalentes bajo demora fija, cola inicial conocida y aleatoriedad acoplada; el plan implementa la de observación ([04](04_IMPLEMENTACION.md) §3) |
| **score** | `(W + 0,5·empates) / N`. Los intervalos de Wilson solo se usan sobre W/N binario |
| **margen** | media de `stocks_bot − stocks_rival` por partida |
| **B48 / B96p** | bloque de 48 partidas / el mismo bloque en las dos orientaciones de puerto (48 pares) |
| **SIMTRAJ24 / SIMTRAJ12** | modo de **recogida de datos** (no de inferencia de score): 24 partidas train / 12 val por demora y rival, `games == lanes`, seis escenarios y dos puertos balanceados ([03](03_DATOS.md) §2.3) |
| **recuperación R(D)** | `(S_brazo(D) − S_A(D)) / (S_A0 − S_A(D))` contra el mismo rival y protocolo, con IC; solo se interpreta si el límite inferior del IC95 de `S_A0 − S_A(D)` es ≥ 10 pp y existe una referencia `A0` comparable (mismo rival, mismos bloques, `own=1`): F3a y las curvas con celda D = 0. **F6-1 no incluye `A0` y no proporciona R(D)** |
| **W1-L** | el JEPA previo: latente por bloque de 4 frames, `ARPredictor`, `MSE + 0,09·SIGReg` (`E1/models.py`) |
| **cabeza inversa** | cabeza auxiliar que predice `u_{f+1}` desde `(z_f, z_{f+1})` con el controlador oculto al encoder |
| **SIM-TRAJ** | trayectorias cerradas recogidas en la granja con mandos elegidos, enviados y aplicados ([03](03_DATOS.md)) |
| **SIM-BANK-v2** | banco contrafactual **cruzado estado × orden** con desenlaces físicos verificados ([03](03_DATOS.md), [11](11_LECCIONES_JEPA_PUSHT.md) §2.5) |
| **gimnasio** | batería de cinco ejes (información, intensidad, suavidad predictiva, alineación, plausibilidad) sobre tres distribuciones; diagnostica, nunca selecciona |
| **cinta de aleatoriedad** | números aleatorios indexados por `(campaign_seed, game_seed, logical_frame, policy_role, sampling_head, sampling_index)`; el brazo no altera los números comunes ([04](04_IMPLEMENTACION.md)) |
| **T25 / T50 / B50** | métricas de control de Push-T; aquí solo como evidencia externa |
| **Elo BT** | Bradley-Terry MAP en escala Elo; bench oficial con ancla `cpu:9 = 1500` |

## 6. Canon (normativo para `01`–`11`)

### 6.1 Brazos e inventario de información

| Clase | Brazo | Qué es | Información |
|---|---|---|---|
| Referencia | `A0` | Faynt congelado a D = 0, `own=1` (**referencia D0**, no «techo»: un agente adaptado puede superarla) | causal |
| Referencia | `A` | Faynt congelado, `own=1`, demora D, sin predictor | causal |
| Oráculo | `E-full` | presente verdadero desde el primer frame físico, parser y caché propios | **privilegiada** |
| Oráculo | `E-matched` | arranque neutral idéntico al de la condición con demora; después, presente verdadero | **privilegiada** |
| Oráculo | `Ea` | `E-matched` pasado por el adaptador común del predictor | **privilegiada** |
| Prueba técnica | `Es` | simulador sombra con los mandos reales de ambos; verifica la física del arnés | **privilegiada** |
| Diagnóstico SIM | `Xp` / `Xq` / `Xz` | simulador exacto desde `s_F` con rival persistente / muestreado por q / neutro | **ampliada** (estado interno de SIM); no compite |
| WM causal | `S` | GRU sobre estado estructurado, sin JEPA | causal |
| WM causal | `S-geo` | `S` con coordenadas relativas y marco canónico por *facing* ([02](02_ARQUITECTURAS.md)) | causal |
| WM causal | `L0` | W1-L publicado, sin alteraciones (control histórico) | causal |
| WM causal | `L2-Z` | representación aprendida **pura** (sin vía estructurada: la recurrencia se inicia con `decode(z_F)` y ningún campo estructurado observado entra en la transición latente, [02](02_ARQUITECTURAS.md) §6.1) + dinámica de un frame | causal |
| WM causal | `H` | estado estructurado + residuo aprendido con objetivo JEPA | causal |
| Control de representación | `H-RND` / `H-SUP` | como `H` con representación aleatoria congelada / supervisada sin objetivo JEPA | causal |
| Política directa | `C0`, `CD<d>`, `CM` | control de ajuste a D0; especialista a demora d; generalista multidemora con D como entrada continua | causal |
| Política directa | `CQ-pad` / `CQ-full` | adaptador de cola sobre el último oculto de Faynt / acceso a **los mismos campos causales** que el WM (historia estructurada, proyectiles, escenario, cola, máscaras) | causal |
| Política directa | `CDAG`, `CQ-full-DAG` | las anteriores entrenadas sobre las trayectorias del propio alumno | causal |
| Pista aparte | `C18` | especialista entrenado en D = 18; fuera de los contrastes de generalización | causal |
| Consumidor | `P` | política adaptada al presente predicho (DAgger sobre SIM real) | causal |
| RL | `R` | PPO a demora D (`R-fix`, `R-orig`) | causal |
| Capa | `N2` | neutral2; se desarrolla para **Fox D = 0** (§7.2). Se permiten exclusivamente dos diagnósticos con demora: **F0b** (144 partidas a D ∈ {0, 1, 2}, emparejadas con las celdas `own=1` de F0a) y **F5-N2** (96 partidas a D = 2, `W*` frente a `W* + N2`, después de STOP-5). Ninguno selecciona checkpoints ni interviene en la confirmación científica. Sin multidemora y sin aplicación a Yoshi | causal |

Definiciones derivadas (reglas deterministas; detalle en [05](05_EXPERIMENTOS.md), «Cierre de F2» y «Cierre de F4»):

- **`W-cand`** ∈ `{H, L2-Z}`, elegido y registrado por sha **antes** de leer `V_b` (T-F2-09a). Entre los candidatos técnicamente válidos (causalidad e integridad) se elige primero el que supera la puerta del banco, después el de mayor acierto individual balanceado en el banco principal y después el de menor divergencia de decisiones respecto a Faynt sobre las mismas trazas. Los empates favorecen a `H`. Si ninguno supera el banco, `H` participa como diagnóstico siempre que sea técnicamente válido. Si ambos incumplen causalidad o integridad, STOP-B queda bloqueado.
- **`W*`** = el WM latente que representa a la tesis en H1/H3–H5. **`W* = W-cand`** en STOP-C. Cambiar al otro candidato exige jugar antes sus cuatro celdas de F3b (192 partidas adicionales prerregistradas) y hacerlo siempre antes de STOP-5.
- **`C*`** = el mejor alumno **generalista** (unos solos pesos para todas las D) entre `{CM, CQ-pad, CQ-full, CQ-full-DAG}` por macropromedio del panel F4 sobre D ∈ {2, 6, 12}; empates por menor coste de inferencia; elegido antes de STOP-5, sin ningún resultado de `D_HELD`.
- **`C_info`** = el mejor de `{CQ-full, CQ-full-DAG}` según el mismo panel y desempate. Si `C_info ≠ C*`, entra como **sexto brazo obligatorio** de F6-1 (primer bloque de todas las celdas) y H3 exige también superioridad frente a él.
- La igualdad de presupuesto se registra por módulo (parámetros entrenables y congelados, posiciones de entrenamiento, transiciones de SIM, presupuesto de búsqueda, GPU-h, coste de inferencia, información visible), no como «±10 % de parámetros».

### 6.2 Demoras y protocolos de supervisión

- `D_TRAIN = {0, 1, 2, 4, 6, 12}`; `D_HELD = {3, 8, 18}`. D = 3 y 8 miden **interpolación de régimen** (ninguna política, consumidor ni alumno se entrena o selecciona a esas demoras); D = 18 mide **extrapolación**.
- Dinámica: `dense12` (pérdida en todos los pasos 1…12) es la receta principal y sostiene la afirmación de extrapolación por encima de 12. `sparse` (pérdida solo en pasos {1, 2, 4, 6, 12}) es la ablación que sostiene la afirmación de interpolación *de la dinámica* a objetivos omitidos. No se afirma que el modelo «no ha visto» los pasos 3 y 8: participan en la recurrencia. La comparación `dense12`/`sparse` usa en ambas condiciones despliegue autorregresivo **predicho**; el muestreo programado es una ablación aparte ([02](02_ARQUITECTURAS.md) §6.1). `specialist18` pertenece a la pista `C18`.
- Rival q: `q-lim` (horizonte ≤ 12, persistencia más allá) en la pista estricta; `q-ext` (19 pasos) solo en la pista especializada.
- Ningún informe de selección, curva de entrenamiento ni evaluación periódica incluye `D_HELD` antes de STOP-5. Las pruebas **sintéticas** de longitud 18 (formas, cursores, colas) sí están permitidas. Ninguna etiqueta (`hist`, `diagnóstico`…) concede permiso de lectura: la cifra histórica de D = 18 se cita de su informe y no se remide antes de STOP-5.

### 6.3 Rivales

| Rival | D del rival | Papel | Estado |
|---|---:|---|---|
| `faynt:10M-Arena/FOX` | 0 | **formato de estrés**: máximo hueco entre `A` y `A0` (§7.2) | desarrollo |
| `faynt:10M-Base,delay=D,own=1/FOX` | D | **duelo a igual demora** contra otra política | desarrollo |
| `phillip:plat/FOX` | 21 (verificar) | rival fijo con demora natural | desarrollo |
| `phillip:gm/FOX` | 21 (verificar) | rival fuerte fijo; curva completa | **referencia ya observada** (P4 del barrido) |
| `phillip:fox_d18_ditto_v4/FOX` | 18 | referencia externa principal | **reservado** hasta STOP-10 |
| `phillip:fox_d18_imitation_v3/FOX` | 18 | segundo reservado, política distinta | **reservado** hasta STOP-10 |
| `phillip:fox_d18_vs_yoshi_v3/FOX` | 18 | Fox anti-Yoshi (pista Yoshi) | usado en P0/P1 del barrido |

Los tres formatos (estrés, igual demora, rival fijo con demora natural) se informan **siempre por separado**; ninguno sustituye a otro. Siempre se registra la D propia y la D efectiva del rival (leída del agente; hoy `RemoteBrain` no la devuelve, [04](04_IMPLEMENTACION.md)). Queda prohibido entrenar q o cualquier alumno con partidas de los rivales reservados; si T-F0-07 descubre que alguno ya se usó, se reclasifica y se busca otro antes de F6.

### 6.4 Tesis, hipótesis y veredictos

| Tesis | Afirmación | Contrastes |
|---|---|---|
| **T1** | predecir el presente recupera juego perdido por la demora | H1; R(D) solo donde exista una referencia `A0` comparable (F3a y curvas) |
| **T2** | el componente latente aprendido aporta | H2 (`H − S`), H2z (`L2-Z − S`), H2b (`H − H-RND`) |
| **T3** | imaginar generaliza mejor que adaptar la política | H3, H4, H5; interpolación D3/D8 |

Confirmatorio (F6-1, bloques 40000+, rivales reservados, D ∈ {6, 12, 18}):

| ID | Contraste | Criterio |
|---|---|---|
| H1 | `W* − A` | límite inferior del IC95 emparejado > 0 **en score y en margen** (coprimarias: deben cumplirse las dos) **y** diferencias puntuales ≥ +10 pp y ≥ +0,5 stocks |
| H3 | `W* − C*` (y `W* − C_info` cuando `C_info ≠ C*`) | límite inferior del IC95 > 0 y estimación puntual ≥ +10 pp frente a cada control directo prespecificado |
| H4 | `W* − C*` a D = 18 | límite inferior del IC95 > 0 con pesos sin ajuste a D = 18; **sin** requisito adicional de +10 pp |
| H5 | `W* − C*` por rival reservado | superioridad **individual** frente a cada uno de los dos reservados (prueba de intersección-unión: los dos contrastes deben rechazar) |
| H2 | `H − S` | superioridad (Holm) |
| H2z | `L2-Z − S` | no inferioridad con margen −5 pp (Holm); la superioridad solo entra en la familia si se pretende afirmar |
| H2b | `H − H-RND` (F6-2) | superioridad (Holm); **solo** si su pertenencia a la familia se firmó en el prerregistro antes de F6-1; en otro caso se informa «no evaluado» |

**Multiplicidad.** El presupuesto confirmatorio familiar total es **α = 0,05**: 0,025 unilateral para la secuencia fija H1 → H3 → H4 → H5 (se detiene en el primer incumplimiento; los escalones siguientes se informan como descriptivos) y 0,025 para la familia de representación —H2, H2z de no inferioridad y, cuando se pretenda afirmar, H2z de superioridad y H2b— mediante Holm. T2 se evalúa en su familia **aunque falle H1**. Se informan siempre los IC95 nominales y, aparte, las decisiones corregidas por multiplicidad.

**Veredictos.** El informe distingue dirección estadística, equivalencia práctica y cumplimiento de la hipótesis. El resumen de cuatro estados se asigna **en este orden**: **equivalencia** si el IC95 completo pertenece a [−5, +5] pp; **superioridad** si el límite inferior supera cero; **inferioridad** si el límite superior es menor que cero; **inconcluso** en los demás casos. Los umbrales de relevancia de cada hipótesis se comprueban por separado. Un intervalo degenerado por saturación (todos los scores iguales) no acredita equivalencia: se exige un intervalo conservador válido en la frontera o se declara información insuficiente. La no inferioridad de H2z demuestra únicamente sustitución dentro del margen admitido. Una hipótesis no superada queda **inconclusa** salvo que se cumpla su criterio explícito de refutación.

**Refutación en este montaje** (criterios explícitos): T1, si el límite superior del IC95 de `W* − A` queda por debajo de +10 pp; T2, si los límites superiores de `H − S` y de `L2-Z − S` quedan por debajo de +5 pp **y** no se ha cumplido ni H2 ni la superioridad de H2z (si H2 se cumple con un intervalo dentro de ±5 pp se informa «aporta de forma detectable, por debajo del umbral de relevancia»); T3, si `C* − W*` tiene límite inferior > 0 o el límite superior de `W* − C*` queda por debajo de +5 pp. `S − A` apoya de forma **exploratoria** la predicción estructurada; el contraste confirmatorio de T1 sigue siendo `W* − A`. Un empate puntual nunca refuta. Todo veredicto se limita a la arquitectura, datos, presupuesto y consumidor evaluados. Detalle estadístico en [06](06_EVALUACION_Y_ESTADISTICA.md) §5.5.

### 6.5 Registro de semillas de partida

| Rango | Uso | Se abre |
|---|---|---|
| 0–63 | réplica histórica E41 (`--games 64 --lanes 32`, semilla 0) | F5-Y |
| 10000–10199 | **históricas**: barrido en curso, evaluación periódica de Mateo (10000–10047) y `yoshi_present` (10100–10147); no sirven para confirmación nueva. T-REG-01 vuelve a jugar 10000–10047 **solo** como réplica histórica (G-HIST-FARM) | — (réplica: T-F0-14) |
| 20000–20003 | **histórica**: humo del barrido (`S18/farm_scripts/07_smoke.sh:7-9`) | — |
| 20008–20015 | humo nuevo (`F0-smoke`) | tras T-F0-07 |
| 20048–20095 | F0a y F0b (mismo bloque; `pair_group` y `campaign_seed` comunes) | tras T-F0-07 |
| 20096–20143 | F0c | tras T-F0-07 |
| 20144–20191 | perfilado común (`F0-profile`) | tras T-F0-07 |
| 30000–30031 | **histórica**: prueba de escala del barrido (`S18/farm_scripts/08_scale.sh:6-8`) | — |
| 30096–30191 | F3b (D = 2: 30096–30143; D = 12: 30144–30191) | STOP-A, STOP-B y STOP-Ca |
| 30192–30287 | F3a (D = 2: 30192–30239; D = 12: 30240–30287) | STOP-A |
| 30288–30383 | ampliación de F3a (`Xp − A`, dos bloques a D = 12) | regla escrita en el prerregistro de F3a |
| 30384–30479 | ampliación de F3b (`W-cand − CQ-full`; D = 2: 30384–30431; D = 12: 30432–30479) | regla escrita en el prerregistro de F3b |
| 30480–30575 | F3a-q, `Xq` frente a `Xp` (D = 2: 30480–30527; D = 12: 30528–30575) | STOP-A y T-F2-04 |
| 31000–31431 | SIM-TRAJ: `train_i = [31000+48i, 31047+48i]`, `val_i = [31288+24i, 31311+24i]`, i = 0…5 en el orden D = (0, 1, 2, 4, 6, 12); dentro de cada tramo, la primera mitad contra `faynt:10M-Base` y la segunda contra `phillip:plat` | STOP-A y T-F0-13 |
| 31432–31999 | recogida de DAgger (F4c-collect, F4d-collect): datos de **entrenamiento**, nunca evaluación | STOP-C |
| 32000–32047 | F4a | STOP-A |
| 32048–32999 | panel F4 (alumnos, `P`, `W*` en el panel, M-EXP, evaluación de RL) | STOP-C (RL: además STOP-4) |
| 33000–33999 | raíces de SIM-BANK-v2 (partición por partida de origen) | tras T-F0-11 y T-F2-02 |
| 34000–34999 | pista Yoshi (desarrollo) | STOP-A |
| 35000–35143 | F5-1 | **STOP-5** |
| 35144–35335 | F5-2 | **STOP-5** |
| 35336–35383 | comprobación SIM de F5-N2 | **STOP-5** |
| 36000–36911 | F5-3, curva contra `gm`: la demora D usa el bloque `[36000+48·D, 36047+48·D]`, común a todos los brazos | **STOP-5** |
| 37000–37911 | F6-C, curva contra `fox_d18_ditto_v4`: la demora D usa `[37000+48·D, 37047+48·D]` | **STOP-10** y cierre registrado del análisis de F6-1 |
| 38000–38999 | Dolphin | STOP-6 |
| 40000–41999 | F6-1 y F6-2 | **STOP-10** |
| 42000–42999 | F6-R (confirmación de receta) | **STOP-11** |
| 1000000–1999999 | entornos de **entrenamiento** de RL (`--env-seed0 1000000`); nunca evaluación | STOP-4 |

### 6.6 Reservas y sellos (registro único)

| Objeto | Regla |
|---|---|
| Test independiente E1 (822 partidas) | **cerrado todo el ciclo**. Pertenece a otro protocolo (`E1/final_eval.py` exige `G1-dyn`/`G1-q`, 5 semillas y 30 M de muestras; `E1/e1common.py:124-128` bloquea entrenar tras abrirlo). La confirmación offline de DWM, si se quiere, usa una cohorte nueva generada en SIM |
| Test retirado de 1.128 partidas | no se usa |
| `V_b` (170 partidas de validación) | **una única pasada conjunta** registrada en STOP-B (T-F2-09b), **después** de registrar por sha la elección de candidatos. Produce las tablas de cierre y los agregados históricos de R-PAR por sha, que se conservan para toda comprobación posterior. F0, F1 y F2 usan solo train y `V_a` (las 128 partidas val de R-PAR incluyen 68 de `V_b`: su réplica histórica completa también espera a STOP-B) |
| `D_HELD` | cerradas hasta STOP-5. La cifra histórica de D = 18 se **cita** de su informe y no se remide antes. La etiqueta `hist` nunca concede permiso de lectura |
| E0 (`W/evidence/E0/splits.jsonl`, 288 partidas) | por cruce de metadatos con E1: 180 train, 10 `V_a`, 14 `V_b` y **84 del test retirado**. Solo se recorre su subconjunto permitido (train y `V_a`); ninguna prueba recorre el test retirado ni reproduce la cifra histórica recorriendo E0 entero |
| Rivales reservados | cerrados hasta STOP-10. Leer sus **metadatos** (sha de pesos, demora del agente con `tools/inspect_rival.py`) está permitido desde F0; jugar una sola partida contra ellos, no |
| Bloques 35000+, 40000+, 42000+ | según §6.5 |

Cada apertura añade una línea a `DWM/registry/access_log.jsonl`. La autoridad de los registros de acceso es **única** y vive en `W/` (no en copias de WSL). Además del detector de informes, una **guarda de acceso previa a la lectura de filas** (`dwm.registry.access.require`, test T-RES-02) impide cargar `V_b`, `D_HELD`, bloques o rivales reservados sin su línea de STOP.

### 6.7 Fases y campañas

| Fase | Contenido | Partidas SIM |
|---|---|---:|
| **F0** | arreglos, arnés, oráculos, sombra, cinta de aleatoriedad, supervisor; **F0a** réplica homogénea Fox D ∈ {0, 1, 2} × `own` ∈ {0, 1} contra Arena D0 (288); **F0b** neutral2 D ∈ {0, 1, 2} homogéneo (144); **F0c** `A` contra `plat` a D ∈ {0, 2, 6, 12} (192). De las réplicas históricas, F0 ejecuta **únicamente G-HIST-FARM** | 624 |
| **F1** | representación offline con train y `V_a`: evaluador de sondas, persistencia temporal (M-PERM-obs, con la intervención k = 1 frente a k = 4), encoders de un frame, gimnasio | — |
| **F2** | `S` y `S-geo` (primeros días tras STOP-A), SIM-TRAJ (432, modo SIMTRAJ24/12), dinámicas sobre representaciones, `q-lim`, concordancia con cruce de cachés, SIM-BANK-v2, etapa 2b, latencia. Cierre en dos pasos: elección registrada → STOP-B → pasada única de `V_b` | 432 |
| **F3a** | mecanismo: `A, A0, E-matched, Ea, Xp, Xz` a D ∈ {2, 12} contra Arena D0 (formato de estrés) | 576 |
| **F4a** | `A, C0, CD2` en dos formatos | 288 |
| **F3b** | comparación cerrada: `A, L0, S, W-cand, CQ-full, CD` a D ∈ {2, 12} en dos formatos (estrés y duelo a igual demora) | 1.152 |
| | **Campaña 1 (tamaño base) = F0a + F0b + F0c + SIM-TRAJ + F3a + F4a + F3b** (termina en STOP-C). Excluye tests de integración, réplicas históricas, humo, perfilado y ampliaciones | **3.072** |
| | **Ampliaciones reservadas de la Campaña 1**: F3a-q, `Xq` frente a `Xp` (192; se ejecuta tras entrenar `q-lim`); ampliación de F3a, `Xp − A` (192, condicional); segundo bloque de F3b, `W-cand − CQ-full` (384, condicional); celdas del otro candidato para cambiar `W*` (192, condicional) | hasta 960 |
| **F4b–f** | (tras STOP-C) F4b `CM`, `CD6/12`, `CQ-pad`, `CQ-full` (672); F4c DAgger (384); F4d consumidor `P` más `W*` en el panel F4 (384); F4e M-EXP (144); F4f-eval, RL (192; STOP-4). **F4b-min** (solo entrenamiento de `CD12` y `CQ-full`, sin partidas) se adelanta porque F3b lo necesita | 1.776 (1.584 sin la evaluación de RL) |
| **F5** | (STOP-5) F5-1 demoras reservadas con rivales de desarrollo (1.440); F5-2 estabilidad con 3 semillas (1.728); F5-3 curva D0–18 contra `gm` (2.736); F5-4 Dolphin escalonado; F5-N2 pista oficial D0 más su comprobación SIM (96); F5-Y pista Yoshi | 5.904 + 96 + pistas |
| **F6** | (STOP-10) **F6-1** confirmación: `A, S, H, L2-Z, C*` —y `C_info` como sexto brazo **obligatorio** si difiere de `C*`— × D ∈ {6, 12, 18} × 2 rivales reservados × B96p, más bloques extra a D = 18 para `W*` y `C*` (768): **3.648** partidas con cinco brazos y **4.224** con seis. **F6-C** curva D0–18 contra `fox_d18_ditto_v4` (2.736): obligatoria, empieza después de cerrar y registrar el análisis de F6-1, con idénticos checkpoints y sin selección adicional. **F6-2** `H-RND` (384): se ejecuta únicamente si H2b quedó incluido en el prerregistro firmado antes de F6-1; en otro caso H2b se informa como no evaluado. **F6-R** receta con 5–7 semillas (2.688 con siete; STOP-11). Las dos curvas (F5-3 y F6-C) se publican incluso cuando el resultado principal sea negativo | 6.384 (6.960 con seis brazos) + F6-2 y F6-R |

F3a, F4a y `S` (F2-1) arrancan en cuanto pasa STOP-A, **sin esperar a F1**. Ninguna fase espera a un veredicto de Push-T salvo las extensiones listadas en [11](11_LECCIONES_JEPA_PUSHT.md) §5.

### 6.8 Contratos únicos (un solo valor normativo y el documento que manda)

Cada fila tiene **un único valor normativo**. Los demás documentos lo **citan**; si alguno difiere, es una errata y manda el documento de la columna «Manda». Cambiar un valor exige enmienda fechada antes de jugar.

**Umbrales**

| Contrato | Valor normativo | Manda |
|---|---|---|
| α confirmatorio familiar | 0,05 total = 0,025 unilateral (secuencia H1 → H3 → H4 → H5) + 0,025 (familia de representación, Holm) | 00 §6.4 |
| Efecto mínimo de interés; margen de equivalencia; no inferioridad de H2z | 10 pp de score; ±5 pp; −5 pp | 00 §6.4 |
| H1 | límites inferiores del IC95 > 0 en score y margen; puntuales ≥ +10 pp y ≥ +0,5 stocks | 00 §6.4 |
| H3 / H4 | H3: límite inferior > 0 y puntual ≥ +10 pp (también frente a `C_info` si difiere de `C*`); H4: límite inferior > 0 a D = 18, sin +10 pp | 00 §6.4 |
| Refutación | T1: límite superior de `W* − A` < +10 pp; T2: límites superiores de `H − S` y `L2-Z − S` < +5 pp sin H2 ni superioridad de H2z; T3: límite superior de `W* − C*` < +5 pp o `C* − W*` > 0 | 00 §6.4 |
| Interpretación de R(D) | solo si el límite inferior del IC95 de `S_A0 − S_A(D)` ≥ 10 pp | 06 §4 |
| Saturación (diagnóstico; nunca excluye celdas) | score < 0,10 o > 0,90 | 06 §5.3 |
| Promoción en F3b | diferencia con `A` ≥ +10 pp con IC90 emparejado > 0 (macropromedio D × formato) | 05 F3b |
| Ampliación de F3b | IC90 de `W-cand − CQ-full` cruza cero con \|Δ\| ≥ 5 pp ⇒ segundo bloque (384) | 05 F3b |
| Ampliación de F3a | `Xp − A ≤ 0` en ambas D ⇒ dos bloques más a D = 12 (192) | 05 F3a |
| Promoción de q | límite inferior del IC95 agregado de `Xq − Xp` > 0; pierde prioridad si el superior < +5 pp | 05 F3a-q |
| Puerta de F4a | `CD2 − A` ≥ +10 pp y `CD2 − C0` > 0 en al menos un formato | 05 F4a |
| Puerta de DAgger | ≥ +10 pp sobre el mejor control supervisado en el panel F4 | 05 F4c |
| Puerta del banco | acierto individual balanceado ≥ 60 %; límite inferior del IC95 de la ventaja sobre los controles triviales > 0; límite inferior del IC95 del signo de la interacción > 50 % (el +5 pp frente a noINV es solo de la decisión sobre la inversa) | 03 §6.7 |
| Puerta de fiabilidad | `wm_fail` en ≤ 2 % de las partidas y `fallback_frames` ≤ 0,1 % de los frames, por brazo | 06 §6 |
| Latencia de tiempo real | p99 ≤ 10 ms para **predictor + adaptador** (D = 12, lote 1, CPU 2 hilos, 10.000 repeticiones); `NO_EVALUABLE` si `loadavg > 2` | 04 §9 |
| Concordancia SIM ↔ Dolphin | IC95 de `Δ_transferencia` dentro de ±10 pp | 06 §7 |
| *Fallback* por muerte predicha | probabilidad **predicha** de pérdida de stock en ≤ D > 0,5 | 02 §7.2 |
| Selector neutral2 | 2,0 nats, T = 1 | 02 §11 |
| Tolerancias de test | réplica de sondas ±1 pp; GRU histórica ±1,5 pp; streaming-lote 1e-4; reflexión 1e-5; logits grafo-eager 0,05; `logp` 1e-5; gradiente PPO sintético 0,25 ± 0,02 | 07 |
| Simulación del procedimiento (T-STAT-09) | ≥ 4.000 simulaciones por escenario; falla si el límite inferior unilateral del 95 % de la tasa de error supera 0,05 | 06 §5.3 |
| Remuestreo | Rao-Wu por estrato, 10.000 réplicas, semilla en el prerregistro | 06 §5.2 |
| Memoria antes de lanzar | RSS máximo medido del perfil × procesos concurrentes + 2 GB (3 GB provisionales solo hasta que exista el perfil); alarma con `MemAvailable` < 2 GB | 08 §3.2 |
| Disco | ≥ 20 GB libres en `C:` antes de campaña; alarma a < 15 GB durante la ejecución | 08 §6 |
| Sombra | `es_mismatch_frames == 0` en 10.000 frames a D ∈ {1, 6, 12}; RSS ≤ +1,0 GB a 48 carriles | 07 §4 |

**Semillas, rangos y conjuntos**

| Contrato | Valor normativo | Manda |
|---|---|---|
| Semillas de partida | tabla de §6.5 (los demás documentos remiten a ella) | 00 §6.5 |
| Semillas de entrenamiento | 0, 1, 2 (`inv`, `noinv`, `invperm`; `S`, `W*`, `C*` en F5-2; réplicas de M-EXP); el resto, 0. Nunca se elige una semilla por su puntuación | 05 F1-3 |
| Semilla de anclas de evaluación | `default_rng(20261212)` sobre partidas ordenadas por sha | 03 §4.4 |
| RL | `--seed 0 --env-seed0 1000000` en los dos brazos | 04 §10 |
| Demoras | `D_TRAIN = {0, 1, 2, 4, 6, 12}`; `D_HELD = {3, 8, 18}`; pérdida `dense12` = 1…12, `sparse` = {1, 2, 4, 6, 12} | 00 §6.2 |
| Splits de replays | train 2.199; `V_a` 163; `V_b` 170; `V_a`-128 = primeras 128 de `V_a` por sha, 16 anclas por partida; val de R-PAR = 60 de `V_a` + 68 de `V_b` | 03 §1 y §3.2 |
| Modos de bloque | B48; B96p; SIMTRAJ24 / SIMTRAJ12 (solo recogida); `hist_e41` (64 partidas, 32 carriles) | 06 §2 |

**Dimensiones**

| Contrato | Valor normativo | Manda |
|---|---|---|
| Historia | `hist_len = 16`; solo `L0` admite `16 + r`, con `r = (−D) mod 4` (hasta 19) | 04 §3.2 |
| Fila y mandos | NC = 33; NC61 = 61 (33 + 4 × 7); `chosen13` = 13; `ctrl14` = 14; `ctrl15` = 15 | 04 §3.1 y §4 |
| Cola | `Dmax` = 12 en lotes de entrenamiento; en la granja, la D del brazo (≤ 18), con `queue_mask` por muestra | 04 §3.2 y §6.1 |
| Representación | `latent_dim` (solo el residuo aprendido): `S` = 0, `H*` = 64, `L2-Z` = 128; `rep_dim` = representación completa, leída del checkpoint | 02 §4 |
| Salidas de la dinámica | 180 categorías de animación (179 + OTHER); 4 eventos (los 3 de `StateHeads` + cabeza propia de primer contacto); two-hot de 41 bins; 1.396 salidas por paso; GRU-128 | 02 §6.2 |
| Rival q | 8 bits + 2 sticks (los analógicos se copian, sin pérdida); horizonte ≤ 12 y persistencia más allá | 02 §7 |
| SIM-BANK-v2 | hasta 4.096 raíces y 16.384 candidatas; 2.048 familias = 512 de ajuste + 1.536 de evaluación; L ∈ {2, 4} y {6, 12} (18 solo tras STOP-5); continuación de 30 frames; 1.152 frames por candidata (máximo 18.874.368) | 03 §6 |
| SIM-TRAJ | 432 partidas = 6 demoras × 2 rivales × (24 train + 12 val); ≥ 600 B/frame ⇒ ≥ 6,14 GB sin comprimir antes de inputs crudos, `chosen13`, máscaras y metadatos | 03 §2.3 |
| Duración y ritmo | 23.694 frames/partida (Fox espejo); 393 f/s medido con un proceso; 700 f/s es previsión | 08 §5.1 |

**Comandos**

| Contrato | Valor normativo | Manda |
|---|---|---|
| Entorno | `source ~/melee-farm/dwm-code/scripts/env.sh` | 04 §2.3 |
| Sincronización | `bash scripts/sync_wsl.sh` (exclusiones ancladas `--exclude=/registry/ --exclude=/experiments/`; ambos destinos validados con `realpath`) | 04 §2.2 |
| Campaña | `bash scripts/camp.sh ID JOBS` (contrato sellado en `$DWM_EXP/ID/contract.json`; nunca se regenera) | 10 §0.1 |
| Puertas | un comando pytest literal por puerta | 07 §14 |
| STOP | `python -m dwm.registry.access open --stop STOP-n --note "…"`; denegación esperada: `access check --phase X --expect-denied STOP-n` | 10 §1 |
| Congelación | `frozen write` → `frozen verify` → G-CONGELACION → apertura del STOP; un manifiesto inmutable por fase (`$DWM_REG/frozen/…`) | 04 §7 |
| Encoder | `encode_last(win61, history_mask, stage)` | 02 §4 |
| Rival q | `sample_chains(…, D = min(D, 12) − 1, …)` para D > 0, más persistencia; cadena vacía a D = 0 | 04 §4 |
| Checkpoint `L0` | copia local de `D:\melee-data\e1_runs\w1_pair_seed1_local\w1l_seed1_actions_auto_20261129-023407\ckpt.pt`, sha256 `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491` | 04 §7 |
| Vigilante de Push-T | `find … -maxdepth 5` sobre `J4/` y `JC/` | 11 §6 |

**Contadores, nombres y presupuestos**

| Contrato | Valor normativo | Manda |
|---|---|---|
| Discrepancia de la sombra | `es_mismatch_frames` (único nombre) | 06 §9 |
| Modo de ejecución y firma | `exec_mode` ∈ {`sim-tape`, `sim-graph`, `sim-eager`, `dolphin-fast`, `dolphin-realtime`}; `rng_sig` | 06 §1 |
| Emparejamiento | `pair_group`, `design_D`, `delay_D`, `rival_id`; `pair_id = f"{pair_group}:{block}:{seed}"` | 06 §1 y §2.5 |
| Nombre de brazo | en las filas, siempre el nombre científico del canon (§6.1); la tabla de conversión a la spec `arm=` es única | 04 §3.3 |
| Partidas | Campaña 1 base 3.072; ampliaciones reservadas ≤ 960; F4b–f 1.776; F5-1/2/3 5.904; F5-N2 96; F6-1 3.648 (4.224 con seis brazos); F6-C 2.736; F6-2 384; F6-R 2.688. Escenarios: núcleo Fox 16.416; tabla Fox completa 17.136 (17.232 con F5-N2); ampliado 23.792 (24.752 con las ampliaciones de la Campaña 1) | 05 «Presupuesto» |
| Días-agente | F0 27,75; F1 10,5; F2 17; F3 4; F4 14,75; F5 11,5; F6 5,25 ⇒ **90,75** + 0,25 por cada ejecución de T-F0-15b | 10 §8 |
| Manifiestos de congelación | `frozen/candidates_stopB.sha256`, `frozen/f3b_students.sha256`, `frozen/core_stop5.sha256`, `frozen/replicas_<exp>.sha256` | 04 §5 |

## 7. Estado de partida verificado (2026-12-12)

### 7.1 Infraestructura [H]

| Pieza | Estado | Fuente |
|---|---|---|
| Granja SIM en WSL | funciona; `G/melee-llm` (copia de `M/`), melee-brute `090e54b`, Faynt-Tournament `d209617`, slippi-ai `5ada33e` | `S18/FARM_SETUP.md` §1 |
| Pesos locales | Faynt-10M-Arena `96929127`, Faynt-10M-Base `c2842c66`, Phillip `a5045c53` (`gm`, `plat`, `fox_d18_ditto_v4`, `fox_d18_imitation_v3`, `fox_d18_vs_yoshi_v3`) | `S18/farm_smoke/weights_sha256.txt:31-35` |
| Velocidad | 393 f/s (1 proceso, 32 carriles, d6); 235 f/s a d0; 118–290 f/s contra Phillip. Duración medida en Fox espejo: **≈ 23.694 frames/partida** (no 10.000) | `FARM_SETUP.md` §4; `W/research/fox_neutral2/confirm192/README.md` |
| Recursos (instantánea de hoy; remedir antes de cada campaña) | barrido con `JOBS=5`; RAM de WSL 9/15 GB; VRAM 6,9/12,2 GB; `C:` 51 GB libres, `D:` 19 GB libres | `free -g`, `nvidia-smi`, `df -h` |
| Dolphin | WSLg ya ejecutó tres partidas simultáneas a ≈ 19,9 f/s cada una; `fast` tiene un **límite externo de 25 min** (`M/melee_llm/bench/scheduler.py:51`) | `W/research/fox_bench/DOLPHIN.md:162-195` |
| Datos | caché `D:\melee-data\cache\e1_v1_trval`: 2.199 partidas train, 333 val (`V_a` 163, `V_b` 170), 24.753.258 filas, 179 animaciones; R-PAR: 512/128 partidas (val: 60 de `V_a`, 68 de `V_b`) | índice de la caché; `E1/runpod/build_w1_pair_bundle.py` |
| Checkpoints propios | W1-L par acciones/sin acciones (semilla 1), 2.326.468 parámetros. Copia local verificada del de acciones (`enc_kind=prereg`: `BlockEncoder`, NC33, sin sidecar de proyectiles): `D:\melee-data\e1_runs\w1_pair_seed1_local\w1l_seed1_actions_auto_20261129-023407\ckpt.pt`, sha256 `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491` | `W/deliverables/runpod_w1_pair/README.md`, `TRACEABILITY.md:19`; `sha256sum` del 13-dic |

### 7.2 Barrido de demora [H] (exploratorio; sigue corriendo, no tocar)

`G/sweep_1812/results.csv`, semillas 10000–10047, 48 partidas por celda (W-L-D). Lectura del **13-dic-2026, 00:59 hora local**: fases P0, P1 y P2 completas hasta D = 18; **P3 en curso**; P4 todavía sin filas. **Nuestro bot lleva la demora y `own=1`; a D = 0 el script omite `own=1`** (`S18/farm_scripts/sweep.py:29-31`) y la agrupación de cerebros cambia en el espejo (`M/train/farm/run.py:78-86`).

| Enfrentamiento | D = 0 | D = 1 | D = 2 | D = 4 | D = 6 |
|---|---|---|---|---|---|
| Fox control vs `faynt:10M-Arena/FOX` sin demora (P2) | **28-20-0** (58,3 %; Wilson 44,3–71,2) | **3-45-0** (6,3 %; 2,1–16,8) | 1-47-0 (2,1 %) | 0-48-0 | 0-48-0 |
| Fox neutral2 vs ídem (P2) | **34-13-1** (score 0,719) | 0-48-0 | 2-46-0 | 0-48-0 | 0-48-0 |
| Yoshi control vs `phillip:fox_d18_vs_yoshi_v3` (P0/P1) | 11/48 | 4/48 | 0 | 0 | 0 |
| Yoshi neutral2 vs ídem (P1) | 3/48 | 0 | 0 | 0 | 0 |
| Yoshi control vs `faynt:10M-Arena/YOSHI` sin demora (**P3, línea base en curso**; descriptivo) | **28-20-0** (58,3 %; margen +0,188; 487.998 frames; 288 f/s) | 18-30-0 | 8-40-0 | 3-45-0 | pendiente |
| Yoshi neutral2 vs ídem (P3; descriptivo) | 19-29-0 | 8-40-0 | pendiente | pendiente | pendiente |

De D = 8 a D = 18, todas las celdas de P1 y P2 tienen cero victorias (Fox neutral2 arranca un empate a D = 12 y otro a D = 16). Las filas de P3 son **datos descriptivos**: en la lectura de las 00:59 solo estaba completa la celda control a D = 0; una relectura a las 01:50 (misma fecha, solo lectura) encontró completas las celdas que figuran en la tabla. Las celdas parciales no se citan ni se usan, y nada de P3 interviene en ninguna decisión del plan.

Lecturas [I]:

1. **Un solo frame basta**: 58,3 % → 6,3 % (−52 pp). La dirección es inequívoca; el tamaño exacto del efecto de un frame queda confundido con `own` y con la agrupación, y lo aísla F0a.
2. **neutral2 se replica a D = 0** (0,719 frente al 0,737 previo; agregado 175-63-2, score 0,733) **y no aporta nada con demora** (0-48-0 a D = 1; 2-46-0 frente a 1-47-0 del control a D = 2; cero desde D = 4). `N2` se desarrolla solo para D = 0.
3. **neutral2 no se transfiere a Yoshi** (3/48 frente a 11/48 del control; descriptivo, no aísla por sí solo el efecto del selector): `N2` es solo Fox.
4. Contra un igual sin demora, `A` está en el suelo desde D = 2, pero `A0` no: ese formato tiene **el mayor hueco aparente** (≈ 56 pp a D = 2, todavía confundido con `own` y con la agrupación). Es el formato principal de diagnóstico de F3a, donde el hueco se **remide** con `own=1` y agrupación homogénea antes de interpretar R(D); no sirve, en cambio, para distinguir brazos que no despegan del suelo, y por eso F3b conserva además el duelo a igual demora (§6.3).
5. Un predictor puramente espacial no basta: mejorar solo la posición prevista del rival a D = 1 en Yoshi dio +0,0208 y −0,0625 stocks (`W/research/yoshi_present/RESULT.md:14-15`).

### 7.3 Evidencia sobre el world model [H]

| Evidencia | Cifra | Fuente |
|---|---|---|
| Sonda de animación **actual**, encoder congelado | W1-L s1 11,96 %; s0 18,26 %; **aleatorio 96,78 %** (arquitectura anterior: remedir el control aleatorio de cada arquitectura nueva) | `A/melee_ronda2_respuesta.md` §B.3 |
| Animación del rival a D = 6 / 12 / 18 | persistencia 59,86 / 40,92 / 29,59 %; **GRU sobre estado estructurado 60,74 / 43,60 / 32,57 %**; sobre Z de W1-L ≈ 14,6 % | ídem §B.4 |
| Afinar desde W1-L | peor NLL que desde cero en las seis combinaciones cabeza × régimen (p. ej. `buttons/I_full` +0,009522, IC por replay positivo) | `W/evidence/E1/mac_w1l_finetune_multiseed_20261129/RESULT.md:9-27` |
| W1-L como selector contrafactual | 36,99 % vs 42,77 % sin dinámica (−5,78 pp, IC [−10,40, −1,73]) | `W/research/fox_e1_firsthit/latent/README.md` |
| Sensibilidad de Faynt a la posición futura del rival (1 f) | cambia el 0,577 % de los mandos | `W/research/faynt_xy_sensitivity/SUMMARY.md` |
| Predictibilidad mecánica | 98,52 % con 15,86 % de cobertura a h = 7 | `W/evidence/E1/predictability/PREDICTABILITY.md` |

Consecuencia [I]: W1-L queda como control histórico `L0`, no como inicialización universal.

### 7.4 Push-T (resumen; detalle y rutas en [11](11_LECCIONES_JEPA_PUSHT.md))

| Resultado | Cifra | Consecuencia en Melee |
|---|---|---|
| PERMANENCIA | la correspondencia temporal invierte qué factor ocupa el código: +95,77 pp (VICReg) y +95,23 pp (SIGReg) | vigilar la pérdida selectiva de variables rápidas; vía estructurada |
| Cabeza inversa | sin ella 0/120; siempre 82/120 | inversa de un frame en la familia base |
| VARIANTES 4B | el orden se lee (R² residual 0,228) pero no mejora el control (81 vs 82/120); más R² latente (0,887) da peor control (64/120) | ninguna métrica offline selecciona |
| ARMÓNICOS | estructura geométrica: 111/120 frente a 82/120; gimnasio externo 338/384 frente a 198/384 | `S-geo`, `H` |
| Factorial de ejes (posterior a la revisión de Astra) | posición relativa +11,88 pp y ejes locales +18,96 pp cumplen; imponer la rotación exacta −0,63 pp no | coordenadas relativas y marco canónico como ablaciones; no imponer restricciones duras |
| COMPRESIÓN | predictor 10× menor sobre código denso: 18/120 frente a 82/120, y la tercera etapa con predictor congelado 0/120. En código estructurado (lecturas del 12–13 dic), 1.024 → 304 conserva el control tras 15.000 pasos (114 frente a 113/120); empezar con una dinámica mayor no supera su contraste | `DYN-G1-c` fuera del camino principal; solo con un WM útil en juego y un problema medido de latencia |
| Contacto cruzado | JEPA densa: banco natural 83,17 %; cruzado 49,84 % (azar). Código de fase estructurado en el mismo banco cruzado (posterior a la revisión de Astra): 78,71 % a 4.000 pasos y **86,90 %** a 15.000 (B12 explícito: 100 %) | SIM-BANK-v2; la estructura también mejora lo contrafactual. Matiz posterior: el 86,90 % cae a 49,66 % al intercambiar tonos, así que en Melee se exige estabilidad de la ventaja frente a puerto, perspectiva, escenario y codificación de mandos |
| Explotación | exceso de optimismo +0,03838 [0,02314, 0,06174]; mínimo coste predicho 80/120 frente a mínimo observado 100/120 | M-EXP; `P` se entrena sobre SIM real |
| PÚBLICAS (estado parcial, 13-dic) | SG 0/80; EMA 0/40 en su primera semilla; SVReg y Slow 1/40, pendientes | no se habilita ninguna receta de regularización adicional |
| Actor en imaginación (parcial, 13-dic) | fase: protegido 109/120 frente a 92 de la imitación y 104 sin protección; el intercambio de encoder falla por T25; el actor se especializa en los errores de su predictor; confirmación de 400 episodios pendiente | M-EXP con intercambio de predictor, trazas exógenas y rendimiento físico; sin imaginación libre ni MPC |

### 7.5 Lo que publica Mateo [H]

- Bench oficial (Fox espejo, Dolphin, BF/FD): `faynt` > 3326 (370–0), `phillip:gm` 2549, `hal:MASTER` 2300 — **última instantánea verificada**, generada el 17-nov y capturada el 21-nov; no se ha confirmado el estado actual.
- Yoshi (tabla completa en [01](01_BENCHMARKS_Y_SOTA.md)): `yoshi-rl-1`@1000 48/48 a D0; con `own=1` 42/48, 20/48, 0/48, 0/48 a D = 1/2/4/10. **Referencia prioritaria** `yoshi-rl-2-delay`@125 a D = 2: 51/64 (anti-Yoshi), 59/64 (Phillip Yoshi), 60/64 (Master Fox), receta `--games 64 --lanes 32`, semilla 0 (`M/train/own/eval-rl-d2.sh` [H]). E38 final a D = 12: Platinum 23/32, Master Fox 8/32 (E37 final: Platinum 20/32).
- No hay pesos publicados de ningún Yoshi suyo. El repositorio público puede ir por delante del fork local (Astra informa de HEAD `f7bd941` y de E47 con ciclos entre checkpoints; **no verificado por Fable**, tarea T-F0-18 con STOP-12).

### 7.6 Errores conocidos que F0 arregla

| Error | Dónde | Arreglo |
|---|---|---|
| El supervisor acepta celdas incorrectas; `collect` incluye parciales y reescribe el CSV | `S18/farm_scripts/sweep.py:90-91,147-192` | supervisor nuevo con integridad |
| `own=1` se omite a D = 0 | `sweep.py:29-31` | `delay=0,own=1` en todas las celdas nuevas; F0a mide ambos |
| Espejo a D = 0: un modelo de 96 asientos frente a dos de 48 | `M/train/farm/run.py:78-87` | specs distintas + cinta de aleatoriedad |
| `GraphStep` usa el generador CUDA global | `M/train/farm/faynt.py:72-115` | cinta indexada; tres pruebas de paridad |
| `phillip:gm`/`plat` tratados como 18 f | protocolo P4; `M/train/farm/remote.py` no devuelve la demora (cliente `:61-64`, servidor `:105-110`) | registro de rivales con demora leída del agente |
| Empates contados de dos maneras | `rl_eval.py:55-58` vs `sweep.py:173-183` | score único |
| `LIVE` compartido: `rl.py:435` escribe en el árbol de la granja original | `M/train/farm/rl.py:435` | `MELEE_LLM_LIVE=$G/melee-llm-dwm` |
| El crítico de PPO ve el mando elegido cuyo crédito estima | `M/train/farm/rl.py:152-171,240-246` | pertenece **solo** a F4f; no bloquea el resto |

## 8. Historial

| Versión | Fecha | Cambio |
|---|---|---|
| R1 | 2026-12-12 | borrador inicial `00`–`10` |
| R2 | 2026-12-12 | reescritura tras [REVISION_ASTRA_R1](REVISION_ASTRA_R1.md): canon §6, reordenación de fases, F6 de cinco brazos, sello E1 cerrado, datos del barrido, [11](11_LECCIONES_JEPA_PUSHT.md). Decisiones en [RESPUESTA_FABLE_R1](RESPUESTA_FABLE_R1.md) |
| R3 | 2026-12-13 | enmienda de cierre tras [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md): 17 parches (reservas de `V_b`/D18/E0, aislamiento y `camp.sh`, `L2-Z` puro y `sparse`, `chosen13` exacto, `q-lim`, cinta y `pair_group`, protocolo del banco, subpuertas, manifiestos y entrenamientos explícitos, reglas de `W-cand`/`W*`/`C*`/`C_info`, α familiar 0,05, congelaciones por fase, contratos únicos §6.8, presupuesto, Push-T, alcance de S3/S7/F6-R). Detalle en [CIERRE_FABLE_R2](CIERRE_FABLE_R2.md) |
