# 09 · Riesgos y casuísticas

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y canon como en [00_INDICE](00_INDICE.md) §2, §5 y §6. Probabilidad (P) e impacto (I) en escala B/M/A; son juicios [P] apoyados en la evidencia citada. Los experimentos se nombran por los IDs del canon ([00](00_INDICE.md) §6.7); los STOP son los del registro normativo de [10](10_ROADMAP_AGENTE.md) §1. Toda lectura usa los **cuatro veredictos**, asignados en este orden (equivalencia ±5 pp, superioridad, inferioridad, inconcluso), y las reglas de refutación de [00](00_INDICE.md) §6.4: una hipótesis se refuta por el **límite superior** de un intervalo, nunca por un empate puntual; una hipótesis no superada queda inconclusa salvo que se cumpla su criterio explícito de refutación.

## 1. Matriz de riesgos

### 1.1 Científicos

| ID | Riesgo | P | I | Señal temprana | Respuesta |
|---|---|---|---|---|---|
| R-01 | **El encoder no se rescata**: ninguna representación aprendida conserva el estado rápido | M | M | F1: sondas de animación/fase por debajo del control aleatorio **de la misma arquitectura** | §2.1 |
| R-02 | **Pérdida selectiva de variables rápidas por permanencia temporal** (Push-T PERMANENCIA: +95,77 / +95,23 pp [H]) | **A** | M | buena posición, rango alto y mala fase de animación; M-PERM-obs muestra caída de sonda creciente con la rapidez del campo | residuo estructurado (`H`), cabeza inversa de un frame, reconstrucción, medición factorial; [11](11_LECCIONES_JEPA_PUSHT.md) |
| R-03 | **`S` iguala o gana a `H` y `L2-Z`** | **A** | M (para T2) | F2: `S + latente ≤ S` offline (antecedente −0,63 pp, IC [−1,71, +0,44] [H]) | §2.2 |
| R-04 | **`C*` gana a todo** | **A** | M (para T3) / positivo (para el bot) | F3b: `CQ-full − W-cand` con IC95 > 0 | §2.3 |
| R-05 | **Los oráculos fallan**: ni el presente verdadero ayuda a Faynt congelado | M | A | F3a: `E-matched − A` sin superioridad contra Arena D0 | §2.4 |
| R-06 | Mejor predicción, peor juego | M | M | sondas y R² suben y el score no (Push-T: R² 0,887 con 64/120 frente a 0,859 con 82/120 [H]; Yoshi: error 1,365 → 0,578 y margen ±0,06 [H]) | ninguna métrica offline selecciona; cruce 2×2 de cachés; consumidor `P` |
| R-07 | **Falsa mejora contrafactual** | M | A | banco natural alto y SIM-BANK-v2 cruzado próximo al azar (Push-T: 83,17 % frente a 49,84 % [H]) | suspender cualquier planificación; revisar la interacción estado × acción; el banco es puerta de la familia, no de un brazo |
| R-08 | **Explotación del predictor por el consumidor** | M | A | el consumidor obtiene mejores costes o concordancias previstas y peores resultados físicos (Push-T: +0,03838 [0,02314, 0,06174]; 80/120 frente a 100/120 [H]) | §2.8 |
| R-09 | **Historia predicha incoherente** | M | M | buen presente aislado y mal consumo cerrado; celda verdadero/predicha del cruce cae | cruce 2×2 (F2-5); caché con historia verdadera retrasada como alternativa; registrar *fallback* y su contexto acumulado |
| R-10 | **Degradación por compresión** | M | M | buen R² y pérdida de score (Push-T, código denso: 18/120 frente a 82/120, y la tercera etapa con predictor congelado 0/120; en código estructurado 1.024 → 304 conserva 114/120 frente a 113 tras 15.000 pasos, pero 1.024 → 88 deja un IC que admite pérdidas > 5 pp [H]) | §2.7; la compresión no está en el camino principal |
| R-11 | **Ciclos competitivos** en alumnos y RL | M | M | mejor duelo directo y peor panel (E47 de Mateo según Astra: 41/64 → 9/64 contra el mismo rival; no verificado por Fable) | seleccionar por **panel congelado**; evaluar contra checkpoints anteriores; nunca por un solo duelo |
| R-12 | Los alumnos sobreajustan (como E25) | M | M | pérdida de imitación baja y score baja | parada temprana por partidas del panel fijo; KL hacia Arena |
| R-13 | **Suelo/techo**: contra Arena D0, `A` está en 1/48 a D = 2 y 0/48 desde D = 4 [H]; un brazo que no despega no se distingue de otro | **A** | A | celdas 0/48 en varios brazos | los **tres formatos** de [00](00_INDICE.md) §6.3 siempre por separado; las celdas en el suelo **se conservan** en el estimador confirmatorio |
| R-14 | **Confusión `own` / agrupación en el efecto de un frame**: el 58 % → 6 % del barrido compara D = 0 sin `own=1` y con otra agrupación de cerebros | M | M | F0a: `A0(own=1)` ≠ `A0(own=0)` | F0a mide las seis celdas homogéneas antes de citar «un frame» como tamaño de efecto; toda celda nueva a D = 0 lleva `own=1` |
| R-15 | **neutral2 sin valor con demora y negativo en Yoshi** (Fox D = 1: 0-48-0; Yoshi D = 0: 3/48 frente a 11/48, descriptivo [H]) | A (ya visto) | B | — | `N2` se desarrolla para Fox D = 0; solo dos diagnósticos con demora (F0b, en condiciones homogéneas, y F5-N2 a D = 2 tras STOP-5); sin multidemora y sin Yoshi |
| R-16 | **Desajuste humano → bot**: los mandos futuros humanos reaccionan a estados que el agente retrasado no ve | A | M | error de telemetría en F3 ≫ error offline | SIM-TRAJ como parte esencial (F2-2, etapa 2b); selección con ambos regímenes |
| R-17 | Fuga de información en el camino causal | B | A | G-ORACULOS falla; resultado «demasiado bueno» (`W-cand ≈ E-matched`) | parar; auditar con T-CAUS-02; todo resultado previo se invalida |
| R-18 | Ventaja por información, no por dinámica | M | A | `W* > CM` pero `W* ≈ CQ-full` | §4; `CQ-full` y T-CQ-01 |
| R-19 | **Resultados inconclusos** tras F5/F6 | **A** | M | IC que cruzan los umbrales | §2.9 |
| R-20 | Varias comparaciones inflan falsos positivos | M | A | muchas celdas «prometedoras» a n = 48 | 48 solo criba; presupuesto familiar α = 0,05 repartido (0,025 secuencia fija + 0,025 Holm); T-STAT-09 con nulos parciales y la frontera de no inferioridad |
| R-21 | Tres semillas de entrenamiento no sostienen una receta (potencia ilustrativa ≤ 47 % con σ = 5 pp [I]) | A | M | dispersión entre semillas en F5-2 | F6-1 certifica **checkpoints**; la receta exige F6-R (5–7 semillas, STOP-11) |
| R-22 | Ítems (láseres): el adaptador degrada | M | M | `Ea` inferior a `E-matched` en F3a | estado causal del asignador de ítems; `E-full`/`E-matched` usan el parser verdadero y `Ea` usa I1 con el adaptador común: la diferencia mide el coste |
| R-23 | La pista Yoshi no alcanza a Mateo con el presupuesto inicial | **A** | M | SIM-TRAJ Yoshi escaso; alumnos lejos de 51/64 | tres niveles de afirmación ([01](01_BENCHMARKS_Y_SOTA.md)); pista separada con su propio presupuesto; `N2` no se usa |
| R-24 | **Veredicto tardío de Push-T que contradice una decisión tomada** | M | M | el vigilante detecta un `decision.json` o informe nuevo en las familias de [11](11_LECCIONES_JEPA_PUSHT.md) §5 | protocolo de [11](11_LECCIONES_JEPA_PUSHT.md) §6: enmienda fechada **antes** de la siguiente campaña afectada + STOP; nunca se reinterpreta un resultado ya obtenido |

### 1.2 De arnés, infraestructura y protocolo

| ID | Riesgo | P | I | Señal temprana | Respuesta |
|---|---|---|---|---|---|
| R-30 | La paridad observación ≡ actuación no se consigue | M | M | T-PAR-02 falla en el nivel (ii) | usar la demora de actuación de Mateo para los brazos causales **solo tras** darle su propio contrato de telemetría y sus pruebas; documentar la pérdida de oráculos en línea |
| R-31 | El simulador sombra no es exacto | B | A | `es_mismatch_frames > 0` | revisar cursor, buffers y vistas (no solo el estado nativo); alternativa `save/restore`; si nada, `X` solo offline |
| R-32 | Acoplamiento de RNG entre cerebros con grafo CUDA [H] | A | M | resultados distintos al cambiar el orden de argumentos | **toda comparación emparejada usa `TapeStep` eager con `campaign_seed` común** (`exec_mode = sim-tape`), sin condición de sobrecoste; el grafo queda como backend de rendimiento y su equivalencia (G-GRAFO) es opcional y no bloquea la cinta. El RNG de Phillip se registra aparte |
| R-33 | **Rivales reservados ya contaminados** | M | A | T-F0-07 encuentra `fox_d18_ditto_v4` o `fox_d18_imitation_v3` en registros de desarrollo previos | reclasificar como desarrollo y designar otro Phillip **antes** de F6 (descarga con STOP-12); nunca después de ver resultados |
| R-34 | Se abre por error un conjunto reservado o el sello E1 | B | A | línea inesperada en `access_log.jsonl`; T-RES-01, T-RES-02, T-SEAL-01 | guarda de acceso **previa a la lectura** (`dwm.registry.access.require`) + STOP; si ocurre se declara, el conjunto pasa a desarrollo y se define uno nuevo. El sello E1 no se abre en este ciclo |
| R-34b | **Lectura anticipada por una réplica «histórica»**: las 128 partidas val de R-PAR incluyen 68 de `V_b`; la GRU histórica tiene una cifra a D = 18; E0 contiene 84 partidas del test retirado | M (ya detectado en R2) | A | un test `hist` que recorre R-PAR val, D = 18 o E0 entero | la etiqueta `hist` no concede permiso: réplicas de R-PAR en la pasada única de `V_b` (STOP-B, G-HIST-REP); D = 18 se cita y no se remide antes de STOP-5; E0 solo en su subconjunto permitido; F0 ejecuta únicamente G-HIST-FARM |
| R-35 | **Saturación de RAM por NC61**: R-FOX train+val ocupa 12,08 GB en float32 frente a 15 GB de WSL [H] | **A** | A | `MemAvailable` < 2 GB al cargar | memmap, lectura por bloques, ventanas bajo demanda; nunca un tensor NC61 residente completo ([08](08_INFRA_Y_COMPUTO.md)) |
| R-36 | Disco: SIM-TRAJ (≥ 6,14 GB sin comprimir por campaña antes de inputs crudos, `chosen13`, máscaras y metadatos) y logits de DAgger | M | M | `C:` < 15 GB; proyección de las primeras 24 partidas | fragmentos, presupuesto proyectado con las primeras 24 partidas, ≥ 20 GB libres antes de lanzar; recomputar logits del maestro por bloques; no se borra evidencia automáticamente |
| R-37 | El barrido en curso se rompe por nuestras acciones | B | A | — | árbol `G/melee-llm-dwm`, T-ISO-01, STOP-0; `collect` del barrido no se ejecuta |
| R-38 | **Infrapresupuesto de calendario**: las tareas enumeradas suman 90,75 días-agente más relecturas (47 en R1, 83,75 en R2) [H] | **A** | M | F0 no cabe en la primera semana | calendario de 8–11 semanas como hipótesis, por pistas paralelas con dependencias explícitas ([10](10_ROADMAP_AGENTE.md) §8); la Campaña 1 es el primer compromiso; lo demás se decide en STOP-C |
| R-39 | Duración real de partida (≈ 23.694 frames, no 10.000 [H]) duplica las horas de granja | A | M | perfilado de F0 | presupuestos por enfrentamiento y duración observada |
| R-40 | **Timeout de 25 min de `fast`** en el bench (`scheduler.py:51` [H]): a 16,4 f/s una partida completa necesita ≈ 29 min | A | A (para B1) | más cortes externos en el candidato | §2.5; piloto de compatibilidad; separar resultado interno del juego y **censura externa**; timeout local 40–45 min solo para medir |
| R-41 | **Efecto de la duración**: un brazo que alarga partidas sufre más *timeouts* o cortes | M | M | curva de *timeouts* por brazo | informar por tipo de terminación; los cortes externos van al registro de intentos y a sensibilidad, nunca se excluyen a favor |
| R-42 | **Deriva del repositorio público de Mateo** (HEAD `f7bd941` y E47 informados por Astra; no verificados) | M | M | diferencias al actualizar | el plan queda fijado a `b35e35e`; actualizar es una tarea explícita con STOP-12 y reejecución de G-HIST-FARM |
| R-43 | **Mateo cambia el bench** o no ejecuta entrantes | M | M | commits en `docs/bench.md`, `entrants.py` | §2.10 |
| R-44 | Dolphin difiere de SIM | M | A | diferencia de efectos fuera del margen | §2.5 |
| R-45 | La latencia excede el presupuesto de tiempo real | M | B (bench) / A (netplay) | T-LAT-01 > 10 ms p99 | §2.7 |
| R-46 | El arreglo del crítico de PPO es irrelevante o empeora | M | B | `R-fix ≈ R-orig` | ablación de F4f; no bloquea nada más |
| R-47 | Licencias (CC BY-NC en lejepa, ijepa, jepa-wms) | B | M | — | solo el módulo MIT de le-wm ya copiado |
| R-48 | Dependencia de LLM o de la API de Anthropic por descuido | B | A | T-ENV-01 | el supervisor aborta si detecta la variable (sin imprimirla) o un SDK |

## 2. Casuísticas con respuesta escrita de antemano

### 2.1 El encoder no se rescata (R-01, R-02)

1. Comprobar la réplica histórica (T-MODEL-08) cuando exista: se ejecuta dentro de la pasada única de `V_b` (STOP-B), no en F1. Si no reproduce, no se declara incorrecto el evaluador sin reconstruir la prueba original.
2. Remedir el control aleatorio **de cada arquitectura nueva** (el 96,78 % es de la anterior).
3. Si solo conservan el estado rápido las variantes con vía estructurada o reconstrucción: se escribe «el objetivo JEPA puro no conserva el estado rápido en este dominio». **`L2-Z` llega siempre a F6-1** (H2z puede quedar sin demostrar; ese es su papel) y llega a F3b **cuando sea `W-cand`**.
4. `L0` va a F3b de todos modos (control histórico barato).
5. No se abre una búsqueda de hiperparámetros: una familia base y, como máximo, **un** brazo adicional por veredicto favorable de Push-T ([11](11_LECCIONES_JEPA_PUSHT.md) §5).
6. `S`, `S-geo`, los oráculos y las políticas directas **no dependen** de este resultado.

### 2.2 `S` iguala o gana a `H` y `L2-Z` (R-03)

Es el desenlace más probable con la evidencia de hoy.

| Evidencia en F6-1 | Veredicto | Qué se afirma |
|---|---|---|
| `H − S` con límite inferior > 0 (Holm) | superioridad (H2) | T2 apoyada: el residuo aprendido aporta (si además el IC cae dentro de ±5 pp: «aporta de forma detectable, por debajo del umbral de relevancia») |
| `L2-Z − S` con límite inferior > −5 pp (Holm) | no inferioridad (H2z) | sustitución dentro del margen admitido, nada más |
| IC de `H − S` y de `L2-Z − S` dentro de ±5 pp, sin H2 | equivalencia | el latente no aporta ni resta en este montaje |
| límites superiores de `H − S` y `L2-Z − S` < +5 pp, sin H2 ni superioridad de H2z | **T2 refutada en este montaje** | se descarta una ventaja latente de al menos 5 pp |
| `S − H` o `S − L2-Z` con IC95 > 0 | inferioridad del latente | la solución estructurada es superior |
| IC amplio que cruza 0 | inconcluso | §2.9 |

Qué sobrevive: `S − A` apoya de forma **exploratoria** la predicción estructurada; el contraste confirmatorio de T1 sigue siendo `W* − A` (H1). T2 se evalúa en su familia aunque falle H1. Si además `H − H-RND` no muestra superioridad (H2b, solo si se firmó), la especificidad del objetivo JEPA queda **sin demostrar**. En desarrollo (F3b) este desenlace no detiene nada: `H` y `L2-Z` llegan a F6-1 por diseño, no por mérito. Vías que quedan para el latente, cada una con su propio prerregistro: información ausente de la fila (hitboxes/ECB), más personajes, o el latente como entrada del consumidor `P`.

### 2.3 `C*` gana (R-04)

- **Dos objetivos distintos.** El campeón competitivo (F5, pistas) puede ser `C*` o `R`; la confirmación científica (F6-1) **conserva** `A, S, H, L2-Z, C*` (y `C_info` si difiere de `C*`) pase lo que pase. Elegir el campeón nunca elimina un brazo científico.
- Lectura de T3: `C* − W*` con límite inferior > 0, o límite superior de `W* − C*` < +5 pp ⇒ **T3 refutada en este montaje**. Si `C*` gana solo a `D_TRAIN` y `W*` gana a D = 18 (H4), T3 se apoya en su forma de extrapolación y se dice exactamente eso.
- Control de justicia antes de concluir en cualquier sentido: **`C_info`** (el mejor de `CQ-full` y `CQ-full-DAG`) presente como sexto brazo **obligatorio** cuando difiere de `C*`, con H3 exigiendo superioridad también frente a él; T-CQ-01 en verde y `budget.json` por módulo.
- Combinación: `P` frente a `CQ-full-DAG` a igual presupuesto. Si `P` es superior, el WM aporta **como entrada** aunque pierda como reconstrucción para Faynt congelado.

### 2.4 Los oráculos fallan (R-05)

Condición previa: G-ORACULOS y G-SOMBRA en verde y T-PAR-10 (cada oráculo coincide con su referencia). Formato: Arena D0, donde `A0` ≈ 58 % y `A` ≈ 2 % a D = 2 [H].

| Subcaso en F3a | Lectura | Acción |
|---|---|---|
| hueco `A0 − A` sin límite inferior ≥ 10 pp | el formato no deja un hueco estable | el mecanismo se declara **inconcluso para este formato**; R(D) no se interpreta; F3b conserva estrés y duelo |
| `E-matched − A` sin superioridad (límite superior < +10 pp) con hueco estable | **el problema no es conocer el presente**: arranque, caché de Faynt o el propio formato | no se entrena más dinámica para Faynt congelado; cruce 2×2 de cachés sobre trazas; se sigue con políticas directas y `P` |
| `E-matched ≫ A` y `Ea` claramente inferior | el adaptador destruye información | arreglar ítems, porcentaje, OTHER; repetir F3a |
| `E-matched ≫ A` y `Xp ≈ A` | **no** implica que q sea el cuello. Candidatos, en este orden de comprobación: adaptador, historia sintética de la caché, selección de acción, hipótesis del rival | cruce 2×2; ampliación F3a-amp según su regla; F3a-q (`Xq` frente a `Xp`) decide la prioridad de q |
| `Xp ≈ Xz` | no identifica por sí solo si Faynt usa el mando supuesto del rival (ambas hipótesis pueden fallar igual, o el formato saturar) | se anota; F3a-q y cruce de cachés; consumidor adaptado `P` |
| `E-matched ≈ A` por techo o suelo en los tres formatos | la demora no es medible ahí | revisar el formato; no es un resultado sobre la tesis (contradiría §7.2) |

`Xp − Ea` y `W-cand − Xp` son contrastes **diagnósticos** (mezclan información, hipótesis rival, adaptación y distribución de trayectorias): no cierran ni abren líneas por sí solos.

### 2.5 Dolphin difiere de SIM (R-44, R-40)

1. Paridad de entradas (T-PAR-04) con la misma cinta. Diferencias conocidas [H]: sin ECB ni bandera de powershield en SIM; `hitstun_frames_left` vale 0 fuera de hitstun; gatillos analógicos del runner antiguo (E30). El bot de Dolphin usa `seed`, no `pseed`: hace falta la traducción verificable.
2. Variar la semilla de política y comprobar la tasa de trayectorias repetidas (antecedente: 29 partidas → 15 trayectorias [H]).
3. Concordancia = **diferencia de efectos** `(S_T − S_A)_SIM − (S_T − S_A)_Dolphin` con margen de equivalencia prerregistrado de ±10 pp y su potencia. Con 16–24 partidas por brazo solo se detectan problemas gruesos: en ese caso la evidencia Dolphin se rotula **exploratoria**. Un IC que contiene 0 no demuestra concordancia.
4. Si la discrepancia persiste con potencia suficiente, **Dolphin manda** para toda afirmación pública.
5. Cortes externos (límite de 25 min): se informan aparte del resultado interno; nunca se descartan a favor del candidato.

### 2.6 Phillip satura (R-13)

- Los tres formatos **no se sustituyen** entre sí, ni en desarrollo ni en confirmación. Si un rival reservado satura en F6-1, sus celdas permanecen y la saturación se informa como diagnóstico; el contraste queda, si procede, **inconcluso** para ese rival.
- En desarrollo, por arriba (`A` > 0,90 contra `plat`) o por abajo (< 0,10): se añade un rival de desarrollo, anotándolo antes de jugar; no se retira el saturado.
- `gm` y `plat` tienen 21 frames (a verificar con el *handshake*): la igualdad estricta de demora con ellos exige D = 21 (extensión opcional).

### 2.7 La latencia excede (R-45, R-10)

Orden: (1) medir qué parte corresponde a encoder, dinámica, adaptador y política (el umbral de 10 ms p99 es de **predictor + adaptador**; la política se mide aparte); (2) eliminar pasos redundantes, conversiones y transferencias a CPU; (3) encoder incremental solo si T-LAT-02 demuestra equivalencia; (4) dinámica en CPU con 2 hilos y TorchScript; (5) aceptar que el agente de tiempo real es `C*` y dejar el WM para contextos sin plazo. **Compresión** ([11](11_LECCIONES_JEPA_PUSHT.md) §5): la compresión de la dinámica puede destruir control incluso cuando las sondas apenas cambian. En el código **denso**, la tercera etapa con predictor congelado fracasa (0/120). En el código **estructurado**, 1.024 → 304 conserva el rendimiento tras 15.000 pasos, aunque comenzar con una dinámica mayor no supera el contraste principal; las reducciones más agresivas requieren comprobar por separado el margen de conservación. `DYN-G1-c` sigue **fuera del camino principal** y solo se ensaya después de disponer de un predictor útil en juego y de detectar un problema **medido** de latencia. Ningún resultado de la curva ni de Yoshi depende de la latencia; `NO_EVALUABLE` bloquea una afirmación de tiempo real, no las partidas de SIM.

### 2.8 Explotación (R-08, R-11)

- **Del rival** (ventaja no transitiva): la afirmación exige efecto en ≥ 2 formatos y ≥ 2 rivales, uno reservado; informe por tipo de terminación; ningún rival de evaluación en el entrenamiento; selección de checkpoints por panel congelado que incluye versiones anteriores.
- **Del predictor por el consumidor** (afecta a `P`, DAgger con predictor en el bucle, PPO sobre predicciones y cualquier planificación futura): vigilar `cmd_agree_d0` es insuficiente. Se ejecuta **M-EXP** (F4e), que incorpora obligatoriamente: tres réplicas independientes de predictor y consumidor entrenadas y congeladas **antes** del intercambio, intercambio de predictor sin reajustar, trazas propias y exógenas (`A`, `CQ-full`), comparación con presente verdadero y **evaluación del rendimiento físico**. Un incremento del optimismo se interpreta junto con el coste físico y los resultados cerrados (en Push-T el actor aumentó el optimismo y también mejoró el coste real: el criterio de explotación perjudicial no se cumplió). Señal de explotación: caída específica al cambiar de predictor que no aparece con presente verdadero ni en trayectorias exógenas. Respuesta: `P` se entrena sobre SIM real (DAgger), no en imaginación libre; reentrenamiento sobre errores verificados; *fallback* a `s_F` gobernado por incertidumbre y registrado.
- La cola `Q_F` ya está comprometida: las intervenciones sobre ella diagnostican la dinámica; una búsqueda desplegable solo puede variar mandos desde `F+D+1`.

### 2.9 Resultados inconclusos (R-19)

- Se clasifica **inconcluso**: nunca «sin efecto» sin equivalencia, nunca «mejora» sin IC.
- El tamaño de F6-1 se fija **antes** de la campaña con la varianza y las correlaciones medidas en desarrollo (simulación de potencia del diseño definitivo). Si el prerregistro incluye una reestimación o un diseño secuencial, su regla queda escrita antes de observar resultados; no hay ampliaciones decididas a la vista del score.
- Agotados los límites prerregistrados, el **informe inconcluso con recomendación de potencia es un desenlace válido** del ciclo. Un inconcluso con IC estrecho acota el efecto.

### 2.10 Mateo cambia el bench (R-43, R-42)

| Cambio | Respuesta |
|---|---|
| Nueva revisión de `melee-llm` o del simulador | tarea explícita (STOP-12), reejecución de G-HIST-FARM y de las paridades |
| Publica pesos de sus Yoshi | se activa el nivel «victoria directa» |
| Publica nuevos puntos (E45, E47…) | se actualiza la tabla de [01](01_BENCHMARKS_Y_SOTA.md) **antes** de congelar; los umbrales solo pueden endurecerse |
| Cambia reglas del bench | la pista oficial se redefine; la curva D0–18 (nuestra) no cambia |
| No ejecuta entrantes externos | la pista oficial queda en *overlay* local y se dice |
| Añade un predictor del presente a su granja | la comparación pasa a incluir su implementación, con su protocolo |

## 3. Árbol de decisión

Ninguna rama anterior a STOP-5 usa resultados a D ∈ {3, 8, 18}.

```text
F0  ¿G-ARNES, G-RNG, G-SUPERVISOR, G-ESTADISTICA en verde?
├─ no ──> arreglar arnés (R-30, R-32); nada más avanza
└─ sí
   F0a  ¿cuánto cuesta un frame con own y agrupación homogéneos?
   ├─ A0(own=1) ≈ A0(own=0) y D1 ≪ D0 ──> efecto de un frame confirmado; seguir
   ├─ own explica parte del salto ───────> corregir la cifra citada; seguir (la dirección no cambia)
   └─ no hay caída a D1/D2 ──────────────> contradice el barrido: auditar arnés antes de seguir
   STOP-A ──> en paralelo, sin esperar a F1:
   ┌─ F3a (oráculos, Arena D0) ─────────────┬─ F4a (C0, CD2) ───────────┬─ F2-1 (S, S-geo) + SIM-TRAJ ─┐
   │ E-matched − A superior?                │ CD2 − A superior?         │ S supera a persistencia     │
   │ ├─ no ──> §2.4 fila 1: sin dinámica    │ ├─ sí ──> CM, CQ-pad,     │ en D_TRAIN?                 │
   │ │        para Faynt congelado; P y C   │ │        CQ-full, DAgger  │ ├─ sí ──> candidato S       │
   │ └─ sí ──> ¿Ea, Xp?  (§2.4)             │ └─ no ──> revisar datos y │ └─ no ──> revisar datos y   │
   │                                        │          alineación       │          alineación (hist)  │
   └────────────────────────────────────────┴───────────────────────────┴─────────────────────────────┘
   F1/F2 resto: encoders, H, L2-Z, H-RND, H-SUP, q-lim, cruce de cachés, SIM-BANK-v2
   T-F2-09a  W-cand por regla determinista, registrado por sha ANTES de leer V_b
   ├─ H o L2-Z pasan banco ──> gana el que pasa; después mayor acierto en el banco; después menor divergencia con Faynt; empates a favor de H
   ├─ ninguno pasa el banco ──> W-cand = H como diagnóstico (si es técnicamente válido); anotar §2.1
   └─ ambos incumplen causalidad o integridad ──> STOP-B bloqueado
   STOP-B ──> pasada única conjunta de V_b (tablas de cierre + réplicas históricas de R-PAR; no cambia la elección)
   F3a analizado ──> STOP-Ca (lectura de F3a: ¿hueco A0 − A estable?, ¿ampliación?, ¿arreglar adaptador?) ──> F3b
   F3b (fin de la Campaña 1; STOP-C; W* = W-cand)
   ├─ W-cand y S superiores a A ──────────────> F4b–e completos; hacia STOP-5
   ├─ solo S superior a A ────────────────────> igual; T2 en riesgo (§2.2); F4d (P) con S
   ├─ ninguno superior a A, CQ-full/CD sí ────> F4d: ¿P superior a CQ-full-DAG?; T1 en riesgo
   ├─ nadie superior a A ─────────────────────> revisar §2.4 y el formato; decidir en STOP-C si se reduce el ciclo
   └─ inconcluso ─────────────────────────────> ampliar solo según regla previa (F3b-amp); cambiar W* exige F3b-alt; STOP-C
   STOP-5  frozen write → frozen verify → G-CONGELACION → apertura; C* y C_info por regla determinista; se abren D_HELD
   F5-1 (D 3, 8, 18; rivales de desarrollo) · F5-2 (3 semillas) · F5-3 (curva vs gm) · pistas N2, Y, Dolphin
   STOP-10  prerregistro firmado (cinco o seis brazos; H2b dentro o fuera); se abren rivales reservados y bloques 40000+
   F6-1 ──> veredicto por contraste (tabla siguiente) ──> cierre registrado ──> F6-C (curva vs ditto, obligatoria) ──> F6-R si procede (STOP-11)
```

| Desenlace en F6-1 | T1 | T2 | T3 | Siguiente paso |
|---|---|---|---|---|
| H1, H3, H4, H5 y H2 (o H2z) cumplidas | apoyada | apoyada | apoyada | F6-C; F6-R para la estabilidad de `W* − C*` entre semillas |
| H1 sí; H2 y H2z en equivalencia o refutadas; H3 sí con `W* = H` | apoyada | no apoyada / refutada | apoyada para la dinámica, no para el latente | informar «imaginar gana; el latente no aporta». F6-R mantiene la receta prerregistrada `W*` frente a `C*`; confirmar `S` exigiría otra receta y presupuesto |
| H1 sí; H3 falla con límite superior < +5 pp o `C* − W*` > 0 | apoyada | según H2 | **refutada en este montaje** | campeón competitivo = `C*`/`R`; informar; `P` como vía abierta |
| H1 sí; H3 sí; H4 falla | apoyada | según H2 | apoyada solo en `D_TRAIN`; extrapolación no demostrada | informar el alcance exacto; curva F6-C descriptiva |
| H1 falla con límite superior de `W* − A` < +10 pp | **refutada en este montaje** | **se evalúa en su familia independiente** aunque falle H1 | no evaluable (la secuencia fija se detiene; H3–H5 descriptivos) | informe negativo con intervalos |
| Algún contraste inconcluso | — | — | — | §2.9; informe inconcluso válido |
| `W*` resulta inferior a `S` y `S` supera a `A` | `S − A` apoya **exploratoriamente** la predicción estructurada; el contraste confirmatorio de T1 sigue siendo `W* − A` | refutada (si se cumple su criterio) | se evalúa con `W*`, el contraste prerregistrado | nuevo prerregistro si se quiere confirmar con `S` |

Las dos curvas completas D0–18 (F5-3 y F6-C) se publican **también** si el resultado principal es negativo.

## 4. Qué puede fallar aunque todo «salga bien»

- **Ventaja del WM debida a la información y no a la dinámica**: `W* > CM` no basta; se exige el contraste con el mejor control directo con información equivalente (`CQ-full`/`CQ-full-DAG`), T-CQ-01 en verde y una **auditoría del inventario de entrada** de cada brazo de F6-1 (campos, longitud de historia, máscaras) firmada en el prerregistro.
- **Generalización aparente por suelo**: si todos los brazos están cerca de 0 a D = 18, «mantiene ventaja» no significa nada; H4 se interpreta junto a las celdas reservadas y las curvas disponibles. R(D) requiere una referencia `A0` comparable, que F6-1 no incluye.
- **Ventaja de `S`/`W*` por haber visto al rival de desarrollo en SIM-TRAJ**: lo descartan los rivales reservados.
- **Identidad a D = 0 mal entendida**: solo comparten identidad con `A0` los brazos con los mismos pesos, `own` y consumidor, sin `N2`; el bench oficial a D = 0 no mide la contribución del WM.
- **Ganar a Mateo en el protocolo y no en la realidad**: sin sus pesos solo caben «réplica competitiva» y «superación de la referencia publicada»; el criterio `≥ 51/64` con Wilson inferior > 0,65 es réplica, no superioridad.
- **Checkpoints, no receta**: F6-1 con un checkpoint por brazo no autoriza afirmaciones sobre el método; F6-R solo certifica la estabilidad de `W* − C*` a D12 y D18, no H1, H2 ni la totalidad de S1–S4.
- **Banco resuelto por una convención frágil**: en Push-T el 86,90 % del banco cruzado cae a 49,66 % al intercambiar tonos. En Melee se comprueba la estabilidad de la ventaja frente a cambios de puerto, perspectiva, escenario, codificación equivalente de mandos y distribución de rivales, separando siempre recuperación de información y control funcional.
- **Métricas offline excelentes**: sondas, R², rango, NLL e inversa diagnostican; nunca seleccionan ([11](11_LECCIONES_JEPA_PUSHT.md)).
- **Decisiones tomadas con Push-T desactualizado**: toda decisión que cite un veredicto de Push-T lleva la fecha de lectura; si cambia, R-24.
