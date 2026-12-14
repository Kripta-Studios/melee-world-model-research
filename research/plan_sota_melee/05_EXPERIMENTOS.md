# 05 · Programa de experimentos F0–F6

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y **canon** (brazos, demoras, rivales, hipótesis, semillas, reservas, fases) en [00_INDICE](00_INDICE.md) §2 y §5–§6, y valores únicos en [00](00_INDICE.md) §6.8; este documento no los redefine, los usa. Arquitecturas en [02](02_ARQUITECTURAS.md); datos, SIM-TRAJ y SIM-BANK-v2 en [03](03_DATOS.md); protocolo de partidas y estadística en [06](06_EVALUACION_Y_ESTADISTICA.md); tests en [07](07_TESTS.md); STOP en [10](10_ROADMAP_AGENTE.md) §1; lecciones de Push-T en [11](11_LECCIONES_JEPA_PUSHT.md).

Reglas comunes a todo experimento con partidas:

1. Umbrales y celdas son [P] y se congelan en `DWM/experiments/<id>/PREREG.md` (+ `prereg.json`, `PREREG.sha256`, `contract.json`) **antes** de jugar; los genera y sella `camp.sh --prepare` ([10](10_ROADMAP_AGENTE.md) §0.1).
2. Toda celda de inferencia es B48 con `--lanes == --games`, o B96p (las dos orientaciones de puerto); la **recogida** de SIM-TRAJ usa su propio modo SIMTRAJ24/12; `own=1` **también a D = 0**; specs textualmente distintas en espejos; **cinta de aleatoriedad (`TapeStep`) en toda comparación emparejada** ([06](06_EVALUACION_Y_ESTADISTICA.md) §2).
3. Todos los brazos de un experimento juegan **los mismos bloques de semillas** contra el mismo rival (emparejamiento).
4. Los tres formatos de rival ([00](00_INDICE.md) §6.3) se informan siempre por separado: **estrés** (`faynt:10M-Arena/FOX`, D0), **duelo a igual demora** (`faynt:10M-Base,delay=D,own=1/FOX`), **rival fijo con demora natural** (`phillip:plat/FOX`; `phillip:gm/FOX` solo para la curva).
5. Ningún informe, curva de entrenamiento ni evaluación periódica anterior a STOP-5 contiene D ∈ {3, 8, 18}, y ninguna tarea anterior a STOP-B lee `V_b`. Las pruebas sintéticas de longitud 18 (formas, cursores, colas) sí se permiten. La etiqueta `hist` no concede permiso de lectura.
6. 48 partidas por celda **criban**: promocionan o dejan «inconcluso»; nunca refutan (salvo los contrastes deterministas de paridad).
7. Costes: **23.694 frames/partida** en Fox [H] (`W/research/fox_neutral2/confirm192/README.md`) y 393 f/s (un proceso [H]) o 700 f/s (tres procesos [P], por validar en F0-D): 1.000 partidas ≈ 16,7 h o 9,4 h. Las GPU-h de entrenamiento no se presuponen: cada receta mide posiciones/s, VRAM y RSS en sus primeros 200 pasos y con eso fija su presupuesto.

## 0. Mapa y dependencias

```text
F0-A arreglos ─> F0-B paridades/arnés ─> F0-D perfilado ─> F0-C (F0a, F0b, F0c) ─> STOP-A
                                                                                      │
        ┌──────────────────────────────┬──────────────────────────────┬───────────────┤
        ▼                              ▼                              ▼               ▼
   F3a mecanismo                  F4a C0, CD2                  F2-1 S, S-geo     F1 representación
   (oráculos, Xp, Xz)             F4b-min (CD12, CQ-full)      F2-2 SIM-TRAJ     (réplica, M-PERM-obs,
        │                              │                       F2-3…F2-8          encoders, gimnasio)
        │                              │                              │               │
        │                              │                              └── STOP-B ─────┘  (W-cand, S congelados; lectura de V_b)
        └──────────────┬───────────────┴──────────────────────────────┘
                       ▼
                 F3b comparación cerrada ─> STOP-C (fin de Campaña 1: 3.072 partidas) ─> árbol de decisión
                       ▼
        F4b–f (CM, CQ-pad, DAgger, P, M-EXP, RL tras STOP-4) ─> congelar ─> STOP-5
                       ▼
        F5-1 D reservadas · F5-2 estabilidad · F5-3 curva vs gm · F5-4 Dolphin · F5-N2 · F5-Y
                       ▼
        STOP-10 ─> F6-1 confirmación ─> F6-2 · F6-C curva vs ditto · F6-R (STOP-11)
```

F3a, F4a y F2-1 arrancan en cuanto pasa STOP-A, **sin esperar a F1**. Entre F3a y F3b está **STOP-Ca** (lectura de F3a); la extensión **F3a-q** (`Xq` frente a `Xp`) se juega cuando existe `q-lim`. **Regla de dependencia con Push-T** ([11](11_LECCIONES_JEPA_PUSHT.md) §5): F0, `S`, `CQ-*`, SIM-TRAJ, SIM-BANK-v2 y F3a/F3b empiezan sin esperar ningún veredicto adicional; las extensiones de compresión, imaginación libre, regularización alternativa (brazo SG/EMA/SVReg) y automatización temporal solo se habilitan con una actualización fechada del registro de evidencia de [11](11_LECCIONES_JEPA_PUSHT.md) antes de iniciar la familia correspondiente.

### Controles que pueden refutar la tesis

| Si ocurre (con el tamaño y el criterio de [00](00_INDICE.md) §6.4)… | …queda refutado en este montaje | Dónde se mide |
|---|---|---|
| límite superior del IC95 de `W* − A` < +10 pp | T1: predecir el presente recupera juego | F6-1 (H1); indicios en F3a/F3b |
| límites superiores de `H − S` y de `L2-Z − S` < +5 pp, sin que se cumpla H2 ni la superioridad de H2z | T2: el latente aprendido aporta (se evalúa en su familia aunque falle H1) | F6-1 (H2, H2z); indicios en F2, F3b |
| `H − H-RND` sin superioridad | **no refuta**: deja la especificidad del objetivo JEPA **sin demostrar** (la aportación podría venir de «más dimensiones») | F2-3, F6-2 (H2b, solo si se firmó) |
| `C* − W*` con IC95 > 0, o límite superior de `W* − C*` < +5 pp | T3: imaginar generaliza mejor que adaptar | F6-1 (H3–H5) |
| `CQ-full` iguala al WM cuando recibe los mismos campos | con información igualada **no se demuestra una ventaja adicional** del WM | F3b, F5-1, F6-1 |
| ventaja solo contra rivales de desarrollo | «generaliza a rivales no vistos» | F6-1 (H5) |
| mejores métricas offline sin mejor juego | «mejor predicción ⇒ mejor juego» | F2 frente a F3b |

Un empate puntual nunca refuta; se necesita el límite del intervalo ([06](06_EVALUACION_Y_ESTADISTICA.md) §5.5).

---

## F0 · Arreglos, arnés y calibración

### F0-A · Arreglos y supervisor

- **Qué**: arreglos de [04](04_IMPLEMENTACION.md) (aislamiento `MELEE_LLM_LIVE=$G/melee-llm-dwm`, parseo estricto de specs, `own=1` a D0, specs de espejo distintas, score único, registro de rivales con demora leída del agente, supervisor con integridad, esquema de filas DWM). **El arreglo del crítico de PPO no está aquí**: es dependencia exclusiva de F4f.
- **Puerta**: G-SUPERVISOR, G-ESTADISTICA y los tests de aislamiento y specs de G-ARNES-BASE ([07](07_TESTS.md) §14) en verde; **G-HIST-FARM**: T-REG-01 reproduce 11/48 y margen −1,3125, T-REG-04 compara el árbol base con el parcheado (≈ 30 min de granja; STOP-0 si el barrido sigue vivo). Es la única réplica histórica que se ejecuta en F0.
- **Coste**: 3–4 días de agente.

### F0-B · Paridades del arnés

| Bloque | Hipótesis | Criterio (determinista; no usa IC) |
|---|---|---|
| D0 | a D = 0 todo brazo con los mismos pesos, mismo `own`, mismo consumidor y sin `N2` reproduce a `faynt:…,delay=0,own=1` | mandos idénticos sobre una traza de referencia fija con hash registrado; se separan «diferencia de mando leído» y «diferencia de acción elegida» |
| Obs ↔ act | `A` con demora de observación ≡ cola de actuación de Mateo | dos pruebas: (1) entradas y logits iguales con política determinista; (2) mandos **exactamente** iguales con cinta de aleatoriedad idéntica (`TapeStep`). D ∈ {1, 2, 6, 12} en juego; longitud 18 solo sintética. La equivalencia del backend con grafo es una comprobación **aparte y opcional** (G-GRAFO): no bloquea, porque toda comparación emparejada usa la cinta |
| Oráculos | `E-full` ≡ su referencia `A0` desde el primer frame válido; `E-matched` ≡ un `A0` con el mismo calentamiento neutral impuesto | mandos idénticos (T-PAR-10); `Ea` = `E-matched` + adaptador |
| Sombra | `Es` reproduce el estado verdadero con los mandos reales | `es_mismatch_frames == 0`; estado nativo **y** observación canónica, cursor, máscaras, cruce de la frontera 1024, carriles terminados |
| Causalidad | los brazos causales no dependen de lo privilegiado | perturbar el canal privilegiado no cambia sus salidas; **control positivo sintético**: una perturbación de efecto conocido sobre un campo y una política centinela sensible a ese campo sí cambian la salida del oráculo |
| *Checker* | las comparaciones realmente ocurren | `compared == expected_active_seat_frames`, `compared > 0`, `unexpected_differences == 0`, validado **antes** de `own` y de la reconstrucción del presente |
| RNG | activar telemetría, q u observadores no altera la aleatoriedad del rival; permutar carriles y deshacerlo conserva las decisiones | T-RNG-03, T-RNG-04 |

- **Puerta**: todos en verde, primero con *fixtures* (rival determinista de prueba) y repetidos al integrar cada brazo nuevo.
- **Criterio de parada**: si la paridad obs ↔ act (prueba 2) no se consigue en 3 días, los brazos causales se implementan sobre la cola de actuación de Mateo, que entonces necesita su propio contrato de telemetría y sus pruebas ([09](09_RIESGOS_Y_CASUISTICAS.md)); los oráculos se limitan a trazas grabadas.
- **Coste**: < 1 h de granja; 7–9 días de agente (arnés, oráculos, sombra, cinta).

### F0-D · Perfilado (antes de F0-C)

- **Humo** (`F0-smoke`): 8 partidas (`--games 8 --lanes 8`, semillas 20008–20015; las 20000–20003 ya las usó el humo del barrido) por brazo disponible: solo comprueba que arranca y mide f/s instantáneos.
- **Perfil** (`F0-profile`): **un B48 común** (semillas 20144–20191) jugado por siete configuraciones, con un solo proceso: `A`, `E-full`, `E-matched`, `Es` y `Xp` a D = 12 contra Arena D0; `A` a D = 6 contra Base D6; y `A` a D = 12 contra `phillip:plat` (perfil con Phillip, antes de F0c). 336 partidas: frames/partida reales, f/s, `shadow_ms`, RSS máximo y VRAM por proceso. Mil frames no predicen la duración de una partida de varios minutos.
- **Salida**: `JOBS`, presupuesto de RAM (RSS máximo × procesos + 2 GB) y corrección de todos los costes de este documento. El modo de ejecución no se decide aquí: es `sim-tape` en toda campaña emparejada. Coste: ≈ 6–10 h de granja (STOP-0 si el barrido vive).

### F0-C · Calibración: primera medición científica

Semillas 20048–20143. Depende de F0-A, F0-B (brazos `A`, `A0`), F0-D, supervisor y esquema de filas. F0a y F0b comparten bloque, `pair_group = F0ab` y `campaign_seed`, y se analizan **conjuntamente** por `pair_group` (tienen `exp_id` distinto).

| ID | Pregunta | Celdas | Partidas |
|---|---|---|---:|
| **F0a** | ¿cuánto cuesta **un** frame, aislado de `own` y de la agrupación? | Fox control × D ∈ {0, 1, 2} × `own` ∈ {0, 1} contra `faynt:10M-Arena/FOX` (D0), bloque 20048–20095 | 288 |
| **F0b** | ¿neutral2 aporta algo con demora bajo configuración homogénea? | Fox neutral2 × D ∈ {0, 1, 2}, `own=1`, mismo rival y **mismo bloque** que F0a (emparejado con sus celdas `own=1`) | 144 |
| **F0c** | ¿qué hueco deja un rival con demora natural? | `A` × D ∈ {0, 2, 6, 12} contra `phillip:plat/FOX`, bloque 20096–20143 | 192 |

- **Por qué F0a**: el barrido en curso da 28-20-0 a D0 y 3-45-0 a D1 ([00](00_INDICE.md) §7.2), pero a D0 omite `own=1` y agrupa los dos Fox en un solo cerebro. F0a repite las tres demoras con `own` cruzado, lotes de 48 asientos por modelo y cinta de aleatoriedad. Estimandos: `S(1) − S(0)` y `S(2) − S(0)` con `own=1` (coste de la demora), y `S(D, own=1) − S(D, own=0)` (efecto de `own`), emparejados.
- **F0c**: contraste **primario** de calibración: `S_A(0) − S_A(12) > 0` (unilateral, α = 0,05); D = 2 y 6 son descriptivas. **D = 18 no se juega** (reservada).
- **Lecturas**:

| Resultado | Decisión |
|---|---|
| F0a reproduce una caída ≥ 30 pp de D0 a D1 con `own=1` | el efecto de un frame es real; el formato de estrés tiene hueco ⇒ F3a tal cual |
| la caída desaparece con `own=1` a D0 homogéneo | el salto de hoy era artefacto de `own`/agrupación ⇒ revisar el arnés y recalcular el hueco antes de F3a |
| F0b: neutral2 ≤ control a D ≥ 1 (hoy 0/48 frente a 3/48 a D1) | `N2` queda como pista exclusiva de D0 (canon); se cierra |
| F0c: `A` contra `plat` en [0,15, 0,85] a D ∈ {6, 12} | `plat` sirve como rival fijo de desarrollo; si satura, se declara y el desarrollo usa estrés + duelo (no se cambia de rival después de ver brazos de tratamiento) |
| la demora no cuesta frente a ningún rival | contradice el barrido ⇒ parar y auditar el arnés |

- **Coste**: 624 partidas ≈ 10,4 h (393 f/s) / 5,9 h (700 f/s); contra Phillip, más lento.
- **Cierre de F0**: informe y **STOP-A**.

---

## F1 · Representación (offline)

Sin partidas de granja. Datos: R-PAR y R-FOX ([03](03_DATOS.md)); `V_b` cerrado hasta STOP-B. Lecciones que fijan el diseño: [11](11_LECCIONES_JEPA_PUSHT.md) §2.

### F1-1 · Réplica histórica y evaluador de sondas

- **Evaluador en F1** (solo `V_a`): 128 partidas elegidas determinísticamente entre las 163 de `V_a` de R-FOX (**las primeras 128 por sha**, «`V_a`-128»), 16 anclas por partida (2.048 anclas) con `default_rng(20261212)`; IC por bootstrap de partidas. El control aleatorio se **remide para cada arquitectura nueva** (el 96,78 % es de la anterior). Como comprobación temprana **descriptiva** se evalúa además W1-L s1 sobre las 60 partidas val de R-PAR que pertenecen a `V_a` (sin valor de referencia: la cifra histórica es de las 128).
- **Réplica histórica (aplazada a STOP-B)**: la tabla de la ronda 2 (W1-L s1 11,96 %, aleatorio 96,78 %) se midió sobre **las 128 partidas de validación de R-PAR**, de las que **68 pertenecen a `V_b`**. Reproducirla en F1 abriría `V_b` antes de tiempo, así que se hace dentro de la **pasada única conjunta de `V_b`** (T-F2-09b), que guarda los agregados por sha (`rpar_hist_by_sha.json`) para toda comprobación posterior (G-HIST-REP). Se informa como verificación del evaluador previamente usado, no como resultado nuevo. El release contiene el par acciones/sin acciones de la **semilla 1**; la semilla 0 de W1-L (18,26 %) se identifica y fija por separado (ruta y sha) o se declara no reproducible. Si la réplica no cuadra a ±1 pp, se documenta la diferencia de implementación; no se declara automáticamente incorrecto el evaluador.
- **Campos**: animación, `action_frame`, hitlag, hitstun, facing, saltos, escudo, posición, velocidad; sonda lineal y MLP; desde H y desde Z.

### F1-2 · M-PERM-obs: permanencia temporal observacional

- **Pregunta** (PERMANENCIA de Push-T): ¿el JEPA descarta precisamente las variables de menor permanencia temporal?
- **Protocolo**: M-PERM-obs calcula la persistencia de cada campo **en train** para Δ ∈ {1, 2, 4, 8, 16}, mediante autocorrelación en continuos y entropía condicional normalizada en discretos. La **pérdida de legibilidad** se define como rendimiento de la sonda aleatoria menos rendimiento de la sonda JEPA, sobre las mismas anclas de `V_a`-128, en `L0` y en cada encoder de F1-3. Se informa la correlación de Spearman con IC por partida, y se compara **k = 1 frente a k = 4** (`inv` frente a `inv_k4`) manteniendo arquitectura, datos y presupuesto. Ambas partes son **obligatorias**.
- **Lectura**: el resultado es evidencia **compatible o incompatible** con la hipótesis de permanencia; una correlación observacional no es una confirmación causal. Compatible ⇒ respalda la vía estructurada (`H`) y la inversa; incompatible ⇒ el colapso de W1-L tiene otra causa y se anota. Solo diagnostica. El ensayo **sintético** con correspondencias temporales manipuladas es opcional: queda condicionado a que el resultado sea ambiguo y a una enmienda previa. Coste: CPU + 1 entrenamiento corto (`inv_k4`).

### F1-3 · Encoders de un frame

| Brazo | Config (`configs/enc_*.json`) | Qué cambia | Estado |
|---|---|---|---|
| `ENC-1F` | `noinv` | resolución de un frame, sin BatchNorm temporal (LayerNorm en el proyector), sin cabeza inversa | base |
| `+INV` | `inv` | cabeza inversa de **un** frame (las variantes de cuatro pasos quedan aplazadas por VARIANTES 4B) | familia base |
| control de `+INV` | `invperm` | misma arquitectura, coste y actualizaciones, con etiquetas de mando permutadas | control |
| `+REC` | `rec` | reconstrucción supervisada sin `detach`. **Hipótesis verificable**: conserva los campos rápidos; no se da por hecho «por construcción» | familia base |
| `+SIG` | `sig` | regularizador SIGReg sobre `+INV` (única variante de regularización de la matriz base) | familia base |
| aleatorio | `rnd128` | encoder aleatorio congelado de 128 dimensiones (control de sondas, sin entrenamiento) | control |
| residuos de `H`, `H-RND`, `H-SUP` | `inv64`, `rnd64`, `sup64` | residuo de 64 dimensiones: JEPA con inversa / aleatorio congelado / supervisado sin objetivo JEPA | obligatorios |
| intervención de permanencia | `inv_k4` | `inv` con objetivo a bloque de 4 (k = 4) frente a k = 1 | obligatorio (F1-2) |
| un único brazo `SG`/`EMA`/`SVReg` | — | la receta que seleccione PÚBLICAS | **condicionado** al veredicto completo de PÚBLICAS a 15.000 pasos ([11](11_LECCIONES_JEPA_PUSHT.md) §5). Estado parcial al 13-dic: SG descartado (0/80) y EMA incumple en su primera semilla (0/40); SVReg y Slow pendientes ⇒ **no se ejecuta** |
| `L0` | — | W1-L publicado | control histórico |

- **Matriz F1** (`configs/matrix_F1.json`; valores iniciales de diseño, sujetos al perfilado): `inv`, `noinv` e `invperm` se comparan con **semillas 0, 1 y 2**; los controles restantes (`sig`, `rec`, `inv64`, `sup64`, `inv_k4`) empiezan con semilla 0; `rnd128` y `rnd64` no se entrenan. Son **14 entrenamientos y 2 encoders aleatorios**. Cada config declara optimizador, LR, tamaño de lote, número de actualizaciones, horizonte, máscara, distribución de D, gradientes y pesos de pérdida ([04](04_IMPLEMENTACION.md) §6.2). El piloto de 200 pasos congela **una sola vez** el presupuesto común antes del entrenamiento comparativo. El manifiesto `runs.json` se genera automáticamente a partir de las configs y de los `run.json`. **No se permite escoger una semilla por su puntuación.** Los valores numéricos exactos de LR, lote y actualizaciones quedan escritos en los JSON antes de autorizar los entrenamientos comparativos; los iniciales no se presentan como óptimos.
- Stop-gradient, EMA y regularizador se varían por separado; `λ` y escalas de cada pérdida se fijan tras un piloto de escala de gradientes y antes de los entrenamientos comparados ([02](02_ARQUITECTURAS.md)).
- **Inversa con 3 semillas**: `+INV − ENC-1F` en legibilidad de variables rápidas, con el control `invperm`. La decisión sobre la inversa **no se toma aquí**: depende del banco (F2-6) y se cierra en T-F2-09a.
- **Métricas**: sondas de F1-1 sobre `V_a`-128; ninguna selecciona por sí sola.
- **Coste**: 14 entrenamientos cortos; GPU-h medidas en los primeros 200 pasos (carga por bloques con memmap: NC61 de R-FOX son 12 GB, [08](08_INFRA_Y_COMPUTO.md)).

### F1-4 · Gimnasio

Cinco ejes (información, intensidad —PCA al 90/99 %, sensibilidad absoluta **y** relativa—, suavidad predictiva, alineación, plausibilidad) sobre tres distribuciones (replays humanos; trayectorias cerradas con demora de SIM-TRAJ; estados de SIM-BANK-v2), en los pasos 0, 500, 1.000, 2.000, 4.000 y final (por eso los entrenadores guardan instantáneas individuales). En F1 se ejecuta sobre replays (T-F1-06) y se **repite con las tres distribuciones** al cerrar F2-6 (T-F2-06). Sin puntuación agregada. Solo informa.

### Cierre provisional de F1

Lista de encoders que entrenan y pasan los tests de fuga, con manifiesto de variantes, hashes y distribuciones pendientes declaradas; **ninguna eliminación por sondas** salvo fallo técnico. La selección definitiva de `W-cand` y de la inversa se hace **tras F2-6**, en T-F2-09a, antes de STOP-B.

---

## F2 · Predictor del presente (offline) y datos de SIM

Evaluación ordinaria **solo en D ∈ {1, 2, 4, 6, 12}** y **solo sobre train y `V_a`** hasta STOP-B.

| ID | Qué | Dependencias | Puerta / lectura | Coste |
|---|---|---|---|---|
| **F2-1** | `S` y geometrías: GRU-128 sobre estado estructurado. **Matriz F2-1** (10 entrenamientos; reduce expresamente el factorial 4 geometrías × 2 protocolos × 3 semillas): las cuatro geometrías (`S`, geo-T, geo-R, `S-geo`) en `dense12` con semilla 0; fijada la **geometría principal** (por defecto `S-geo` donde T-GEO-01b pasa, salvo inferioridad offline frente a `S` con límite superior del IC < 0), `sparse` con semilla 0 y `dense12` con semillas 1 y 2 para `S` y para la geometría principal. **Primeros días tras STOP-A** (no espera a F1) | STOP-A, ventanas y anti-fugas | supera a persistencia en animación propia/rival y eventos a D ∈ {1, 2, 4, 6, 12}; controles: cola barajada (debe empeorar la animación propia), mandos reales del rival (cota diagnóstica). La réplica de la GRU de la ronda 2 a D = 6 y 12 (60,74 / 43,60 %) pasa a la pasada única de `V_b`; **su cifra de D = 18 (32,57 %) se cita de su informe y no se remide antes de STOP-5** | 10 entrenamientos pequeños |
| **F2-2** | **Recogida de SIM-TRAJ**: 432 partidas, seis demoras, semillas 31000–31431, modo **SIMTRAJ24/12** (24 train y 12 val por demora y rival; 50 % por tipo de rival), esquema con `chosen13`/`sent_raw`/`applied_raw` y registro en dos etapas ([03](03_DATOS.md)) | F0 completo (telemetría, cinta), perfilado | manifiesto con hashes; T-DATA de mandos; presupuesto de disco proyectado tras las primeras 24 partidas (≥ 6,14 GB sin comprimir antes de los campos crudos); va **antes** del banco y de 2b | 432 partidas ≈ 7,2 / 4,1 h |
| **F2-3** | dinámicas sobre representaciones. **Matriz F2-3**: `L2-Z`, `H`, `H-RND`, `H-SUP`, control directo no composicional (`DYN-DIR`) y controles marginal y condicional, con la misma GRU y la geometría principal; `dense12` principal; `L0` se integra sin reentrenar; parámetros por módulo construidos y contados, no estimados. Genera `models.json` | F1-3, F2-1 | `H − S`, `H − H-RND`, `H − H-SUP`, `L2-Z − S` en eventos y animación (exploratorio; todos con **la misma geometría estructurada**). **Control directo no composicional** con D como entrada continua (sin *embeddings* por horizonte), capaz de extrapolar por diseño: su comparación con la composición es la prueba de «componer transiciones» | ≈ 8 entrenamientos pequeños |
| **F2-4** | rival `q-lim` (horizonte ≤ 12; cadena de longitud `min(D, 12)` y persistencia más allá): entrenador, config y checkpoint propios; frente a persistencia, desconocido y oráculo (diagnóstico) | F2-3 (`models.json`) | se registran **las dos** métricas por separado: NLL frente a marginal y persistencia, y animación del rival/contacto. La promoción de q **no** se decide aquí: se decide en **F3a-q** | 1 entrenamiento |
| **F2-5** | concordancia con Faynt con **cruce 2×2 de cachés** sobre las mismas trazas: presente {verdadero, predicho} × historia de la caché {verdadera, predicha}. Antes de F3b solo existen trazas reales de `A`: se ejecuta sobre las **24 partidas val de SIM-TRAJ por demora** (sumando ambos rivales) y se **repite tras F3b** sobre las trazas de `A`, `S`, `W-cand` y `CQ-full` (y `P` cuando exista), cada predictor sobre las trazas de todos los generadores; observadores independientes | F2-1/3, `PresentModel`, SIM-TRAJ | separa error instantáneo del predictor, efecto acumulado de la historia sintética y sistema completo; `cmd_agree_d0`, TV y KL de botones y de stick condicionado; divergencia de decisiones respecto a Faynt por modelo (insumo de la regla de `W-cand`). Diagnóstico | CPU, 1–2 días |
| **F2-6** | **SIM-BANK-v2** con el protocolo cerrado de [03](03_DATOS.md) §6: hasta 4.096 raíces y 16.384 candidatas para 2.048 familias informativas (512 de ajuste de lectura + 1.536 de evaluación); partición **por partida de origen**; multiconjunto de mandos idéntico; orden de presentación aleatorizado; tarea primaria = primer contacto favorable a L ∈ {6, 12}; horizontes L ∈ {2, 4} secundarios; **L = 18 se genera y evalúa únicamente tras STOP-5** | sombra (`copy_matches_from`), SIM-TRAJ | puerta de desarrollo: acierto individual balanceado ≥ 60 %, límite inferior del IC95 de la ventaja sobre los controles triviales > 0 y límite inferior del IC95 del signo de la interacción > 50 % (IC agrupados por partida de origen; empates de predicción = 0,5). La regla «+5 pp frente a la variante sin inversa» pertenece **solo** a la decisión sobre la inversa y no impide que `S` llegue a juego | 2–3 días de agente; hasta 18.874.368 frames de SIM más la restauración de prefijos para las dos modalidades previstas (≤ 8–14 h) |
| **F2-7** | etapa 2b. **Matriz F2-7**: ajuste con colas reales de SIM-TRAJ train (mezcla con replays) y control de igual coste solo con replays, para `S`, `H` y `L2-Z`; genera `models_2b.json` y repite F2-5 y F2-6 para las dos variantes | F2-2, F2-3, F2-5, F2-6 | se selecciona con **ambos regímenes** (humano y trayectorias del bot): no se rechaza 2b solo por perder ≤ 1 pp de animación en replays humanos si mejora en las trayectorias del bot | 6 ajustes cortos |
| **F2-8** | latencia por componente (encoder, dinámica, adaptador, política), CPU 2/8 hilos y CUDA, D ∈ {6, 12} (18 sintético) | `PresentModel` | el umbral de 10 ms p99 es de **predictor + adaptador**; la política se mide aparte; con máquina cargada el resultado es `NO_EVALUABLE` (no `xfail`), lo que bloquea una afirmación de tiempo real, no las partidas de SIM | 0,5 día |

### Cierre de F2 · STOP-B (dos pasos)

**Paso 1 (T-F2-09a, antes de leer `V_b`).** Con las tablas de F1/F2 sobre train y `V_a`, el banco, el cruce de cachés y el gimnasio, se eligen y **registran por sha** (`frozen/candidates_stopB.sha256`, inmutable): `S`, la geometría principal, `L0`, `H`, `L2-Z`, `H-RND`, `H-SUP` y **`W-cand`** ∈ `{H, L2-Z}`. Regla determinista de `W-cand` ([00](00_INDICE.md) §6.1; prioridad de [11](11_LECCIONES_JEPA_PUSHT.md) §2.4): entre los candidatos técnicamente válidos (causalidad e integridad) se elige primero el que supera la puerta del banco, después el de mayor acierto individual balanceado en el banco principal y después el de menor divergencia de decisiones respecto a Faynt sobre las mismas trazas; los empates favorecen a `H`. Nunca decide por sí solo el R² latente, el error de reconstrucción, el rango efectivo, la NLL ni la recuperación inversa. Si ninguno supera el banco, `H` participa como diagnóstico siempre que sea técnicamente válido. Si ambos incumplen causalidad o integridad, **STOP-B queda bloqueado**.

**Paso 2 (T-F2-09b, tras la validación humana de STOP-B).** **Una única pasada conjunta de `V_b`** sobre los candidatos registrados produce las tablas de cierre y los agregados históricos de R-PAR por sha (réplicas de la ronda 2: sondas, y GRU a D = 6 y 12), que se conservan para cualquier comprobación posterior (G-HIST-REP). Las tablas de `V_b` **no cambian la elección registrada**.

**`W* = W-cand`** en STOP-C. Cambiar al otro candidato exige jugar antes sus cuatro celdas de F3b (192 partidas adicionales prerregistradas, `F3b-alt`) y hacerlo siempre antes de STOP-5. **`H` y `L2-Z` llegan a F6-1 en cualquier caso**; `L2-Z` llega a F3b solo cuando es `W-cand`.

---

## F3 · Juego cerrado de cribado

Semillas 30096–30575 según [00](00_INDICE.md) §6.5 (las 30000–30031 ya las usó la prueba de escala del barrido y no se reutilizan). Sin `N2`.

### F3a · Mecanismo (576 partidas) — depende solo de F0

- **Pregunta**: con el presente **verdadero**, ¿recupera Faynt congelado el juego perdido? ¿Cuánto cuesta el adaptador? ¿Qué queda con simulador exacto y rival supuesto?
- **Brazos**: `A`, `A0`, `E-matched`, `Ea`, `Xp`, `Xz`. **Demoras**: 2 y 12. **Rival**: `faynt:10M-Arena/FOX` (D0, formato de estrés). Bloques 30192–30239 (D = 2) y 30240–30287 (D = 12); `pair_group = F3a`; `A0` juega los dos bloques (dos réplicas, `design_D` ∈ {2, 12} y `delay_D = 0`). 6 × 2 × 48 = **576**.
- **Por qué este rival**: F3a utiliza Arena D0 como formato principal de **diagnóstico** porque es el de mayor hueco aparente: en el barrido `A` gana 1/48 a D2 y 0/48 desde D4 y `A0` 28/48 (≈ 56 pp), cifra todavía confundida con `own` y con la agrupación de cerebros. El hueco se **remide** aquí con `own=1`, agrupación homogénea y los mismos bloques de partida. **R(D) solo se interpreta si el límite inferior del IC95 de `A0 − A` es al menos 10 pp**; en ausencia de hueco estable, el resultado del mecanismo se declara **inconcluso para este formato**. Con 48 por celda, un oráculo que recupere la mitad del hueco (≈ 30 % frente a ≈ 2 %) se detecta con potencia > 95 %; efectos de 10 pp no (potencia ≈ 17 %). F3b conserva estrés y duelo a igual demora con independencia de este resultado.
- **Estatus**: contrastes **diagnósticos** (mezclan información, hipótesis de rival, adaptación y distribución de trayectorias); no entran en ninguna familia confirmatoria. Las igualdades deterministas son de F0-B, no de aquí: `E-full` se compara con `A0` y `E-matched` con **`A0w`** (`A0` con el mismo calentamiento impuesto).

| Resultado | Lectura y decisión |
|---|---|
| `E-matched ≈ A0 ≫ A` | T1 es alcanzable en principio: el techo del predictor es todo el hueco ⇒ F3b |
| `E-matched ≈ A` | **el presente verdadero no rescata a Faynt congelado**: el cuello es el consumidor o el arranque ⇒ prioridad a `P` (F4d) y a las políticas directas; F3b se juega igual (obligatorio) |
| `Ea` claramente < `E-matched` | arreglar el adaptador (ítems, OTHER, porcentaje, códec de mandos) antes de F3b |
| `Xp − A` grande | la dinámica exacta con rival persistente basta ⇒ un predictor aprendido tiene hueco real |
| `Xp ≈ A` y `E-matched ≫ A` | **no implica que q sea el cuello**: también puede ser el adaptador, la caché sintética, la selección de acción o un rival mal especificado ⇒ leer el cruce 2×2 de F2-5 antes de priorizar q; `Xq` solo si F2-4 pasó |
| `Xp ≈ Xz` | la semejanza de `Xp` y `Xz` **no identifica por sí sola** si Faynt usa el mando supuesto del rival (puede deberse a que ambas hipótesis fallan igual o a la saturación del formato); se anota y se contrasta con F3a-q y con el cruce de cachés |

- **Sin criterio de parada a 48**. Si `Xp − A ≤ 0` en ambas D, se amplía con otros dos bloques a D = 12 (**F3a-amp**: 192 partidas, semillas 30288–30383; regla escrita en el prerregistro, solo en desarrollo).
- **Coste**: 576 partidas ≈ 9,6 / 5,4 h, más el sobrecoste de sombra en `Xp`/`Xz`. Tras el informe: **STOP-Ca** (lectura de F3a antes de decidir la ampliación, arreglar el adaptador o lanzar F3b).

### F3a-q · ¿Aporta q? (192 partidas) — depende de `q-lim` (F2-4) y de la sombra

`Xq` se evalúa, tras entrenar `q-lim` y validar la sombra, en F3a-q, **extensión diagnóstica independiente** de 192 partidas: `Xp` y `Xq` juegan B48 emparejados a D = 2 (30480–30527) y D = 12 (30528–30575) contra Arena D0. **Se promociona q** si el límite inferior del IC95 agregado de `Xq − Xp` supera cero; **pierde prioridad** si el límite superior es inferior a +5 pp; en cualquier otro caso queda **inconcluso**. NLL y animación se registran por separado (F2-4). Coste: ≈ 3,2 / 1,8 h más sombra.

### F4a · Política directa mínima (288 partidas) — depende solo de F0 y de las entradas de Faynt

- **Pregunta**: ¿adaptar el checkpoint a la alineación temporal correcta recupera lo perdido sin dinámica?
- **Brazos**: `A`, `C0` (ajuste con **alineación de D0** y mismo presupuesto; se **evalúa a D = 2** como los demás), `CD2`. **D = 2** para los tres. **Formatos**: estrés y duelo. Bloque 32000–32047. 3 × 2 × 48 = **288**.
- **Puerta de promoción**: `CD2 − A` ≥ +10 pp y `CD2 − C0` > 0 en al menos un formato ⇒ F4b completo. **Lectura nula**: `CD2 ≈ C0 ≈ A` ⇒ revisar carga de Arena y alineación (T-ALIGN-02) antes de concluir.
- **F4b-min** (sin partidas propias; requisito de F3b): entrenar `CD12` y `CQ-full` con la misma receta.
- **Coste**: 288 partidas ≈ 4,8 / 2,7 h + 2–4 ajustes (medir posiciones/s).

### F3b · Comparación cerrada (1.152 partidas)

- **Dependencias**: STOP-B con su pasada de `V_b` hecha (`S`, `L0`, `W-cand` en `frozen/candidates_stopB.sha256`), F4a, **F4b-min** (`CD12`, `CQ-full` en `frozen/f3b_students.sha256`), F3a analizado y **STOP-Ca**.
- **Brazos**: `A`, `L0`, `S`, `W-cand`, `CQ-full`, `CD` (`CD2` a D = 2, `CD12` a D = 12). **D ∈ {2, 12}**. **Formatos**: estrés y duelo. Bloques 30096–30143 (D = 2) y 30144–30191 (D = 12). 6 × 2 × 2 × 48 = **1.152**. `A`, `S`, `W-cand` y `CQ-full` juegan con telemetría y `simlog` reproducibles (sus trazas alimentan el cruce de cachés posterior).
- **Métricas**: score (primaria), margen, timeouts, telemetría en trayectorias visitadas (`anim_acc`, `event_f1`, `pos_rmse`), `cmd_agree_d0`, tasa de *fallback*.
- **Promoción (agregada, definida de antemano)**: macropromedio sobre D × formato con pesos iguales; un brazo predictivo se promociona si su diferencia con `A` es ≥ +10 pp con IC90 emparejado > 0. No hay ampliación dependiente del score fuera de la regla escrita en el prerregistro: un segundo bloque (**F3b-amp**: 384 partidas = `W-cand` y `CQ-full` × 4 celdas × 48; semillas 30384–30479) para el contraste `W-cand − CQ-full` si su IC90 cruza cero con estimación |Δ| ≥ 5 pp; solo desarrollo.
- **Coste**: 1.152 partidas ≈ 19,3 / 10,8 h + sobrecoste del predictor.

### STOP-C · Fin de la Campaña 1 (3.072 partidas) y árbol de decisión

Campaña 1 (tamaño base) = F0a 288 + F0b 144 + F0c 192 + SIM-TRAJ 432 + F3a 576 + F4a 288 + F3b 1.152 = **3.072**; excluye tests de integración, réplicas históricas, humo, perfilado y las **ampliaciones reservadas** (hasta 960: F3a-q 192, F3a-amp 192, F3b-amp 384 y F3b-alt 192). Se presenta un informe único —con el cruce de cachés repetido sobre las trazas de F3b, la regla `W* = W-cand` aplicada, y el estado `COMPLETED`/`SKIPPED` de cada ampliación— y la rama que toca:

| Desenlace de la Campaña 1 | Rama |
|---|---|
| `E-matched ≫ A` y algún brazo predictivo (`S` o `W-cand`) ≥ `A` + 10 pp | camino principal: F4b–e, congelar, F5 |
| `S` promociona y `W-cand` no | la línea de predicción del presente sigue con `S`; T2 llega a F6 con expectativa baja y se dice; el esfuerzo de encoder se limita a `H` |
| `CQ-full`/`CD` ≥ brazos predictivos | la política directa es el campeón competitivo provisional; **F6 conserva igualmente los cinco brazos científicos**; se prioriza `P` (¿aporta el WM como entrada de una política adaptada?) |
| `E-matched ≈ A` | el consumidor congelado es el cuello ⇒ `P` y políticas directas primero; el predictor se evalúa a través de `P` |
| mejor estado y peor juego (`anim_acc` sube, score no) | F4d (`P`) y F4e (M-EXP); revisar el cruce de cachés |
| todo en el suelo en estrés pero diferencias en duelo | se informa por formato; el formato de estrés se mantiene (no se sustituye) |
| nada se separa de `A` en ningún formato | STOP: revisar arnés, adaptador y potencia antes de gastar más |

---

## F4 · Políticas directas, consumidor y RL

Panel fijo de desarrollo de F4 («**panel F4**», semillas 32048–32999): D ∈ {2, 6, 12} en duelo + D = 2 en estrés, B48 ⇒ **192 partidas por candidato**, el mismo para todos; las tasas de entrenamiento de RL **no** se comparan con tasas de evaluación de alumnos. Las partidas de **recogida** de DAgger (F4c, F4d) son datos de entrenamiento con semillas propias (31432–31999) y contrato sellado; no cuentan como evaluación. F4b completo y las ramas posteriores dependen de la decisión de STOP-C.

| ID | Qué | Dependencias | Puerta / lectura | Partidas |
|---|---|---|---|---:|
| **F4b** | `CM` (D ∈ `D_TRAIN` como **entrada continua**, evaluable en valores no entrenados), `CD6`, `CD12`, `CQ-pad`, `CQ-full` (mismos campos causales y máscaras que el WM: T-CQ-01). `C18` solo en su pista especializada, fuera de todo contraste de generalización | F4a | panel F4 para `CM`, `CQ-pad`, `CQ-full`; `CD6`/`CD12` solo su celda de duelo. Predicción falsable para T3: los generalistas degradan más que el WM fuera de `D_TRAIN` (se verá en F5-1) | 576 + 96 |
| **F4c** | DAgger: `CDAG` y **`CQ-full-DAG`** sobre las trayectorias del propio alumno; presupuesto de reetiquetado declarado (frames generados, posiciones reetiquetadas, GPU-h) y control supervisado de **igual coste**; los logits del maestro se recalculan por bloques (no se almacenan 3 GB) | F4b, SIM-TRAJ | ≥ +10 pp sobre el mejor control supervisado en el panel F4. Parada temprana: imitación mejor y juego peor en dos evaluaciones seguidas. Máximo 3 iteraciones, cada una decidida, no automática | 384 |
| **F4d** | consumidor **`P`**: política adaptada al presente predicho, entrenada con DAgger **sobre SIM real** (no en imaginación libre); adaptador de incertidumbre (compuerta FiLM a identidad) cargado explícitamente por la spec, y *fallback* registrado. Para poder leer `P − W*` sobre los mismos bloques, **`W*` juega también el panel F4** | F3b, F4c, `W-cand` y `S` congelados | `P − W*` y `P − CQ-full-DAG` con IC emparejado en el panel F4 (misma información, sin WM), con control de coste equiparado. Identidad a D0 comprobada por separado en inicialización y en *bypass* del predictor (un alumno ajustado no tiene por qué ser idéntico a Arena) | 384 (192 + 192) |
| **F4e** | **M-EXP** (explotación del predictor): tres réplicas independientes `W_1..W_3` y `P_1..P_3`, **entrenadas y congeladas antes** del intercambio (`frozen/replicas_F4e.sha256`); los tres predictores sobre exactamente las mismas entradas; intercambio de predictor sin ajustar pesos; repetición sobre trayectorias exógenas de `A` y `CQ-full`; evaluación del rendimiento físico | F4d | offline: errores de puntuación de acciones, calibración de eventos, `D_i = O_ii − media(O_ij)` solo si hay valor común; cerrado: `P_1` con `W_1`, `W_2`, `W_3` a D = 12 en duelo. Un incremento del optimismo se interpreta **junto con el coste físico**; una caída al cambiar de mundo se contrasta con estados verdaderos y controles exógenos antes de llamarla explotación | 144 |
| **F4f** | RL a D = 2 (**STOP-4**): `R-fix` frente a `R-orig`, cambiando **solo** el mecanismo evaluado (mismo muestreo de rivales, referencia, decisiones, presupuesto y checkpoint de partida `CD2`); `--publish 0`; personaje parametrizado; `--seed 0 --env-seed0 1000000` (la semilla de entrenamiento se separa de las semillas de entorno, que no invaden ningún bloque de evaluación). El arreglo del crítico y sus tests (incluida la referencia con caché reconstruida, T-RL-05) pertenecen a esta tarea | F4a, PPO-fix, STOP-C | panel fijo (D = 2, estrés + duelo) para ambos; **selección de checkpoint por panel congelado y contra checkpoints anteriores** de la propia política (ciclos tipo E47), nunca por un solo duelo. Parada: guarda rota dos veces o sin salir del calentamiento de valor | 192 |

Total F4b–f: **1.776** partidas (≈ 29,7 / 16,7 h; 1.584 sin las 192 de evaluación de RL), más el entrenamiento de RL (≈ 18 h locales por los dos brazos [P], a confirmar en STOP-4) y la recogida de DAgger. Los brazos no ejecutados se registran `SKIPPED` con motivo y presupuesto.


### Cierre de F4

**`C*`** se elige por **regla determinista fijada antes de STOP-5**: el mejor generalista (unos solos pesos) entre `{CM, CQ-pad, CQ-full, CQ-full-DAG}` por macropromedio del panel F4 sobre D ∈ {2, 6, 12}; empates por menor coste de inferencia. No se usa ningún resultado de `D_HELD`. **`C_info`** es el mejor de `{CQ-full, CQ-full-DAG}` según el mismo panel y desempate; si `C_info ≠ C*`, entra como **sexto brazo obligatorio** de F6-1 (primer bloque de todas las celdas) y H3 exige también superioridad frente a él. El núcleo se congela por sha en `frozen/core_stop5.sha256` (inmutable), en el orden `frozen write` → `frozen verify` → G-CONGELACION → apertura de STOP-5; las réplicas posteriores van en manifiestos propios, sin modificar el núcleo.

---

## F5 · Generalización (checkpoints congelados)

**STOP-5** antes de empezar: primera apertura de `D_HELD` y de los bloques 35000+. Rivales reservados **siguen cerrados**.

### F5-1 · Demoras reservadas (1.440 partidas)

- **Brazos**: `A`, `S`, `H`, `L2-Z`, `C*`. **D ∈ {3, 8, 18}**. **Formatos**: estrés y duelo. Bloques 35000–35143. 5 × 3 × 2 × 48 = **1.440**.
- **Lecturas** (desarrollo, no confirmatorias): interpolación de régimen (D = 3, 8): ¿algún brazo muestra un escalón frente a sus vecinos entrenados?; extrapolación (D = 18): `W* − C*` y `S − C*`. El modelo `sparse` se evalúa aquí offline para la afirmación de interpolación *de la dinámica*.
- **Coste**: ≈ 24,1 / 13,5 h.

### F5-2 · Estabilidad con tres semillas (1.728 partidas)

- **Qué**: `W*`, `S`, `C*` reentrenados con 3 semillas; D ∈ {2, 12}; rivales de desarrollo (duelo y `plat`); B48. 3 × 3 × 2 × 2 × 48 = **1.728**. Bloques 35144–35335.
- **Alcance**: es un **estudio de estabilidad**: estima la desviación entre checkpoints (σ_seed) para dimensionar F6-R. Con 3 semillas no se afirma reproducibilidad de la receta ni de la generalización a D = 18 ([06](06_EVALUACION_Y_ESTADISTICA.md) §5.4).

### F5-3 · Curva D = 0…18 contra `gm` (2.736 partidas)

- **Qué**: `A`, `C*`, `W*` en los 19 enteros contra `phillip:gm/FOX` (referencia ya observada), B48, semillas 36000–36911: la demora D usa el bloque de 48 semillas que comienza en `36000 + 48·D`, común a todos los brazos. 3 × 19 × 48 = **2.736**; `S` opcional (+912). La celda D = 0 (`A0`) proporciona el denominador de R(D) donde el hueco lo permite.
- **Métricas**: `AUC_1_18`, `AUC_1_4`, `AUC_5_12`, `AUC_13_18`, `S(1) − S(0)`, `S(18)` con IC, margen, timeouts, D50 y D50 sostenida, diferencias frente a ambos controles. Contrastes por demora individual solo en las prefijadas; el resto, descriptivo o con bandas simultáneas.
- **Se publica aunque el resultado principal sea negativo**: es el entregable central pedido.

### F5-4 · Dolphin escalonado (STOP-6; STOP-1 solo si WSLg no basta)

Orden de inversión: (1) validación técnica de entradas y mandos, piloto de compatibilidad con el límite de 25 min de `fast`; (2) neutral2 contra Faynt a D0 (pista oficial); (3) mejor candidato con demora frente a sus controles a D ∈ {2, 12}, 16–24 partidas por brazo; (4) D = 18 contra `fox_d18_ditto_v4` **tras STOP-6 y el cierre de F6-1**. Estimador primario por partida; las trayectorias únicas son sensibilidad (manteniendo el requisito de diversidad de trayectorias). Concordancia SIM ↔ Dolphin por diferencia de efectos con margen prefijado ([06](06_EVALUACION_Y_ESTADISTICA.md) §7); con estos tamaños solo detecta incompatibilidades gruesas y se declara exploratoria.

### F5-N2 · Pista oficial D0

- `N2` se desarrolla para **Fox D = 0** ([00](00_INDICE.md) §7.2: 0-48-0 a D1; en Yoshi 3/48 frente a 11/48, descriptivo). Se permiten exclusivamente dos diagnósticos con demora: **F0b** (144 partidas a D ∈ {0, 1, 2}, emparejadas con las celdas `own=1` de F0a) y **F5-N2** (96 partidas a D = 2, después de STOP-5). Ninguno selecciona checkpoints ni interviene en la confirmación científica. Se eliminan las 1.536 partidas de «neutral2 sobre los ganadores a todas las demoras» de R1 y toda aplicación de `N2` a Yoshi.
- SIM: la comprobación de **96 partidas** a D = 2 (`W*` y `W* + N2`, B48 cada uno sobre el mismo bloque 35336–35383, duelo). Si no hay señal, se cierra.
- Dolphin: campaña local hacia ≥ 100 partidas directas válidas contra Faynt, con semilla de política variada, BF/FD y puerto balanceados, runner de gatillos corregido, cortes registrados y overlay con y sin agrupar trayectorias repetidas ([01](01_BENCHMARKS_Y_SOTA.md)). El rango oficial solo existe si Mateo acepta y ejecuta el entrante (STOP-7).

### F5-Y · Pista Yoshi

- **Entrenamiento explícito por demora**: solo se evalúa una D para la que exista un modelo entrenado o una transferencia declarada. Mínimo: SIM-TRAJ Yoshi, `S`-Yoshi y `CD`/`CQ-full`-Yoshi a D = 2 y D = 12 con vocabulario, estadísticas y cobertura propios. **D = 0 y D = 1** se juegan con `faynt:10M-Arena/YOSHI` sin ajuste (política y procedencia declaradas: es la referencia, no un candidato). D = 4 y 10 solo como **transferencia declarada** de un generalista; PPO corto desde una política fuerte, con selección por panel, solo tras STOP-4. La transferencia D4/D10, la réplica histórica y la evaluación nueva se informan **por separado**, y se registra la demora efectiva de cada rival (el panel incluye modelos distintos, que no comparten universalmente D18).
- **Evaluación**: (a) réplica histórica E41 (`--games 64 --lanes 32`, semilla 0; excepción documentada en [06](06_EVALUACION_Y_ESTADISTICA.md) §2.1) frente a los tres rivales; (b) bloque nuevo balanceado B96p (34000+) con el panel de [01](01_BENCHMARKS_Y_SOTA.md). Referencias de modelos distintos en columnas separadas.
- **Tres niveles de victoria**: réplica competitiva; superación de la referencia publicada (IC sobre la diferencia, con la incertidumbre histórica); victoria directa (imposible sin sus pesos). Superar un cero histórico se presenta como mejora en régimen difícil, junto a las mejores políticas posteriores.
- **Coste [P]**: ≈ 2.000–2.500 partidas; las GPU-h se miden, y alcanzar al mejor Yoshi de Mateo con RL queda probablemente fuera del presupuesto inicial (se dice).

---

## F6 · Confirmación prerregistrada

**STOP-10**: el investigador principal firma `DWM/experiments/F6-1/PREREG.md` (y los de F6-2, F6-C y F6-R si se ejecutan) antes de abrir los bloques 40000+ y los rivales reservados. La **pertenencia de H2b** a la familia de representación se firma (o se descarta) ahí, antes de comenzar F6. **No hay acceso al sello E1** en ninguna tarea de F6.

### F6-1 · Bloque confirmatorio (3.648 partidas con cinco brazos; 4.224 con seis)

| Dimensión | Valor |
|---|---|
| Brazos científicos | **obligatorios**: `A`, `S`, `H`, `L2-Z`, `C*`. `C_info` (el mejor de `CQ-full` y `CQ-full-DAG` según el mismo panel y desempate que eligieron `C*`) entra como **sexto brazo obligatorio** si difiere de `C*`, en el primer bloque de todas las celdas (+576) |
| Demoras | 6, 12, 18 |
| Rivales | `phillip:fox_d18_ditto_v4/FOX`, `phillip:fox_d18_imitation_v3/FOX` |
| Celda | B96p (48 pares de puerto) |
| Base | 5 × 3 × 2 × 96 = **2.880** (576 por brazo); con seis brazos, 3.456 |
| Extra D = 18 | `W*` y `C*`, dos bloques B96p más por rival: 2 × 2 × 2 × 96 = **768** |
| Total | **3.648** (cinco brazos) o **4.224** (seis) |

- **Hipótesis y criterios**: los de [00](00_INDICE.md) §6.4. Presupuesto familiar total α = 0,05: 0,025 unilateral para la secuencia fija H1 → H3 → H4 → H5 y 0,025 con Holm para la familia de representación (H2, H2z y, si se firmó, H2b). H3 exige también superioridad frente a `C_info` cuando sea distinto de `C*`. Los contrastes agregados usan el **primer** bloque de cada celda (para no cambiar el peso de D = 18); H4 usa todos los bloques de D = 18.
- **Reglas**: tamaño fijo, sin miradas parciales; **ninguna celda se excluye por el score observado** del control (la saturación se informa como diagnóstico); **ningún formato sustituye a otro** si un rival satura; los *fallbacks* del predictor cuentan en el análisis del sistema desplegado ([06](06_EVALUACION_Y_ESTADISTICA.md) §6). F6-1 no incluye `A0`: **no proporciona R(D)**.
- **Si `W*` no contiene componente aprendido** (no puede ocurrir por definición: `W*` ∈ {`H`, `L2-Z`}) H2 no se redefine; si el campeón competitivo de F5 es otro brazo, **no altera** los brazos de F6-1.
- **Coste**: ≈ 61,1 / 34,3 h (70,7 / 39,7 h con seis brazos).

### F6-2 · `H-RND` (384; solo si H2b se firmó)

`H-RND` a D ∈ {12, 18} × 2 rivales × B96p, mismos bloques que F6-1 (`pair_group = F6`) ⇒ H2b. Se ejecuta **únicamente** si H2b quedó incluido en el prerregistro firmado antes de F6-1; en otro caso se informa como **no evaluado**. `H-SUP` se mantiene como control offline: sin compararlo también en juego, la atribución específica al objetivo JEPA tiene alcance limitado.

### F6-C · Curva D = 0…18 contra `fox_d18_ditto_v4` (2.736; obligatoria)

`A`, `C*`, `W*`, 19 demoras, B48, semillas 37000–37911: la demora D usa el bloque que comienza en `37000 + 48·D`, común a todos los brazos. Comienza **después de cerrar y registrar el análisis de F6-1** (el rival era reservado), con idénticos checkpoints y sin selección adicional. Descriptiva. Las dos curvas (F5-3 y F6-C) se publican incluso cuando el resultado principal sea negativo.

### F6-R · Confirmación de receta (condicional, STOP-11)

Certificar checkpoints no certifica la receta. Si se quiere esa afirmación: `W*` y `C*` con **5–7 semillas**, D ∈ {12, 18}, 2 rivales, B48 (7 semillas: 2.688 partidas, bloques 42000+), tamaño fijado con la σ_seed de F5-2 y la simulación de potencia; las réplicas se congelan en `frozen/replicas_F6-R.sha256` antes de su primera partida. **Alcance**: F6-R permite una afirmación de estabilidad de la ventaja `W* − C*` a D12 y D18, sobre los dos rivales reservados y las semillas de entrenamiento estudiadas; **no replica H1, H2 ni la totalidad de S1–S4**. La certificación de otras hipótesis como método requiere incluir sus controles y condiciones correspondientes.

### Entregables de F6

Informe con veredicto por hipótesis (equivalencia, superioridad, inferioridad, inconcluso, asignados en ese orden; umbrales de relevancia comprobados aparte), estado de T1–T3 y de las siete afirmaciones de [01](01_BENCHMARKS_Y_SOTA.md), cada una limitada a los contrastes efectivamente jugados, desviaciones, y sección «qué no demuestra». **Un informe inconcluso con recomendaciones de potencia es un desenlace válido** si se agotaron los límites prerregistrados.

## F7 · Posterior (fuera del primer ciclo)

Compresión de la dinámica (solo tras el veredicto de «capacidad» de Push-T y con una dinámica que ya funcione en juego), MPC/imaginación libre (tras fiabilidad contrafactual), K = 4 con decisión robusta, auto-troceo temporal, RL con el WM en el bucle, D = 21 frente a `gm`/`plat` a igualdad estricta, más personajes. Cada uno con prerregistro propio.

## Presupuesto

| Bloque | Partidas | h a 393 f/s | h a 700 f/s |
|---|---:|---:|---:|
| F0a + F0b + F0c | 624 | 10,4 | 5,9 |
| SIM-TRAJ (F2-2) | 432 | 7,2 | 4,1 |
| F3a | 576 | 9,6 | 5,4 |
| F4a | 288 | 4,8 | 2,7 |
| F3b | 1.152 | 19,3 | 10,8 |
| **Campaña 1 (tamaño base)** | **3.072** | **51,45** | **28,88** |
| Ampliaciones reservadas de la Campaña 1 (F3a-q 192; F3a-amp 192; F3b-amp 384; F3b-alt 192) | hasta 960 | 16,08 | 9,03 |
| F4b + F4c | 1.056 | 17,7 | 9,9 |
| F4d (`P` + `W*` en el panel) / F4e / F4f-eval | 384 / 144 / 192 | 6,4 / 2,4 / 3,2 | 3,6 / 1,4 / 1,8 |
| F5-1 | 1.440 | 24,1 | 13,5 |
| F5-2 | 1.728 | 28,9 | 16,2 |
| F5-3 | 2.736 | 45,8 | 25,7 |
| F5-N2 (SIM) | 96 | 1,6 | 0,9 |
| F6-1 (cinco brazos / seis) | 3.648 / 4.224 | 61,1 / 70,7 | 34,3 / 39,7 |
| F6-C (obligatoria) | 2.736 | 45,8 | 25,7 |
| F5-Y | ≈ 2.000–2.500 | ≈ 33–42 | ≈ 19–24 |
| F6-2 / F6-R / curva opcional de `S` | 384 / 2.688 / 912 | 6,4 / 45,0 / 15,3 | 3,6 / 25,3 / 8,6 |

Escenarios (suma de las filas anteriores):

| Escenario | Partidas | h a 393 f/s | h a 700 f/s |
|---|---:|---:|---:|
| **Núcleo Fox**: Campaña 1 + F4b/c + F5-1/2/3 + F6-1 (cinco brazos) + F6-C; sin `P`, M-EXP, RL ni F5-N2 | **16.416** | 274,92 | 154,35 |
| Tabla Fox completa (núcleo + F4d + F4e + F4f-eval), sin F5-N2 | 17.136 | 286,98 | 161,12 |
| Tabla Fox completa con F5-N2 | 17.232 | 288,59 | 162,02 |
| Escenario ampliado (tabla con F5-N2 + sexto brazo 576 + F6-2 + F6-R + Yoshi 2.000 + curva de `S`) | 23.792 | 398,45 | 223,70 |
| Escenario ampliado + ampliaciones de la Campaña 1 | 24.752 | 414,53 | 232,73 |

Ningún subtotal se denomina «obligatorio» sin más: el núcleo incluye F6-C (obligatoria) y excluye lo condicional. Horas con 23.694 frames/partida; contra Phillip, con sombra o con predictor serán mayores (F0-D lo corrige). Humo (8), perfilado (336), tests de regresión, recogida de DAgger, generación del banco y Dolphin van aparte. Todas las pistas a la vez no caben en pocas decenas de GPU-h ni en una semana de granja: el orden lo marca el mapa de §0.

### Qué se recorta primero

Compresión de la dinámica; todas las variantes SG/EMA/SVReg simultáneas; MPC; K = 4 robusto; RL con el modelo aprendido en el bucle; iteraciones automáticas de DAgger; la campaña Yoshi completa; Dolphin a varias demoras antes de conocer al candidato; F6-R; F6-2.

### Qué se conserva siempre

Réplica homogénea D0–D1–D2 (F0a); paridad temporal y de aleatoriedad; oráculo de presente verdadero; diagnóstico con simulador sombra; `S` y `CQ-full`; `L0` como control histórico; un híbrido con estructura geométrica (`H`); SIM-BANK-v2; el cruce de cachés verdadera/predicha; un contraste reservado a D = 18; la curva D = 0…18.
