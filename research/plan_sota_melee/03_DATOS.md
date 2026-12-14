# 03 · Datos: corpus, splits, alineación temporal, anti-fugas, SIM-TRAJ y SIM-BANK-v2

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y **canon** como en [00_INDICE](00_INDICE.md) §2, §5 y §6 (convención temporal §5.1, semillas §6.5, reservas §6.6, valores únicos §6.8). STOP en [10](10_ROADMAP_AGENTE.md) §1.

## 1. Inventario

| ID | Corpus | Tamaño | Dónde | Estado |
|---|---|---|---|---|
| **R-FOX** | replays Slippi Fox–Fox de `erickfm/melee-ranked-replays@ef54ddc2` | caché train+val: **2.199 train / 333 val** (`V_a` 163, `V_b` 170), 24.753.258 filas, vocabulario de 179 animaciones | `E0_DATA` = `D:\melee-data` = `/mnt/d/melee-data`; caché `cache/e1_v1_trval` (`index.json` sha `9100d565…`) | [H] índice de la caché, `E1/e1common.py:39-51` |
| **R-ITEMS** | sidecar de proyectiles de la caché principal | `cache/e1_v1_trval_items/` (`projectiles.npy` ≈ 2,77 GB, más `action.npy`, `action_frame.npy`…) | ídem | [H] existe; la correspondencia de los índices `e1_v1_trval` y `e1_v1_trval_items` está **comprobada por metadatos** (las 2.532 partidas coinciden en sha, split, escenario, longitud y desplazamiento en caché; 24.753.258 filas; los NPZ originales referenciados están presentes). T-DATA-03 la vuelve a comprobar en cada máquina (§2.1) |
| **R-RETIRADO** | split `test` de `A6-split-v1-E1` | 1.128 partidas | fuera de la caché `trval` | [H] **retirado: no se usa** |
| **R-SELLADO** | cohorte independiente `diamond_a5/a6`, `master_a3/a4`, `platinum_a2/a3` | **822 partidas** | sello `W/evidence/E1/independent_test_seal.json` | [H] **cerrado todo el ciclo** ([00](00_INDICE.md) §6.6). No es un split de `load_cache`: pertenece al protocolo de `E1/final_eval.py` (puertas `G1-dyn`/`G1-q`, 5 semillas, 30 M de muestras) y su apertura bloquea entrenar (`E1/e1common.py:124-128`) |
| **R-PAR** | subconjunto del par W1-L | 512 train / 128 val; 4.916.363 + 1.267.095 = 6.183.458 filas (selección sha `5beff46e…`); **las 128 de val son 60 de `V_a` y 68 de `V_b`** | misma caché; **el bundle publicado no trae proyectiles** | [H] `E1/runpod/build_w1_pair_bundle.py:23-30` (primeras n por sha1), `W/deliverables/runpod_w1_pair/README.md` |
| **HAL-MDS** | `ericyuegu/hal-mds-dataset` (todos los personajes) | ≈ 173 GB | no está en local | [H] **no cabe** (`D:` 19 GB, `C:` 51 GB). No bloquea ninguna fase Fox. Alternativa futura: selección por manifiesto con presupuesto de disco cerrado (STOP-12), sin suponer que los fragmentos se filtran por personaje antes de inspeccionar índices |
| **SIM-TRAJ** | trayectorias cerradas de la granja | por generar (§2.3) | `G/dwm-data/simtraj/` | [P] |
| **SIM-BANK-v2** | banco contrafactual cruzado estado × orden | por generar (§6) | `G/dwm-data/bank/` | [P] |
| **DWM-OFF** | cohorte offline nueva generada en SIM, solo si se quiere confirmación offline de DWM | por definir en el prerregistro de F6 | `G/dwm-data/off/` | [P] sustituye al uso de R-SELLADO |

Avisos [H]:

- Faynt, HAL y slippi-ai se entrenaron con los **mismos volcados ranked** que R-FOX: esas partidas no son «nunca vistas» por Faynt; sí lo son las trayectorias de SIM.
- La caché de E0 `e0_floors_v1` contiene partidas que son test en E1. No usarla. Las 288 partidas de `W/evidence/E0/splits.jsonl` son, por cruce de metadatos con E1, 180 train, 10 `V_a`, 14 `V_b` y **84 del test retirado**: cualquier prueba que use E0 recorre solo su subconjunto permitido (train y `V_a`) y ninguna reproduce una cifra histórica recorriendo E0 entero ([00](00_INDICE.md) §6.6).
- El 3,41 % de los frames tiene copias por rollback; se conserva la **última** copia.
- `pre_action(f) == post_action(f−1)` solo en el 96,97 %: los campos *pre-frame* no se usan como observación.
- Los inventarios y sellos se verifican por **metadatos permitidos** (índices, shas, recuentos); nunca se abre el contenido sellado para probar que sigue cerrado.

## 2. Qué corpus alimenta a qué

| Consumidor | Corpus | Nota |
|---|---|---|
| Réplica histórica de sondas y de la GRU (ronda 2) | las 128 partidas val de R-PAR (60 de `V_a` + 68 de `V_b`) | **aplazada a la pasada única de `V_b` en STOP-B** (T-F2-09b), que guarda los agregados por sha; se informa como **verificación del evaluador ya usado**, no como selección nueva. En F1 solo se evalúan, de forma descriptiva, las 60 de `V_a` |
| Encoders y sondas nuevas (F1) | R-PAR train; el finalista, R-FOX train. Selección: 128 partidas de `V_a` (§3.2) | mismas partidas para todas las variantes |
| Dinámica, etapa 2a (F2) | R-PAR / R-FOX train | la cola son mandos futuros humanos: **proxy offline** (§4.3) |
| Dinámica etapa 2b, `CDAG`, `CQ-full-DAG`, consumidor `P` | **SIM-TRAJ** (parte esencial del diseño, no opcional) | colas realmente comprometidas por un agente con demora |
| Políticas directas `C0/CD/CM/CQ-*` | R-FOX train convertido a entradas de Faynt (§2.2) | `CQ-full` recibe exactamente los campos causales del WM |
| q (`q-lim`) | R-FOX train; para rivales bot, SIM-TRAJ de rivales de **desarrollo** | nunca trayectorias de rivales reservados |
| Gimnasio (B8-5) | tres distribuciones: R-FOX val, SIM-TRAJ val, estados de SIM-BANK-v2 | |
| Pista Yoshi (F5-Y) | SIM-TRAJ Yoshi | vocabulario, estadísticas y cobertura **propios** (§2.4) |

### 2.1 De NC33 a NC61 y el sidecar de proyectiles [H/P]

`Prereg16Encoder` (el encoder de los brazos nuevos) espera las filas con **cuatro ranuras de proyectiles anexadas**: `NC61 = 33 + 4·7` por jugador-fila. `L0` no: el checkpoint W1-L usa `BlockEncoder` NC33, sin sidecar ([02](02_ARQUITECTURAS.md) §4.1). La caché guarda NC33 y el sidecar aparte. Antes de entrenar nada con R-PAR se construye y verifica la correspondencia partida a partida entre R-PAR y R-ITEMS por **sha de partida, longitud, desplazamiento en caché (`start`) y escenario**; `start` es un desplazamiento dentro de la caché: el índice no demuestra por sí solo la igualdad del identificador físico del primer frame. Una discrepancia invalida la partida, no se rellena. La transformación NC33 + sidecar → NC61 es una función única y versionada ([04](04_IMPLEMENTACION.md)); la memoria se dimensiona con NC61 (R-FOX train+val ≈ 12,1 GB en float32, frente a 6,5 GB en NC33): **nunca residente entera** en los 15 GB de WSL, sino memmap y ventanas bajo demanda con una implementación **nueva** de ventanas acotadas (`E1/data.py:85-106` construye un `Block` materializando los datos y no cumple la restricción de memoria sobre el corpus completo; [08](08_INFRA_Y_COMPUTO.md)).

### 2.2 Entradas de Faynt para las políticas directas [H/P]

`a6_frame_to_game` (`E1/adapter_faynt.py`) necesita campos procesados que **no están íntegros en las filas NC33**. Camino adoptado (T-F4-01): los ejemplos BC se construyen **desde los NPZ originales de train**, no desde la caché, con:

1. **traducción explícita de rutas**: los índices guardan rutas de origen de Windows (`D:/melee-data\parsed`, `D:/melee-data\e1\parsed`); el cargador las convierte respecto de `E0_DATA`;
2. **ficha de disponibilidad por campo**: la paridad contra el parser real distingue campos **reproducibles**, **aproximados** y **ausentes**. Las plataformas de FoD se reconstruyen como `(0, 0)` porque A6 no guarda el evento (`E1/adapter_faynt.py:466`) y el `CacheItemTracker` solo tiene información aproximada sobre ítems (`:639-643`): FoD y la identidad de proyectiles se informan por separado. Una aproximación **no se certifica como identidad exacta** mediante el *roundtrip* del propio adaptador.

El corpus de observaciones Faynt generado aparte por el parser de la granja queda como alternativa no adoptada. El último mando propio (`own`) se reconstruye con **el mismo códec que Faynt** (`controller_of`, `M/train/farm/faynt.py:219-248`), distinto del de `E1/adapter_faynt.py:230-261`; se distinguen `ctrl14`, `ctrl15_raw_visible` y `ctrl15_normalized` para no normalizar dos veces. `CQ-full` y los WM reciben la **misma** representación adicional (T-CQ-01).

### 2.3 SIM-TRAJ: recogida en la granja [P]

Un registrador en el arnés (`dwm/data/simlog.py`, T-F0-13) escribe por partida fragmentos con este esquema. La distinción entre mando **elegido**, **enviado** y **aplicado** es obligatoria. **El registro tiene dos etapas** (`M/train/farm/run.py:123-139` ensambla los dos inputs y ejecuta el paso después de `br.act`, así que un observador llamado solo dentro de `act` no ve esa información, sobre todo en el último frame): `farm.run` entrega al registrador copias del input ensamblado **antes** de `env.step`, y del estado, el input aplicado y el terminal **después** del paso, antes de cualquier reinicio. `SimLog` empareja ambas etapas por partida, generación, jugador y frame, y no devuelve información al cerebro. Directorio de salida: `DWM_SIMLOG_DIR`.

| Campo | Contenido |
|---|---|
| `frame_age` | índice lógico desde el reset |
| `frame_id` | identificador real del motor |
| `rows` | estado NC33 verdadero por frame físico, perspectiva del puerto 1 |
| `items` | sidecar de proyectiles `[T, 4, 7]` |
| `chosen13` | mando empaquetado elegido por Faynt, cuando existe |
| `chosen14` | conversión documentada al códec del predictor |
| `sent_raw` | entrada cruda enviada al motor |
| `applied_raw` | entrada que produjo el estado actual |
| `applied14` | mando aplicado en las unidades del predictor |
| `decision_id` | índice lógico de la decisión (`F`) |
| `application_frame` | frame previsto y frame observado de aplicación |
| `available_mask` | disponibilidad efectiva de cada dato |
| `reset / active / done` | estado del carril |
| `delay` | D de cada jugador (rival: la leída del agente) |
| `match_config` | configuración exacta para reproducir la partida (necesaria para las raíces de §6) |
| `metadata` | hashes de modelos, código, simulador, política, escenario, semillas, `pseed`, brazo |

- El rival Phillip no expone el mando elegido antes de su cola (el servidor de `M/train/farm/remote.py:105-110` devuelve filas ya preparadas para el motor): sin instrumentación adicional, su `chosen*` se marca **ausente** en `available_mask`. Tampoco consume la cinta de aleatoriedad: su semilla, tamaño y orden de lote se registran aparte.
- Invariantes comprobados (T-DATA-05): para cada emisión física `t` con aplicación observada, `applied_raw[t+1]` coincide con `sent_raw[t]` y `applied14[t+1]` con `decode_raw(sent_raw[t])`; la relación entre `chosen13[F]` y `sent_raw[F+D]` se contrasta con el mismo recorrido de generación del mando físico que usa el bot; se verifican reset, máscaras, decisiones sin aplicación por terminación y mandos elegidos no disponibles del rival remoto.
- Frontera de precisión: el `GameState` de SIM conserva `percent` como float32 (`M/melee_llm/sim/state.py:118`); el truncado a entero ocurre en el adaptador posterior. Las filas SIM y de replay difieren además en hurtbox y gatillos lógicos: se entrena con indicador de origen y se documentan tolerancias por campo ([07](07_TESTS.md)).
- **Campaña inicial Fox–Fox: 432 partidas**, semillas 31000–31431. Para `i = 0…5` en el orden D = (0, 1, 2, 4, 6, 12): `train_i = [31000+48i, 31047+48i]`, `val_i = [31288+24i, 31311+24i]`. Dentro de cada tramo, la primera mitad se juega contra `faynt:10M-Base,delay=D,own=1/FOX` y la segunda contra `phillip:plat/FOX`: **24 partidas train y 12 val por demora y rival**. Esos tamaños no son B48: SIM-TRAJ usa un **modo de recogida propio, SIMTRAJ24 / SIMTRAJ12**, independiente de los bloques de inferencia, siempre con `games == lanes` y balanceando los seis escenarios y los dos puertos (4 y 2 partidas por escenario, mitad por puerto). No se utiliza para inferencia de score (T-RNG-02 admite explícitamente `simtraj24` y `simtraj12`). Generador: `A` con `own=1` (también a D = 0). Las iteraciones de DAgger añaden después trayectorias de los propios alumnos con versión nueva (`v2`…) y semillas 31432–31999.
- Ninguna partida contra rivales reservados entra en SIM-TRAJ (`simlog` rechaza sus specs).
- **Almacenamiento por fragmentos** con manifiesto verificable. El esquema mínimo ocupa ≈ 600 B/frame sin los campos crudos: `432 × 23.694 × 600 = 6.141.484.800` bytes, es decir **≥ 6,14 GB sin comprimir antes de incluir los inputs crudos, `chosen13`, máscaras y metadatos**. No hay un máximo fijado de antemano: el presupuesto de disco se **proyecta con las primeras 24 partidas** (tamaño real por frame y compresión) antes de lanzar el resto, y la recogida no continúa si la proyección deja menos de 20 GB libres. Los logits del maestro para DAgger **no se almacenan**: se recalculan por bloques ([08](08_INFRA_Y_COMPUTO.md)).

### 2.4 Pista Yoshi [P]

SIM-TRAJ Yoshi (Faynt-Arena Yoshi contra los rivales de `rl_eval.py`, semillas 34000+) con **vocabulario de animaciones, estadísticas de normalización y cobertura propios**; se informa cuántas animaciones caen en OTHER. No se reutiliza el vocabulario Fox.

## 3. Splits

### 3.1 Replays [H]

- Unidad de split: la **partida** (sha1 del `.slp`). Nunca frames ni ventanas.
- `A6-split-v1-E1`: `bucket = int(sha256('A6-split-v1|' + sha1)[:8], 16) / 2³²`; train < 0,606 ≤ val < 0,697 ≤ test (`E1/e1common.py:48-51,86-100`). `V_a` = bucket < 0,6515 (163), `V_b` = resto (170).
- `data.load_cache` falla si hay partidas de test sin `--allow-test`; ningún código de DWM pasa ese flag.

### 3.2 Uso [P]

| Conjunto | Uso |
|---|---|
| train | ajuste de todo |
| val de R-PAR (128 = 60 `V_a` + 68 `V_b`) | **solo** réplica histórica del evaluador de la ronda 2, y **solo dentro de la pasada única de `V_b`** (STOP-B, T-F2-09b). No da 16 anclas × 163 partidas: el protocolo de R1 era imposible |
| **`V_a`-128** | selección nueva: las **primeras 128 partidas por sha1** entre las 163 de `V_a` de R-FOX, 16 anclas por partida (el RNG registrado se usa únicamente para las anclas) |
| `V_b` | excluido de toda selección; **una única pasada conjunta** en el cierre de F2, tras la validación humana de STOP-B y **después** de registrar por sha la elección de candidatos, anotada en `DWM/registry/access_log.jsonl`. Produce las tablas de cierre y los agregados históricos de R-PAR por sha (`rpar_hist_by_sha.json`), que sirven a toda comprobación posterior. La guarda `dwm.registry.access.require` impide cargarlo antes |
| R-RETIRADO, R-SELLADO | no se usan |

Nota de honradez: val ya se usó en desarrollo (ronda 2); las cifras sobre `V_a` y `V_b` son de selección. Si la réplica histórica no reproduce la ronda 2, puede faltar información de implementación: se investiga, no se declara incorrecto el evaluador de forma automática.

### 3.3 Splits por origen

[P] Los replays son anónimos: el split por partida puede repartir a un jugador entre train y val. Se informan las métricas **por carpeta de origen** y con un control «dejar fuera una carpeta». Esto reduce la dependencia de la **fuente**; **no garantiza** separación de identidad de jugador, y así se declara. Lección de Push-T: muchos episodios comparten pocos orígenes; los intervalos se agrupan por origen ([11](11_LECCIONES_JEPA_PUSHT.md)).

### 3.4 SIM-TRAJ y SIM-BANK-v2

SIM-TRAJ: split por **semilla de partida** (§2.3). SIM-BANK-v2: split por **partida de origen**, hecho **antes** de generar variantes; todas las raíces, ramas y continuaciones de una partida pertenecen a la misma partición (§6).

## 4. Alineación temporal exacta

### 4.1 Convención de fila [H]

La fila `f` = PostFrame(f) + PreFrame(f): **el mando de la fila `f` ya actuó para producir la fila `f`**, es decir, `ctrl(rows[f]) = u_f` en la notación de [00](00_INDICE.md) §5.1. El análisis de E0 lo respalda bajo su condicionamiento concreto (salto → KneeBend en k = 0 en el 98,3 % de 33.186 comprobaciones); el test de alineación (T-ALIGN-01) reproduce **ese** condicionamiento sobre una fixture y sobre el **subconjunto permitido** de E0 (train y `V_a`), no exige el 97 % para cualquier flanco en cualquier estado ni recorre E0 entero. El objetivo de imitación sin fuga es el mando de `f+1`.

### 4.2 Muestra de entrenamiento del presente

Para un ancla `F`, demora `D` e historia `H = 16`:

```text
historia     X    = rows[F-15 .. F]                    # + sidecar → NC61; history_mask si faltan filas
cola propia  Q_F  = ctrl(rows[F+1 .. F+D], jugador 0)  # [D,14] = (u_{F+1..F+D}) = (a_{F-D..F-1}); queue_mask; D por muestra
rival real   Ur   = ctrl(rows[F+1 .. F+D], jugador 1)  # SOLO oráculos y diagnóstico
objetivo     Y_i  = rows[F+i], i ∈ pasos supervisados ∩ [1, D]   # dense12: 1..12; sparse: {1,2,4,6,12}
objetivo BC  a_F  = ctrl(rows[F+D+1], jugador 0)       # mando a elegir (= u_{F+D+1})
```

| Elemento | Granja | Fila de datos |
|---|---|---|
| Estado observado | `s_F` | `rows[F]` |
| Último mando elegido (`own=1`) | `a_{F−1}` = `queued[i,-1]`, actúa en `F+D` | `ctrl(rows[F+D], 0)` |
| Cola pendiente | `a_{F−D..F−1}` | `ctrl(rows[F+1..F+D], 0)` |
| Mando a elegir | `a_F`, actúa en `F+D+1` | `ctrl(rows[F+D+1], 0)` |
| Presente | `s_{F+D}` | `rows[F+D]` |

Coincide con `M/train/own/data.py:57-66` [H]. A D = 0 la cola es vacía y la derivación de identidad se ejecuta **antes** de indexarla.

**El horizonte del estado es D; el del mando es D + 1.** `E1/configs/q.json` modela mandos a D + 1, lo cual es correcto para q; la corrección afecta al **consumo** de la cadena por el predictor de estado, que recorta a los D primeros mandos ([04](04_IMPLEMENTACION.md)). `W/pilot/e0_timing/wm_models.py:453-455` usa D + 1 para el estado y no se reutiliza sin corregir.

En el arnés de **observación**, el mando emitido físicamente en `t` se aplica en `t+1`; la relación `chosen[·] ↔ applied[·+D+1]` se cumple sobre el índice **lógico** de decisión. Los tests comprueban ambos caminos con la misma traza ([07](07_TESTS.md)).

### 4.3 Dos regímenes de cola, etiquetados [P]

| Régimen | Origen de `Q_F` | Qué es |
|---|---|---|
| **proxy offline** | mandos futuros humanos de un replay | preentrenamiento condicional. **No** replica la cola comprometida de una política con demora: los mandos posteriores a `F` pueden reaccionar a estados y acciones que el agente retrasado desconoce |
| **cola comprometida** | SIM-TRAJ | lo que el agente desplegado tiene de verdad |

Todo informe offline dice con qué régimen se midió. Los modelos se seleccionan con **ambos** regímenes: empeorar ligeramente la animación humana no descarta un modelo que mejora en las trayectorias del bot.

### 4.4 Anclas

- Válidas: `F ≥ 15 + margen` y `F + D_max + 1 < T − margen`, `margen = 120`.
- Zancada de evaluación 4; de entrenamiento, aleatoria. La demora de cada muestra se sortea en `D_TRAIN`; ningún lote de entrenamiento ni de selección contiene `D_HELD` antes de STOP-5.
- Semilla de anclas de evaluación: `default_rng(20261212)` sobre partidas ordenadas por sha.

### 4.5 Perspectiva y simetría

- `persp(x, self_port)` pone al jugador propio en la ranura 0. En **replays** cada partida aporta las dos perspectivas (proxy offline).
- En **SIM-TRAJ** la segunda perspectiva solo es una muestra causal si se **reconstruye la cola propia del segundo jugador en su demora real** (la del rival, que puede ser 0, D, 18 o 21, y cuyo mando elegido puede estar ausente). Si no se puede, esa perspectiva no se usa como cola comprometida.
- No se usan vistas espejo ni *jitter* de fase como aumento por defecto (bajaron las sondas de facing y fase en el antecedente de juguete, `W/evidence/A3/REPRESENTATIONS.md` [H]). El marco canónico por *facing* de `S-geo` es una ablación explícita de [02](02_ARQUITECTURAS.md), no un aumento de datos.

## 5. Anti-fugas

| # | Fuga posible | Guardia |
|---|---|---|
| L1 | El encoder ve el mando y la cabeza inversa lo copia | máscara explícita de las columnas de controlador en el encoder. `Feat` **no** es una representación fija (tiene un embedding aprendido de 32 dimensiones, `E1/models.py:83-99`): se declara si se congela, se entrena o se sustituye |
| L2 | El `GameState` de la granja trae `controller_state` de ambos; el presente predicho hereda campos de `s_F` | lista blanca de campos copiados; el mando del rival posterior a `F` no existe en el camino causal |
| L3 | La cola incluye el mando objetivo `u_{F+D+1}` | la cola termina en `F+D`; forma `[D, 14]` y máscara |
| L4 | La historia incluye filas > `F` | **envenenamiento selectivo**: primero se construye la cola autorizada; después se envenenan **solo el estado y los mandos del rival posteriores a `F`**, manteniendo la cola propia y las etiquetas; la salida debe ser idéntica. Envenenar todas las filas posteriores (R1) destruía también la cola legítima |
| L5 | Modificar etiquetas futuras cambia las entradas | los tensores de entrada se calculan antes y no dependen de las etiquetas |
| L6 | La normalización del encoder de origen depende de objetivos futuros del mismo lote (BatchNorm del proyector) | LayerNorm en el proyector nuevo, o normalización en la que las ventanas futuras no intervienen ([02](02_ARQUITECTURAS.md)) |
| L7 | Estadísticas (`mu`, `sd`) o vocabulario calculados con val | solo train; guardados en el checkpoint con el sha del índice; tasa de OTHER informada |
| L8 | Partidas duplicadas entre carpetas | deduplicar por sha1 antes del split; intersección vacía comprobada por metadatos |
| L9 | El rival real del futuro llega a brazos no oráculo | interfaces separadas `CausalArm` / `OracleArm` / `Observer`; `Ur` solo existe en la segunda |
| L10 | Semillas de fases distintas solapadas | `DWM/registry/seeds.json` según [00](00_INDICE.md) §6.5 + aserción en el supervisor |
| L11 | q o la dinámica entrenan con rivales reservados | `simlog` rechaza sus specs |
| L12 | La telemetría con verdad de `F+D` influye en la decisión | el observador se ejecuta después de congelar la decisión; no comparte tensores mutables, generadores, cachés ni referencias al entorno; cambiar la tasa de telemetría no altera decisiones ni pesos |
| L13 | `lane`, semilla del simulador o identificador de partida entran como entrada numérica del modelo | solo el arnés los usa para enrutar |
| L14 | Selección de checkpoint mirando bloques reservados o `D_HELD` | congelación por sha en manifiestos **inmutables por fase** (`DWM/registry/frozen/candidates_stopB.sha256`, `f3b_students.sha256`, `core_stop5.sha256`, `replicas_<exp>.sha256`), escritos y verificados antes de cada apertura; los informes de entrenamiento no contienen `D_HELD`; la guarda de acceso impide leer filas reservadas |
| L15 | Una segunda copia del árbol se salta el registro del sello | autoridad única de los registros en `W/` ([00](00_INDICE.md) §6.6) |

Los IDs de test de cada guardia están en [07](07_TESTS.md). No se usa como guardia la regla «un encoder aleatorio debe quedar a dos puntos de la marginal»: un encoder aleatorio conserva información suficiente para inferir el mando por sus consecuencias (96,78 % en animación [H]).

## 6. SIM-BANK-v2: banco contrafactual cruzado estado × orden

### 6.1 Por qué cambia [H]

En Push-T el banco natural da 83,17 % con futuro predicho, pero un banco que exige invertir la respuesta **tanto al cambiar el estado como al reordenar las acciones** deja a la JEPA en 49,84 %, con el signo de la interacción en 43,68 % (`JC/GEOMETRIA_CONTACTO.md`). El banco de R1 (cuatro permutaciones desde **una** raíz) se puede resolver con una preferencia aditiva por una acción o una secuencia. SIM-BANK-v2 cancela esas preferencias por construcción.

### 6.2 Familia 2 × 2 [P]

| Estado inicial | Secuencia A | Secuencia B |
|---|---|---|
| `s_1` | favorable | desfavorable |
| `s_2` | desfavorable | favorable |

- **`s_1` y `s_2`** difieren en **una propiedad causal relevante**: un frame de fase de animación; posición relativa junto al alcance de contacto; *facing*; final del hitstun; disponibilidad de salto; distancia o altura respecto al borde; inicio o final de la protección de escudo. Ambos son estados **alcanzados por el simulador** (nunca memoria editada): `s_2` se obtiene avanzando un frame más o variando el prefijo de mandos propios.
- **A y B conservan exactamente el mismo multiconjunto de mandos** (sin excepción) y cambian el orden mediante permutaciones físicamente verificadas (retraso de 1 o 2 frames de un flanco, intercambio de subsegmentos). Una candidata que no pueda conservarlo se descarta y se cuenta.
- **Raíces**: hasta **4.096**, identificadas por **partida de origen, semilla, prefijo y frame**. La **partición se hace por partida de origen antes de generar variantes**: todas sus raíces y ramas pertenecen a la misma partición. Las fuentes de **ajuste** de la cabeza de lectura proceden de SIM-TRAJ **train**; las de **evaluación**, de SIM-TRAJ **val** o de escenas guionizadas independientes (`melee_llm/sim/scenes.py`), estratificadas en neutral, presión de escudo, combo, fuera del escenario y aturdimiento. Semillas 33000–33999.
- **Reproducibilidad**: checkpoint del simulador validado (`EnvBatch.copy_matches_from`, `MB/melee_sim/env_batch.py:331-391` [H], comprobando además buffers Python, cursor y vistas) **o** reconstrucción del prefijo completo con `applied_raw` y `match_config` de SIM-TRAJ.
- **Rival durante la rama**: dos modalidades, siempre etiquetadas: (a) secuencia **abierta** grabada, la misma en las cuatro ramas; (b) política que **reacciona** al estado bifurcado. La modalidad reactiva exige comprobar además la **reproducción del estado interno y del RNG de la política rival** al restaurar la raíz; si no se reproduce, la familia solo cuenta en la modalidad abierta. Dentro de una familia la política de continuación es la misma.
- **Presentación**: el orden de presentación de estados y secuencias se **aleatoriza después de establecer la verdad física**, y la orientación de la etiqueta permanece **oculta al evaluador** (ninguna posición fija es «la favorable»).
- **Cola comprometida**: las intervenciones sobre `u_{F+1..F+D}` sirven para **diagnosticar la dinámica**; el agente desplegado no puede cambiar esa cola, y una búsqueda desplegable empezaría en `F+D+1`.

### 6.3 Horizontes

| Banco | L | Uso |
|---|---|---|
| corto | 2, 4 | sensibilidad a errores de uno o dos frames |
| principal | 6, 12 | comparación de dinámicas candidatas (los mismos L en construcción y evaluación) |
| extrapolación | 18 | **se genera y se evalúa únicamente tras STOP-5** (ni siquiera se generan sus ramas antes) |

Cada rama se despliega `L + 30` frames; la continuación de 30 es **la misma** en las cuatro ramas de una familia y sirve solo para etiquetar.

### 6.4 Etiquetas [P]

**Tarea primaria**: **primer contacto favorable hasta L ∈ {6, 12}**, definido por el primer inicio de hitstun **causado al rival antes de recibirlo**. Los empates simultáneos se excluyen de la tarea y se contabilizan. Las ramas utilizan la misma continuación de 30 frames y, en la modalidad abierta, la misma secuencia del rival.

**Tareas secundarias** (binarias e independientes; se informan, pero **no entran en la puerta** hasta disponer de definiciones numéricas completas, que se escriben como enmienda fechada antes de usarlas):

| Tarea secundaria | Favorable si | Falta por definir |
|---|---|---|
| primer contacto desfavorable | no nos golpean primero | — (espejo de la primaria) |
| pérdida de stock en la continuación | no la perdemos / la pierde el rival | ventana exacta |
| recuperación | volvemos al escenario | criterio operacional de «volver» |
| diferencia de daño acumulado | Δ% a favor mayor que un umbral | valor del umbral |
| tiempo hasta volver a ser accionable | menor | definición de «accionable» |

### 6.5 Filtro, sobremuestreo y denominador

Una familia es **informativa para una tarea** si las cuatro ramas cumplen el patrón cruzado de §6.2 en esa tarea. La tasa de aceptación es desconocida (en Push-T hicieron falta entre 2.697 y 24.576 intentos para 512 parejas): se generan candidatas por lotes, a partir de hasta 4.096 raíces, hasta alcanzar el objetivo o agotar un tope de **16.384 candidatas**, y se registra el **denominador completo** (candidatas, descartes por motivo, aceptadas por estrato y tarea). Objetivo: **2.048 familias informativas en total** en la tarea primaria: **512 de ajuste** de la cabeza de lectura (raíces de la partición de ajuste) y **1.536 de evaluación** (raíces de la partición de evaluación). Si no se alcanza, se informa la cobertura lograda y los estratos vacíos; no se relaja el patrón.

### 6.6 Métricas

Sea `V(s, a)` la puntuación predicha de una rama y

```text
I = [V(s_1, A) − V(s_1, B)] − [V(s_2, A) − V(s_2, B)]
```

- acierto de la preferencia individual; acierto de las dos preferencias de cada par; **signo correcto de `I`**; acierto de las cuatro combinaciones;
- *regret* físico al elegir con la predicción; cobertura de familias informativas;
- resultados con **futuro observado** (techo de la cabeza de lectura), con mandos reales del rival (diagnóstico) y con rival por `q-lim` o persistencia (causal).

**Controles triviales** (ignoran la interacción): estado sin acciones; acciones sin estado; persistencia; etiquetas barajadas. Con el multiconjunto idéntico y la presentación aleatorizada deben dar azar; si no, el banco está mal balanceado y se rehace. **Controles conjuntos estado + acción** (estado + mando sin dinámica, que ganó a W1-L 42,77 % frente a 36,99 % en el antecedente de primer golpe [H]; representación aleatoria; y `S`): **pueden aprender interacciones** y se informan como **competidores**, no se les exige azar.

A los empates de predicción se les asigna **0,5**. La cabeza de lectura se ajusta **solo** con las 512 familias de la partición de ajuste. Los intervalos se agrupan por **partida de origen**.

### 6.7 Puerta de desarrollo (B8-4) [P]

1. acierto individual balanceado ≥ 60 %, **y**
2. límite inferior del IC95 de la ventaja sobre los **controles triviales** > 0, **y**
3. límite inferior del IC95 del signo de la interacción > 50 %.

Todo ello sobre la tarea primaria y el banco principal (L ∈ {6, 12}), con las 1.536 familias de evaluación.

La comparación «+5 pp frente a la variante sin inversa» pertenece solo al experimento de la cabeza inversa: no impide que una representación estructurada sin inversa (`S`, `S-geo`) llegue a juego. Un banco natural alto con banco cruzado al azar suspende cualquier planificación en imaginación ([09](09_RIESGOS_Y_CASUISTICAS.md)).

### 6.8 Coste [P]

Por familia candidata: 4 ramas × 2 modalidades de rival × Σ(L+30) para L ∈ {2, 4, 6, 12} = 4 · 2 · 144 = **1.152 frames**. Con el tope de 16.384 candidatas: **hasta 18.874.368 frames** de simulador, más la restauración de raíces (prefijos de hasta miles de frames si no se usan checkpoints; por eso se prefieren checkpoints validados). Al ritmo del simulador solo (≈ 17.500 f/s [H]) son decenas de minutos; el coste real es la infraestructura de raíces reproducibles, el verificador físico y los tests del banco (varios días de agente, [10](10_ROADMAP_AGENTE.md)). El banco se genera **después** de recoger SIM-TRAJ. Orden de trabajo (T-F2-06): primero el evaluador sobre un banco sintético, después generación y verificación del banco real, después la puerta completa.

## 7. Caché, versiones y hashes

| Artefacto | Ruta | Identidad |
|---|---|---|
| caché de replays | `E0_DATA/cache/e1_v1_trval/` | sha de `index.json` (`9100d565…`) |
| sidecar de proyectiles | `E0_DATA/cache/e1_v1_trval_items/` | sha por fichero + tabla de correspondencia verificada |
| selección R-PAR / `V_a`-128 | listas de sha1 | sha de la lista (`5beff46e…` para R-PAR) |
| normalización y vocabulario | dentro de cada checkpoint + `train_index_sha` | sha256 |
| SIM-TRAJ | `G/dwm-data/simtraj/<campaña>/{chunks/, manifest.json}` | sha256 de cada fragmento, specs, semillas, `code_rev`, `sim_rev`, shas de pesos de **los dos** contrincantes, `exec_mode`, `campaign_seed` y firma de la cinta de aleatoriedad (`rng_sig`) |
| SIM-BANK-v2 | `G/dwm-data/bank/v2/{families/, manifest.json, denominator.json}` | ídem + semilla del generador y denominador |
| ventanas precomputadas | `E0_DATA/cache/dwm_windows_v1/` | derivable; **regenerable** |

Reglas:

1. Todo entrenamiento escribe en su `run.json` los sha de **todas** sus entradas; los evaluadores se niegan a evaluar un checkpoint cuyo `train_index_sha` no coincide.
2. Versionado por nombre: un cambio de esquema nunca reescribe una versión.
3. No hay borrado automático de evidencias ni de intentos parciales: se conservan manifiesto y huellas, y se marca explícitamente qué artefactos son regenerables.
4. Presupuesto de disco: SIM-TRAJ ≥ 6,14 GB sin comprimir por campaña Fox antes de los campos crudos (se proyecta con las primeras 24 partidas), otro tanto en Yoshi; el disco virtual de WSL crece sobre `C:` (51 GB libres; ≥ 20 GB libres antes de cada campaña, alarma a < 15 GB). Ver [08](08_INFRA_Y_COMPUTO.md).
5. Nada de esto entra en git.
