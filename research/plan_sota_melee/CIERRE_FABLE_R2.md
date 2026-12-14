# Cierre de Fable 5.2 a la revisión R2 de Astra

Fecha: 2026-12-13 (01:55 hora local). Responde a [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md). Los documentos `00`–`11` quedan en **versión R3**. No se ha modificado código, no se ha hecho ningún commit ni push, no se ha abierto ningún fichero de secretos, el sello E1 sigue cerrado y el barrido y `J/` solo se han leído.

## 1. Resultado

- **17 parches aplicados, 0 parciales, 0 rechazados.** Antes de aplicar se comprobaron en código y datos las afirmaciones de Astra que podían discutirse (§3); todas se confirmaron, así que no había base para rechazar ninguna.
- En cuatro puntos el texto aplicado **va más allá** de la sustitución propuesta (§4); en uno la **cifra difiere** de la de Astra por una adición propia (F4d).
- Verificación propia de F0 y Campaña 1: superada con un hueco corregido y cuatro pendientes declarados (§6).

## 2. Tabla de parches

Las líneas son las de la versión R3 y señalan el punto principal de cada cambio; el parche se propagó además a todos los documentos que mencionan lo mismo.

| Nº | Estado | Ficheros:líneas | Qué se hizo y motivo |
|---|---|---|---|
| P01 | aplicado | `00:197,231-233,243`; `03:22,31,100-102,119`; `05:11,61,119-120`; `06:68,261`; `07:15,113,148,179,275,286`; `09:45`; `10:112,126-127,148` | G-HIST se divide en **G-HIST-FARM** (única réplica de F0) y **G-HIST-REP** (pasada única de `V_b` en STOP-B, que guarda `rpar_hist_by_sha.json`). La réplica de sondas y de la GRU sale de F1/F2 porque 68 de las 128 partidas val de R-PAR son `V_b`. D = 18 se cita y no se remide antes de STOP-5. E0 solo en su subconjunto permitido (84 de sus 288 partidas son del test retirado). Guarda previa a la lectura `access.require` (T-RES-02) |
| P02 | aplicado | `04:27,45-53,77`; `00:322`; `07:242`; `10:99` | `rsync` con exclusiones **ancladas** (`--exclude=/registry/ --exclude=/experiments/`): las no ancladas borraban `dwm/registry/` del destino. `realpath` en los dos destinos, `--snapshot-base` (copia `G/melee-llm-base` previa a los parches), entorno completo (`PYTHONPATH`, `PYTHONDONTWRITEBYTECODE=1`, `UV_OFFLINE=1`, `DWM_SIMLOG_DIR`). Test T-SYNC-01 |
| P03 | aplicado | `10:22-37`; `04:478,487-498,541-555`; `05:7`; `06:230,257`; `08:138-148` | `CAMP` deja de ser una lista de comandos: `camp.sh --prepare ID` sella contrato y prerregistro; `camp.sh ID JOBS` termina ante error, comprueba accesos, sellos, puertas, memoria y disco, y exige `verify` y `analysis.json`. El contrato vive en `$DWM_EXP/ID/` y nunca se regenera. 29 ID de campaña admitidos desde el principio |
| P04 | aplicado | `02:28,38,185,193-196,212`; `00:126,148`; `07:155`; `10:141` | `L2-Z` inicia la recurrencia con `decode(z_F)` y sus copias y residuos solo dependen de estados decodificados o predichos (T-MODEL-15): antes recibía campos de `s_F` y H2z no era interpretable. `dense12`/`sparse` usan despliegue predicho en ambas condiciones; el muestreo programado pasa a ablación aparte, porque con *teacher forcing* T-MODEL-03 era insatisfacible |
| P05 | aplicado | `02:245`; `04:111,132-133,217-219,270,485`; `03:55,76-77`; `07:76,120`; `10:108,111` | `last_chosen13 [B,13]` en `CausalBatch` y `controller_of` tras `present_game`, como `FayntBrain` (la conversión del adaptador a 14 valores es aproximada). Registro de SIM-TRAJ en **dos etapas** (antes de `env.step` y después del paso, antes del reinicio), porque `run.py:123-139` ensambla los inputs después de `br.act` |
| P06 | aplicado | `02:225,231,234`; `04:356-360`; `00:328`; `05:169`; `07:156`; `10:142` | `q-lim` llama a `sample_chains(…, D = min(D, 12) − 1, …)` y repite el último mando; cadena vacía a D = 0. La llamada anterior fallaba a D = 12 (`L = D + 1` y `1 ≤ L ≤ self.L`). Test T-QLIM-01 |
| P07 | aplicado | `06:14,19,23,28,50,67,74,82`; `00:99,198-208,301,337-338`; `03:79`; `04:273,313`; `05:8,84,88,192`; `07:195`; `09:42`; `10:104,115,139` | Modo de recogida **SIMTRAJ24/12** (24 + 12 partidas por demora y rival no caben en B48). `TapeStep` eager en **toda** comparación emparejada (`exec_mode = sim-tape`), sin condición de sobrecoste; el grafo queda como comprobación opcional (G-GRAFO). `pair_group`, `design_D`, `rival_id` y `campaign_seed`: con la clave anterior no se podían emparejar F0b con F0a ni `A0` con `A(D)`. Semillas reasignadas (20000–20003 y 30000–30031 ya estaban gastadas por el barrido) |
| P08 | aplicado | `03:113,203-209,219-236,240,254-264,270`; `05:171`; `07:129-133`; `10:144`; `00:278,313` | Protocolo cerrado del banco: hasta 4.096 raíces y 16.384 candidatas; partición por **partida de origen** antes de generar variantes; multiconjunto idéntico sin excepción; presentación aleatorizada; tarea primaria = primer contacto favorable a L ∈ {6, 12}; tareas secundarias fuera de la puerta hasta tener definición numérica; modalidad reactiva solo si se reproduce el estado interno y el RNG del rival; L = 18 ni se genera antes de STOP-5; empates 0,5; controles conjuntos como competidores |
| P09 | aplicado | `07:253-305`; `10:39-67`; `05:61` | 25 puertas con comando literal. Subpuertas que rompen los ciclos: G-SUPERVISOR-BASE, G-ARNES-BASE, G-DATOS-OFFLINE / G-DATOS-SIM, G-ENCODER-BASE, G-DINAMICA-BASE, G-TIEMPO-REAL, G-HIST-FARM / G-HIST-REP. G-CONSUMIDOR, G-RL y G-DOLPHIN solo si se ejecuta su pista. Filas de F5-Y, F5-N2 y F3a-q en la tabla de puertas |
| P10 | aplicado | `10:129-131,137-148`; `04:458,563-592`; `05:131-146,161-172` | Matrices explícitas: F1 (14 entrenamientos + 2 encoders aleatorios, `runs.json` generado), F2-1 (10 entrenamientos), F2-3 (`models.json`), F2-7 (`models_2b.json`), entrenador y config de `q-lim`, instantáneas individuales por paso. Tareas nuevas T-F2-03a, T-F3-01q, T-F3-03w y T-F4-06b |
| P11 | aplicado | `00:139-142`; `05:175-181,261`; `02:149,294`; `09:89-91,173-185`; `10:147,160,168,174` | Reglas deterministas: `W-cand` (banco → acierto → divergencia con Faynt; empate a `H`; bloqueo de STOP-B si ambos incumplen causalidad) registrado por sha **antes** de leer `V_b`; `W* = W-cand` (cambiar exige F3b-alt, 192 partidas); `C*` y `C_info` por el panel F4; `C_info` es sexto brazo **obligatorio** si difiere de `C*` |
| P12 | aplicado | `00:186-190,265-269`; `06:148,171-186`; `01:156-166`; `05:44-48,321,353`; `07:203`; `09:3,30,77-84,190-196` | α familiar 0,05 = 0,025 unilateral (secuencia H1 → H3 → H4 → H5) + 0,025 (Holm): dos familias al 5 % sumaban hasta 9,75 %. Veredictos asignados en orden (equivalencia, superioridad, inferioridad, inconcluso), con los umbrales de relevancia aparte y sin acreditar equivalencia con intervalos degenerados. T-STAT-09 con nulos parciales y la frontera de −5 pp. Correcciones de H1, H4, H5 y de los textos de refutación |
| P13 | aplicado | `04:374,406,531-534`; `00:326,342`; `03:185`; `05:177,222,261,353`; `07:188,302`; `08:130`; `10:77,84,159,174-176,187` | Un manifiesto **inmutable por fase** (`candidates_stopB`, `f3b_students`, `core_stop5`, `replicas_<exp>`) y orden obligatorio `frozen write` → `frozen verify` → G-CONGELACION → apertura. Nuevo STOP-Ca entre F3a y F3b |
| P14 | aplicado | `00:257-342` | Tabla «Contratos únicos»: umbrales, semillas y conjuntos, dimensiones, comandos, contadores y presupuestos, cada uno con un solo valor y el documento que manda. Nombres unificados (`es_mismatch_frames`, `rng_sig`, `exec_mode`, `encode_last(win61, history_mask, stage)`, `latent_dim`/`rep_dim`) |
| P15 | aplicado | `10:205-226`; `08:68-88,100`; `05:333-378`; `01:263-276`; `09:46,49`; `00:340-341` | Desaparece el margen de 60–75 días. Suma real de tareas, escenarios de partidas separados y ampliaciones identificadas (§5) |
| P16 | aplicado | `11:3-4,137-166,172-181,222-237,241-256,277-308`; `00:330`; `02:104`; `09:20,123,128`; `01:253` | Actualización de Push-T con tres lecturas fechadas (§7), rutas reales, vigilante con `-maxdepth 5` y relectura registrada también cuando no hay cambios |
| P17 | aplicado | `01:18-28,160-164`; `05:325,331`; `09:192,205,209`; `00:48,100,170` | S3 se limita al valor incremental del residuo (atribuirlo a JEPA exige `H-RND` y `H-SUP`); S7 no afirma «mejor Fox público»; F6-R solo certifica la estabilidad de `W* − C*` a D12 y D18; F6-1 no proporciona R(D) porque no incluye `A0` |

## 3. Comprobaciones previas en código y datos (solo lectura)

Todas confirmaron lo que afirma Astra.

| Afirmación | Dónde se comprobó |
|---|---|
| Semillas 20000–20003 y 30000–30031 ya usadas | `S18/farm_scripts/07_smoke.sh`, `08_scale.sh` |
| `sample_chains` usa `L = D + 1` y el decodificador exige `1 ≤ L ≤ self.L` | `E1/models.py` |
| No existe `test_neutral2_select_boundaries`; el test real es `test_neutral2_gate_changes_only_eligible_low_confidence_disagreements` | `M/tests/test_neutral2.py:23` |
| El saludo del rival remoto se recibe en el cliente (`:61-64`) y lo envía el servidor (`:105-110`) | `M/train/farm/remote.py` |
| `--seed` fija a la vez el entrenamiento (`:434`) y las partidas (`:500`); `LIVE` en `:435` | `M/train/farm/rl.py` |
| `phillip.py` no importa `os` y lanza `uv run --no-project --with onnx --with numpy` | `M/train/farm/phillip.py` |
| `controller_of` sobre el paquete de 13 valores; ensamblado de inputs después de `br.act` | `M/train/farm/faynt.py:283-284`, `run.py:123-139` |
| W1-L s1 está en local, sha256 `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491` | `D:\melee-data\e1_runs\w1_pair_seed1_local\…\ckpt.pt` |
| Cifras de Push-T del §6.1 de Astra (muestreo) | `J4/`, `JC/` |

## 4. Diferencias respecto al texto de Astra

1. **F4d pasa de 192 a 384 partidas**: `W*` juega también el panel F4 para que `P − W*` se lea sobre los mismos bloques. Por eso F4b–f son 1.776 (y no 1.584), la tabla Fox completa 17.136 (Astra: 16.944) y el escenario ampliado 23.792 (Astra: 23.600).
2. **Días-agente 90,75** en lugar de 83,75: los 7 días de diferencia son las tareas y ampliaciones que la propia revisión exige.
3. **Refutación de T2 precisada**: exige además que no se haya cumplido H2 ni la superioridad de H2z; con la regla literal, un IC de [+1, +3] pp cumplía H2 y refutaba T2 a la vez.
4. **Añadidos no pedidos**: rango 31432–31999 para la recogida de DAgger y 1000000+ para entornos de RL; estados `IMPLEMENTED`/`DONE` para separar implementación y verificación de granja mientras viva el barrido; tests T-SYNC-01, T-ISO-03, T-FX-01/02, T-PROBE-01, T-MODEL-15, T-QLIM-01, T-DATA-10, T-RES-02 y T-CAMP-01; puerta opcional G-GRAFO; fila R-34b en la matriz de riesgos.

## 5. Cambios de cifras

| Concepto | R2 | R3 |
|---|---:|---:|
| Días-agente (suma de las 67 tareas, sin relecturas) | 83,75 (62 tareas) | **90,75** |
| Ídem sin Dolphin y Yoshi / además sin F5-N2 | 76,75 / 75,25 | 83,75 / 82,25 |
| Calendario | 6–9 semanas | 8–11 semanas (hipótesis) |
| Campaña 1, tamaño base | 3.072 | 3.072 (+ hasta 960 de ampliaciones reservadas) |
| F4b–f | 1.584 | **1.776** (1.584 sin la evaluación de RL) |
| F6-1 | 3.648 | 3.648 con cinco brazos; **4.224** con seis |
| «Subtotal obligatorio» 14.304 | sí | eliminado |
| Núcleo Fox | — | **16.416** (274,92 h a 393 f/s; 154,35 h a 700) |
| Tabla Fox completa, sin / con F5-N2 | ≈ 16.940 | **17.136 / 17.232** (286,98 / 288,59 h a 393 f/s) |
| Escenario ampliado / con ampliaciones de la Campaña 1 | ≈ 23.600 | **23.792 / 24.752** (398,45 / 414,53 h a 393 f/s) |
| SIM-TRAJ sin comprimir | ≈ 6,1 GB «como máximo» | ≥ 6,14 GB antes de campos crudos; se proyecta con las primeras 24 partidas |
| Banco, frames de simulador | ≈ 2,6 M (en `05`) | hasta 18.874.368 más restauración de prefijos |

## 6. Comprobaciones de coherencia realizadas

| Comprobación | Resultado |
|---|---|
| Puertas citadas en `00`–`11` frente a las 25 definidas en `07` §14 | ninguna sin definir |
| Tareas `T-Fn-xx` citadas frente a las 67 filas de `10` | una errata (`T-F2-09` sin sufijo en `10:211`), corregida |
| Tests citados frente a los 138 del catálogo de `07` | ninguno sin definir |
| STOP citados frente a los 17 del registro de `10` §1 | ninguno sin definir |
| Nombres y cifras retirados (`G-HIST` y `G-DATOS` sin sufijo, `frozen_models.sha256`, `ereal_mismatch_frames`, `rng_signature`, `test_no_llm_sdk`, `-maxdepth 3`, `rpar_val` en F1, `60–75`, `14.304`, `16.944`, `17.040`, `23.600`, semillas 30000–30095 y 20100, `36000–37999`, «Versión R2») | cero apariciones normativas; las tres que quedan son explicaciones de por qué no se usan |
| Rangos de semillas de `01`–`10` frente a la tabla única de `00` §6.5 | todos dentro de la tabla |
| Suma de días-agente recalculada desde las tablas de `10` | F0 27,75; F1 10,5; F2 17; F3 4; F4 14,75; F5 11,5; F6 5,25 = 90,75 |
| Sumas de partidas y horas recalculadas desde las celdas | 3.072; 960; 1.776; 5.904; 3.648 / 4.224; 16.416; 17.136; 17.232; 23.792; 24.752: coinciden en `00`, `01`, `05`, `08` y `10` |
| Aritmética auxiliar | 7 × 48 = 336 (perfilado); 6 × 2 × (24 + 12) = 432; 16.384 × 1.152 = 18.874.368; 432 × 23.694 × 600 = 6.141.484.800 |
| Rutas de Push-T citadas en `11` | las 14 comprobadas existen |
| Insumos externos de F0 | caché `e1_v1_trval`, sidecar y checkpoint de W1-L presentes |
| Finales de línea | CRLF en el 100 % de las líneas de los doce documentos |

**Recorrido de `10` como agente sin contexto (F0 y Campaña 1, 47 tareas hasta T-F3-03w).** Hecho de forma mecánica sobre las tablas (columnas de dependencias, ficheros, comando y aceptación) y con lectura dirigida de las tareas de arranque y de cierre, no con una relectura completa línea a línea.

- Todas las tareas tienen comando literal y criterio de aceptación; todas las dependencias apuntan a tareas anteriores, sin ciclos.
- Todo fichero que consume un comando lo produce esa tarea o una anterior (`runs.json`, `models.json`, `models_2b.json`, `profile.json`, manifiestos de congelación, contratos).
- Cada puerta se cierra en una tarea que ya dispone de sus dependencias.
- **Hueco encontrado y corregido**: las campañas `F4c-collect` y `F4d-collect` no tenían fila en la tabla de puertas (`07:294`).

Pendientes que el agente encontrará y que el plan ya declara como tales:

1. Los valores numéricos de LR, lote y actualizaciones de las matrices F1 y F2 se escriben en los JSON tras el piloto de 200 pasos; no hay evidencia local para fijarlos ahora.
2. Las tareas secundarias del banco carecen de definición numérica y por eso quedan fuera de la puerta.
3. Mientras el barrido siga vivo, toda verificación de granja espera a STOP-0: las tareas quedan `IMPLEMENTED` hasta entonces.
4. T-F0-18 (revisión pública de Mateo) puede quedar `BLOCKED` sin STOP-12; no bloquea F0.

## 7. Push-T: lecturas

- 12-dic, 21:20 UTC (Fable): corte histórico, conservado.
- 12-dic, 23:49 UTC (Astra): incorporadas las novedades de su §6.
- **13-dic, 00:43 UTC (Fable)**, nuevo respecto a Astra: actor denso (96/120 frente a 62; las protecciones no añaden) y selección conjunta `pronto_seguro` de fase, que pasa a una confirmación de 400 episodios aún sin decisión; cruce entre mundos (el actor se especializa en los errores de su predictor; entrenar con los tres mundos lo reduce); llegada y freno; ajuste con élites (87 frente a 82, no supera su regla); SG con el encoder desconectado 2.000 pasos (0/80).
- Consecuencia: **no se abre ninguna familia nueva**. Ninguna receta de PÚBLICAS cumple su criterio; `P` sigue entrenándose sobre SIM real, sin imaginación libre ni MPC; la compresión sigue fuera del camino principal.

## 8. Barrido (solo lectura)

Se incorporó como dato descriptivo en `00` §7.2. Entre la lectura de las 00:59 y la de las 01:50 se completaron más celdas de P3 (Yoshi contra `faynt:10M-Arena/YOSHI`): control 28-20-0, 18-30-0, 8-40-0 y 3-45-0 a D = 0, 1, 2 y 4; neutral2 19-29-0 y 8-40-0 a D = 0 y 1. Las añadí a la tabla descriptiva aunque el encargo citaba solo la celda control a D = 0; las celdas parciales no se citan. Nada de P3 interviene en ninguna decisión. El barrido seguía activo (6 procesos `farm.run`) y no se tocó.

## 9. Dictamen

**El plan está listo para entregarse a un agente autónomo**, que debe empezar por T-F0-01 y pararse en STOP-0 antes del primer lanzamiento de granja si el barrido sigue vivo. Quedan fuera de lo que este cierre puede garantizar: que los comandos funcionen (los módulos aún no existen) y la relectura independiente de R3 por parte de Astra, que no se ha hecho.
