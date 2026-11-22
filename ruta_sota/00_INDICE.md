**R10 invalida una pieza central de la ruta: la justificación empírica de H1.** Las cifras de E32 que la ruta atribuía a Faynt Fox contra Fox («48/48 sin demora, 0/48 con 1 frame, `own=1` 42/48, 20/48 y 0/48 desde 4») son de un Yoshi entrenado con RL y no publicado; nadie ha medido Faynt Fox con demora. El objetivo (estado del arte con demora impuesta) se mantiene, pero el orden cambia: primero se mide (A0, A1) y solo después se entrena.

# 00 · Índice de `ruta_sota/`

Fecha: 2026-11-22. Tanda de lectura, verificación y redacción: no se entrenó, no se jugó ninguna partida, no se alquiló GPU y no se modificó ningún fichero existente. Todo lo que hay aquí es especificación, borrador o veredicto; nada es un resultado experimental nuevo. Los únicos cálculos ejecutados son scripts de segundos en CPU, guardados con su salida en [anexos/](anexos/).

## Qué decide este conjunto de documentos

1. La ruta de [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) y [RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md) no puede ejecutarse tal como está escrita: su prueba de cordura del arnés es irreproducible, su descomposición de brazos no identifica lo que dice y su puerta offline compara objetos distintos ([10](10_REVISION_CRITICA.md) §5, C-1 a C-7).
2. La ruta corregida empieza por dos mediciones sin piezas aprendidas: A0 (línea base de Faynt Fox con demora) y A1 (¿le sirve a Faynt recibir el presente exacto del simulador?). Solo si A1 muestra efecto se entrenan q y el predictor (fase 1 offline). Es una PROPUESTA del coordinador a partir de [10](10_REVISION_CRITICA.md) §4; la decide el usuario ([12](12_DECISIONES_DEL_USUARIO.md), D-01).
3. Todo lo que se juega exige ISO, Linux y CUDA en una máquina propia; nada de eso está comprobado en la máquina actual (Windows 11). Es el primer bloqueo real ([11](11_BACKLOG.md), T-01).

## Documentos y orden de lectura

| Orden | Documento | Qué es | Estado |
|---|---|---|---|
| 1 | [10_REVISION_CRITICA.md](10_REVISION_CRITICA.md) | Veredicto afirmación por afirmación (54 de HALLAZGOS, 46 de TRABAJO), tres argumentos contra la ruta, ruta alternativa A0 → A1 → A2 y lista de correcciones C-1 a C-17 | Completo; escrito sin leer los demás documentos |
| 2 | [12_DECISIONES_DEL_USUARIO.md](12_DECISIONES_DEL_USUARIO.md) | Decisiones que bloquean el trabajo, con opciones, recomendación y valor por defecto | Completo |
| 3 | [11_BACKLOG.md](11_BACKLOG.md) | Tareas ordenadas con dependencias, ficheros, criterio de hecho y coste | Completo |
| 4 | [01_OBJETIVO_Y_ESTADO_DEL_ARTE.md](01_OBJETIVO_Y_ESTADO_DEL_ARTE.md) | Afirmación falsable S-B(D), titulares atribuidos, panorama a 22-11 con URL y SHA, novedad | Completo, segunda pasada hecha |
| 5 | [04_ARNES_DE_JUEGO_Y_DEMORA.md](04_ARNES_DE_JUEGO_Y_DEMORA.md) | Integración en melee-llm, demora, plataforma, comandos de A0, diseño de A1 en la granja, fila por partida | Completo; ningún comando ejecutado |
| 6 | [05_PREREGISTRO_E3_BORRADOR.md](05_PREREGISTRO_E3_BORRADOR.md) | Preregistro de A0, A1 y E3: brazos, celdas, potencia, multiplicidad, criterios, sellado | BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO |
| 7 | [03_PREDICTOR_DEL_PRESENTE.md](03_PREDICTOR_DEL_PRESENTE.md) | Brazos canónicos 2×2, predictor directo, ítems, consumo de K hipótesis, latencia | Completo, segunda pasada hecha |
| 8 | [02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) | q-seq y q-act (`q_route`), métricas, híbrido, curva de datos, ficheros de `pilot/e1` y pruebas T1–T13 | Completo, segunda pasada hecha |
| 9 | [06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) | Cierre del contrato reducido, enmienda AMEND-01 de G1-q, contrato de la fase 1 | BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO |
| 10 | [07_EVALUADOR_Y_PRESUPUESTO.md](07_EVALUADOR_Y_PRESUPUESTO.md) | Evaluador focal reanudable, muestreo de anclas, horas y coste por fase, comprobación de cada EST | Completo, segunda pasada hecha |
| 11 | [08_AJUSTE_DE_POLITICA_Y_RL.md](08_AJUSTE_DE_POLITICA_Y_RL.md) | Fase 4: alumno nuevo (brazo c) por DIDA y RL con correa KL, liga, rendimiento de simuladores, comprobaciones previas | Completo, segunda pasada hecha |
| 12 | [09_RIESGOS_LICENCIAS_Y_PUBLICACION.md](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) | Licencias, restricción de Faynt, ISO, privacidad, lockfile, qué publicar, registro de riesgos | Completo; no es asesoría legal |

Ficheros de trabajo del swarm: [_BRIEF_COMUN.md](_BRIEF_COMUN.md) (encargo compartido) y [_RESOLUCIONES_COORDINADOR.md](_RESOLUCIONES_COORDINADOR.md) (hechos confirmados RC-1 a RC-9 y resoluciones RES-1 a RES-11). Afirmaciones con evidencia: `claims/R1.jsonl` … `claims/R10.jsonl` (259 líneas, todas JSON válido). Scripts y salidas: [anexos/](anexos/).

## Cómo se trabajó

Diez agentes en paralelo (Opus 5.5; esfuerzo alto en R1, R2, R3, R4, R5, R7 y R10, medio en R6, R8 y R9). Primera pasada independiente; R10 no leyó los documentos de los demás. Después el coordinador fijó las resoluciones y R1–R9 hicieron una segunda pasada para incorporar las correcciones de R10; cada documento termina con una tabla «Reconciliación con R10 y con otros roles». Comprobaciones finales del coordinador: 0 enlaces relativos rotos en los trece documentos, todas las líneas de claims parsean, y `git status` no muestra ningún fichero existente modificado por esta tanda.

Límite de la verificación: el coordinador no releyó línea a línea los diez documentos; la coherencia se apoya en los informes de cada rol y en las tablas de reconciliación. Las citas de ruta y líneas de cada rol no se han cruzado entre sí salvo donde dos roles citaron lo mismo.

## Qué queda confirmado, corregido y refutado de la ruta

| Pieza de la ruta | Veredicto | Dónde |
|---|---|---|
| Objetivo B: estado del arte con demora impuesta | Se mantiene. El hueco sigue abierto a 22-11: nadie publica partidas a igual demora ni política fuerte con presente predicho | [01](01_OBJETIVO_Y_ESTADO_DEL_ARTE.md) §4 |
| Cifras de E32 como línea base de Faynt Fox | FALSO. Son de `yoshi-rl-1` paso 1000 (Yoshi, no publicado) contra `phillip:fox_d18_vs_yoshi_v3`. Verificado por siete roles | [10](10_REVISION_CRITICA.md) §1.1 |
| Prueba de cordura «48/0/42» de la fase 2 | Irreproducible. Sustituida por E29 sin demora y Faynt Arena Yoshi 11/48 → 0/48 | [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §5 |
| «Bastan 48 partidas» (Fisher 8/48 frente a 0/48) | Aritmética correcta (p = 0,0057), pero sin base hasta medir A0 y sin corregir multiplicidad | [05](05_PREREGISTRO_E3_BORRADOR.md) §12 |
| b-oráculo − d mide el coste irreducible de la demora | FALSO. b-oráculo es idéntico a d; pasa a prueba del arnés | [03](03_PREDICTOR_DEL_PRESENTE.md) §3 |
| b-exacto como reserva si q falla | FALSO. b-exacto usa q. La reserva es b-exacto-persist o b-exacto-imitación | [03](03_PREDICTOR_DEL_PRESENTE.md) §3 |
| H2 y puerta de q frente a la tabla mecánica | Compara mandos con acciones. Hace falta la cabeza q-act y una enmienda de G1-q | [02](02_MODELO_DEL_RIVAL_Q.md) §7, [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §3 |
| q actual alimenta al predictor directo | FALSO. Solo da marginales de mandos en h ∈ {1, 7, 13, 19}; hace falta q-seq | [02](02_MODELO_DEL_RIVAL_Q.md) §4 |
| Faynt puede recibir un estado sintético | CONFIRMADO con condiciones: se sustituye el `Game` antes de los tensores; faltan los ítems (láseres), que el encoder base no predice | [03](03_PREDICTOR_DEL_PRESENTE.md) §2, §4.3 |
| «Solo falta la ISO» y «fase 2 solo en CPU» | FALSO. La demora impuesta vive en la granja, que exige Linux y CUDA; el simulador sí necesita la ISO | [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §4 |
| `cpu:9` como rival en el simulador | FALSO. Solo existe en Dolphin | [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §4 |
| La demora de Phillip es configurable | FALSO. `gm` y `plat` juegan a 21 frames; solo hay pesos de 18, 21 y 24 | [10](10_REVISION_CRITICA.md) §1.4 |
| 84,9 % de error de W1-L, «decodificador sin entrenar» | FALSO lo segundo: el decodificador se entrena. La sonda propuesta no detecta un predictor que copia | [10](10_REVISION_CRITICA.md) §1.5 |
| 57 minutos de validación | Aritmética correcta; entre el 87 y el 93 % es W0-S autorregresivo, que la ruta abandona. Para los modelos base, 1,5 min por semilla | [07](07_EVALUADOR_Y_PRESUPUESTO.md) §6 |
| 18 minutos por ejecución de q | CONFIRMADO como cota conservadora (18,34 min; 15,42 separando el arranque) | [07](07_EVALUADOR_Y_PRESUPUESTO.md) §6 |
| Curva de datos al 10 y 30 % «más barata» | FALSO con el preregistro vigente (mismas muestras vistas) | [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §7 |
| Fase 4 «ajustar Faynt» | Corregido: Faynt no tiene canal de mandos pendientes; hay que entrenar un alumno nuevo, que es además el único brazo c posible para Fox con D < 18 | [08](08_AJUSTE_DE_POLITICA_Y_RL.md) §2.3 |
| Faynt «MIT con restricción offline» | Matizado: la licencia es MIT; la petición «Offline use only» está en la ficha de Hugging Face y se trata como vinculante | [09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §2 |
| Inventario de clones | `ops/clone_inventory.txt` dice `7e179081`; el clon está en `f274f930` y `main` remota en `ef8ff4ac`. El arnés se fija en `ef8ff4ac` o posterior | [09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §5.1 |

## Contradicciones entre roles

### Resueltas

| Tema | Posiciones | Resolución |
|---|---|---|
| Dónde se inyecta el presente en Faynt | R3: en `bot_faynt.py`, mismo punto que `own`. R4: la vía `BotAgent` no sirve, hace falta un `Brain` en la granja | Ambas son ciertas. La vía canónica es el `Brain` de la granja (`FayntPresentBrain`); la de `BotAgent` queda solo para confirmar en Dolphin ([03](03_PREDICTOR_DEL_PRESENTE.md) §2, [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §6) |
| Tamaño de la confirmación | Ruta: 400 por brazo. Plan sellado: 1.000. R5: 1.200 | 1.200 por brazo (5 bloques de 240); R7 rehízo el presupuesto con esa cifra (RES-7) |
| Especificación de q en el contrato de la fase 1 | R6: `configs/q.json`. R2: no basta, hace falta `q_route` | `q_route` (q-seq y q-act); R6 lo adoptó y deja `q.json` como opción F1-Q0 (RES-4) |
| Horizontes | R2 hablaba de D+1, R3 de D | Con la convención F+1+D: el predictor usa h = D y la cadena del rival f+1…f+D; q-act y la puerta usan h = D+1 ∈ {7, 13, 19} (RES-2) |
| Presupuesto de la fase 1 | R6: 21,4 h. R7: 14,3–15,8 h prudentes | Diferencia de convención, desglosada en [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §4.7. Canónica la de R7; las 21,4 h quedan como escenario de estrés. Paradas de 22 y 25 h sin cambios (RES-10) |
| Qué parte de los 57 min es W0-S autorregresivo | R6 y R7: 86,8 %. R10: 93 % | Mismo dato, distinto recuento: R10 suma también W0 oracle. La conclusión no cambia |
| Validación sin W0-S autorregresivo | R10: 3,8 min. R7: 1,5 min | R10 cuenta los dos encoders; R7 solo los modelos base |
| Coste de la curva de datos | R10 (T-18) la da por más barata; R2, R6 y R7 no | El preregistro fija las mismas muestras vistas: no es más barata (RC-8) |

### Abiertas (van a decisión del usuario)

| Tema | Posiciones | Por qué sigue abierta | Decisión |
|---|---|---|---|
| Orden: A0 y A1 antes que la fase 1 offline, o al revés | R10 y el coordinador: medir primero. Argumento contrario: la fase 1 no exige ISO ni Linux y puede empezar ya | Depende de si el usuario dispone de plataforma e ISO | D-01 |
| Cómo se implementa la demora | R10 §4: demora de acción y `peek_n` de la cola de Phillip. R3 y R4: demora de observación, que hace innecesario `peek_n` y vale contra cualquier rival | Son equivalentes en la convención F+1+D solo si la prueba del arnés lo demuestra; no se ha ejecutado | D-05 |
| Celda con titular real a igual demora | Resolución inicial: D = 18. R1: `phillip:gm` juega a 21, así que el titular del tablero a igual demora es D = 21; a D = 18 el rival es `fox_d18_ditto_v4`, que no está en el tablero | Cambia la rejilla de confirmación | D-04 |
| Criterio de cierre de A1 | R10: si los brazos exactos no superan a `own=1` con 48 por celda, la línea se cierra. R5: con 48 eso cierra por error el 72 % de las veces ante un efecto real de 0,5 stocks en una sola celda (12 % con 200) | Es un umbral que debe fijarse antes de ver datos | D-06 |
| Número de partidas de A1 | [05](05_PREREGISTRO_E3_BORRADOR.md): 1.584 (5.688 con 200 por celda). [07](07_EVALUADOR_Y_PRESUPUESTO.md): presupuesta 1.152 | No reconciliado en la segunda pasada. Manda el preregistro; el coste de A1 de 07 (3,1–7,4 h) hay que escalarlo ×1,375 antes de sellar | T-06 del backlog |
| Potencia del cribado original con tasa real del 15 % | R10: 0,43. R5: 0,10–0,17 con sus supuestos | Supuestos distintos sin unificar. Ambos concluyen lo mismo: el cribado de 48 no basta sin A0 | Ninguna; se anota |
| K cachés de Faynt para K hipótesis | R10 (C-13): hacen falta K cachés. R3: con la regla primaria basta una evaluación y una caché | Depende del código remoto de Faynt en Hugging Face, que nadie leyó | T-09 del backlog |
| Parada de 22 h de la fase 1 | R7: un sobrecoste del 15 % en las cabezas de `q_route` ya la supera | Hay que perfilar `q_route` antes de sellar el contrato | T-13 del backlog |

## Qué no se pudo verificar (conjunto)

- El comportamiento de Faynt Fox con demora: no lo ha medido nadie. Es exactamente lo que mide A0.
- Si la granja y melee-brute corren en WSL2 con CUDA en la máquina del usuario, o en Windows.
- El código remoto de Faynt (`modeling_faynt.py`, cabezas, caché KV); solo se leyó la ficha.
- Los comandos y la semilla de la tabla de demora de E32: el autor no los documenta.
- Coste real del predictor directo y de las cabezas nuevas de q en la 4090 (sin perfil).
- Frames por partida y ritmo de partidas en esta máquina; todas las tasas son las documentadas por los autores.
- Clones que el inventario marca como hechos y no están en `sources/`: Faynt-Tournament, MIMIC, melee-sim-light y HAL.
- La privacidad del corpus E1 más allá de las 204 partidas de E0 comprobadas. La reserva y el test no se abrieron, por regla.
- La búsqueda de trabajos nuevos no es exhaustiva; el PDF de DIDA y varios artículos solo se leyeron en resumen.

## Qué cambiaría esta conclusión

- Si A0 da `own=1` ≈ 0/48 contra `plat` a D ≥ 4, H1 recupera la detectabilidad con muestra pequeña (las correcciones C-3 a C-7 siguen en pie).
- Si A1 no muestra efecto con el tamaño que fije D-06, la dinámica aprendida no puede ayudar a una política congelada y la fase 1 no se entrena; la línea pasa al alumno de la fase 4 o se cierra.
- Si alguien publica partidas a igual demora con política fuerte y presente predicho (E33 de melee-llm y HAL O65 son los más cercanos), la novedad de [01](01_OBJETIVO_Y_ESTADO_DEL_ARTE.md) §4 cae.
- Si no hay máquina Linux con GPU e ISO, toda la parte jugada queda bloqueada y solo es ejecutable la fase 1 offline.
