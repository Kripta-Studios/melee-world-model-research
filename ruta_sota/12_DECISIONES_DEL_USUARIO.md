Cinco decisiones bloquean el arranque (D-01 a D-05); con sus valores por defecto se puede empezar mañana por T-01 y T-02 del backlog sin más preguntas.

# 12 · Decisiones del usuario

Cada decisión indica opciones, recomendación del coordinador, valor por defecto (el que se aplica si no hay respuesta) y qué bloquea. Ningún valor por defecto autoriza gasto, entrenamiento, descarga de pesos, apertura de la reserva ni cambios en documentos sellados: eso exige respuesta explícita. Todas las recomendaciones son PROPUESTA. Tareas referidas: [11_BACKLOG.md](11_BACKLOG.md).

## Bloquean el arranque

| ID | Decisión | Opciones | Recomendación | Por defecto | Bloquea |
|---|---|---|---|---|---|
| D-01 | Orden de la ruta | (a) A0 → A1 → fase 1 offline solo si A1 muestra efecto. (b) Fase 1 offline primero, porque no exige ISO ni Linux. (c) En paralelo: trabajo de CPU de la fase cero ya, entrenamiento solo tras A1 | (c): es (a) sin tiempo muerto. La fase cero no gasta GPU y sirve en los dos órdenes ([02](02_MODELO_DEL_RIVAL_Q.md) §12, [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §4.0) | (c) | T-07 en adelante; el sellado del contrato de la fase 1 |
| D-02 | Plataforma para todo lo que se juega | (a) Máquina Linux propia con GPU. (b) WSL2 con CUDA en el portátil actual. (c) Ninguna: solo fase 1 offline | Probar (b) en T-01, que cuesta medio día; si falla, (a). Mientras la ISO no pueda subirse a terceros, A0, A1, E3 y el RL no pueden ir a GPU alquilada ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.1) | (b), solo la comprobación | T-01, T-04 y todo lo jugado |
| D-03 | ISO y pesos | ISO: volcado de un disco propio, md5 registrado y no publicado. Pesos: autorizar la descarga de Faynt-10M-Arena, Faynt-10M-Expert y los modelos de Phillip (`fox_d18_ditto_v4`, `fox_d18_imitation_v3`, `plat`, `gm`) con SHA fijado | Autorizar ambas con lockfile previo (T-02). No ejecutar `setup.sh` de MIMIC: descarga una ISO de terceros ([09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §3) | No se descarga nada | T-04, T-05, T-09 |
| D-04 | Alcance de la afirmación de estado del arte | (a) Solo a igual demora con rival publicado: D = 18 contra `fox_d18_ditto_v4`. (b) Añadir D = 21 contra `phillip:gm`, único titular del tablero a igual demora (propuesta de R1). (c) Mantener D = 6 y 12, lo que obliga a entrenar el brazo c propio (fase 4) y declarar asimétricas las celdas contra Phillip | (a) + (b) para la afirmación; D = 6 y 12 como resultado descriptivo y asimétrico hasta que exista c ([01](01_OBJETIVO_Y_ESTADO_DEL_ARTE.md) §1.2, [08](08_AJUSTE_DE_POLITICA_Y_RL.md) §9) | (a) + (b) | Sellado de [05](05_PREREGISTRO_E3_BORRADOR.md); presupuesto de la fase 4 |
| D-05 | Implementación de la demora en el arnés | (a) Demora de observación (R3 y R4): un solo mecanismo, vale contra cualquier rival, no necesita `peek_n`. (b) Demora de acción con `peek_n` de la cola de Phillip (R10 §4) | (a), con la prueba del arnés E-real (estado sombra igual byte a byte, y el brazo debe reproducir d) como condición de aceptación ([04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §0, §6) | (a) | T-08 |

## Protocolo y documentos sellados

| ID | Decisión | Opciones | Recomendación | Por defecto | Bloquea |
|---|---|---|---|---|---|
| D-06 | Criterio de cierre de A1 | (a) R10: 48 por celda y cierre si los brazos exactos no superan a `own=1`. (b) R5: con 48 A1 solo puede dar paso; el cierre exige 200 por celda (+4.104 partidas) | (b). Con 48, el cierre por error es del 72 % ante un efecto real de 0,5 stocks en una celda, frente al 12 % con 200 ([05](05_PREREGISTRO_E3_BORRADOR.md) §3.2, §12) | (b) | Sellado de A1 (T-06) |
| D-07 | Firmar el cierre del contrato reducido como NO EJECUTADO | Firmar / no firmar el borrador A | Firmar. Declara que nunca se selló para la campaña, que las 77,5 h incluyen un margen de 1,251 sobre 64,7 h y que la decisión se tomó conociendo resultados exploratorios ([06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §2) | Sin firmar | T-03 |
| D-08 | Enmienda AMEND-01 de G1-q | Aprobar la puerta sobre acción futura del rival (q-act frente a tabla, umbral en V_a, evaluación en V_b); margen de riesgo 0,005 o 0; nueva consecuencia de fallo en lugar de «E3 no se ejecuta» | Aprobar con margen 0: el 0,005 se eligió conociendo el 1,48 % de la tabla, y está declarado ([06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §3.5) | Sin aprobar | Cualquier entrenamiento de la fase 1 (T-14) |
| D-09 | Enmiendas E-1 a E-7 al plan sellado | E-1 Faynt congelado como π0; E-2 predictor directo en lugar de W0-S paso a paso; E-3 qué se juega si falla la puerta de q; E-4 A0 y A1 previas y rejilla de D; E-5 brazos ORACLE y PRIV solo como diagnóstico; E-6 solo `I_full`; E-7 familia de hipótesis con Holm, umbral de 0,5 stocks, bloques de 240, c = alumno | Aprobar E-1, E-2, E-4, E-5, E-6. E-3: aprobar solo con la reserva A1 (persist o imitación), nunca b-exacto con q. E-7: el umbral de 0,5 stocks es propuesta de R5 sin dato detrás; fijarlo antes de A0 ([05](05_PREREGISTRO_E3_BORRADOR.md) §14, §15) | Sin aprobar | Sellado de [05](05_PREREGISTRO_E3_BORRADOR.md) (T-06) |
| D-10 | Reglas de consumo de hipótesis | Primaria: sortear una hipótesis y una sola evaluación de Faynt. Secundaria: voto entre K evaluaciones. K = 4 y 8 | Aceptar ([03](03_PREDICTOR_DEL_PRESENTE.md) §5.2). Con la primaria en CPU el p99 estimado es 17,2 ms: el cribado va sin plazo estricto y el plazo se mide aparte | Aceptadas | T-15, T-16 |

## Fase 1 offline

| ID | Decisión | Opciones | Recomendación | Por defecto | Bloquea |
|---|---|---|---|---|---|
| D-11 | Dónde se entrena la fase 1 | (a) RTX 4090 alquilada: 6,7 h y 6,0 USD puntual; 14,3 h y 12,7 USD prudente (EST). (b) GPU local: 0 USD, 40–100 h y throttling térmico ya observado; exige paradas propias porque no cabe en las 22 h | (a), con tope de 25 USD, tras perfilar `q_route` (T-13) ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.2) | No se entrena | T-14 |
| D-12 | Configuración de q | `q_route` (q-seq y q-act) o `configs/q.json` estricto (F1-Q0, +1,53 h EST) | `q_route`; sin él no hay cadenas del rival ni puerta comparable con la tabla | `q_route` | T-10, T-14 |
| D-13 | Curva de datos y muestreo | Política de pasos al 10 y 30 % (mismas muestras o pasos escalados); m = 1.024 anclas por partida para riesgo y cobertura y 256 para el resto | Mismas muestras, como fija el preregistro; m = 1.024 y 256 ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §4) | Las recomendadas | T-11, T-14 |
| D-14 | W1-L | Fuera de la fase 1, o dentro con las sondas ampliadas de R10 (C-6) | Fuera. Las sondas ampliadas son de coste casi nulo y pueden hacerse aparte | Fuera | Nada inmediato |

## Fase 4 y publicación

| ID | Decisión | Opciones | Recomendación | Por defecto | Bloquea |
|---|---|---|---|---|---|
| D-15 | Naturaleza de la fase 4 | Aceptar que se entrena un alumno nuevo con cola de mandos (DIDA y después RL con correa KL), no un ajuste de Faynt; 5 o 10 semillas para el contraste c − b (MDE con Holm de unos 17 frente a unos 11 pp) | Aceptar; 5 semillas hasta ver A1. Fijar tope de horas y USD solo tras las comprobaciones previas de [08](08_AJUSTE_DE_POLITICA_Y_RL.md) §7 | Aceptado; sin presupuesto | T-18 |
| D-16 | Enmienda del criterio E1b | La vara de «≥ 10× 6.337 frames/s» está superada por cifras que los autores ya documentan (15.025 a 70.000) | Enmendarla, declarada, antes de medir ([08](08_AJUSTE_DE_POLITICA_Y_RL.md) §5) | Sin enmendar | T-18 |
| D-17 | Licencia y publicación del repositorio | Elegir licencia; decidir si se reescribe el historial (33 commits con un correo personal como autor); pedir permiso a los autores de melee-llm y Faynt y una pista con demora en el tablero antes de publicar | Decidir antes de hacer público nada. melee-llm, melee-brute, melee-sim-light y HAL no tienen LICENSE: no se pueden redistribuir su código ni parches en forma de diff ([09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §1, §8) | Nada se publica | Fase 5 |
| D-18 | Volumen de RunPod | Conservarlo (al menos 3,5 USD al mes, EST) o borrarlo | Decidir junto con D-11 | Sin cambios | Nada inmediato |

## Qué no se pudo verificar

- Los efectos de cada opción sobre el coste son EST de [07](07_EVALUADOR_Y_PRESUPUESTO.md); ninguna está medida en la máquina del usuario.
- Si WSL2 con CUDA funciona en el portátil (D-02) y si la legislación aplicable permite volcar la ISO de un disco propio (D-03); el coordinador no es abogado.
- El umbral de 0,5 stocks (D-09) y el margen de riesgo (D-08) no tienen medición detrás.

## Qué cambiaría esta conclusión

- Si T-01 demuestra que la granja no corre en la máquina actual y no hay Linux con GPU, D-01 pasa a (b) por necesidad y D-04 a D-06 quedan en suspenso.
- Si A0 da una línea base cercana a cero para `own=1`, D-06 pierde peso (48 por celda bastarían) y D-04 (c) se abarata.
