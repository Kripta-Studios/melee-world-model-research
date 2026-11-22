# Qué apostar para llegar al estado del arte

**Continuación de [HALLAZGOS.md](HALLAZGOS.md), a 22 de noviembre de 2026.** El único estado del arte que esta línea puede disputar es **jugar Fox contra Fox con demora impuesta**. Ahí el mejor bot sin demora se hunde, nadie ha comparado agentes a igual demora y ningún competidor usa un modelo del rival. La apuesta es dejar de mejorar la dinámica aprendida y medir, en partidas, si una política fuerte ya publicada recupera su nivel cuando se le entrega un presente predicho. El orden de ejecución y los costes están en [RUTA_SOTA_TRABAJO.md](RUTA_SOTA_TRABAJO.md).

Todo lo que sigue es **PROPUESTA** salvo las cifras enlazadas, que proceden de ejecuciones registradas o se atribuyen a sus autores. Ninguna propuesta cambia umbrales ya sellados; las que tocan el preregistro o el contrato reducido requieren aprobación del usuario antes de entrenar.

## Qué significa «estado del arte» aquí

| Objetivo | Quién lo ostenta hoy | ¿Alcanzable desde lo que tenemos? |
|---|---|---|
| **A. Benchmark sin demora** | Faynt 10M-Arena, 370-0, Elo > 3326. Phillip gm queda a unos 780 Elo | No con esta línea. Sin demora y con el mando actual del rival visible, un predictor del presente no tiene nada que predecir. Faynt sale de imitar unas 840.000 partidas y de RL con 96 emuladores. Nuestro corpus tiene 3.660 |
| **B. Juego con demora impuesta de 6 a 18 frames** | Nadie lo ha medido a igual demora. Phillip gm está diseñado para 18–24 frames. Faynt pierde todo a partir de 1 frame | **Sí, y es el objetivo recomendado.** Es el único tablero donde la hipótesis del proyecto tiene efecto posible y donde el titular no está establecido |
| **C. Modelo del rival calibrado** | Nadie lo publica. Nuestra tabla de predecibilidad es la única referencia | Sí, sin ISO. Es un instrumento para B y un resultado publicable por sí mismo, pero no es fuerza de juego |

Fuentes: [leaderboard](research/landscape_2611/leaderboard.md) · [competidores](research/landscape_2611/competitors.md) · [repos de Mateo y E32](research/landscape_2611/mateo_repos.md)

**Recomendación:** fijar B como objetivo, usar C como puerta barata previa y declarar A fuera de alcance. A solo se reabre por la vía de búsqueda con simulador exacto sobre Faynt (E4 de [DECISION.md](decision/DECISION.md)), que es una línea distinta y posterior.

## Qué dicen los hallazgos sobre dónde está la ganancia

| Hallazgo | Lectura (INFERIDO) | Consecuencia |
|---|---|---|
| Con mandos futuros reales W0-S acierta el 64,2 % a cuatro frames. Sin ellos, el 32,4 %, frente al 28,9 % de la línea base. [E0](evidence/E0/floors/FLOORS_REPORT.md) | El modelo ya aprende la mecánica cuando conoce los mandos. Lo que falta es saber qué pulsará el rival | La inversión va al modelo del rival **q**, no a la dinámica ni al encoder |
| Con los mandos del rival muestreados de q, el error de W0 es del 41,3 %. Con los reales, del 22,5 %. [Checkpoints de calibración](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) | Una semilla y 2.000 pasos, exploratorio. Parte de esos 19 puntos es irreducible: el rival aún no ha decidido | La métrica correcta deja de ser el acierto. Pasa a ser la calibración de q y, al final, el margen de stocks |
| Los dos encoders difieren en menos de un punto y ninguno gana de forma concluyente | La pregunta «qué encoder» no está en el camino hacia B | No gastar la campaña de 125 ejecuciones en resolverla |
| La tabla mecánica cubre el 15,86 % de los casos a siete frames con un 98,52 % de acierto. Fuera de esa zona acierta el 57,1 %. [Curvas](evidence/E1/predictability_reliability/RELIABILITY.md) | Hay una zona comprometida que no necesita red neuronal y una zona de decisión donde está toda la incertidumbre | El predictor debe ser híbrido: mecánica para lo comprometido y distribución calibrada para lo demás |
| Todo despliegue paso a paso excede 10 ms en el percentil 99. La predicción directa en CPU con dos hilos cumple. [Latencia](evidence/E0/timing/pc/PC_TIMING_REPORT.md) | W0-S-AR no es desplegable en tiempo real con este plazo | Los modelos nuevos predicen en una pasada a f+D. Se abandona el brazo AR, que además concentraba el coste de validación |
| W1-L (JEPA) erró el 84,9 % de las acciones en eventos, frente al 22,5 % de W0 en las mismas condiciones | Una diferencia tan grande con 2.000 pasos apunta a colapso o a un decodificador sin entrenar antes que a un veredicto sobre JEPA | Pasar la sonda de colapso sobre los checkpoints ya pagados antes de entrenar nada más de W1-L |
| Faynt gana 48/48 sin demora y 0/48 con un frame. Con su último mando propio recupera 42/48 a un frame, 20/48 a dos y 0/48 desde cuatro (cifras de Mateo) | Existe una política fuerte, pública, cuyo fallo bajo demora es total. Cualquier mejora se ve con pocas partidas | Es el banco de pruebas ideal. No hace falta entrenar una política propia para el primer veredicto |

## La apuesta central: devolverle el presente a una política fuerte

**H1.** Faynt-10M, congelada y entrenada sin demora, recupera victorias con demora D ≥ 4 si en vez de la observación envejecida recibe el presente predicho: su propia cola de mandos aplicada de forma exacta y K hipótesis del rival muestreadas de q.

Por qué es la primera prueba:

- **Mide partidas.** Es la medición que le falta a toda la investigación.
- **El efecto detectable es grande.** La línea base `own=1` gana 0/48 desde cuatro frames. Con 48 partidas por celda, un 8/48 ya se distingue de 0/48 (Fisher exacto bilateral, p < 0,01). No hacen falta las 400 partidas por brazo que exige comparar agentes de nivel parecido.
- **No depende de entrenar una política propia.** Los pesos de Faynt tienen licencia MIT con la restricción «offline use only», que este uso local respeta.
- **Mata la línea con limpieza.** Si el presente predicho no supera a `own=1` en ninguna demora de 4 a 12 frames, el predictor no aporta a una política sin reentrenar, y solo queda H3.

Brazos, todos a igual demora y contra los mismos rivales:

| Brazo | Qué recibe la política | Qué aísla |
|---|---|---|
| a | Observación envejecida | Suelo |
| a′ | Observación envejecida y su último mando propio (`own=1`) | Línea base barata de Mateo |
| b-directo | Presente predicho por el modelo directo con q, K hipótesis | La propuesta |
| b-exacto | Presente obtenido con el simulador exacto y los mandos del rival muestreados de q | Cuánto pierde la dinámica aprendida frente a la exacta. Exige pasar el `World` al agente |
| b-oráculo | Presente con los mandos reales del rival | Techo de cualquier q. Si este brazo tampoco gana, el problema es la política, no la predicción |
| c | Política entrenada con demora y con sus mandos pendientes como entrada | El competidor real: la receta de slippi-ai y del `student` de Mateo |
| d | Sin demora | Techo absoluto |

La diferencia entre b-oráculo y d mide lo que cuesta la demora de forma irreducible. La diferencia entre b-exacto y b-oráculo mide lo que cuesta no conocer al rival. La diferencia entre b-directo y b-exacto mide lo que cuesta aprender la dinámica. Ese desglose en partidas es el resultado que hoy no existe en ningún trabajo publicado.

**Cómo consume la política las K hipótesis.** Hay que fijarlo antes de jugar. Propuesta: evaluar la política en cada hipótesis y promediar sus probabilidades de acción. Alternativa a preregistrar como secundaria: una sola muestra.

## Hipótesis siguientes, en orden

**H2. q cubre más situaciones que la tabla al mismo error.** Es la puerta barata antes de pedir la ISO. Pasa si, a siete frames y con un riesgo del 1,48 %, q supera la cobertura del 15,86 % con un intervalo por partida que excluya el cero, y si en la zona de decisión mejora la probabilidad asignada frente a la tabla. Si no pasa, q no sabe más que la mecánica y H1 se juega solo con b-exacto y b-oráculo, para decidir si merece la pena insistir en q. Requiere una enmienda de G1-q, ya propuesta en [PENDIENTE.md](PENDIENTE.md) y pendiente del usuario.

**H3. Una política ajustada al presente predicho supera a la entrenada con demora.** El presente predicho no es un estado real: mezcla hipótesis y arrastra errores, y Faynt nunca vio algo así. El ajuste consiste en reetiquetar con lo que haría el maestro viendo el presente verdadero (el paso tipo DIDA del `student`) y, después, RL con demora en el simulador con penalización KL hacia la política imitada. Esta es la receta que da los saltos grandes en todo el campo, y sin ella no hay opción realista de superar a Phillip gm. El criterio de muerte ya está en la decisión: si c gana a b por 10 puntos o más a igual cómputo, basta entrenar con demora y se cierra la dinámica aprendida para control.

**H4. El resultado se sostiene contra el titular.** El estado del arte en B se declara solo con duelos directos contra `phillip:gm` a su demora nativa, en Dolphin y con plazo estricto, usando el protocolo de HAL O65: pares con cambio de puerto, cota inferior del margen de stocks y una sonda de explotabilidad contra un rival congelado.

**H5. La curva de datos de q.** Entrenar q con el 10, el 30 y el 100 % del corpus. Si la mejora no se aplana, ampliar el corpus rinde más que cualquier cambio de arquitectura, y el mismo flujo de descarga permite hacerlo.

## Qué se deja de hacer

- **La campaña de 125 ejecuciones tal como está sellada.** Responde a qué encoder predice mejor, una diferencia inferior a un punto que no decide nada en partidas. Se propone cerrarla como no ejecutada.
- **W0-S-AR.** No cabe en el plazo y su validación suponía 24 de las 35,6 horas proyectadas. [Proyección](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md)
- **Comparar encoders, proyectiles y atención.** Se congela el encoder base por ser el más barato. Es una decisión de coste: no se afirma que sea mejor.
- **JEPA como apuesta principal.** Queda como ablación condicionada a la sonda de colapso. La regla de la decisión se mantiene: si W1-L no supera a W0-S, lo que sobreviva se llama modelo predictivo aprendido.
- **Perseguir el tablero sin demora.**

## Qué observación cambiaría esta ruta

| Observación | Cambio |
|---|---|
| b-oráculo no supera a `own=1` | El cuello está en la política. Se salta a H3 sin predictor o se cierra la línea |
| b-exacto gana y b-directo no | Se invierte en el simulador sombra en vivo (E5) y se abandona la dinámica aprendida |
| b-directo iguala a b-exacto | La dinámica aprendida basta en Dolphin y el simulador sombra deja de hacer falta |
| Mateo publica E33 (RL con demora 10) o HAL publica sus brazos de 16 frames con buenos resultados | Pasan a ser el brazo c obligatorio. Si ya igualan a d, el hueco de B se cierra por la vía de la política |
| H2 falla y b-oráculo gana | Toda la ganancia depende de un q mejor. Se prioriza H5 y un q derivado de políticas publicadas |

## Límites de este análisis

- No se ha jugado ninguna partida. Las cifras de Faynt, Phillip y E32 son de sus autores.
- Las lecturas sobre q y W1-L parten de una semilla y 2.000 pasos. Orientan la prioridad y no sustituyen a las cinco semillas.
- Que nadie haya medido a igual demora procede de una búsqueda del 21 de noviembre que no es exhaustiva. Conviene repetirla antes de afirmar novedad.
- El tablero público está congelado desde el 17 de noviembre y no impone demora. Un resultado en B exigirá publicar el protocolo y las partidas propias para que sea verificable.
