# Resultados de la investigación de Melee

Corte del 14 de diciembre de 2026 a las 12:59:34 UTC. La sesión se cerró por indicación del usuario. [Estado técnico y reanudación](ESTADO_Y_REANUDACION.md) · [Registro de ejecución](IMPLEMENTACION_LOG.md)

**Aún no se ha demostrado una mejora competitiva sobre Mateo ni sobre el estado del arte.** El resultado más claro es que la animación actual se puede recuperar de casi todas las representaciones nuevas, incluso las aleatorias. Para saber si una representación ayuda a ganar hacen falta pruebas de predicción, decisiones y partidas contra rivales comparables.

## Qué se ha medido

| Pregunta | Evidencia | Conclusión |
|---|---|---|
| ¿Conservan los encoders la animación actual? | 18 variantes, 128 partidas de validación y 4.096 lecturas por sonda | Sí en casi todas las variantes nuevas. Los controles aleatorios también puntúan alto. |
| ¿Ayuda añadir la cabeza inversa? | Tres semillas fijas por familia y control con etiquetas permutadas | En H las diferencias son pequeñas. En Z la inversa queda por debajo de las otras dos familias en esta métrica. |
| ¿Reproduce la granja su comportamiento histórico? | Un bloque histórico de 48 partidas y tres bloques técnicos de 48 | Se recuperaron los marcadores históricos y coincidieron las filas canónicas de los controles. |
| ¿Se puede restaurar de forma exacta la simulación en sombra? | 37 pruebas completas, dos vías de 40.000 pares cada una | Cero discrepancias dentro de las condiciones verificadas. Las huellas brutas dependen de la asignación nativa. |
| ¿Se ha ganado a los modelos de Mateo? | Revisión documental de E45, E47 y E48 | Falta un enfrentamiento directo verificable bajo el mismo protocolo. |

## F1 · Qué conserva cada representación

El [informe provisional](../delay_world_model/experiments/F1/REPORT.md) reúne 14 entrenamientos de 5.000 actualizaciones, dos controles aleatorios sin entrenamiento y dos referencias de la arquitectura histórica. Con lotes de 128, los entrenamientos sumaron 8.960.000 posiciones. Se conservaron todos los modelos y semillas.

Las sondas se ajustaron en 512 partidas y se evaluaron en 128 partidas de desarrollo, con 16 anclas por partida y dos perspectivas. H es el estado antes de la proyección y Z el posterior. El objetivo es leer la animación del último frame de entrada, que el encoder ya ha recibido. El acierto se calcula por observación y pondera más las animaciones frecuentes. Una puntuación alta sigue siendo compatible con una mala predicción del estado futuro.

| Representación | Animación propia, MLP sobre H | Animación propia, MLP sobre Z |
|---|---:|---:|
| W1-L histórico | 14,84 % | 11,45 % |
| Control aleatorio de W1-L | 98,61 % | 94,75 % |
| Control aleatorio de 128 dimensiones | 97,71 % | 91,24 % |
| Con inversa, media de semillas 0–2 | 99,80 % | 99,55 % |
| Sin inversa, media de semillas 0–2 | 99,84 % | 99,72 % |
| Etiquetas permutadas, media de semillas 0–2 | 99,84 % | 99,76 % |

La [auditoría independiente](../delay_world_model/experiments/F1-auditoria/INFORME.md) reconstruyó 24.480 estimaciones e intervalos a partir de las estadísticas por partida. Los identificadores de las partidas de ajuste y validación son disjuntos. Los agregados permiten comprobar esa separación, aunque no descartar vínculos más amplios entre partidas de un mismo origen.

- En H, `inv` acertó cuatro observaciones menos que `noinv` sobre las mismas 12.288 lecturas. Empataron en número de aciertos en 119 de las 128 partidas. El intervalo nominal de la diferencia incluye cero.
- En Z, la diferencia media `inv − noinv` fue de −0,171 puntos porcentuales, con IC nominal del 95 % de −0,293 a −0,057. Al excluir una partida cada vez, quedó entre −0,189 y −0,156 puntos.

Se hicieron 10.000 remuestreos emparejados de partidas con semilla 0. Se mantuvieron fijos los encoders, las sondas, las anclas, los controles y las tres semillas de entrenamiento. Los intervalos son descriptivos y carecen de corrección por multiplicidad. La variación entre nuevas inicializaciones sigue sin cuantificarse.

En el [gimnasio de replays](../delay_world_model/experiments/F1/GIMNASIO.html), la correlación media de distancias de H con los botones de Faynt fue de 0,1442 con inversa y 0,0479 sin ella. Sin embargo, al predecir la posición horizontal a doce frames, la referencia cinemática obtuvo un RMSE de **12,54**, frente a **32,34** y **40,30** respectivamente. Aquí un valor menor indica más precisión. Las mediciones en trayectorias simuladas y en el banco común siguen pendientes.

## F0 · Réplica histórica y controles técnicos

La [referencia histórica](../delay_world_model/experiments/F0/HISTORICAL.md) se jugó una sola vez. Arena Yoshi frente a `phillip:fox_d18_vs_yoshi_v3` obtuvo **11 victorias y 37 derrotas**, saldo de −63 vidas y margen medio de −1,3125 en 393.355 frames. Se usaron 48 carriles y semillas 10000–10047. Es la réplica de T-F0-14 de un emparejamiento existente.

En los tres bloques técnicos de Arena Fox contra Base Fox, semillas 20144–20191, Arena ganó 48 de 48 partidas en cada ejecución y se procesaron 177.067 frames por bloque. Las 48 filas canónicas de la base coincidieron con las de la granja modificada. La repetición de la versión modificada también produjo cero diferencias de puntuación. Las filas históricas no permiten reconstruir la secuencia completa de mandos.

### Simulación en sombra y perfil pendiente

La [ejecución local de G-SOMBRA](../delay_world_model/experiments/F0/sombra_verificada_6d8562a7fa9d8b46.json) aprobó 37 pruebas en 744,49 s. Hubo 40.000 pares de checkpoint y 40.000 en la vía de dos lotes, sin discrepancias. Se probaron D = 1, 6 y 12, además de un caso **sintético** a D = 18.

Una comprobación adicional falló al comparar las huellas brutas de 32 series producidas por procesos distintos. Las capturas nativas incluyen direcciones de memoria. El [control posterior](../delay_world_model/experiments/F0/control_direcciones_825261f20a9c98fa.json) usó dos carriles, ancla 777, 600 pasos y semillas 20008 y 20009. En ambos procesos cambiaron las 1.202 huellas de parejas en asignaciones distintas. Al restaurar las copias portables en un destino común, las 2.404 parejas coincidieron exactamente en bytes y SHA-256. También coincidieron observaciones, mandos, máscaras y terminales. Se conserva el fallo original. La comprobación de restauración se limita a este recorrido y a las condiciones del contrato.

La última espera térmica de **G-ARNES** terminó antes de iniciar las pruebas. Los fallos e interrupciones anteriores se conservan por separado. **T-F0-12 queda pendiente** hasta completar las puertas de la revisión local, el arranque de los nueve brazos y Phillip, el humo y los siete bloques del perfil.

## Comparación con Mateo

El [cotejo de la revisión pública](../delay_world_model/experiments/F0/MATEO_UPSTREAM.md) registró en E45 a D2 un resultado de 32/48 ante la línea Faynt D2 de Mateo en el paso 150 y de 17/48 en el paso 170. En la revisión `505346a`, [E47](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E47-own-rl-2.md) a D0 informó 46/48 frente a cuatro rivales y 48/48 frente a Phillip Yoshi en el paso 1100. El veredicto seguía abierto. [E48](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E48-own-rl-2-d2.md) a D2 aún no tenía resultados en ese corte.

Faltan pesos públicos verificables, equivalencia del entorno y un duelo directo. Los datos históricos usan otros rivales y demoras. Para reclamar una mejora habrá que cerrar la calibración F0a/b/c, evaluar decisiones y victorias en el protocolo previsto, congelar las candidaturas y completar la confirmación reservada.
