# Qué aprendimos sobre predecir Fox contra Fox

**Para jugar hoy elegiríamos una política ya probada, como Faynt o Phillip.** Nuestro prototipo tiene medidas de predicción sobre replays y cero partidas jugadas. El resultado más útil de la investigación es una referencia barata y cuantificada: podemos detectar situaciones en las que el estado actual anticipa con mucha fiabilidad la acción de un personaje varios frames después. Sigue abierta la pregunta de si esa información cambia qué mando conviene pulsar. [Trabajo realizado](TRABAJO_REALIZADO.md)

## Cuándo se puede anticipar la acción

Una tabla aprendió en entrenamiento qué acción futura era más frecuente dado el estado actual del personaje, incluida la acción en curso y su progreso. En 333 partidas distintas de validación medimos **cobertura** (en qué fracción de casos la tabla se atreve a predecir) y **acierto** (cuántas de esas predicciones son correctas). Con un umbral de confianza del 95 % obtuvimos lo siguiente. [Método e intervalos por partida](evidence/E1/predictability_reliability/RELIABILITY.md)

| Horizonte | Cobertura | Acierto dentro de esa cobertura |
|---|---:|---:|
| 4 frames | 24,76 % | 98,45 % |
| 7 frames | 15,86 % | 98,52 % |
| 13 frames | 8,46 % | 98,67 % |

A siete frames, fuera del grupo de alta confianza, la misma tabla acertó el 57,1 %. Subir el umbral al 99 % dejó una cobertura del 8,63 % y elevó el acierto al 99,87 %. Eso da a cualquier modelo nuevo una comparación concreta: ¿cubre más situaciones al mismo nivel de error? La etiqueta predicha es la acción del juego, que puede seguir siendo la animación en curso. Estas cifras por sí solas no establecen la intención del jugador, el mando exacto, ni un límite a lo que podría aprender otro método. [Mapa de predecibilidad](evidence/E1/predictability/PREDICTABILITY.md) · [Curvas por umbral](evidence/E1/predictability_reliability/RELIABILITY.md)

## Cuánto aportó aprender la dinámica

En la media de tres semillas de E0, al predecir eventos a cuatro frames, W0-S acertó el 64,2 % con acceso a los mandos futuros reales. Al prolongar el último mando observado, el acierto cayó al 32,4 %, frente al 28,9 % de la línea base. Eso equivale a reducir el error relativo un 4,9 %, por debajo del 10 % fijado como referencia para dinámica. Es un resultado de piloto. La distancia entre ambas condiciones explica por qué una puntuación obtenida con mandos futuros conocidos sobreestima lo disponible al jugar. [Comparación de E0](evidence/E0/floors/FLOORS_REPORT.md)

**Ningún encoder ganó de forma concluyente.** En el piloto directo con tres semillas y seis partidas de validación, la variante de 16 frames con proyectiles ganó 0,74 y 0,78 puntos porcentuales de acierto a cuatro y ocho frames. Solo a ocho frames el intervalo corregido por los dos horizontes excluyó el cero. Se cambiaron a la vez la atención y los proyectiles, así que el ensayo tampoco identifica cuál de los dos produjo la diferencia. [Réplica de dinámica directa](evidence/E1/encoder_comparison/W0_DIRECT_RESULT.md)

En los checkpoints de la 4090, evaluados sobre 24 partidas con una semilla, el encoder base obtuvo mejor puntuación al asignar probabilidades al mando del rival. W1-L también tuvo 1,44 puntos porcentuales menos de error con el encoder base y mandos futuros reales. En la condición más cercana al uso esperado, W0 con mandos rivales muestreados de q, el error fue **41,30 % con el base y 41,45 % con el alternativo**. El intervalo de la diferencia abarcó de −0,42 a +0,68 puntos. Son intervalos entre partidas de esa semilla. Sigue sin medirse cuánto variaría la comparación al repetir el entrenamiento. [Resultados por modelo y condición](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md)

## Tiempo real y coste

Con demoras de 6, 12 y 18 frames, todas las configuraciones medidas que desplegaban la predicción paso a paso excedieron los 10 ms en el percentil 99. Las tres configuraciones directas de CPU con dos hilos cumplieron en las tres repeticiones. Esto hace viable en tiempo una predicción en una pasada en esas condiciones. Su precisión y su efecto al elegir mandos necesitan evaluaciones propias. El mecanismo de respuesta de reserva también llegó tarde con varias cargas sintéticas lentas. [Banco de latencia en modo turbo](evidence/E0/timing/pc/PC_TIMING_REPORT.md)

La RTX 4090 aceleró los seis entrenamientos entre 6,58 y 13,54 veces respecto al entorno del portátil. El alquiler observado se acota a **0,53–0,55 USD**, almacenamiento aparte. Para la campaña completa, la estimación central fue de **64,677 horas** y la prudente de **77,535 horas**, contando trabajo previo y ocho horas de reserva. Validar los modelos suponía más tiempo que entrenarlos. La proyección extrapoló una sonda real de dos partidas y usó aproximaciones para los controles. Aplicamos la parada acordada de 75 horas. Las 77,535 horas nunca se facturaron como campaña. [Calibración remota](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) · [Cálculo y supuestos](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md)

## Qué decisión permite tomar la evidencia

La instantánea del benchmark del 21 de noviembre de 2026 recoge 4.082 partidas de Fox contra Fox sin demora impuesta. Faynt llevaba 370 victorias y cero derrotas y Phillip gm registraba 2.549 Elo. Son resultados de terceros. En otro experimento de Mateo, Faynt pasó de ganar 48/48 sin demora a 0/48 con un frame de demora. Darle su último mando propio recuperó 42/48 a ese horizonte. Eso convierte el historial de mandos propios en un control especialmente importante para cualquier ensayo sobre retraso. [Leaderboard, condiciones y experimento E32](research/landscape_2611/SYNTHESIS.md)

**Recomendación: cerrar la campaña de entrenamiento en su alcance actual.** Conservamos un corpus con reserva sellada, una referencia de predicción con cobertura conocida y un banco de latencia que ya descarta varias configuraciones para el plazo elegido. Para reabrir la cuestión competitiva haría falta medir si la misma política gana más partidas al activar el predictor, fijando rivales y demora y comparando también con una política que conoce sus mandos pendientes. Hasta entonces, la ventaja de un JEPA para jugar Melee sigue sin demostrarse. [Plan experimental y criterios de decisión](decision/DECISION.md)
