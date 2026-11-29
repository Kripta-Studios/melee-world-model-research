# Un Fox entrenado desde cero

La pregunta de esta línea es si una política propia puede convertir la imitación de replays humanos en victorias en Dolphin contra CPU 9 y Faynt-10M-Arena. Los pesos empiezan aleatorios. El Transformer, la codificación del mando y el lector Slippi proceden de `mateo19182/melee-llm`. El selector anterior `neutral2` utilizaba los pesos de Faynt y sus victorias pertenecen a ese otro candidato.

El primer Fox tiene **1.027.668 parámetros**. Entrenó durante 8,55 minutos en la RTX 5070 Ti Laptop y procesó 8.192.000 posiciones en ventanas muestreadas. En la comparación emparejada de 24 replays, la pérdida del mando completo cayó de 10,6825 a 1,6841. El modelo acertó las cuatro partes del mando en el 55,82 % de las posiciones, frente al 73,76 % al repetir el mando anterior. Cuando el humano cambió el mando, el modelo acertó el 14,76 % de 42.988 cambios. El entrenador amplió la cohorte a 2.199 partidas antes de completar el protocolo original de 128, por lo que este resultado es exploratorio. [Informe y métricas](train/RESULT.md) · [Desviación](train/DEVIATION.md)

## Datos y paridad con Dolphin

El conjunto inicial preparado contiene 128 partidas de entrenamiento y 24 de validación. La conversión ampliada comprende 2.199 partidas de entrenamiento y 333 de validación. Cada partida Fox contra Fox aporta dos perspectivas, siempre asignadas al mismo conjunto. La entrada contiene el mando propio ya enviado y el estado observable. La etiqueta es el mando del siguiente frame. La normalización y los 40 centros del stick principal se ajustan con el conjunto de entrenamiento. [Protocolo inicial](train/PROTOCOL.md)

Comparamos el dataset binario con una segunda lectura de los eventos pre-frame y post-frame del replay usando el decodificador de la política en vivo. En las tres primeras partidas de entrenamiento por nombre, las dos perspectivas coincidieron byte por byte en **56.760 registros**. El chequeo cubre estado y mando en cada frame de esas partidas. La ejecución en Dolphin comprueba por separado el transporte y la elección de acciones. [Resultados del chequeo](replay_input_check.json)

Para reproducir la comparación, usa un entorno con las dependencias del entrenador, el checkout que se usó para convertir los datos y el directorio de replays seleccionados del piloto.

```bash
PYTHONPATH="$MELEE_LLM/train" python research/own_fox/verify_replay_inputs.py "$DATASET" "$SELECTED_SLP"
```

## Experimentos

En Dolphin, el checkpoint de 1.000 pasos perdió los cuatro cruces contra CPU 9 y los cuatro contra Faynt 10M Arena. De los 32 stocks perdidos, siete se perdieron fuera del escenario sin haber recibido daño desde la reaparición. El siguiente checkpoint, entrenado hasta 5.300 pasos, mejoró del 55,82 % al 63,81 % de acierto de mando completo en validación. Volvió a perder los cuatro cruces emparejados contra CPU 9. En las doce partidas el rival conservó sus cuatro stocks. [Informe Dolphin](game/RESULT.md) · [Replays y verificador](game/replays/) · [Diagnóstico de las pérdidas](diagnostics/REPORT.md)

El tercer checkpoint acumuló **25.300 pasos y 207.257.600 posiciones muestreadas**. Se especializó para jugar a demora cero con rango y resultado desconocidos. Bajo esa condición exacta, en las mismas ventanas de 24 replays, el acierto de mando completo subió del **63,65 % al 69,07 %** entre los pasos 5.300 y 25.300. En Dolphin perdió también los cuatro cruces de CPU 9 por 0–4 stocks. Así, los tres checkpoints suman **0 victorias en 16 partidas locales**. Los rivales conservaron sus cuatro stocks en cada una. Se publicaron los pesos de la última política para que pueda evaluarse y compararse directamente. [Checkpoint de 25.300 pasos](train/weights/step25300.pt) · [Mediciones bajo demora cero](train/step25300_d0_offline.json) · [Cuatro partidas del último checkpoint](game/manifest_step25300_cpu9.json) · [Replays finales](game/replays_step25300/)

| Línea | Qué se mide |
|---|---|
| [Imitación](train/) | Predicción del mando completo, comparación con el modelo aleatorio y con repetir el mando anterior. |
| [Evaluación en Dolphin](game/) | Resultado por oponente, escenario y puerto con un checkpoint identificado por SHA-256. |
| [Aprendizaje por refuerzo](rl/) | Un paso PPO actualizó la política en 4.096 frames activos. Contra la copia inicial, en 32 encuentros cortos de simulador obtuvo 11 victorias, 13 derrotas y 8 empates. |
| [PPO con rival congelado](league_rl/RESULT.md) | Tras cuatro iteraciones de ajuste de la función de valor y 28 actualizaciones de la política, el Fox de 25.300 pasos pasó de 5 a 3,5 puntos sobre 32 contra el de 5.300 en el panel emparejado de simulador. |
| [Búsqueda táctica](search/) | Probar cuatro acciones a ocho frames cambió 0 de 7.200 decisiones. En un diagnóstico posterior con 600 estados, las acciones candidatas eran físicamente diferentes, pero la función de puntuación les asignó siempre el mismo valor. |
| [Selector de cambios de mando](persistence/) | En validación mejoró en 200 de 163.840 mandos frente a repetir el anterior. Al jugar con sus propias salidas en el simulador, mantuvo un único mando durante cada una de cuatro trayectorias de 1.800 frames. Quedó descartado para Dolphin. |
| [Recuperación de Fox](recovery/RESULT.md) | Sobre 24 situaciones emparejadas fuera del escenario, la política aprendida regresó 19 veces y la variante con maniobra programada regresó 21. El criterio previo exigía cuatro recuperaciones adicionales para pasar a partidas. |
| [Condición de rango Master](steering/) | Aplicar al Fox de 5.300 pasos la condición «Master ganador» redujo su margen medio en 0,28 stocks respecto a dejar rango y resultado sin especificar, en 32 celdas emparejadas del simulador. |
| [Predicción auxiliar de dinámica](dynamics/RESULT.md) | Con ocho replays de entrenamiento y dos de validación, añadir esta pérdida empeoró la pérdida de imitación en las tres semillas. El aumento medio fue del 0,396 %. |
| [Inventario y selección de partidas](data/) | Corpus de entrenamiento disponible, asignación por replay y volumen de datos. |

## Comparación con la línea de Mateo

El experimento E35 de Mateo entrenó una arquitectura de 10 millones de parámetros para todos los personajes. Su última fase acumuló 6.500 millones de posiciones, unas 793 veces las 8,19 millones del primer ciclo de nuestro Fox especializado. Esa relación compara posiciones procesadas, no coste por posición, número de replays distintos ni eficiencia. A demora cero y con el código de rango Master, su Fox ganó 24/24 contra CPU 9, 19/24 contra Faynt 10M Base y 0/12 contra Faynt 10M Arena en Dolphin. Para la comparación con el líder importa cuál de esas dos versiones de Faynt jugó. [Experimento E35, revisión consultada](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/docs/experiments/E35-own-pretrain.md)
