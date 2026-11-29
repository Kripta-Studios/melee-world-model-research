# Búsqueda y aprendizaje en juego propio

Hipótesis: con el mismo número de frames simulados, una política aprendida concentra la búsqueda en continuaciones mejores. Al aprender de las visitas de esa búsqueda, la siguiente política también juega mejor cuando actúa directamente.

El piloto usa decisiones entre secuencias cortas de mando. Ambos jugadores deciden con la información disponible en ese instante. Al explorar una alternativa, se restaura el estado del juego y se muestrean las respuestas del rival con la política congelada de esa generación. La política propia no recibe los mandos futuros del rival. Se registran el repertorio de secuencias y el origen de los pesos iniciales.

1. Congelar la política y la función de valor iniciales. Generar posiciones mediante juego propio, registrar las visitas de la búsqueda en la raíz y vincular cada ejemplo al desenlace de su partida. Si el horizonte termina antes, identificar explícitamente los ejemplos truncados y el objetivo usado.
2. Entrenar la política para predecir la distribución de visitas y el valor para predecir el desenlace. Congelar el nuevo modelo y repetir la generación de partidas y el entrenamiento al menos una vez.
3. En posiciones y semillas reservadas, comparar búsqueda con prioridad uniforme y aprendida con el mismo presupuesto, rival y evaluador. Comparar también las políticas inicial y final jugando directamente. Registrar partidas, victorias, stocks, frames simulados y coste. Mantener separados los resultados del simulador y los de Dolphin.

Una réplica de la elección del buscador mide imitación. Para atribuir una mejora al ciclo hacen falta resultados de juego de ambos lados de la hipótesis.
