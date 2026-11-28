# Brazo secundario con el predictor directo de E1

Durante el piloto de posición se identificó un checkpoint local de W0-S Direct con cabeza a un frame. Se incorpora un contraste secundario antes de jugar ninguna partida con ese checkpoint. El plan de los dos bloques del predictor lineal se mantiene.

Usar los pesos del ensayo de 300 pasos `direct_s0_20261121-150944` y la cabeza h=1. Sustituir únicamente la posición x/y del Fox rival en la observación de Faynt. La historia llega al frame F, la cola aporta el mando propio ya decidido para F+1 y el mando del rival se enmascara o persiste conforme a una variante implementada en E1. Fijar y registrar la variante antes de lanzar la celda. Nunca usar el mando ni el estado rival realizado de F+1 en la inferencia.

Comparar con el control Yoshi D=1, `own=1`, semillas 10000–10047. Verificar la construcción de entradas y su correspondencia temporal con el evaluador antes de lanzar. Aplicar el mismo análisis de margen por semilla, bloques de puerto y escenario. El checkpoint se entrenó en Fox contra Fox y esta aplicación a Yoshi contra Fox cambia la distribución de entrada. La intervención solo evalúa las coordenadas que lee la política, aunque el modelo emita más campos. Es un ensayo exploratorio de un checkpoint y un rival.
