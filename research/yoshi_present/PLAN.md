# Piloto de predicción del desplazamiento de Fox

Plan escrito el 24 de noviembre de 2026, antes de recibir resultados de juego con ningún predictor. Pregunta: a un frame de demora, ¿cambia el margen de stocks de Faynt Arena con Yoshi si sustituimos la posición observada del Fox rival por una estimación causal de su posición un frame después?

- Control: Faynt-10M-Arena con D=1 y `own=1`, frente a Phillip `fox_d18_vs_yoshi_v3`. Cuatro stocks, seis escenarios, alternancia de puertos, simulador con UCF, 48 carriles y un trabajador.
- Intervención primaria: sustituir solo x e y del rival en la observación entregada a Faynt. Ajustar el estimador con ejemplos de entrenamiento de Fox. Mantener pesos de Faynt, rival, cola, muestreo y campos restantes. El futuro realizado de cada partida solo puede usarse para puntuar después.
- Comparador descriptivo: extrapolar el desplazamiento a partir de observaciones previas si el arnés permite conservar exactamente los mismos campos y la misma demora.
- Primer bloque: semillas 10000–10047, para las que ya existe el control. Repetición: semillas 10100–10147, con un control propio y el mismo predictor congelado, independientemente del signo del primer bloque. Registrar por separado cualquier desviación.
- Medida principal: diferencia de margen de stocks (Yoshi menos Fox), emparejada por semilla, escenario y puerto. Medidas secundarias: victorias, empates y tiempos agotados. Informar cada bloque por separado.
- Incertidumbre descriptiva: remuestrear juntos los dos puertos adyacentes de cada escenario y los dos brazos. Hay cuatro pares por escenario en cada bloque. Usar 10.000 réplicas con el ajuste m−1 del proyecto y semilla fija. Los intervalos describen partidas bajo este diseño y un checkpoint. Los dos bloques son exploratorios.

El tratamiento adelanta un campo de la observación bajo demora de acción. Sigue siendo necesario un ensayo específico para el predictor directo de estado completo y para la ruta Fox de A0/A1.
