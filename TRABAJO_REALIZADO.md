# Qué se hizo para evaluar un modelo del mundo en Melee

**Balance al 22 de noviembre de 2026.** Investigamos si aprender la dinámica de Fox contra Fox puede ayudar a una política a elegir mandos, especialmente cuando observa el juego con 6–18 frames de retraso. Construimos la tubería de replays, medimos referencias sencillas, entrenamos prototipos en dos GPU y evaluamos sus predicciones. El último experimento ejecutado comparó checkpoints en replays de validación. La fuerza en partidas sigue sin medirse. [Conclusiones y decisión](HALLAZGOS.md)

## Del benchmark a una pregunta comprobable

Revisamos el agente, el protocolo de Dolphin, el simulador de Mateo, las políticas de imitación y aprendizaje por refuerzo, los datos disponibles y la literatura de dinámica aprendida. El inventario fija 66 fuentes y el registro reúne 240 afirmaciones con su evidencia. En el benchmark el agente recibe una observación del juego. Usar el estado interno del simulador para buscar jugadas exigiría otra integración. De ahí salió una primera tarea más acotada: reconstruir el presente a partir de una observación retrasada y los mandos propios conocidos. [Decisión de diseño](decision/DECISION.md) · [Inventario](deliverables/sources.lock.json) · [Registro de evidencia](deliverables/EVIDENCE.jsonl)

Revisamos por separado los repositorios de Mateo, la clasificación y las condiciones de demora que usaron otros autores. También contrastamos cuatro artículos con el diseño. Fast-JEPA motivó probar predicción directa en una pasada. SADL sugirió un control del colapso de la representación. Counterfactual World Models aportó un posible diagnóstico por residuos y JEPA4R ofreció poca transferencia directa desde nubes de puntos al estado estructurado de Melee. De esas propuestas se midió el coste de la ruta directa en nuestro banco. [Panorama de competidores](research/landscape_2611/SYNTHESIS.md) · [Revisión de los cuatro artículos](research/sota_2611/SYNTHESIS.md)

## E0 y preparación de E1

| Trabajo | Qué quedó comprobado |
|---|---|
| Extracción de replays Slippi | Regeneramos E0 en Windows con 288 partidas y 2.829.740 frames. El índice, las particiones y el manifiesto coincidieron byte a byte con los del servidor. Adaptamos los scripts de medición y reutilizamos el entorno local de PyTorch. [Registro de E0](HECHO.md) |
| Líneas base y fugas | Separamos por partida, ejecutamos las comprobaciones de datos y completamos tres semillas de prueba por modelo. Comparamos la acción futura con una mayoría condicionada al estado y repetimos la predicción con y sin los mandos futuros reales. [Informe y anexo de semillas](evidence/E0/floors/FLOORS_REPORT.md) |
| Tiempo real | Instrumentamos el plazo de 10 ms, corregimos el arranque del proceso trabajador en Windows y medimos predicción directa y paso a paso en CPU y CUDA. La campaña en modo turbo produjo 381 de los 396 registros previstos. Nueve ejecuciones llegaron al límite de tiempo. [Auditoría de latencia](evidence/E0/timing/pc/PC_TIMING_REPORT.md) |
| Ampliación del corpus | Parseamos 3.372 partidas adicionales. El reparto original de las 3.660 partidas fue de 2.199 para entrenamiento, 333 para validación y 1.128 para test. El vocabulario de entrenamiento contiene 179 acciones. [Estado del corpus](PENDIENTE.md) |
| Reserva independiente | Una auditoría abrió metadatos de puertos de las 1.128 partidas del test original. Retiramos ese test y sellamos una reserva independiente de 822 partidas. Las métricas de este balance proceden de validación. [Registro de acceso](evidence/E1/administrative_access.jsonl) · [Sello de la reserva](evidence/E1/independent_test_seal.json) |
| Protocolo científico | Fijamos criterios para dinámica, mando del rival, predicción latente y utilidad del preentrenamiento. Después sellamos un estudio reducido de predecibilidad con dos encoders, cinco semillas previstas y una parada por proyección superior a 75 horas dentro de un tope de 80. [Prerregistro](evidence/E1/PREREGISTRATION.md) · [Contrato reducido](evidence/E1/reduced_predictability/CONTRACT.md) |

## Qué se ejecutó en las GPU

Comparamos un encoder que agrupa la historia en bloques de cuatro frames con otro que atiende a 16 frames e incorpora cuatro ranuras de proyectiles. Usamos tres familias: **q** estima la distribución del mando rival, **W0-S-AR** despliega el estado del juego paso a paso y **W1-L** predice una representación latente de tipo JEPA. En un piloto adicional de dinámica directa repetimos los entrenamientos desde una copia inmutable del código y comprobamos la igualdad de checkpoints y métricas con la ejecución anterior. [Réplica del piloto](evidence/E1/encoder_comparison/W0_DIRECT_RESULT.md)

| Dónde | Ejecución y alcance |
|---|---|
| RTX 5070 Ti del portátil | Completamos los seis perfiles locales que sirven de referencia para comparar rendimiento con la 4090. También calculamos el mapa de predecibilidad y sus curvas de riesgo y cobertura sobre validación. [Perfiles locales](evidence/E1/reduced_predictability/CALIBRATION_RESULTS_LOCAL.md) · [Curvas](evidence/E1/predictability_reliability/RELIABILITY.md) |
| RTX 4090 en Runpod | Ejecutamos seis pruebas de arranque y **seis entrenamientos reales de calibración**, uno por combinación de familia y encoder, de 2.000 pasos con lotes de 1.024. Después cronometramos el evaluador sobre dos partidas para estimar el coste de validar. El último estado verificado del pod fue `EXITED`. [Mediciones de la 4090](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) |
| GPU local tras la calibración | Verificamos los hashes de los artefactos remotos y evaluamos los seis checkpoints de la semilla 0 en 24 partidas de validación, con 6.144 puntos de predicción comunes. El protocolo fijó de antemano la selección y las métricas. [Resultados, intervalos y comando reproducible](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) |

La campaña confirmatoria de 125 ejecuciones quedó detenida por la regla de cómputo. Las cuatro puertas científicas siguen sin un veredicto confirmatorio. Tampoco se llegó a la fase en Dolphin, que requiere una ISO propia. Los registros distinguen el tiempo medido, el alquiler remoto estimado y las horas proyectadas para la campaña pendiente. [Desglose de coste](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md)
