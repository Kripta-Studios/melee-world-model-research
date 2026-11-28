# Cómo continuar el trabajo hacia el estado del arte

**Actualización del 28 de noviembre.** La granja local ya dispone de ISO, simulador y pesos. Las referencias de [Fox](research/fox_gm/README.md) y [Yoshi](research/yoshi_delay/README.md) están reproducidas. Para el estado actual de las pruebas y los bloqueos, véanse [README](README.md) y [PENDIENTE](PENDIENTE.md). El plan que sigue conserva las decisiones y estimaciones del día 22.

**Continuación de [TRABAJO_REALIZADO.md](TRABAJO_REALIZADO.md), a 22 de noviembre de 2026.** El siguiente paso útil es jugar partidas, y lo bloquea una sola cosa: la ISO. Mientras llega, queda trabajo local sin coste que deja listo el modelo del rival y el arnés de juego. La campaña de 125 ejecuciones se sustituye por un conjunto mucho menor, porque casi todo su coste procedía de un brazo que ya sabemos que no cabe en tiempo real. La justificación de cada elección está en [RUTA_SOTA_HALLAZGOS.md](RUTA_SOTA_HALLAZGOS.md).

Las cifras marcadas **EST** son extrapolaciones lineales de mediciones registradas y no se han ejecutado. Los costes marcados **HIP** proceden de [DECISION.md](decision/DECISION.md) y tampoco se han medido.

## Decisiones que necesito del usuario

| # | Decisión | Recomendación | Qué bloquea |
|---|---|---|---|
| 1 | Aportar la ISO NTSC 1.02 ya, sin esperar a las puertas de E1 | Sí. Las puertas offline no pueden confirmarse dentro del presupuesto y no responden a si se ganan partidas | Fases 2 a 5 |
| 2 | Objetivo: estado del arte con demora impuesta, y no el tablero sin demora | Sí | El diseño de todos los brazos |
| 3 | Cerrar el contrato reducido de dos encoders como no ejecutado y sellar uno nuevo | Sí | Fase 1 |
| 4 | Enmendar G1-q para leerla sobre riesgo y cobertura frente a la tabla mecánica | Sí, antes de entrenar | La puerta de la fase 1 |
| 5 | Aprobar el cambio en melee-llm para pasar el `World` al agente | Sí al llegar a la fase 3. Solo hace falta para el brazo b-exacto | Un brazo de la fase 3 |
| 6 | Techo de gasto en GPU alquilada para el ajuste con RL | Fijarlo tras la fase 3, con el rendimiento medido | Fase 4 |

Las decisiones 3 y 4 modifican documentos sellados. La regla del proyecto se mantiene: se aprueban y se sellan antes de entrenar, y nunca después de ver resultados.

## Fase 0. Cerrar lo abierto, en local y sin coste

1. **Sellar un snapshot con las correcciones de dispositivo del evaluador.** El snapshot sellado no puede validar W0 ni W1 con los datos en CPU. [Corrección](evidence/E1/EVALUATION_DEVICE_FIX.md)
2. ✅ **Sonda de colapso sobre los dos checkpoints de W1-L ya pagados.** Cerrada en CPU sobre 4.096 anclas comunes de val: ambos pesos quedan en clase OK (`f_H = 0,8699` y `0,8863`), por lo que W1-L sigue como ablación. [Método, resultados y artefactos](research/w1_representation/README.md) · [Propuesta original](research/sota_2611/SYNTHESIS.md)
3. **Repetir la campaña del envoltorio de plazo con la máquina descargada.** En modo hilo excede el plazo entre 5 y 7 ms en el percentil 99, y el modo proceso está corregido pero sin campaña comparativa. Sin esto no se puede afirmar nada en tiempo real estricto. Completar también los 15 registros que faltan del banco de latencia. [Estado](PENDIENTE.md)
4. **Evaluador focal y reanudable.** Un ejecutable solo de evaluación, direccionado por checkpoint, que calcule únicamente las métricas del contrato nuevo y muestree 256 anclas fijas por partida en vez de las 805.808 de la validación completa. La unidad estadística sigue siendo la partida.
5. **Repetir la búsqueda de competidores.** Comprobar si Mateo ha publicado E33 o HAL sus brazos con 16 frames de demora. Si existen, entran como rivales.

Con el punto 4, validar los seis checkpoints de una semilla sobre las 333 partidas costaría unos 57 minutos en la GPU local, y las cinco semillas unas 4,8 horas (**EST**: 246,85 s medidos para 24 partidas × 333/24). La proyección anterior asignaba 35,6 horas remotas a la validación. [Medición de partida](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) · [Proyección anterior](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md)

## Fase 1. El modelo del rival como producto, sin ISO

Contrato nuevo, con el encoder base y cinco semillas:

| Modelo | Qué se entrena | Coste |
|---|---|---|
| q | Distribución del mando rival a los horizontes D+1 para D de 6, 12 y 18, con las 50 M de muestras del preregistro original | Unos 18 minutos por ejecución en la 4090, 1,5 horas las cinco semillas (**EST**: 45,064 s por 2.000 pasos de 1.024) |
| q al 10 y al 30 % de datos | Curva de datos | Menor que la fila anterior |
| Predictor directo del presente | Una pasada a f+D con la cola propia real y los mandos del rival dados | Sin perfilar en la 4090. Medir con una ejecución de 2.000 pasos antes de proyectar |
| W1-L | Solo si la sonda de la fase 0 descarta el colapso | 139,7 s por 2.000 pasos, medido |

El alquiler de la 4090 se observó a 0,89 USD por hora. Todo el bloque cabe también en la GPU local, entre 6,6 y 13,5 veces más lenta según la familia. [Calibración](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md)

**Puerta de la fase 1.** A siete frames y con un riesgo del 1,48 %, q debe cubrir más que el 15,86 % de la tabla, con un intervalo por partida que excluya el cero. En la zona de decisión debe asignar más probabilidad al mando real que la tabla. Se informa además de la calibración (ECE) y del coste de inferencia en CPU con dos hilos. [Referencia](evidence/E1/predictability_reliability/RELIABILITY.md)

Si la puerta falla, la fase 3 se juega igualmente con los brazos b-exacto y b-oráculo, que no dependen de q aprendido. La reserva independiente de 822 partidas no se abre en esta fase.

## Fase 2. Arnés de juego, con ISO y solo CPU

1. Instalar melee-llm y melee-brute en las revisiones ya fijadas, usando una sola revisión de melee-brute para todo lo que se mida. La ISO reside solo en la máquina del usuario.
2. Descargar Faynt-10M-Expert y Arena, `phillip` en sus niveles plat y gm, y MIMIC fox.
3. **Reproducir E32 en pequeño antes de construir nada.** Faynt sin demora, con un frame y con `own=1`, 48 partidas por celda. Deben salir resultados del orden de 48/48, 0/48 y 42/48. Si no salen, el arnés o la demora están mal implementados y nada posterior es interpretable.
4. Implementar la demora impuesta como envoltorio del agente, con trazas, y el `Agent` del predictor del presente.
5. Medir en esta máquina el coste por partida en modo simulador y en Dolphin, y `python -m melee_brute bench`. Con eso se recalcula el presupuesto de las fases 3 y 5.

Entregable: un comando reproducible que, dados dos agentes, una demora y una semilla, juega pares con cambio de puerto y escenario y escribe una fila por partida.

## Fase 3. Cribado y confirmación del predictor

Rivales: `cpu:9` como comprobación de cordura, `phillip:plat` como principal y `phillip:gm` como objetivo. Los brazos a, a′, b-directo, b-exacto, b-oráculo, c y d están definidos en el [documento de hipótesis](RUTA_SOTA_HALLAZGOS.md).

| Paso | Diseño | Para qué |
|---|---|---|
| Cribado | 48 partidas por celda, D de 2, 4, 6, 12 y 18, modo simulador sin plazo | Localizar dónde hay efecto. Frente a un 0/48 basta un 8/48 para descartar la igualdad |
| Confirmación | 400 partidas por brazo en las celdas que superen el cribado, con margen de stocks como métrica primaria | Sostener un efecto de 10 puntos o declarar «sin efecto» |
| Brazo c | 5 semillas de 200 partidas | Comparar recetas, donde la unidad es la semilla |
| Dolphin | Las celdas confirmadas, con plazo lento y con plazo estricto | Comprobar que el resultado sobrevive fuera del simulador |

El plan de celdas, la regla para consumir las K hipótesis y los criterios de paso se sellan antes del cribado. Coste **HIP**: entre 30 y 60 horas de núcleo por demora, a recalcular con la medición de la fase 2.

**Criterios de parada.** Si b-oráculo no supera a `own=1`, el predictor no puede ayudar a una política congelada. Si el brazo c gana a b por 10 puntos o más a igual cómputo, se cierra la dinámica aprendida para control bajo demora.

## Fase 4. Ajustar la política al presente predicho

Solo si la fase 3 muestra efecto en b y Faynt con predictor sigue lejos del techo d.

1. Generar partidas con demora en el simulador y reetiquetar cada frame con lo que haría Faynt viendo el presente verdadero.
2. Ajustar la política sobre el presente predicho con esas etiquetas.
3. RL con demora en el simulador, con penalización KL hacia la política ajustada. Usar el protocolo de liga con rivales explotadores, porque el autojuego diverge en varios proyectos del campo.

Requiere GPU durante días y no está presupuestado. Antes de alquilar, medir las transiciones por segundo de política y predictor juntos, que es el E1b pendiente.

## Fase 5. Reclamar el resultado

- Duelos directos contra `phillip:gm` a su demora nativa, al menos 200 partidas por demora, en Dolphin con plazo estricto.
- Pares con cambio de puerto y escenario, cota inferior al 95 % del margen de stocks y sonda de explotabilidad contra un rival congelado.
- Abrir la reserva independiente una sola vez, con el plan y los checkpoints congelados, para las cifras offline de q.
- Publicar protocolo, semillas y partidas. El tablero público está congelado y no impone demora, así que la verificación dependerá de lo que publiquemos.

## Qué se reutiliza y qué se aparca

| Se reutiliza | Se aparca |
|---|---|
| Corpus de 3.660 partidas, caché y reserva sellada | Campaña de 125 ejecuciones y comparación de encoders |
| Tabla de predecibilidad y curvas de riesgo y cobertura | W0-S-AR y cualquier despliegue paso a paso |
| Banco de latencia y envoltorio de plazo | Cabezas congeladas BC, q y V̂ y sus controles, hasta que H1 tenga veredicto |
| Lanzador y bundle de Runpod, con el pod actual parado | Búsqueda con simulador exacto (E4) y simulador sombra (E5), salvo que la fase 3 los active |
| Seis checkpoints de calibración, para la sonda de colapso | Tablero sin demora |

## Riesgos operativos

- **Licencias.** melee-llm y melee-brute no tienen fichero de licencia. Los pesos de Faynt prohíben el uso en Slippi Online. Todo el trabajo es local.
- **Coste de almacenamiento del volumen de Runpod.** Sigue sin conocerse. Conviene decidir si se conserva.
- **Plataforma congelada.** Mateo dio al proyecto una o dos semanas desde el 14 de noviembre. Hay que mantener los pines y no esperar cambios suyos.
- **Solapamiento.** E33 de Mateo y los brazos con demora de HAL atacan el mismo problema sin modelo explícito. La fase 0 lo vigila.
