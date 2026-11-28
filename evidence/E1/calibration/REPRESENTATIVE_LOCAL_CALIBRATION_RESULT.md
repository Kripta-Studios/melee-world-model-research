# E1: resultado acotado de calibración local frozen

Estado: **INCOMPLETO POR CAMBIO DE PRIORIDAD; GPU LIBERADA**. No se abrió test y no se interpreta ninguna métrica
predictiva. Se inició el primero de los seis perfiles fijados, BC con encoder base congelado. Cuando el objetivo
pasó a priorizar el candidato Fox para top-1, se detuvo la validación en curso y no se lanzó ningún otro perfil.

## Qué quedó medido

| elemento | medida |
|---|---:|
| Entrenamiento | 500 pasos × 1.024 = 512.000 muestras |
| Tiempo de train | 72,6225 s |
| Rendimiento | 7.050,2 muestras/s |
| Pico VRAM asignada | 142,03 MiB |
| Extrapolación lineal de solo train a 4.883 pasos | 709,28 s (11,82 min) |
| Proceso hasta la parada | 518,75 s |
| Tiempo transcurrido desde escribir el checkpoint hasta la parada | 364,261 s |
| Validación completa de 333 partidas | **no terminó; sin `timing.json` ni métrica publicada** |

El encoder cargó sus 59 tensores con coincidencia estricta y quedó congelado. El proceso usó train/val, batch
1.024, FP32/MATH, datos en CPU, `eval_batch=256` y un límite del 55 % del asignador CUDA. Las guardas previas
confirmaron que no había otro `train.py` de E1 y que no estaban activos los slowdowns térmicos software ni
hardware. Tras detenerlo quedaron 9.945 MiB de VRAM libres.

## Proyección que admite

La evidencia admite solo una cifra local de entrenamiento BC: **11,82 min por 4.883 pasos**, sin setup ni
evaluación final. No admite una cifra completa para las 60 cabezas porque faltan q, Vhat, la alternativa y un
final de validación. Tampoco convierte el coste de la RTX 4090 en medido.

Sí invalida tratar el proxy q de las cabezas como si ya fuera una medición de BC: el flujo real de validación BC
seguía ejecutándose 364,261 s después de crear el checkpoint. Esa cifra incluye cualquier trabajo posterior al
checkpoint y por tanto no se presenta como `eval_seconds` exacto, sino como evidencia de que la evaluación quedó
incompleta. El gate de 75 h **no se cierra ni se reabre** con este intento.

Los hashes, el comando exacto, la contabilidad del proceso y la limitación de memoria están en
`REPRESENTATIVE_LOCAL_CALIBRATION_RESULT.json`. Los artefactos pesados permanecen fuera del repositorio en
`D:/melee-data/e1_head_calibration_20261128/`.

