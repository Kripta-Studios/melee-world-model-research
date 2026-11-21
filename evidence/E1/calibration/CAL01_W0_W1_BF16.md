# CAL-01 W0/W1 y recorte BF16 provisional

Estado: **train/val provisional; no es una puerta ni autoriza la campaña**.

Las calibraciones FP32 de 2.000 pasos terminaron sobre la caché completa y el snapshot inmutable `aaad20c…`:

| Brazo | total | rendimiento de train | p50/p90 por paso | VRAM asignada |
|---|---:|---:|---:|---:|
| W0-S-AR | 3.383,9 s | 608,3 muestras/s | 1.055/1.620 ms | 4.114 MiB |
| W1-L | 1.691,4 s | 1.274,3 muestras/s | 609/847 ms | 4.959 MiB |

`--no-eval` evitó la evaluación final, pero no la selección periódica: ambos REP incluyen diez validaciones de 16
batches dentro de `train_seconds` y `total_seconds`. El primer intento W0 se excluyó porque el portátil se suspendió
y dejó el hijo CUDA detenido tras el paso 100. El reintento idéntico fue el único REP usado.

Hubo deriva térmica importante. W0 activó `sw_thermal_slowdown` a 87 °C y sus bloques de 100 pasos variaron entre
378 y 1.124 muestras/s; W1 cayó de 1.668 a 873–958 y luego recuperó 1.647–1.766. Por eso la proyección usa el proceso
completo, no el mejor bloque.

## Pares FP32/BF16

Se midieron 200 pasos, batch 1.024, MATH, TF32 apagado, datos en CPU, sin validación ni evaluación final. Los pares
BC y q son end-to-end; no calibran cabezas con encoder congelado.

| Arquitectura | FP32 train | BF16 train | cambio throughput BF16 | VRAM BF16 | pérdida final FP32→BF16 |
|---|---:|---:|---:|---:|---:|
| W0-S-AR | 207,1 s | 357,7 s | −42,1 % | −30,2 % | 5,30→20,68 |
| W1-L | 125,8 s | 157,9 s | −20,3 % | −14,0 % | 7,59→33,20 |
| BC E0b e2e | 27,2 s | 23,0 s | +18,2 % | −26,1 % | 2,38→13,00 |
| q e2e | 29,0 s | 31,2 s | −7,0 % | −25,1 % | 17,67→58,22 |

BF16 reduce memoria, pero no es un recorte utilizable: es más lento en W0, W1 y q, y las cuatro trayectorias de
optimización dejan de ser comparables. No se acredita a la campaña la aceleración aislada de BC.

## Proyección reducida parcial

Para 4.883 pasos (5.000.192 muestras), cinco semillas y dos encoders, sustituir provisionalmente la tasa alternativa
por la base da 36,71 h para los 30 runs principales: q 2,29 h, W0 22,95 h y W1 11,47 h. Al reemplazar las tasas del
contrato por `total_seconds/step`, su total proxy es 69,71 h, por debajo del stop de 75 h pero con margen escaso.

Esto **no admite la campaña**: falta implementar y sellar prereg16 para W0/W1, recalibrar la alternativa y sustituir
las estimaciones de cabezas, controles y evaluación. El ledger actualizado contiene 60 filas, 57 completas y
3,6007 h observadas; no equivale por sí solo a la cuota GPU exacta.

Datos estructurados y rutas de todos los runs: `CAL01_W0_W1_BF16.json`.
