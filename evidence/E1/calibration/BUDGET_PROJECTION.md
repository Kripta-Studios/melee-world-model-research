# Proyección verificable del presupuesto E1 reducido

Estado: **provisional, contrato sin sello; no autoriza entrenamiento**. Esta proyección reemplaza el inventario
obsoleto de 50/30 M muestras y un solo encoder. El contrato reducido compara `prereg` y `prereg16+items` en q,
W0-S-AR y W1-L, cinco semillas por encoder, 4.883 pasos × 1.024 = 5.000.192 muestras por run.

## Tasas FP32 medidas

| Familia | REP completo | total/step | train throughput | VRAM |
|---|---:|---:|---:|---:|
| q | 2.000 pasos | 168,8 ms | 6.467 muestras/s | 563 MiB |
| W0-S-AR | 2.000 pasos | 1.691,9 ms | 608 muestras/s | 4.114 MiB |
| W1-L | 2.000 pasos | 845,7 ms | 1.274 muestras/s | 4.959 MiB |

W0 y W1 incluyen diez selecciones periódicas de 16 batches de val dentro del tiempo; `--no-eval` solo evitó la
evaluación final. La proyección usa `timing.json.total_seconds / steps`, no el mejor bloque ni solo tiempo CUDA.

## Presupuesto vigente

Hasta medir la alternativa después del sello, se usa provisionalmente su misma tasa que la base. Es una sustitución
optimista y explícita, no evidencia de igualdad.

| Componente | Horas |
|---|---:|
| q, 10 runs × 4.883 pasos | 2,29 |
| W0, 10 runs × 4.883 pasos | 22,95 |
| W1, 10 runs × 4.883 pasos | 11,47 |
| Recalibración alternativa q/W0/W1 | 1,50 EST |
| 60 cabezas congeladas | 7,60 EST |
| E0 y E-rand | 4,60 EST |
| Evaluación/bootstrap reservados | 8,00 |
| Fallos/térmica reservados | 8,00 |
| GPU completa observada en ledger | 3,60 |
| **Total proxy parcial** | **70,01** |

Margen proxy: 4,99 h hasta el stop de proyección de 75 h y 9,99 h hasta el tope absoluto de 80 h. El total no se
considera admitido: cabezas/controles/evaluación siguen siendo EST, el número de cabezas está pendiente de resolver
contra el contrato, y faltan soporte, sello y recalibración de W0/W1 `prereg16+items`.

## BF16

Pares end-to-end de 200 pasos, batch 1.024, MATH, sin val ni evaluación final:

| Familia | cambio de throughput BF16 | cambio VRAM | pérdida final FP32→BF16 |
|---|---:|---:|---:|
| W0 | −42,1 % | −30,2 % | 5,30→20,68 |
| W1 | −20,3 % | −14,0 % | 7,59→33,20 |
| BC E0b | +18,2 % | −26,1 % | 2,38→13,00 |
| q | −7,0 % | −25,1 % | 17,67→58,22 |

No se atribuye ahorro a BF16: es más lento en tres familias y las cuatro trayectorias son científicamente no
comparables. BC/q son end-to-end y no calibran las cabezas congeladas.

## Paradas

- No lanzar recalibración alternativa antes de `seal.json` válido.
- Tras recalibrar q/W0/W1 alternativos, sustituir el proxy por sus `total_seconds/step` reales.
- No iniciar la campaña si la proyección supera 75 h; no lanzar un proceso cuyo límite superior pueda cruzar 80 h.
- Actualizar `compute_log.jsonl` después de cada proceso. Estado actual: 60 filas, 57 completas, 3,6007 h observadas.

Fuentes: `CAL01_W0_W1_BF16.json`, `cal01_q_provisional.json`, `compute_log.jsonl` y el contrato reducido.
