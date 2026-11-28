# Confirmación local Mac `risk1`, N=192

Confirmación única ejecutada después de las cohortes exploratorias, que no se incluyen ni se combinan aquí.
`prereg.json` quedó fijado antes de crear cualquier fila confirmatoria; su SHA-256 es
`3c0cdfccbf08aeb954b2dfeafe02312f5441a6b4a283ab9f313f4548e295e8cb`.

## Método congelado

Cuatro lotes independientes B48, un worker y seis hilos por lote, BF/FD y 12 juegos por cada celda etapa × puerto
del candidato:

1. seeds 15000–15047, candidato como raw A;
2. seeds 15048–15095, candidato como raw B;
3. seeds 15096–15143, candidato como raw A;
4. seeds 15144–15191, candidato como raw B.

Las orientaciones A/B quedaron ponderadas 96/96. Ambos cerebros reciben generadores con la misma seed; alternar la
orientación por lote y el puerto dentro de cada lote evita que el estimando primario dependa de un único orden. Los
raws se preservan bajo `batch_N/`; `normalized_results.jsonl` convierte siempre al candidato en A, intercambiando
score, stocks y puerto cuando era raw B.

Criterio primario preespecificado: score medio del candidato con cota inferior Student-t unilateral 95% estrictamente
mayor que 0,5 (`df=191`, crítico `1,652870547230389`). No hubo análisis interino, selección de reintentos ni nuevas
rondas.

## Resultado primario

**No confirma `risk1`.** Resultado 78–114, score **0,40625**, margen medio **−0,46875 stocks** y 7 timeouts. La
cota inferior unilateral 95% es **0,3475118**, por debajo de 0,5.

| Lote | Orientación candidato | W–L | Score | Margen stocks | Timeouts |
|---|---:|---:|---:|---:|---:|
| 1 | A | 23–25 | 0,47917 | 0,0000 | 5 |
| 2 | B | 13–35 | 0,27083 | −1,0417 | 1 |
| 3 | A | 26–22 | 0,54167 | −0,0833 | 1 |
| 4 | B | 16–32 | 0,33333 | −0,7500 | 0 |

La heterogeneidad preespecificada es alta: `Q=9,4143`, `df=3`, `I²=0,6813`; rango de scores 0,27083–0,54167 y
SD entre lotes 0,12558. El diagnóstico descriptivo por orientación da A 49–47 (0,51042) frente a B 29–67
(0,30208), diferencia 0,20833; Fisher bilateral `p=0,00509`. Orientación y bloques contiguos de seeds están
confundidos, por lo que esto detecta heterogeneidad de bloque/orientación, no prueba su mecanismo. El primario sí
mantiene ponderación igual 96/96.

## Auditoría independiente

`runtime_attestation.json` se capturó durante la primera oleada —no se presenta como preflight retrospectivo— y
comprobó los hashes y revisiones reales del árbol Mac. Coinciden con los pins originales: modelo Arena
`d3a841e6…a5409b2`, melee-llm `ef8ff4ac…`, melee-brute `090e54b…`, slippi-ai `5ada33e…`, además de backend,
selector, runner, script y análisis.

`strict_validate.py`, que no importa ni modifica `analyze.py`, validó sobre los mismos raws:

- 192 seeds únicas y exactas, 48 por lote;
- specs y orden A/B congelados, FOX/FOX, UCF/simulador activos;
- tipos y dominios estrictos de score, stocks, timeout, frames, puerto y etapa;
- 12 observaciones en cada celda etapa × puerto del candidato en cada lote;
- telemetría causal consistente y confirmación del backend CPU en cada log;
- hashes runtime iguales a prereg.

Su conteo externo es también 78–114 y `valid=true`. `score.json` es la salida del análisis preregistrado;
`strict_validation.json` es la validación externa.

## Coste

Se ejecutaron dos oleadas fijas de dos procesos B48. Cada lote usó aproximadamente 1,0–1,15 GiB RSS; la memoria
libre observada fue 87–88%. Total: 3 305 531 frames, 1 344,84 s de pared para la ronda completa y throughput
agregado de 2 458 frames/s. `risk1` intervino 2 001 veces (0,06053%).

Hashes de artefactos principales:

- normalized rows: `07dab5dbf56c188612f9854492983eed69b6e3edf9c066664ed69034b80dedb0`
- score: `5ba80bf6a6448c1bc4a2182c27d112b9bf7f82b13ddd2ba67b23bb03d82d94eb`
- strict validation: `69af63febf0b5465b41c6fc5a55625860b7f34780990fac5c55282469d895e56`
- runtime attestation: `77df5959df09a53fb4a8e08ce62d607c09771d7adcaadbb02cf02bdcdd0fb5e3`
