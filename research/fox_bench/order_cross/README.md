# Diagnóstico cruzado de orden `risk1`

Para reproducir las tres condiciones en otro Mac, utiliza la [copia del backend ejecutado](frozen_backend/faynt_backend_override.py) en el directorio `melee-llm/local_overrides` de la instalación del experimento. Su SHA-256 es `0c223070da4a306a1f2fd973e409cba484e2e3ad1fabdd6a1f71e730474652bc`. La variante que usa `neutral2` se carga desde un directorio privado y tiene una huella distinta.

Piloto completo: 12 seeds idénticas × 3 condiciones = 36 partidas, ejecutadas en el Mac mini. El diseño exacto
está en `PROTOCOL.md`; `score.json` contiene el análisis estricto y los raws/logs están bajo `raw/`.

## Resultado

| Condición | Lectura en su slot fijo | Score | Margen stocks | Timeouts |
|---|---:|---:|---:|---:|
| risk1 en raw A | candidato A | 7/12 = 0,5833 | +0,1667 | 1 |
| risk1 en raw B | candidato B | 4/12 = 0,3333 | −0,8333 | 0 |
| vanilla/vanilla | raw A | 5/12 = 0,4167 | −0,1667 | 1 |

Los contrastes causales pareados contra vanilla en el mismo seed, stage, slot y puerto son:

- `risk_a.A - vanilla.A`: **+0,1667** (4 seeds mejoran, 2 empeoran, 6 no cambian).
- `risk_b.B - vanilla.B`: **−0,2500** (2 mejoran, 5 empeoran, 5 no cambian).
- juntos: −1 resultado neto en 24 comparaciones, media **−0,0417**.

El score descriptivo del candidato al cruzar orientaciones es 11/24 = **0,4583**. El control vanilla/vanilla da raw
A 5/12, desviación −0,0833 respecto a 0,5. Con N=12 por orientación no hay potencia para una conclusión
confirmatoria; sí hay evidencia diagnóstica de que el efecto aparente cambia de signo con asiento/orden. Este piloto
no respalda interpretar la cohorte anterior como una ventaja estable de `risk1`.

`risk1` intervino realmente: 105 de 232.379 propuestas (0,0452%) como raw A y 106 de 180.440 (0,0587%) como raw B.

## Invariantes verificadas

- Los tres brazos contienen exactamente seeds 15200–15211 y el mismo stage/puerto por seed.
- Cada brazo tiene 3 filas en cada celda BF/FD × puerto raw A 1/2.
- Dos grupos de brain en todos los brazos: `temperature=1.0` y `temperature=1.00` son funcionalmente iguales pero
  strings distintas, evitando que vanilla/vanilla se fusione en un solo brain.
- Ambos grupos reciben la misma seed y se construyen en el mismo orden A, B.
- Backend SHA-256 `0c223070…` comprobado antes, durante cada brazo y después; revisiones y hashes completos están en
  `runtime_attestation.json`.
- `analyze.py` rechaza seeds, specs, orden, UCF/simulador o balance distintos del contrato.

## Incidente excluido

Un primer intento se detuvo al descubrir una mutación del backend compartido a las 21:45:56, justo al lanzar
`risk_b`. Se preservó remotamente como `order_cross_s15200_n12_invalid_backend_mutation_214556`; no se usa ni se
mezcla. Tras restaurar byte a byte el backend a las 21:46:47 se repitieron las tres condiciones completas. La corrida
válida fue 21:47:27–21:59:42 CET.

## Hashes de evidencia

- `risk_a/results.jsonl`: `6d9b7a8be4c514abccfdd8c318f0bf19fff9ade8ee62b066d8ef6e6840282d95`
- `risk_b/results.jsonl`: `bdc9eef10379d98369a7da2542241424f82325873ceea8f796e86bbcfd54c3c2`
- `vanilla/results.jsonl`: `3f36a55786a4bc2ca413d4ebefb3354da0c04abf1bc5e73b212cd25c224f32d3`
- `score.json`: `8b0d88e961a275722d0ee2c9dfb2e39ab424d1cdcf05a616da9bf771c7e7ec5a`
