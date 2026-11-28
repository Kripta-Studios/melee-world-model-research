# Resultado del predictor lineal de posición

Ejecución local cerrada el 28 de noviembre de 2026. Se comparó Faynt-10M-Arena con
`delay=1,own=1` contra el mismo brazo, sustituyendo exclusivamente `p1.x/y` por la
predicción causal a F+1 de `fox_dxdy_1f.npz`. La decisión se toma tras observar F y,
con la demora del arnés, el mando se aplica en F+2. No se abrió ni usó la reserva
`test`; el estimador estaba congelado a partir de `train` y su diagnóstico previo fue
en `val`.

## Resultado por bloque

| Semillas | Control: victorias, margen | Predictor: victorias, margen | Delta pareada de margen | IC 95 % descriptivo | Peor / igual / mejor |
|---|---:|---:|---:|---:|---:|
| 10000–10047 | 4/48, -1,9375 | 3/48, -1,9167 | +0,0208 | [-0,4167, 0,4722] | 17 / 12 / 19 |
| 10100–10147 | 5/48, -1,9167 | 5/48, -1,9792 | -0,0625 | [-0,5556, 0,4444] | 17 / 12 / 19 |

Ningún bloque tuvo empates ni tiempos agotados. Los intervalos usan 10.000
réplicas, semilla 20261124 y remuestreo por los pares de puertos de cada escenario,
como fija `PLAN.md`. Se informan por separado: no se combinan ni se interpreta el
signo pequeño como evidencia de mejora. En estos dos bloques el predictor lineal no
mostró una ventaja observable de juego frente al control `own=1`.

Las filas de tratamiento y las métricas del predictor se conservan en [seed_10000](seed_10000/) y [seed_10100](seed_10100/). Para reproducir el primer contraste desde la raíz:

```sh
python research/yoshi_present/compare.py research/yoshi_delay/expl_y_d1_own1/results.jsonl research/yoshi_present/seed_10000/results.jsonl --first 10000 --treatment-metrics research/yoshi_present/seed_10000/prediction_metrics.json
```

## Identidad y procedencia

- Control exacto: `faynt:10M-Arena,delay=1,own=1/YOSHI`; rival exacto:
  `phillip:fox_d18_vs_yoshi_v3/FOX`; simulador y UCF verdaderos en las 96 partidas.
- Tratamiento exacto:
  `faynt:10M-Arena,delay=1,own=1,present=learned/YOSHI`.
- Faynt esperado por `ops/route_lock.json`: revisión
  `96929127f522c3fe3fc4721bb6fd6f0236e06888`, `model.safetensors` SHA-256
  `d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2`.
  Es identidad esperada del lock; el resultado histórico del control no emitió una
  atestación runtime de carga.
- El tratamiento sí midió al cerrar cada proceso el archivo realmente cargado:
  `fox_dxdy_1f.npz` SHA-256
  `9ef01961d26030402de2ab28f6946bedae3867b872573d36ff55fb2bfb6e8f5b` en ambos
  bloques. La máscara registrada fue exactamente `p1.x,p1.y`, horizonte 1.
- SHA-256 de resultados: control 10000
  `92aa071d67d534fcbb5701dcbe66ab99f80f125d08cdd35f64af7776a437070b`, tratamiento
  10000 `de59680c45d7c8f81e31d9d282a9bae833a16233245eb313ddf5af0f174a7436`;
  control 10100 `d006e3eb768c137414b47cb317d189fe3e2c76466482d22cc155b576572922b8`,
  tratamiento 10100 `3dce3ea647d79d7a501414f4e75523c54113fc7ac2799f063847e7e6fc426179`.
- Artefactos brutos locales: `~/melee-data/r4/expl_y_d1_own1_seed10100`,
  `~/melee-data/r4/expl_y_d1_present_learned_seed10100` y
  `~/melee-data/r4/expl_y_d1_present_learned_seed10000`; el control 10000 publicado
  localmente está en `research/yoshi_delay/expl_y_d1_own1/results.jsonl`.

## Diagnóstico de predicción y recursos

En 10000–10047 se puntuaron 386.941 predicciones después de observar su target. El
error euclídeo medio fue 0,5783 frente a 1,3654 de persistencia; RMSE por coordenada,
2,8556 frente a 3,0333. En 10100–10147 fueron 379.423 targets, 0,5777 frente a
1,3627 y RMSE 2,8364 frente a 3,0161. La mejora de predicción de posición no se
tradujo en margen competitivo bajo este diseño.

La celda 10000 del tratamiento tardó 27:50,92, usó 454 % de CPU medio y 2.313.424
KiB de RSS máximo, sin swap; 386.989 frames a 237 frames/s. Se ejecutó en WSL2,
48 carriles y un trabajador, sin coste externo.

## Desviaciones registradas

- Los artefactos 10100–10147 ya existían completos al retomar la tarea; por ello la
  repetición se analizó antes de ejecutar 10000–10047. No se cambió el estimador:
  ambos procesos registran el mismo SHA-256 congelado, y cada bloque se informa por
  separado.
- El comparador descriptivo de velocidad constante no se lanzó: se priorizó liberar
  el hardware para el piloto Fox-vs-Fox del tablero una vez cerrados los dos bloques
  primarios. Sigue siendo viable porque el override conserva todos los campos salvo
  `p1.x/y`.

`compare.py` ahora rechaza de forma observable brazos cruzados, políticas que no
coincidan exactamente (incluidos demora, `own`, composición y personajes), y un
SHA-256 del predictor distinto del congelado. Sus cinco pruebas pasan.
