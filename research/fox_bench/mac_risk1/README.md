# Cohorte independiente Mac: Fox `risk1`

Réplica externa cerrada el 28 de noviembre de 2026. No se combina automáticamente con la cohorte WSL: usa otro
backend y seeds nuevas (`14000..14047`). El único cambio entre políticas es el selector de pad causal `risk1`.

## Protocolo congelado

- Candidato: `faynt:10M-Arena,tactical=risk1/FOX`.
- Control: `faynt:10M-Arena/FOX`.
- 48 juegos en una única llamada, 48 lanes, un worker, CPU nativa con 6 hilos, UCF activa y temperatura/delay/own
  predeterminados (`1.0/0/false`).
- `BATTLEFIELD,FINAL_DESTINATION`, 12 juegos en cada celda etapa × puerto del candidato.
- Peso Arena SHA-256: `d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2`.
- Revisiones: melee-llm `ef8ff4ac…`, melee-brute `090e54b…`, slippi-ai `5ada33e…`.

El argv, el entorno y los SHA del backend, selector, runner, scorer y preflight están en `preflight.json`. El log
confirma antes de jugar: `[faynt_backend_override] Faynt eager backend = cpu`. El preflight de capacidad cargó ambos
cerebros/cachés de 48 asientos: 0,444 GiB RSS, 12,93 GiB disponibles y 6 hilos.

## Resultado

- 27 victorias, 21 derrotas, score **0,5625**.
- Margen medio **−0,0417 stocks**; 5 timeouts reglamentarios.
- BF/P1 6–6; BF/P2 6–6; FD/P1 9–3; FD/P2 6–6.
- 842 212 frames en 551,03 s externos; 1 534 frames/s de juego.
- `risk1` intervino 496 veces (0,05889 %): 487 `offstage_inward`, 9 `high_percent_edge`.

`results.jsonl` son las 48 filas crudas; `score.json` es el resumen separado y validado; `selector_metrics.json`
contiene la telemetría causal. Hashes principales:

- results: `2c17a76bc79491fdefa1285b0ca6db63a07b7dad331b4383587e6900eff2892c`
- score: `971e18e48f1cb65a929bc582a174f714fa6cf03d1c679114b0adc2d37fe82b15`
- preflight: `5843f17dcfb08b64f1e4bdb0ca956b22b96718344f54d8d02a534f45d00f454a`
- selector metrics: `17649d39bdaaa6db84a8dda89dfe5a5ad224853c43d3358609ef31329312c980`

## Incidencia preservada

El primer lanzamiento terminó antes de cargar el modelo porque faltaba `PYTHONPATH=.` para importar `farm`; no
produjo `results.jsonl`. Su manifest y log están en `failed_attempt_1/`. El segundo preflight añadió ese entorno,
volvió a congelar los hashes y ejecutó las 48 seeds desde cero.
