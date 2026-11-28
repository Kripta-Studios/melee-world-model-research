# Backend Faynt local para Mac CPU/MPS

Estado: **habilitado como override local y validado para evaluación autónoma por CPU**. No se cambió ningún archivo
de los checkouts upstream. El hook sólo se activa si existe `FARM_FAYNT_DEVICE=cpu|mps`; sin esa variable, Faynt
conserva su ruta CUDA original.

## Qué se implementó

- `ops/mac/faynt_backend_override.py`: sustituye localmente la carga `.cuda()` y el `EagerStep` CUDA por un paso
  parametrizado por dispositivo. Conserva el caché batched, el orden y formato de los packs, y expone los últimos
  logits/labels para sondas. CPU usa `FARM_FAYNT_THREADS` (6 por defecto).
- `ops/mac/faynt_backend_override.pth` e `install_faynt_override.sh`: instalación reversible en el venv local.
- `ops/mac/faynt_parity_probe.py`: fixture teacher-forced fijo, sin RNG, para comparar CPU/MPS/CUDA.

Ejemplo en el Mac:

```sh
FARM_FAYNT_DEVICE=cpu FARM_FAYNT_THREADS=6 \
FARM_FAYNT_WEIGHTS="$PWD/vendor/Faynt-Tournament/weights" \
MELEE_SIM="$HOME/codex/melee-world-model-arm64-probe/melee-brute" \
MSL_DATA_DIR="$HOME/codex/melee-world-model-arm64-probe/msl-data/raw" \
.venv/bin/python -m train.farm.run \
  faynt:10M-Arena/FOX faynt:10M-Arena/FOX --games 4 --lanes 4 --no-graph
```

## Paridad antes de la afirmación

Peso Arena: SHA-256 `d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2`.
La sonda usa 4×8 entradas no neutrales y labels siguientes fijos. CPU Mac frente a MPS dio máximo absoluto
`1.22e-4` en logits de botones, `4.20e-5` en stick y `2.98e-8` en packs. CPU Mac frente a CUDA WSL dio
`1.53e-4`, `3.91e-5` y `5.96e-8`, respectivamente. Todos pasan `allclose(rtol=1e-3, atol=1e-3)`.

Después de esa sonda se completaron partidas reales, sin timeout:

- CPU, 1 lane: 14 381 frames, 398 frames/s de juego, 38.03 s externos.
- CPU, 4 lanes batched: 4 partidas, 57 175 frames, 1 083 frames/s, 55.19 s externos.
- WSL/CUDA, mismo matchup/seed a 1 lane: 11 373 frames, 32 frames/s, 387.18 s externos.

Los resultados crudos están en los tres `faynt_game_*.jsonl`; métricas y revisiones fijadas están en
`faynt_backend_result.json`.

## Límites

- No se fuerza ni se compara RNG entre dispositivos. Por ello las trayectorias, resultados y longitudes de partida
  no tienen por qué coincidir aun con la misma semilla; la equivalencia demostrada es numérica sobre entradas y labels
  fijos, además de integración mediante partidas completas.
- El WSL tenía otro proceso GPU durante el benchmark. El 12.44× observado a favor del Mac CPU es una medida
  end-to-end real de ese estado, no una estimación limpia del máximo de la RTX.
- MPS es funcional en la sonda fija, pero el forward corto costó 0.663 s frente a 0.00903 s en CPU (≈73×). No se
  gastó una partida completa en MPS: para esta granja se recomienda CPU nativa con 6 hilos.
