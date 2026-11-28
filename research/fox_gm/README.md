# Cordura Faynt Fox frente a Phillip gm

Ejecución local en la granja del simulador, WSL2, 24 de noviembre de 2026. No usa Dolphin ni evalúa el
predictor del presente: comprueba que la ruta Faynt Fox frente al rival de referencia `gm` puede jugar partidas
completas.

## Comando y configuración

```text
python -m farm.run faynt:10M-Arena/FOX phillip:gm/FOX \
  --games 64 --lanes 64 --seed 10000 \
  --out /home/alvaro/melee-data/r4/sanity_e29_nospin
```

- melee-llm: `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`
- `FARM_PHILLIP_THREADS=16`, solo para `gm`.
- `FARM_PHILLIP_NO_SPINNING=1`: ONNX Runtime 1.32.0, CPUExecutionProvider,
  `session.intra_op.allow_spinning=0`.
- Simulación local, UCF activado y las seis fases legales de la granja.

El cambio de hilos fue necesario porque la validación de la conversión ONNX por lotes difería hasta 7,153e-6
con 4 hilos y exige igualdad bit a bit. Con 16 hilos pasó la paridad original. El microbenchmark B=64 dio
0,094634 s/paso con busy-wait y 0,076788 s/paso sin él; ambas sesiones produjeron salidas idénticas y se conservó
la paridad upstream a B=8.

## Verificación del resultado

- 64 filas y semillas exactamente 10000–10063.
- Puertos equilibrados: 32 partidas en cada puerto.
- 64/64 `status` implícito correcto: ninguna terminó por timeout; todas marcan `sim=true`.
- Faynt ganó 64/64, con margen medio de +3,796875 stocks.
- 264.897 frames en 6,0 min de pared; la carga de modelos tardó 7 s.

Distribución de escenarios: Battlefield 12, Final Destination 12, Dream Land 10, Fountain of Dreams 10,
Pokémon Stadium 10 y Yoshi's Story 10.

## SHA-256

| Artefacto | SHA-256 |
|---|---|
| [`results.jsonl`](results.jsonl) | `88ec9885279e58ade3fa59b7547cbd1bc4442887f9c1fa2980b4f1581cd3acb7` |
| `gm.onnx` original | `dd4112b3e1fe83aa56a7c74ae365e35d21401f87d7bc78a17ff1fcc105c57b66` |
| `gm.onnx` convertido por lotes | `f5b36b76fd837d5e5edfa116c052b8f47d560cb3ead701319eb082e302dc65ff` |
| `ops/wsl/farm_batched_override.py` | `2eedab721bfe1c792cc990d747ca0c459f28590e48d6e72b639c2727c66dd5ce` |
| `ops/wsl/bench_gm_ort.py` | `a50638e94e3c3daac182e84061eb02f6ec73f54e230ae40326828aefda6abdb7` |

