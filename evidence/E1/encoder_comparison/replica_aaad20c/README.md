# Réplica inmutable de comparaciones de encoder

Snapshot: `D:/melee-data/encoder_replica/aaad20c30723230b7ff73cfff5e19d9b3266f72c897b96a95a09040f1be7a2e8`.
Agregado SHA-256: `aaad20c30723230b7ff73cfff5e19d9b3266f72c897b96a95a09040f1be7a2e8`.
Los 12 runs registran `code_sha256_16=6f3ec61d96e3d8bb`; todos completaron 300 pasos con stride 4 y batch 128.

Ventana experimental: los procesos cargaron solo `D:/melee-data/cache/e1_smoke`, cuyo índice contiene 20
partidas train, 6 val, 0 test y `contains_test=false`. El sidecar de items está alineado a esas mismas filas.

Comandos de agregado, ejecutados desde el snapshot, con las rutas de cada grupo ordenadas s0, s1, s2:

```text
python -X utf8 pilot/e1/encoder_comparison.py --base-runs <q_base_s0> <q_base_s1> <q_base_s2> --alt-runs <q_alt_s0> <q_alt_s1> <q_alt_s2> --cache D:/melee-data/cache/e1_smoke --projectiles D:/melee-data/cache/e1_smoke_items/projectiles.npy --out-dir replica_results/q

python -X utf8 pilot/e1/w0_direct_comparison.py --base-runs <w0_base_s0> <w0_base_s1> <w0_base_s2> --alt-runs <w0_alt_s0> <w0_alt_s1> <w0_alt_s2> --cache D:/melee-data/cache/e1_smoke --projectiles D:/melee-data/cache/e1_smoke_items/projectiles.npy --out-dir replica_results/w0_direct
```

`q/manifest.json` y `w0_direct/manifest.json` incluyen SHA-256 de `config.json`, `metrics_per_game.csv`,
`timing.json` y `ckpt.pt` para cada uno de sus seis inputs. `snapshot_manifest.json` contiene los 218 hashes del
código y metadatos copiados.

Verificación adicional: para q y W0-direct, los 12 estados `model` de `ckpt.pt` de la réplica son exactamente
iguales tensor a tensor a los preliminares emparejados; los 12 `metrics_per_game.csv` son iguales byte a byte.
La réplica confirma que la variación anterior de hashes globales procedía de archivos concurrentes no semánticos
para estos runs, no de los pesos o logits resultantes.
