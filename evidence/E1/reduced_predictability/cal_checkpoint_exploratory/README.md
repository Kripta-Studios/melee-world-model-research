# Evaluación exploratoria local de checkpoints CAL (seed 0)

Estado: **exploratorio, no confirmatorio**. Se evaluaron únicamente 24 partidas de `val` de la caché
`e1_v1_trval`; la caché contiene `train/val`, pero ninguna fila de `train` entró en las métricas y no se abrió
test/holdout. La selección de partidas, las 256 anclas comunes por partida y las métricas quedaron fijadas en
`CAL_CHECKPOINT_EXPLORATORY_PROTOCOL.md` antes de copiar checkpoints o leer métricas.

Los seis checkpoints remotos de seed 0 y 2.000 pasos pasaron carga estricta. Sus listas `train_games` y
`val_games` coinciden, en contenido y orden, con `index.json`; sus 18 artefactos (`ckpt.pt`, `config.json`,
`timing.json`) están inventariados con tamaño y SHA-256 en `input_manifest.json`.

## Resultado

`delta = prereg16_items - prereg_base`; para NLL y error, un delta positivo favorece al baseline. Cada valor
promedia primero los horizontes dentro de partida y después da igual peso a las 24 partidas. Los IC son bootstrap
descriptivos por partida, 10.000 réplicas, seed 20261121. Un único generador NumPy se consume en orden lexicográfico
de `(family, metric, variant)`, tal como registra `result.json`.

| Familia / variante | Métrica | Base | Prereg16+items | Delta [IC95%] |
|---|---:|---:|---:|---:|
| q / I_full, h7+h13 | NLL mando completo | 3.70006 | 3.71452 | +0.01446 [+0.00732, +0.02077] |
| W0-S-AR / oracle_u, h4+h8 | Error acción evento | 0.22516 | 0.22950 | +0.00435 [-0.00244, +0.01071] |
| W0-S-AR / oracle_u, h4+h8 | NLL acción evento | 0.94102 | 0.96594 | +0.02491 [-0.00799, +0.05729] |
| W0-S-AR / present_q mix K=8, h4+h8 | Error acción evento | 0.41298 | 0.41449 | +0.00151 [-0.00419, +0.00676] |
| W0-S-AR / present_q mix K=8, h4+h8 | NLL acción evento | 1.75327 | 1.75603 | +0.00276 [-0.02337, +0.02628] |
| W1-L / oracle_u, h4+h8 | Error acción evento | 0.84892 | 0.86332 | +0.01440 [+0.00726, +0.02171] |
| W1-L / oracle_u, h4+h8 | NLL acción evento | 3.57078 | 3.59734 | +0.02656 [-0.00138, +0.05465] |

Con esta única seed, q y el error de acción de W1 muestran un desplazamiento descriptivo adverso para
`prereg16_items` cuyo IC por partidas no cruza cero. Los contrastes W0, `present_q` y NLL de W1 son inciertos.
Esto no autoriza p-valores, corrección Holm, selección de arquitectura ni afirmaciones de superioridad: falta la
variación entre seeds de la campaña sellada.

`present_q` usa q de la misma arquitectura y seed, K=8, RNG 20261121 y la media de probabilidades de las ocho
trayectorias; se evaluaron las dos perspectivas y ambos puertos. OTHER se mantuvo como clase explícita. Las celdas
con cero eventos se excluyen; todos los pares incluidos tenían el mismo `n` base/alternativa.

## Coste y rendimiento local

- Tiempo total final: 246.850 s; `present_q`: 214.307 s.
- Pico asignado CUDA: 134.62 MiB; pico RSS: 1,700.95 MiB; Torch 2.10.0+cu128; 2 hilos CPU.
- Coste facturable de esta inferencia local: 0 USD. No hubo entrenamiento, escritura remota ni subida de datos.

## Integridad y reproducción

- `result.json`: SHA-256 `efe015aaf824f533ae3e05615a88805666693a459915c939a8adc2618f576104`.
- `metrics_per_game.csv`: 672 filas, SHA-256 `5b0babf8731d04b4989734036cb3e4c363ad19c418a59d9b5257705ba32ff833`.
- `paired_deltas.csv`: 336 filas, SHA-256 `f9812c9a6aa3ae9e16bffea0e112461158b6581d6128937ef6689b66d1c458e5`.
- Los CSV de evidencia usan únicamente `sha1[:10]`; los 336 grupos tienen brazos completos y `n` idéntico.
- Los 18/18 hashes de entrada se recalcularon y coinciden con `input_manifest.json`.

Comando reproducible:

```powershell
py -3.14 -X utf8 pilot/e1/cal_checkpoint_eval.py `
  --artifacts D:/melee-data/runpod_cal_checkpoint `
  --cache D:/melee-data/cache/e1_v1_trval `
  --projectiles D:/melee-data/cache/e1_v1_trval_items/projectiles.npy `
  --out D:/melee-data/runpod_cal_checkpoint/evaluation `
  --evidence-dir evidence/E1/reduced_predictability/cal_checkpoint_exploratory `
  --device cuda --batch 512 --threads 2 --deadline-seconds 1800
```
