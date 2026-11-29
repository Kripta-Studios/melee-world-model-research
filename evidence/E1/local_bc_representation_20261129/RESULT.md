# E1: resultado local BC frente a representaciones W0-S/W1-L

Estado: **COMPLETO, EXPLORATORIO, SÓLO TRAIN/VAL**. Las tres celdas fijadas
terminaron entrenamiento y evaluación. No se abrió ni leyó el test independiente.

## Resultado

La comparación usa exactamente `pilot.e1.models.BCModel` en los tres brazos. Los
encoders congelados proceden de nuestros modelos autosupervisados
`pilot.e1.models.W0S` y `pilot.e1.models.W1L`. Cada celda entrenó 500 pasos sobre
las mismas primeras 128 partidas train y se evaluó en las mismas 24 partidas val.

Delta = candidato menos `bc_e2e`. Para NLL, negativo favorece al candidato; para
accuracy, positivo lo favorece. Los intervalos son bootstrap IC95 % emparejados
por partida, 10.000 réplicas, seed 20261129.

| Régimen | Campo | Candidato | NLL base | NLL cand. | Δ NLL [IC95 %] | Δ accuracy |
|---|---|---|---:|---:|---:|---:|
| I_full | buttons | W0-S | 0,288538 | 0,296658 | +0,008120 [+0,005918; +0,010326] | -0,004897 |
| I_full | stick | W0-S | 1,741880 | 1,769874 | +0,027993 [+0,022408; +0,033533] | +0,015681 |
| I_full | cstick | W0-S | 0,109925 | 0,114645 | +0,004720 [+0,003546; +0,005864] | -0,002019 |
| I_human | buttons | W0-S | 0,286843 | 0,296085 | +0,009241 [+0,007040; +0,011417] | -0,004751 |
| I_human | stick | W0-S | 1,739228 | 1,769387 | +0,030159 [+0,024814; +0,035395] | +0,015247 |
| I_human | cstick | W0-S | 0,109824 | 0,114538 | +0,004714 [+0,003552; +0,005842] | -0,002134 |
| I_full | buttons | W1-L | 0,288538 | 0,335332 | +0,046794 [+0,044196; +0,049334] | -0,007887 |
| I_full | stick | W1-L | 1,741880 | 1,853453 | +0,111573 [+0,103193; +0,119473] | -0,030144 |
| I_full | cstick | W1-L | 0,109925 | 0,132442 | +0,022517 [+0,020407; +0,024765] | -0,004885 |
| I_human | buttons | W1-L | 0,286843 | 0,335770 | +0,048926 [+0,046328; +0,051539] | -0,008036 |
| I_human | stick | W1-L | 1,739228 | 1,855065 | +0,115837 [+0,107110; +0,123861] | -0,032509 |
| I_human | cstick | W1-L | 0,109824 | 0,132589 | +0,022765 [+0,020591; +0,025006] | -0,004816 |

La expectativa registrada no se cumple: W0-S empeora NLL en los seis contrastes,
aunque mejora la accuracy del stick. W1-L empeora NLL y accuracy en los seis
contrastes. Por tanto no hay una mejora general de BC en esta alícuota. Esto refuta
una ventaja amplia en esta única seed/alícuota, pero no decide G1-jepa ni sustituye
la campaña multiseed sellada.

## Coste medido

| Celda | train | evaluación | total proceso | muestras/s train | pico VRAM |
|---|---:|---:|---:|---:|---:|
| `bc_e2e` | 131,236 s | 56,842 s | 206,516 s | 1.950,69 | 283,56 MiB |
| `bc_on_w0s` | 76,950 s | 43,986 s | 142,110 s | 3.326,82 | 85,02 MiB |
| `bc_on_w1l` | 142,054 s | 55,854 s | 227,270 s | 1.802,13 | 85,02 MiB |

Suma de las tres celdas válidas: 575,897 s (9,60 min). Coste facturable: 0 USD.
Se usaron dos hilos, afinidad Windows 0--1, prioridad `BelowNormal`, datos en CPU
y límite CUDA 45 %. No hubo OOM, NaN ni throttle activo; Dolphin no se ejecutó.

Una primera celda de control se excluyó antes del agregado al comprobar en su
`config.json` que había heredado `freeze_encoder=true` con `init_encoder=none`:
era un encoder aleatorio congelado, no el BC end-to-end fijado. Se conserva como
`e1_local_bc_e2e_s0_20261129-015829`, no aparece en `result.json` y consumió
292,182 s adicionales. El incidente y su corrección se reportaron inmediatamente.

## Integridad y reproducción

- Protocolo previo: `PROTOCOL.md`, SHA-256
  `e0d0a6e6eabbf8125054a91f24d36d7269504fe93f7158643a9286928ca3c8eb`.
- Manifiesto de lanzamiento: `launch_manifest.json`, SHA-256
  `7b3a085a209e8a2d5866813483ec4d108ae82aa546940551641b440775af2d0c`.
- Resultado completo: `result.json`, SHA-256
  `b6d2b974a1282c4050b317c38810d0fa5c2e91b7d8d940f1c44caaec49b93c88`.
- Analizador: `analyze.py`, SHA-256
  `6db64da49e4423a6f7a6b6c75a69c4f1b63f632a2e4d705fc158289ba9d78d1c`.
- Una segunda ejecución del analizador produjo exactamente el mismo SHA-256.
- Los hashes de checkpoints, configs, métricas y timings de cada run están dentro
  de `result.json`; los checkpoints pesados permanecen fuera del repositorio.

Reproducción del agregado:

```powershell
python -X utf8 evidence/E1/local_bc_representation_20261129/analyze.py `
  --runs-root D:/melee-data/e1_bc_representation_20261129 `
  --out evidence/E1/local_bc_representation_20261129/result.json
```
