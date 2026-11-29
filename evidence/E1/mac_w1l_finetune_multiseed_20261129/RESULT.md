# E1 Mac multiseed: W1-L full finetune frente a BC scratch

Estado: **COMPLETO, EXPLORATORIO, SÓLO TRAIN/VAL**. Completaron las seis
celdas fijadas: seeds 1, 2 y 3 × BC scratch/W1-L full finetune, 2.000 pasos.
No se abrió el holdout; no hubo rerolls ni búsqueda de configuración.

## Respuesta

**La desventaja de inicializar desde W1-L persiste con cuatro veces más pasos y
tres semillas nuevas.** Full finetune tiene mayor NLL que scratch en las seis
combinaciones cabeza×régimen. Los seis IC95 % por replay quedan por encima de
cero. La accuracy es casi idéntica: cambios absolutos entre −0,000544 y
+0,000744, con resultados mixtos según cabeza.

Delta = W1-L full FT menos scratch. Los IC no tratan 72 filas seed×replay como
independientes: primero promedian las tres semillas dentro de cada uno de los 24
replays y luego bootstrappean esos 24 replays (10.000 réplicas, seed 20261129).
`SD seeds` es la desviación estándar muestral de las tres medias emparejadas por
seed. `s1/s2/s3` son deltas medios por replay dentro de cada seed.

### NLL por cabeza y régimen

| Régimen | Cabeza | Scratch | W1-L FT | Δ agregado [IC95 replay] | s1 / s2 / s3 | SD seeds |
|---|---|---:|---:|---:|---:|---:|
| I_full | buttons | 0,262801 | 0,272323 | +0,009522 [+0,008454; +0,010679] | +0,004411 / +0,013500 / +0,010656 | 0,004649 |
| I_full | stick | 1,460176 | 1,466228 | +0,006052 [+0,004237; +0,007898] | -0,000462 / +0,005185 / +0,013435 | 0,006989 |
| I_full | cstick | 0,090881 | 0,093310 | +0,002429 [+0,002033; +0,002835] | +0,001563 / +0,003179 / +0,002545 | 0,000814 |
| I_human | buttons | 0,261996 | 0,271486 | +0,009490 [+0,008407; +0,010645] | +0,004287 / +0,013606 / +0,010576 | 0,004753 |
| I_human | stick | 1,458251 | 1,463484 | +0,005233 [+0,003417; +0,007117] | -0,001270 / +0,004083 / +0,012886 | 0,007148 |
| I_human | cstick | 0,090712 | 0,093069 | +0,002357 [+0,001981; +0,002735] | +0,001464 / +0,003105 / +0,002502 | 0,000830 |

La dirección es consistente en las tres seeds para buttons y C-stick. En stick,
seed 1 favorece mínimamente W1-L, pero seeds 2–3 no; el estimando agregado por
replay sigue siendo adverso y su IC excluye cero. La variación entre semillas no
se oculta ni se convierte en 72 muestras independientes.

### Accuracy por cabeza y régimen

| Régimen | Cabeza | Scratch | W1-L FT | Δ agregado [IC95 replay] | s1 / s2 / s3 | SD seeds |
|---|---|---:|---:|---:|---:|---:|
| I_full | buttons | 0,929839 | 0,929555 | -0,000284 [-0,000617; +0,000057] | -0,000265 / -0,000171 / -0,000418 | 0,000125 |
| I_full | stick | 0,702657 | 0,703189 | +0,000531 [-0,000200; +0,001346] | +0,000833 / +0,001235 / -0,000475 | 0,000894 |
| I_full | cstick | 0,979793 | 0,979250 | -0,000543 [-0,000863; -0,000256] | -0,000573 / -0,000368 / -0,000687 | 0,000162 |
| I_human | buttons | 0,929864 | 0,929680 | -0,000184 [-0,000555; +0,000197] | +0,000066 / -0,000234 / -0,000384 | 0,000229 |
| I_human | stick | 0,703176 | 0,703920 | +0,000744 [+0,000037; +0,001602] | +0,000891 / +0,001546 / -0,000205 | 0,000885 |
| I_human | cstick | 0,979667 | 0,979123 | -0,000544 [-0,000910; -0,000223] | -0,000520 / -0,000332 / -0,000781 | 0,000226 |

Accuracy sólo favorece claramente scratch en C-stick y a W1-L en stick I_human;
los otros tres IC cruzan cero. La conclusión principal se apoya en NLL, tal como
se fijó antes de ejecutar.

## Coste y ejecución

- Train total: 331,469 s; evaluación total: 18,438 s.
- Suma de procesos válidos: 354,711 s (5,91 min); pared: aproximadamente
  6,47 min, incluida la transición entre celdas.
- Rendimiento por celda: ~18.478–18.610 muestras/s globales; ~55 s de train.
- Coste facturable: 0 USD. MPS, cuatro hilos máximo, un proceso, `nice 10`.
- Sin RTX, RunPod o Dolphin. Mac liberado al finalizar y cedido a `entry` para
  una evaluación CPU posterior no solapada.

Un wrapper zsh pasó inicialmente los flags FT como un argumento compuesto;
`argparse` abortó antes de `main`, crear run o entrenar. Se corrigió usando flags
literales con la misma seed fijada. No hubo reroll ni métrica descartada.

## Integridad y reproducción

- Protocolo SHA-256:
  `225ead63bcdd244eff78836877e5ed72ff5c8067543e0a77e18c431e25f39f25`.
- Manifiesto SHA-256:
  `5c8dcd56acd46db99659e7ec9a4b3ad01e0f29cfe16a29f759613dac78ab3bba`.
- Analizador SHA-256:
  `e2c9d49a5e43419c2560bf640d0ed671b1f66ade0ba4c2f5c7fcaeef009246eb`.
- Resultado JSON SHA-256:
  `ffce8f83aa9260e8c2dc296bf25c65737e4f8c4303b0a168c1f7c51f2a0c913e`.
- `result.json` conserva las 288 diferencias replay×cabeza×régimen×métrica,
  las medias por seed y hashes de checkpoint/config/timing/evaluación/CSV de
  cada uno de los seis runs. Los checkpoints pesados permanecen en el Mac.

Reproducción del agregado tras copiar los runs:

```powershell
python -X utf8 evidence/E1/mac_w1l_finetune_multiseed_20261129/analyze.py `
  --runs-root <multiseed_runs-copiados-del-Mac> `
  --out evidence/E1/mac_w1l_finetune_multiseed_20261129/result.json
```
