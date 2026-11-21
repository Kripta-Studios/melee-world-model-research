# Endpoint del estudio reducido

`pilot/e1/reduced_endpoint.py` consume únicamente `config.json` y
`metrics_per_game.csv` de validación. No abre la caché, checkpoints ni datos de
test. La ejecución real exige el sello vigente y falla cerrada si se intenta
cambiar las 10 000 réplicas bootstrap o las 100 000 permutaciones registradas.

## Manifiesto de runs

El input es JSON con `schema="E1-reduced-endpoint-run-manifest-v1"` y `runs`.
Debe enumerar, sin globs, el producto cartesiano exacto de tres hipótesis, dos
arquitecturas y cinco seeds (30 entradas):

```json
{
  "schema": "E1-reduced-endpoint-run-manifest-v1",
  "runs": [
    {
      "hypothesis": "H_q",
      "architecture": "prereg_base",
      "seed": 0,
      "label": "label_exacta_del_config",
      "run_dir": "D:/runs/directorio_exacto"
    }
  ]
}
```

Las hipótesis permitidas son `H_q`, `H_w0` y `H_w1`; las arquitecturas son
`prereg_base` y `prereg16_items`. Cada entrada se valida contra `label`, `arm`,
`seed`, `enc_kind`, `projectiles` y `val_games` del config. Los identificadores
`sha1[:10]` embebidos en `subset` deben resolver de forma única entre las 333
partidas de val.

## Normalización e inferencia

- `H_q`: modelo `<label>@I_full`, familia `q`, subset `all`; suma NLL de
  `buttons`, `stick` y `cstick` con soporte idéntico en h7 y h13.
- `H_w0`/`H_w1`: modelo `<label>@I_full_oracle_u`, familia `dyn`, campo
  `action`, subset `event`; usa `1-acc` en h4 y h8, conservando OTHER/UNK en la
  métrica que produjo el recorder.
- Una celda juego×seed×horizonte sin eventos se excluye solo si ambos brazos
  tienen `n=0`. Si el soporte válido difiere, el endpoint aborta. El resumen
  publica los recuentos válidos y excluidos.
- Se promedian horizontes disponibles dentro de juego×seed, luego los cinco
  deltas pareados por seed dentro de juego y finalmente las partidas con peso
  igual. El bootstrap agrupa por partida; la sensibilidad jerárquica remuestrea
  partidas y seeds. La permutación de signo opera sobre el delta medio por
  partida.
- Las tres primarias forman una única familia Holm. `prereg16_items` solo se
  declara superior si el delta es negativo, el IC95 no ajustado excluye cero y
  `p_Holm < .05`; cualquier otro caso es inconcluso, nunca equivalencia.

## Ejecución

```text
$PY pilot/e1/reduced_endpoint.py \
  --run-manifest D:/runs/reduced_endpoint_runs.json \
  --contract evidence/E1/reduced_predictability/contract.json \
  --seal evidence/E1/reduced_predictability/seal.json \
  --out-dir D:/runs/reduced_endpoint_result
```

El directorio de salida contiene `primary_cells.csv`,
`seed_game_deltas.csv`, `game_deltas.csv`, `summary.json`, `REPORT.md` y
`artifacts.json`. Este último registra SHA-256 del contrato, sello, manifiesto,
script, cada config y cada CSV nativo, además de todos los outputs salvo su
propio archivo. Solo conserva el basename público de cada run, no rutas locales.

`--allow-unsealed-synthetic` existe exclusivamente para fixtures sintéticos y
marca el resultado como `SYNTHETIC`; no autoriza una campaña real.
