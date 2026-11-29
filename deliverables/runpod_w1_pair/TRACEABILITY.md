# Trazabilidad de curvas W1-L con y sin acciones

Este cierre no modifica el asset publicado ni reabre test/holdout. `training_curves.json` conserva los
49 promedios de entrenamiento y 10 validaciones periódicas de cada brazo. Añade como undécimo punto
de validación el paso seleccionado 4.883 leído de los metadatos del checkpoint, porque esa última
línea quedó en el buffer al detener simétricamente la evaluación exhaustiva posterior al checkpoint.

## Verificación independiente con datos del repositorio

Desde la raíz:

```powershell
python -X utf8 -c "import json; p=json.load(open('deliverables/runpod_w1_pair/training_curves.json')); [(lambda v,c: (_ for _ in ()).throw(AssertionError(a)) if min(v,key=lambda x:x['val_loss'])['val_loss'] != c['checkpoint_val_loss'] else None)(p['arms'][a]['validation'],p['checkpoint_selection_checks'][a]) for a in ('actions','zero_actions')]; print('PASS')"
```

El chequeo debe imprimir `PASS`. Los hashes de checkpoint deben coincidir con el `manifest.json` del
asset `w1-action-ablation-20261129.zip`:

- actions: `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491`
- zero-actions: `30425864016be93702a4dab4452ccab28e359383c67454a8cfd31a00885c76e8`

`training_curves.csv` es la misma información en formato largo y `training_curves.svg` se genera
exclusivamente de esos puntos. Sus SHA-256 son, respectivamente,
`5a751a93897df91fece0493d1a7b722cf1e643cc19f864f36a6896e0da717c80` y
`6e11ab2917c5c4d0da1ead95d82e12857d5ec33c81df6ab020d907d72b522476`.

## Recálculo desde artefactos privados autorizados

No es necesario para auditar lo publicado. Si el operador conserva los dos `train_log.jsonl`, los dos
`ckpt.pt`, la caché train/val y `fixed_panel.json`, puede regenerar todo sin entrenar con:

```powershell
python deliverables/runpod_w1_pair/export_traceability.py `
  --actions-log <actions-run>/train_log.jsonl `
  --zero-log <zero-actions-run>/train_log.jsonl `
  --actions-checkpoint <actions-run>/ckpt.pt `
  --zero-checkpoint <zero-actions-run>/ckpt.pt `
  --cache-index <train-val-cache>/index.json `
  --fixed-panel deliverables/runpod_w1_pair/fixed_panel.json `
  --preexisting-result research/w1_representation/result.json `
  --output deliverables/runpod_w1_pair
```

El exportador falla si el checkpoint elegido no es el mínimo de los puntos de validación disponibles
o si la selección del panel no coincide con `fixed_panel.json`. Ninguna ruta de entrada se copia a las
salidas.

## Panel observable pseudónimo

`panel_ids.json` publica 512 IDs: 8 partidas × 32 anclas × 2 perspectivas. No publica SHA-1 de partida
ni offsets. Cada ID son los primeros 20 hexadecimales de:

```text
SHA256("e1-w1-pair-panel-v1" || NUL || game_sha1 || ":" || frame_offset || ":" || perspective)
```

La lista está ligada a la selección privada mediante
`raw_selection_sha256=21958116fd9d3e3f9e388ef234b099c416078dc6f2486bc41d165ecd75697c92`,
idéntico al de `fixed_panel.json`. El SHA-256 de `panel_ids.json` es
`d25e26d0e0e09ad2c04204babf10e68fbcd200c6c8211fda1cf4aa59ad0bc2f0`.

## Comparación exploratoria con E1 anterior

`research/w1_representation/result.json` registra para `profile_4090_w1l_prereg_base_s0` una pérdida
de validación 5,9739235938 en el mejor paso 1.800. Los nuevos valores quedan +0,1855168641 (acciones)
y +0,2255344987 (acciones cero) por encima. Esta comparación es sólo contextual: cambian semilla,
presupuesto de pasos, extensión del dataset y entorno de ejecución. No es un contraste emparejado,
no sustituye la comparación interna seed-1 y no abre ni modifica ningún gate E1. El resultado previo
de no-colapso (`H` y `Z` clasificados `OK`) sigue siendo el objetivo geométrico preexistente; estas
curvas miden el objetivo de entrenamiento/validación, no utilidad de juego.
