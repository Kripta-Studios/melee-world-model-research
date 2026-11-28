# Predictor causal Fox de desplazamiento a un frame

Artefacto privado para el piloto Yoshi `delay=1,own=1` contra el rival Fox. No usa la reserva/test.

## Contrato temporal y unidades

Observado el estado post-frame `F`, estima `(x[F+1]-x[F], y[F+1]-y[F])` en unidades de coordenadas
del mundo de Melee por frame. Sólo usa historia hasta `F` del propio Fox: dos desplazamientos pasados,
`facing`, `airborne`, stick principal y acción. No usa ningún campo de Yoshi; por tanto ambos brazos pueden
recibir exactamente el mismo `own=1`. En los dos primeros frames de una partida y tras un salto de posición
mayor de 20 unidades devuelve cero.

En `FayntBrain.decide`, después de construir `game`:

```python
from fox_displacement import FoxDisplacementPredictor

model = FoxDisplacementPredictor("research/fox_displacement/fox_dxdy_1f.npz")
# al iniciar/reiniciar el carril:
model.reset(lane)
# en cada observación F:
dx, dy = model.predict_game_player(game.p1, stream_id=lane)
game = game._replace(p1=game.p1._replace(x=game.p1.x + dx, y=game.p1.y + dy))
```

Sólo se sustituyen `p1.x/y`. Acción, mando, estado, facing, percent y todo `p0` permanecen observados en `F`.

## Entrenamiento reproducible en CPU

```powershell
python -X utf8 pilot/train_fox_displacement.py `
  --cache D:/melee-data/cache/e1_v1_trval `
  --out research/fox_displacement/fox_dxdy_1f.npz `
  --report research/fox_displacement/report.json `
  --stride 8
```

La caché es Fox-Fox. El script exige `contains_test=false`, sólo admite juegos etiquetados `train`/`val`,
ajusta normalización, ridge y sesgos por acción exclusivamente con `train`, y sólo después informa métricas
en `val`. El índice de procedencia tiene SHA-256
`9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6`.

Pesos finales: SHA-256 `9ef01961d26030402de2ab28f6946bedae3867b872573d36ff55fb2bfb6e8f5b`.
Las cifras exactas y la procedencia legible por máquina están en [`report.json`](report.json).

### Alcance de la métrica original y diagnóstico integral

Las métricas de `report.json` son **condicionales**: excluyen anclas si los stocks no permanecen constantes
entre `f-2` y `f+1`, si un desplazamiento histórico supera 20 unidades o si el target futuro supera 20 unidades.
Ese filtro resulta útil para medir dinámica local, pero consulta `f+1` y no representa todo el flujo desplegado.

`causal_unfiltered_val.json` evalúa los mismos pesos congelados sin reajuste y sin filtrar por información
futura. Su reset sólo depende del salto ya observado hasta `f`. Incluye RMSE del predictor, persistencia del
último desplazamiento y cero, además del número de anclas que excluía la métrica condicional. Se reproduce con:

```powershell
python -X utf8 pilot/eval_fox_displacement_causal.py `
  --cache D:/melee-data/cache/e1_v1_trval `
  --weights research/fox_displacement/fox_dxdy_1f.npz `
  --out research/fox_displacement/causal_unfiltered_val.json
```
