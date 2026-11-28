# Evaluador focal y reanudable de E1 (T-11)

Implementa el diseño de `ruta_sota/07_EVALUADOR_Y_PRESUPUESTO.md` §3 y §4. Informe, desviaciones y resultados
medidos: `ruta_sota/anexos/T11_evaluador_focal.md`.

## Piezas

| Fichero | Qué hace |
|---|---|
| `focal_common.py` | Hashes canónicos, escritura atómica, `.npz` deterministas, guarda anti-test, regla de anclas, V_a/V_b y semillas por unidad |
| `focal_metrics.py` | Registro de **métricas** (funciones puras por unidad) y **reductores** (filas por ancla → registros por partida). Métricas actuales: `q_ctrl`, `w0s_ar`, `w0s_present_q`, `w1l`, `w0s_direct` y `table_rc` |
| `focal_plan.py` | Construye y escribe el plan sellado (`plan.json` + `anchors.npz`); presets `legacy_exploratory` y `val_base` |
| `focal_eval.py` | Ejecuta las unidades pendientes y se puede reanudar. Se niega a correr si algo no coincide con el plan |
| `focal_aggregate.py` | CPU. Exige el 100 % de las unidades; calcula medias por partida, bootstrap, V_a/V_b, riesgo y cobertura, y la reproducción del exploratorio |
| `focal_repro_check.py` | Compara la reproducción con `evidence/E1/reduced_predictability/cal_checkpoint_exploratory/` (solo la lee) |

## Uso

Las salidas van siempre fuera de `evidence/`, en `D:/melee-data/e1_runs_dev/focal_*`.

```powershell
$PY = "C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\ebook-to-audio\.venv\Scripts\python.exe"
$env:E0_DATA = "D:/melee-data"
& $PY -X utf8 pilot/e1/focal_plan.py --preset val_base --out D:/melee-data/e1_runs_dev/focal_val
# imprime plan_sha256; ese hash es el sello y se apunta fuera del directorio del plan
& $PY -X utf8 pilot/e1/focal_eval.py --root D:/melee-data/e1_runs_dev/focal_val --plan-sha256 <sha>
& $PY -X utf8 pilot/e1/focal_aggregate.py --root D:/melee-data/e1_runs_dev/focal_val --plan-sha256 <sha>
```

Códigos de salida de `focal_eval.py`:

- `0`: todas las unidades del plan están terminadas.
- `3`: ejecución parcial, por plazo global, por plazo de unidad o por `--max-units`. Basta con relanzar el mismo comando.
- `4`: alguna evaluación falló dos veces seguidas, con el mismo reintento idéntico, por OOM, NaN o fallo de carga.

`focal_aggregate.py` sale con `2` si falta alguna unidad. En ese caso no escribe `aggregate/`.

## Artefactos

```
<root>/plan.json, plan.sha256, anchors.npz
<root>/ledger.jsonl                                 # append-only, una fila por evento
<root>/tables/hNN_pP.npz|.json                       # tabla E0c ajustada en train, reutilizable
<root>/units/<eval>__<sha12 de los ckpt>/<sha1[:10]>_bNNN.npz|.json
<root>/aggregate/{per_game.csv, summary.json, comparisons.json, legacy_*, manifest.json}
```

`aggregate/` es determinista byte a byte. Los tiempos están en los `.json` de unidad y en `ledger.jsonl`, nunca en `aggregate/`. `focal_eval.timing_summary` los suma por evaluación.

## Métricas q_route integradas

`focal_metrics_qroute.py` registra tres bloques y entra en la huella sellada del código:

- `q_act_rc`: q-act por `(f, port, h)`, con OTHER conservada, NLL, confianza, acierto y evento;
- `q_seq_chain`: NLL acumulada y media por paso de la cadena real a h ∈ {7, 13, 19};
- `direct_qseqK`: acción del rival del predictor directo como media de probabilidades sobre K cadenas coherentes
  de q-seq, con RNG derivado de la unidad y del puerto.

Los bloques de riesgo comparten `anchor_set` con `table_rc`. El plan declara cada pareja en
`aggregate.q_route`, por ejemplo:

```json
{"q_route": [{"id": "q_s0", "model": "qact_s0", "table": "table", "horizons": [7, 13, 19]}]}
```

La agregación escribe `q_route_analysis.json`: τ en V_a, Δcobertura/Δriesgo en V_b, (ii-b) contra el back-off,
AURC, ECE10 y la sensibilidad sin partidas exploratorias. Una diferencia en `(gi, f, port, h)` detiene el análisis.

## Cómo registrar una métrica nueva

Una métrica es una función **pura** `fn(ctx) -> dict[str, np.ndarray]`:

- Devuelve arrays 1-D de igual longitud. El formato es largo: una fila por (ancla, puerto o ranura, horizonte).
- Las columnas `f` y `h` son obligatorias. El evaluador añade `gi`, el índice de la partida.
- Todo acceso a datos pasa por `ctx.rows(f, lo, hi)`, `ctx.row(f, k)`, `ctx.stage(f)` y `ctx.event(f, p, h)`. Esos métodos lanzan `LeakError` si la ventana sale de la partida o pasa del `h_max` del plan.
- La aleatoriedad sale de `ctx.gen(*etiquetas)`: un `torch.Generator` en el dispositivo del modelo, sembrado solo con la unidad. Así no depende del orden de proceso.
- Una NaN o un infinito en una columna float detiene la evaluación. Para «sin valor» se usa un centinela, por ejemplo `conf = -1`.

Reductores disponibles:

- `ctrl`: NLL del mando por componente.
- `action`: usa `correct`, `nll` y `event`, y `slot` si existe. Da error y NLL de acción en `all`, en `event` y por papel.
- `rc`: usa `conf`, `correct` y `eligible`. Da conteos de riesgo y cobertura por umbral de la rejilla τ de 06 §3.3.
- `table_extra`: error del back-off de la tabla en la zona comprometida y en la de decisión.

Un reductor propio se registra con `@register_reducer("nombre")` y devuelve registros `kind="mean"` (con `mean_record`) o `kind="rc"`.

Ejemplo: q-act con el reductor de riesgo y cobertura. Es orientativo: las firmas reales de la cabeza las documenta el otro agente en `pilot/e1/Q_ROUTE.md`.

```python
# pilot/e1/focal_metrics_qroute.py  (fichero nuevo; se importa antes de construir el plan)
import numpy as np, torch, torch.nn.functional as Fn
import data as DT, e1common as E
import focal_metrics as FM

@FM.register("q_act", version="1", roles=("model",), reducers=("rc", "action"),
             lookahead=lambda p: max(p.get("horizons", (7, 13, 19))))
@torch.no_grad()
def q_act(ctx):
    q = ctx.models["model"]
    regime = ctx.params.get("regime", "I_full")
    cols = {k: [] for k in ("f", "port", "h", "conf", "correct", "eligible", "nll", "event")}
    for port in (0, 1):                                   # puerto del rival predicho; yo = 1 - port
        sp = torch.full((len(ctx.f),), 1 - port, dtype=torch.long)
        win = DT.persp(ctx.rows(ctx.f, -(q.hist - 1), 1), sp).to(ctx.device)
        out = q.forward_route(DT.apply_regime(win, regime), ctx.stage(ctx.f).to(ctx.device),
                              regime == "I_human")        # firma según Q_ROUTE.md
        for j, h in enumerate(ctx.params.get("horizons", (7, 13, 19))):
            logits = out["act"][:, j].float()
            y = DT.q_act_target(DT.persp(ctx.row(ctx.f, h), sp).to(ctx.device), ctx.V, slot=1)
            p = Fn.softmax(logits, -1)
            cols["f"].append(ctx.f); cols["h"].append(np.full(len(ctx.f), h, np.int16))
            cols["port"].append(np.full(len(ctx.f), port, np.int8))
            cols["conf"].append(p.max(-1).values.cpu().numpy().astype(np.float64))
            cols["correct"].append((p.argmax(-1) == y).cpu().numpy().astype(np.uint8))
            cols["eligible"].append(np.ones(len(ctx.f), np.uint8))   # OTHER se conserva como clase (06 ii-a)
            cols["nll"].append(Fn.cross_entropy(logits, y, reduction="none").cpu().numpy().astype(np.float32))
            cols["event"].append(ctx.event(ctx.f, port, h).astype(np.uint8))
    return {k: np.concatenate(v) for k, v in cols.items()}
```

En el plan, a partir de un `--spec` JSON:

```json
{"id": "qact_s0", "metric": "q_act", "roles": {"model": "q_route_s0"}, "anchor_set": "m1024",
 "params": {"horizons": [7, 13, 19]}}
```

Para que un fichero nuevo de métricas entre en la huella del código, añádelo a `FOCAL_FILES` en `focal_common.py`. Si no se añade, cambiarlo no invalida el plan.

El protocolo (ii-a) de 06 §3.3 combina q-act o `direct_qseqK` con `table_rc`:

- calibra τ en V_a contra el riesgo de la tabla a 0,95;
- aplica τ en V_b;
- calcula Δcov y Δrisk con IC por partida.

Esa combinación exige las filas de dos evaluaciones sobre las **mismas anclas**. `focal_plan.py` comprueba el
`anchor_set` y `focal_aggregate.py` comprueba las claves exactas antes de aplicar la regla mediante `q_riskcov.py`.

## Garantías y pruebas

```powershell
& $PY -X utf8 -m unittest pilot/e1/tests/test_focal_eval.py pilot/e1/tests/test_focal_metrics.py -v
```

Las pruebas cubren:

- plan determinista e inmutable;
- rechazo si cambia el hash del plan, `anchors.npz`, un checkpoint o el código;
- guarda anti-test: una partida de test, una caché con test y las rutas de la reserva independiente se rechazan, y el assert de E0 sigue intacto;
- rechazo de un checkpoint entrenado con una partida del plan;
- corte limpio y corte duro a mitad de unidad, con reanudación byte a byte idéntica y sin recalcular unidades terminadas;
- independencia del orden de proceso y unidades corruptas que se rehacen;
- anclas estables, anidadas y dentro de la partida, con historia de 16 y f+19;
- equivalencia numérica con `cal_checkpoint_eval.py`;
- tabla igual a `predictability_reliability.score_arrays` sobre las mismas anclas;
- registro de una métrica nueva.
