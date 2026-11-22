# R7 · Evaluador focal reanudable y presupuesto de la ruta

**Decisión que permite tomar:** ni la validación ni el entrenamiento offline limitan el presupuesto; lo limitan las partidas. Con el orden recomendado (RES-1: A0 → A1 → A2), los dos primeros pasos cuestan poco y se hacen sin GPU alquilada:

- **A0** (línea base Faynt Fox): 2.016 partidas, **0,9–5,9 h** de pared.
- **A1** (presente exacto sin piezas aprendidas): 1.152 partidas, **3,1–7,4 h**.

Ambas cifras son **EST** con las tasas de la granja que documenta el autor (§5.1). La fase 1 offline (A2) solo se ejecuta si A1 muestra efecto. Con el inventario de 06, sus cifras son:

- **6,7 h y 6,0 USD** en la 4090, escenario puntual;
- **14,3 h y 12,7 USD** en el prudente de R7;
- **21,4 h** con la convención de 06, que cuenta la evaluación en local y acota el predictor con la tasa de W0-S-AR.

La diferencia se explica partida a partida en §5.2. Un sobrecoste de solo el 15 % en las cabezas nuevas de `q_route` ya supera el stop de 22 h de 06.

El cuello de botella es E3 con los tamaños canónicos de 05 (RES-7):

- cribado de 3.264 partidas: 1,6–25,5 h;
- confirmación de 12.480 partidas: **6–112 h**, hasta 331 h en el escenario prudente;
- réplica en Dolphin `RT-slow`: 41–72 h en serie.

Nada de eso se puede admitir antes de medir el arnés.

Las dos extrapolaciones de la ruta son aritméticamente correctas. **Los 57 min de validación** son una cota superior para un conjunto de métricas que ya no se quiere: el 93 % del tiempo es W0-S-AR, y el contrato nuevo no está medido (C-10). **Los 18 min por ejecución de q** son una cota conservadora, que no incluye el arranque del pod ni la evaluación. Los 48/48, 0/48 y 42/48 de E32 no son de Faynt Fox (RC-1).

Autor: R7. Fecha: 2026-11-22. Repositorio en HEAD `7202bf25b3d71a6fd68564e843d291297a453ec1`. Etiquetas: **SOPORTADO**, **INFERIDO**, **PENDIENTE**, **PROPUESTA**, **EST** (siempre con fórmula) y **DOCUMENTADO POR EL AUTOR**. No se ha entrenado ni evaluado nada nuevo. Todas las cifras propias salen del script [`anexos/R7_checks.py`](anexos/R7_checks.py) (SHA-256 `df7ffaf9…0d50`, segunda pasada), que corre en unos 40 s de CPU y solo lee evidencia de train/val. Su salida está en [`anexos/R7_checks_output.txt`](anexos/R7_checks_output.txt) (SHA-256 `87b57f82…6e4b`). Las secciones §1–§5 del anexo son de la primera pasada y la §6 de la segunda. Comando:

```powershell
py -3 -X utf8 ruta_sota/anexos/R7_checks.py > ruta_sota/anexos/R7_checks_output.txt
```

## 1. Fuentes y convenciones de precio

| Concepto | Valor | Fuente |
|---|---|---|
| Alquiler observado de la RTX 4090 | 0,89 USD/h | [RUNPOD_4090_CAL_SUMMARY.json](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.json) `pod.usd_per_hour`. SOPORTADO |
| Coste real del único pod | 0,526–0,555 USD, sin almacenamiento | ídem, `final_gpu_cost_usd_interval` |
| Tarifa web de RunPod a 2026-11-22 | RTX 4090 a 0,89 USD/h en Secure Cloud y 0,34 USD/h en Community Cloud. Volumen de red a 0,07 USD/GB-mes; volumen de un pod parado a 0,20 USD/GB-mes | https://www.runpod.io/pricing, consultada el 2026-11-22. Precio de catálogo, no factura |
| Volumen de red exigido por el lanzador | al menos 50 GB | [pilot/e1/runpod/README.md](../pilot/e1/runpod/README.md) L16. El tamaño real del volumen conservado no consta |
| Holgura prudente del contrato | ×1,251054804 | [VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L11 |
| 50 M muestras por modelo de puerta | 48.828,125 pasos de 1.024 | [PREREGISTRATION.md](../evidence/E1/PREREGISTRATION.md) L51; la misma base de 48.828 pasos aparece en [encoder_comparison/costs.csv](../evidence/E1/encoder_comparison/costs.csv) |

Las horas de 4090 se convierten a USD a 0,89, el precio observado. 0,34 se da solo como sensibilidad a la baja; no se ha comprobado que Community Cloud cumpla los requisitos del lanzador (`pod_create.sh` rechaza ofertas de más de 1 USD/h y de menos de 4 vCPU o 32 GB de RAM, [README](../pilot/e1/runpod/README.md) L135). Las horas de GPU local cuestan 0 USD.

**Dónde se puede jugar (RC-4, SOPORTADO por R4 y R10).** La demora impuesta solo existe en la granja (`train/farm/faynt.py`). La granja exige CUDA y Linux, por `fcntl`, y el simulador necesita la ISO. La ISO no se sube a terceros (DECISION §6, decisión 3). Por tanto, A0, A1, la fase 3 y el RL de la fase 4 **no pueden ir a un pod alquilado** mientras se mantenga esa regla: sus costes en USD valen cero, y su coste real son horas de una máquina Linux con GPU del propio usuario. Es INFERIDO que WSL2 en el portátil pueda servir: no lo he comprobado y es el primer riesgo de A0 (R10 §4). La única fase que admite la 4090 alquilada es A2, el entrenamiento offline de q y del predictor, que no usa la ISO.

## 2. Qué hace hoy el evaluador y por qué cuesta tanto

Todo SOPORTADO por inspección de código en HEAD.

| # | Hecho | Dónde |
|---|---|---|
| E1 | La evaluación va dentro de `train.py`, después del entrenamiento. Si falla, se repite el run entero | [pilot/e1/train.py](../pilot/e1/train.py) L655-692 |
| E2 | Evalúa **todas** las anclas de cada partida: `anchors(n)` = `arange(15, n-32)[::4]`, 805.808 en las 333 partidas de val | [pilot/e1/evaluate.py](../pilot/e1/evaluate.py) L182-186; [pilot/e1/e1common.py](../pilot/e1/e1common.py) L63-67; recontado en R7 §3 (frames 3.238.388, anclas 805.808) |
| E3 | Por defecto corre seis variantes en dos regímenes; `present_q` con K=8 despliega W0 y q hasta h=18 | `train.py` L133 y L665; `evaluate.py` L222-321. Cuenta: 912 forwards de W0 y 576 de q **por ancla** (R7 §1) |
| E4 | `--eval-batch` vale 4.096 por defecto; con K=8 se convierte en 32.768 trayectorias | `train.py` L129; [VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L73 |
| E5 | `Recorder` lo acumula todo en memoria y solo escribe al final, así que no queda estado parcial ni se puede reanudar | `evaluate.py` L132-175; `train.py` L688 |
| E6 | Había dos errores de dispositivo con datos en CPU. Están corregidos en el árbol, pero no en el snapshot sellado | [EVALUATION_DEVICE_FIX.md](../evidence/E1/EVALUATION_DEVICE_FIX.md); `evaluate.py` L247-250 y L324-326; prueba `pilot/e1/tests/test_device_alignment.py` |
| E7 | `eval_direct` no admite `present_q` | `evaluate.py` L356 (también lo registra R6, F11) |
| E8 | `eval_ctrl` (q) calcula NLL y acierto, pero no ECE ni riesgo y cobertura | `evaluate.py` L405-456; solo `eval_vhat` calcula ECE (L502-513) |
| E9 | `cal_checkpoint_eval.py` ya es medio evaluador focal. Fija las partidas y las anclas por hash (L60-73), carga los checkpoints en modo estricto (L136-155) y calcula solo las métricas del protocolo | [pilot/e1/cal_checkpoint_eval.py](../pilot/e1/cal_checkpoint_eval.py) |
| E10 | Límites de ese script: las anclas son de paso 1 y solo llegan a h ≤ 13 (L69); los run ids y las partidas están escritos en el código (L24-42); el plazo solo se comprueba entre runs (L427-429); escribe todo al final (L485-517); `present_q` tiene el batch fijado en 64 (L465); y usa **un único generador para todas las partidas** (L247), así que el resultado depende del orden de proceso | `cal_checkpoint_eval.py` |

**Por qué la proyección anterior daba 35,6 h (SOPORTADO).** Juntaba 125 runs, todas las anclas y todas las variantes. Solo la validación de W0 suponía 23,953 h ([VALIDATION_COST_PROJECTION.json](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.json) `validation.main_hours`). El tamaño del batch también pesa. La sonda en la 4090, con `eval_batch=256` y batch efectivo de 2.048, dio unos 164.800 forwards/s. `present_q` en local, con batch 64, dio entre 14.000 y 15.500 por segundo. Es un factor de alrededor de 11 que no se explica solo por la GPU (R7 §1, INFERIDO).

## 3. Diseño del evaluador focal y reanudable (PROPUESTA)

Los ficheros `focal_plan.py`, `focal_eval.py` y `focal_aggregate.py` **no existen**. Esto es la especificación que debe implementarse en `pilot/e1/` en una tarea aparte, con su propio sello. No se ha escrito ni ejecutado código.

### 3.1 Principios

1. **Solo evaluación y direccionado por checkpoint.** El entrenamiento corre siempre con `--no-eval`. La evaluación recibe un `ckpt.pt` identificado por su SHA-256 y nunca reentrena.
2. **Solo las métricas del contrato nuevo.** La lista cerrada sale del contrato de la fase 1 (SUPUESTO sobre R6, §8). Cualquier métrica que no figure en el plan queda fuera.
3. **Plan inmutable y sellado antes de ver ningún resultado.** Fija las partidas, las anclas, los horizontes, K, las semillas, el batch y la lista de métricas. El evaluador se niega a arrancar si el hash del plan no coincide con el del sello.
4. **Unidad de trabajo = (checkpoint, partida, bloque de métricas).** Cada unidad escribe un fichero propio de forma atómica: primero a un temporal y después `os.replace`. Así se puede retomar sin rehacer nada.
5. **Aleatoriedad por unidad.** La semilla de cada unidad es `int(SHA256(plan_seed|ckpt_sha|sha1|port|bloque)[:8], 16)`. No depende del orden de proceso, que es justo lo que falla en `cal_checkpoint_eval.py` L247.
6. **Orden fijo y sin condiciones sobre los resultados.** Las unidades se procesan en orden lexicográfico. Ninguna regla de recorte puede depender de un resultado. Así lo exige [VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L74.
7. **Separación de dispositivos.** `Block` vive en CPU y el modelo en CUDA, con las correcciones de [EVALUATION_DEVICE_FIX.md](../evidence/E1/EVALUATION_DEVICE_FIX.md). La prueba de regresión con GPU (`E1_RUN_GPU_REGRESSION=1`) es obligatoria antes del sello.
8. **Guarda anti-test.** Se carga con `DT.load_cache(..., allow_test=False)`, igual que `cal_checkpoint_eval.py` L415, y el plan contiene solo partidas train/val. El assert de `pilot/e0/models/common.py` no se toca.

### 3.2 Artefactos

```
<eval_root>/
  plan.json            # inmutable; su SHA-256 entra en el sello
  anchors.npz          # sha1 -> índices f (int64), uno por partida del plan
  ledger.jsonl         # append-only: una fila por unidad iniciada/terminada
  units/<ckpt_sha[:12]>/<bloque>/<sha1[:10]>.npz   # salidas por ancla
  units/.../<sha1[:10]>.json                        # sha256 del .npz, segundos, dispositivo, torch
  aggregate/           # lo escribe focal_aggregate.py (solo CPU), se puede regenerar
```

Campos mínimos de `plan.json`:

| Campo | Valor propuesto |
|---|---|
| `schema` | `E1-focal-eval-plan-v1` |
| `cache_index_sha256`, `vocab_sha256` | los de `e1_v1_trval`: `9100d565…7de6` y `ff273845…c4dd` ([CONTRACT.md](../evidence/E1/reduced_predictability/CONTRACT.md) L23-25) |
| `games` | las 333 de val, divididas en V_a (163, calibración del umbral) y V_b (170, evaluación) por bucket < 0,6515 (RES-4) |
| `anchor_rule` | candidatos f con 15 ≤ f ≤ n−1−h_max y paso 1; se ordenan por `SHA256("E1-focal-anchor-v1|"+sha1+"|"+f)` y se toman los m primeros |
| `h_max` | 19, que corresponde a D=18+1. El script del exploratorio limitaba a 13 (`cal_checkpoint_eval.py` L69) |
| `m_per_game` | 256 por defecto; 1.024 para el bloque de riesgo y cobertura de q y de la tabla (§4) |
| `horizons` | Con la convención de la granja (RES-2: el mando elegido tras leer F llega en F+1+D, y se entrega s_{F+D}). Predictor del presente: h = D ∈ {6, 12, 18}. q-ctrl y q-act, para la puerta offline: h = D+1 ∈ {7, 13, 19}, más h=1. Cadena de mandos del rival (q-seq): f+1…f+D |
| `blocks` | Lista cerrada. Para A2: `q_ctrl_nll` (G1-q i), `q_act_rc` (q-act contra la tabla en una pasada), `q_seq_chain` (NLL de cadena M2 de R2), `table_rc` (tabla recalculada sobre las mismas anclas), `direct_oracle` y `direct_qseqK` (predictor directo con K cadenas de q-seq) y `w1_probe` (sonda de colapso con las métricas C-6). Cada bloque declara sus salidas por ancla |
| `K`, `rng_seed` | 8 y 20261121, como en el exploratorio |
| `eval_batch` | fijado por dispositivo antes de sellar: 256 en la 4090, que es lo que usó la sonda, y 512 en local; con K, troceado a ≤ 4.096 filas |
| `regimes` | `I_full` primario e `I_human` secundario. Si el contrato no pide `I_human`, no se calcula |

**Salidas por ancla.** Se guardan los suficientes para recalcular las métricas en CPU sin volver a la GPU. Para q: NLL por componente (8 bits, stick y C-stick) y probabilidad máxima de cada componente. Para los predictores de acción: la distribución completa de la acción (179 clases + OTHER, en float16) o, si el disco no da, el top-5 con su probabilidad y la probabilidad de la clase verdadera. Para la tabla: la confianza, si la predicción está en la tabla y si acierta, calculado en CPU sobre **las mismas anclas**. Estimación de disco: 333 × 1.024 × 2 puertos × 6 horizontes × 180 × 2 B ≈ 1,5 GB por checkpoint con la distribución completa, y unos 0,1 GB con el top-5 (EST de la fórmula).

### 3.3 Reanudación y fallos

- Al arrancar, el evaluador valida el plan y hace inventario de `units/`. Las unidades con `.npz` y `.json` cuyo hash coincide se saltan. Las incompletas, sin `.json` o con hash distinto, se borran y se rehacen.
- `ledger.jsonl` alimenta [compute_log.jsonl](../evidence/E1/compute_log.jsonl), con la misma convención de tiempo de reloj completo ([COMPUTE_LOG.md](../evidence/E1/COMPUTE_LOG.md)).
- Plazo global y por unidad. Si se alcanza, se termina la unidad en curso y se sale con código distinto de 0. Una ejecución parcial nunca produce `aggregate/` (`focal_aggregate.py` exige el 100 % de las unidades del plan).
- Un OOM, un NaN o un fallo de carga estricta paran ese checkpoint. Se permite un reintento idéntico, como en [CONTRACT.md](../evidence/E1/reduced_predictability/CONTRACT.md) L69-71. No se cambia el batch después de ver resultados.
- Pruebas de aceptación:
  - (a) cortar el proceso a mitad y reanudar debe producir `aggregate/` idéntico byte a byte al de una pasada continua;
  - (b) dos órdenes de proceso distintos deben dar los mismos `.npz`;
  - (c) las métricas q h7/h13 sobre las 24 partidas y 256 anclas del protocolo exploratorio deben reproducir las de [result.json](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json) con el mismo checkpoint. Para eso hay que usar la regla de anclas antigua, con su sal y h ≤ 13.

### 3.4 Coste del evaluador focal (EST)

Base: los tiempos medidos en local en [result.json](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json), escalados por partidas: `segundos × 333/24`. La fórmula es lineal en partidas porque las anclas por partida son fijas.

| Bloque | Medido (24 partidas × 256 anclas) | 333 partidas, por checkpoint | 5 semillas |
|---|---:|---:|---:|
| q base (NLL h7 y h13) | 2,868 s | 39,8 s | 3,3 min |
| q base + W1-L base, oracle | 6,543 s | 90,8 s | 7,6 min |
| Las seis del exploratorio, con `present_q` de W0 | 246,85 s | 57,1 min por semilla | 4,76 h |
| Predictor directo + q, K=8, en una pasada: 2 × (1 q + 8 directo) = 18 forwards por ancla | no medido | 1,53 M forwards: 1,7–4,3 min en local, ~0,2 min en la 4090 | 8–22 min en local |
| Predictor directo + q en lazo cerrado de 13 pasos: 2 × 8 × 13 × 2 = 416 forwards por ancla | no medido | 35,5 M forwards: 39–99 min en local, ~3,6 min en la 4090 | 3,3–8,2 h en local |

Para las dos últimas filas, el rango local usa entre 6.000 y 15.000 forwards/s, que es lo que midieron W0 oracle y `present_q` en local. La 4090 se toma a 164.800/s, el ritmo de la sonda. Las dos filas son INFERIDAS.

La especificación canónica de q (RES-4, [02_MODELO_DEL_RIVAL_Q.md](02_MODELO_DEL_RIVAL_Q.md) §4) resuelve la duda que dejaba abierta en la primera pasada. El muestreador principal es **Q-OPEN-SEQ**: q-seq en lazo abierto, con 1 encoder y K·(D+1) pasos de una GRU(128). Su coste está mucho más cerca de la fila «una pasada» que de la de lazo cerrado, porque la GRU es mucho más barata que un forward del encoder (INFERIDO). La puerta de riesgo y cobertura se lee con **q-act**: un forward por ancla, como «q base», unos 40 s por checkpoint. La fila de lazo cerrado queda como cota superior, solo para el caso de que se use el muestreador antiguo (`evaluate.py` L329-346).

## 4. Plan de muestreo de anclas y su efecto en los intervalos

### 4.1 Fórmulas

Sean G partidas, N_g frames candidatos en la partida g, m anclas por partida y x_gi la métrica de cada ancla.

- Estimador con peso igual por partida, el del contrato reducido ([CONTRACT.md](../evidence/E1/reduced_predictability/CONTRACT.md) L75-78): `θ̂ = (1/G) Σ_g x̄_g`. Su varianza es
  `Var(θ̂) = (1/G) [ S_b² + (1/G) Σ_g (σ_g²/m) · (N_g − m)/(N_g − 1) ]`.
  S_b² es la varianza entre partidas de las medias verdaderas y σ_g² la varianza entre frames dentro de la partida g. El segundo término es exacto para muestreo aleatorio simple sin reemplazo dentro de cada partida, **sea cual sea la autocorrelación entre frames**, porque las anclas se sortean del conjunto finito de la partida.
- Estimador ponderado por frames, el de la tabla ([predictability_reliability.py](../pilot/e1/predictability_reliability.py) L92-123): `R̂ = Σ N_g x̄_g / Σ N_g`. Su varianza se linealiza como `Σ N_g² (x̄_g − R̂)² · G/(G−1) / (Σ N_g)² + Σ N_g² v_g / (Σ N_g)²`, con `v_g = σ_g²/m · fpc_g`. El bootstrap por partida que usa el proyecto aproxima las dos varianzas.
- Diferencia emparejada entre dos predictores sobre las mismas anclas: `σ_d² = σ_A² + σ_B² − 2σ_AB ≤ (σ_A + σ_B)²`. Usar las mismas anclas para los dos solo puede reducir la varianza dentro de partida.
- Tamaño óptimo por partida en un diseño de dos etapas con coste `c_0 + c_1 m` por partida: `m* = sqrt(c_0 σ_w² / (c_1 S_b²))`. Si G está fijo en 333, lo que pesa es la parte S_b²/G, y ninguna m la reduce.
- Semiamplitud del IC95: `1,96 · sqrt(Var)`. Efecto mínimo detectable con potencia 0,8: `2,80 · sqrt(Var)`.

### 4.2 Números (R7 §3 y §4; tabla y modelos sobre val)

Controles de coherencia (SOPORTADO): las 333 partidas de [per_game_reliability.csv](../evidence/E1/predictability_reliability/per_game_reliability.csv) suman 3.238.388 frames y 805.808 anclas de contrato, las mismas cifras que la evidencia. La partida más corta tiene 2.567 frames (630 anclas de contrato), así que ninguna se queda sin 256 anclas. Reproduciendo el bootstrap con todos los frames sale una cobertura a h=7 y 0,95 de 0,1586 [0,1562; 0,1608], frente a la publicada de [0,1563; 0,1609].

**Tabla mecánica, h=7 y umbral 0,95, 333 partidas** (bootstrap por partida combinado con extracción hipergeométrica de m anclas por puerto):

| m por puerto | Semiamplitud de la cobertura | Semiamplitud del riesgo | Errores esperados en la zona cubierta |
|---:|---:|---:|---:|
| todos los frames | 0,0023 | 0,0006 | ~15.200 (≈ 6,47 M frames-puerto × 0,1586 × 0,0148) |
| 1.024 | 0,0023 | 0,0009 | 1.601 |
| 512 | 0,0025 | 0,0012 | 800 |
| **256** | **0,0028** | **0,0016** | **400** |
| 128 | 0,0032 | 0,0022 | 200 |
| 64 | 0,0042 | 0,0030 | 100 |

A h=13 con 0,95 y m=256, las semiamplitudes son 0,0021 para la cobertura y 0,0020 para el riesgo. A h=7 con 0,99 y m=256, solo se esperan 19 errores en la zona cubierta y la semiamplitud del riesgo es 0,0006 sobre un riesgo de 0,0013, demasiado relativa para leerla.

**Modelos, a partir de las 24 partidas del exploratorio con m=256.** La desviación típica observada entre partidas ya incluye el ruido de muestrear 256 anclas, así que es la cifra que corresponde al diseño de 256.

| Métrica (encoder base) | sd entre partidas | Semiamplitud con G=24 | Semiamplitud proyectada con G=333 | Parte binomial dentro de partida | Con G=333 y m=1.024 | Con G=333 y todas las anclas de contrato |
|---|---:|---:|---:|---:|---:|---:|
| q, NLL I_full h7+h13 | 0,4270 | 0,171 | 0,046 | no estimable | — | — |
| W0 oracle, error en eventos | 0,0319 | 0,0128 | 0,0034 | 40 % | 0,0029 | 0,0028 |
| W0 `present_q`, error en eventos | 0,0264 | 0,0105 | 0,0028 | 41 % | 0,0024 | 0,0023 |
| W1 oracle, error en eventos | 0,0312 | 0,0125 | 0,0034 | 30 % | 0,0030 | 0,0029 |
| Delta q NLL (alt − base) | 0,0169 | 0,0068 | 0,0018 | — | — | — |

**Lectura.**

1. Para métricas de acierto y error, pasar de 256 anclas a las ~2.420 de contrato estrecha el IC solo un 15–18 % y cuesta 9,45 veces más. **256 anclas bastan** para la dinámica y el predictor del presente. SOPORTADO para la aritmética; INFERIDO al trasladarlo a modelos nuevos.
2. El **riesgo** dentro de la zona cubierta es la medida que más sufre: su semiamplitud pasa de 0,0006 a 0,0016 con 256 anclas. La enmienda de R6 admite un riesgo como mucho 0,005 peor en la cota superior del IC95 (06 §3.3, ii-a), y V_b tiene 170 partidas (RES-4), así que con m=256 la semiamplitud esperada es 0,0016·sqrt(333/170) ≈ 0,0022. Cabe en la tolerancia, pero consume casi la mitad. Recomendación (PROPUESTA): **m=1.024 para los bloques de riesgo y cobertura (`table_rc`, `q_act_rc` y `direct_qseqK`)**, que cuestan minutos (§3.4), y m=256 para el resto.
3. La tabla tiene que recalcularse **sobre las mismas anclas**. Comparar el 15,86 % de todos los frames con la cobertura de un modelo en 256 anclas mezcla dos estimandos. Lo mismo vale para la ponderación: la tabla pondera por frames y el contrato por partida. Aquí difieren en 0,0006 (0,1586 frente a 0,1592), una cuarta parte de la semiamplitud del IC, pero el plan debe fijar una.
4. «La unidad estadística sigue siendo la partida» es correcto. El muestreo de anclas solo cambia el término dentro de partida.

## 5. Proyección de horas y coste por fase

**Orden (RES-1, PROPUESTA).** El orden recomendado es el de R10 §4:

1. **A0:** línea base de Faynt Fox, medida.
2. **A1:** presente exacto del simulador, sin piezas aprendidas.
3. **A2:** fase 1 offline, solo si A1 muestra efecto.
4. Fases 3–5.

La alternativa es ejecutar la fase 1 offline antes de A0/A1, porque no exige ISO ni Linux. Queda como opción del usuario; su coste es el de §5.2.

**Fórmulas.**

- Entrenamiento: `horas = runs × total_seconds_2k/2000 × 48.828,125 / 3600`, la fórmula del contrato ([VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L8).
- Coste: `horas × 0,89`.
- Sesión de pod: (1.659,31 s hasta `profile.PASS` − 1.084 s de runs) más la cola hasta `EXITED`, de 468 a 584 s. Salen 0,322 h por sesión ([RUNPOD_4090_CAL_SUMMARY.json](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.json)).
- Partidas: `horas = Σ partidas × L / fps`.

**Parámetros de partida** (todos DOCUMENTADO POR EL AUTOR, en el clon `f274f930`):

| Parámetro | Valor | Fuente |
|---|---|---|
| Longitud de partida entre bots | L = 6.676 frames (3.418.227 frames en 512 partidas Faynt Arena Yoshi contra Fox) | [E31](../sources/mateo19182__melee-llm/docs/experiments/E31-sim-faithful.md) L48 |
| Longitud de partida humana (alternativa) | L = 9.725 frames, la media de val | 3.238.388/333 |
| Tope de reglas | 28.800 frames | [E32](../sources/mateo19182__melee-llm/docs/experiments/E32-yoshi-rl.md) L30 |
| Ritmo de la granja con Phillip | 650–3.700 frames/s, con 2–4 workers | [E29](../sources/mateo19182__melee-llm/docs/experiments/E29-farm-phillip-hal.md) L64 |
| Ritmo de la granja Faynt contra Faynt | 6.337 frames/s | [E28](../sources/mateo19182__melee-llm/docs/experiments/E28-faynt-farm.md) L55 |
| Simulador optimizado | 39.300 frames/s en un núcleo | E31 L48 |
| Phillip en CPU | 4,9 ms por paso de 64 asientos | E29 L21 |
| Faynt en CPU | 8,1–11,5 ms por paso | [05](05_PREREGISTRO_E3_BORRADOR.md) C10, cifra del autor |
| Arranque por partida en Dolphin | 5–20 s | [performance.md](../sources/mateo19182__melee-llm/docs/performance.md) L91 |

### 5.1 A0 y A1 (EST; 0 USD, máquina Linux con GPU propia)

| Paso | Partidas | Fórmula | L = 6.676 (bots) | L = 9.725 (humana) | L = 28.800 (tope) |
|---|---:|---|---:|---:|---:|
| **A0** · Faynt-10M-Arena Fox tal cual y con `own=1`; D ∈ {0, 1, 2, 4, 6, 12, 18}; rivales `fox_d18_ditto_v4`, `plat` y Faynt-Expert; 48 por celda | 2.016 (1.344 contra Phillip y 672 contra Faynt) | `1.344·L/fps_Phillip + 672·L/6.337` | **0,87–4,03 h** | 1,27–5,87 h | 3,75–17,4 h |
| **A1** · D ∈ {4, 6, 12}; b-exacto-persist con 3 rivales, b-exacto-Phillip-cola con 2 y b-exacto-imitación (K=4) con 3; 48 por celda | 1.152 (864 contra Phillip y 288 contra Faynt) | juego + `persist·L·D/39.300` + `imitación·L·4·D·(4,9 ms/64 + 1/39.300)` | **3,06–5,10 h** | 4,46–7,42 h | 13,2–22,0 h |

**Comprobación de la cifra de R10 (5,6 h para A0).** La fórmula de R10, 2.016 × 10.000 / 1.000 = 5,60 h, es aritméticamente correcta. Cae dentro de mi intervalo con L humana (1,27–5,87 h) y cerca de su extremo superior. Mi desglose separa las 672 partidas contra Faynt-Expert, que van a unos 6.337 frames/s porque no hay ningún cerebro Phillip en CPU, de las 1.344 contra Phillip, que van a 650–3.700 frames/s. Con la longitud de partida entre bots de E31 sale 0,87–4,03 h. **Confirmada como cota prudente.**

En A1 no he contado dos cosas, por falta de datos: el coste de bifurcar o restaurar el estado del simulador en cada frame, y si Faynt se evalúa una vez por cada una de las K=4 cadenas de imitación (si es así, la parte de Faynt se multiplica por hasta 4, C-13). R10 pide perfilar la imitación antes de fijar las celdas, y estoy de acuerdo.

### 5.2 A2 = fase 1 offline en la RTX 4090 (EST). Conciliación con 06 (RES-10)

Uso el inventario de [06 §4.4](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md): F1-Q (5 runs), F1-QC (6 runs: 3 semillas al 10 % y 3 al 30 %, con las mismas muestras vistas, RC-8) y F1-P (5 runs), más perfiles y evaluación. **Corrijo mi primera pasada:** puse la curva de datos con pasos proporcionales a los datos (0,611 h). Con el preregistro vigente cada run de la curva cuesta lo mismo que uno al 100 % (RC-8).

| Partida | R7 puntual (h) | R7 prudente (h) | 06 §4.7 (h) | Por qué difieren |
|---|---:|---:|---:|---|
| F1-Q, `q_route` × 5 | 1,528 | 1,912 (×1,251) | 1,528 | 06 aplica el ×1,251 al subtotal |
| F1-QC × 6, mismas muestras | 1,834 | 2,294 | 1,834 | igual |
| Perfiles: directo y `q_route` | 0,039 | 0,039 | 0,150 | 06 reserva 2 × 2.000 pasos con margen |
| F1-P, predictor directo × 5 | 2,895 (cociente 2,26 frente a q) | 7,243 (×2, ×1,251) | 8,678 (tasa de W0-S-AR) | Dos cotas INFERIDAS distintas. 06 usa la de W0-S-AR, con 8 pasos AR, que es una cota superior; R7 usa el humo local medido |
| Reintento técnico de un run de F1-P | — | 1,449 | — | 06 lo incluye en la reserva |
| Evaluación focal | 0,100 (4090) | 0,374 (4090, lazo cerrado) | 2,500 (GPU local, con la tasa de `present_q` de W0-S-AR) | **dispositivo distinto** |
| Sesiones de pod | 0,322 | 0,966 | — | 06 no cuenta la sesión |
| Reserva de fallos y térmica | — | — | 3,00 | |
| Holgura ×1,251 | por partida | por partida | 18,38 sobre el subtotal de 14,69 | |
| **Total** | **6,72 h · 5,98 USD** | **14,27 h · 12,70 USD** | **21,38 h · 19,0 USD si todo fuera en la 4090** | |
| Sobrecoste x de las cabezas nuevas de `q_route` (R2), sin perfilar | +x·3,36 h | +x·4,21 h | +x·4,21 h | x = 0,15 lleva a 06 a 22,01 h, por encima de su S1; x = 1 lo lleva a 25,58 h, por encima de su S2 |

**Unificación propuesta.** Las dos cifras son coherentes y responden a dos preguntas distintas:

- **14,3 h (R7 prudente)** es el presupuesto de reloj y de dinero si todo, evaluación incluida, va en la 4090.
- **21,4 h (06)** es la proyección prudente para las paradas S1/S2 si la evaluación va en la GPU local y el directo se acota por la tasa de W0-S-AR antes de perfilarlo.

Propongo mantener las paradas de 06 (22 h y 25 h) tal como están y **añadir a 06 una regla**: el perfil de `q_route` (2.000 pasos) se mide antes que F1-QC. Si da x ≥ 0,15, S1 obliga a recortar F1-QC antes de lanzar, con el orden ya fijado en 06 (S1). Con 14,3 h el margen hasta 22 h aguanta x ≤ 1,8. Si el usuario quiere G1-q (i) con `q.json` sellado tal cual, R2 suma 5 runs más: +1,53 h puntual y +1,91 h prudente. Desacuerdo menor con 06: la sesión de pod (0,32 h por sesión) no está en su tabla; propongo sumarla dentro de su reserva de 3 h.

**W1-L** está excluido del contrato de 06 (§4.4) salvo adenda. Si entrase: +4,74 h puntual (4,22 USD) y +5,93 h prudente.

**Alternativa local en la 5070 Ti, 0 USD:**

| Partida | Horas | Fórmula |
|---|---:|---|
| F1-Q | 11,45 | `cal01_q_provisional`, 337,7 s por 2k pasos |
| F1-QC | 13,7 | 6/5 × 11,45 |
| F1-P | 24,4–39,2 | ×8,42–13,54 sobre la 4090 |
| W1-L | 57,7 | ×12,19 |

Sin W1-L, A2 en local son unas 50–64 h de GPU del portátil, que llegó a 86 °C con `sw_thermal_slowdown` ([CALIBRATION_RESULTS_LOCAL.md](../evidence/E1/reduced_predictability/CALIBRATION_RESULTS_LOCAL.md) L14). Con las paradas de 06 contadas en horas de reloj, la opción local no cabe en 22 h (R6 ya lo apuntaba). O se va a la 4090 o hay que redefinir las paradas para el caso local.

**Almacenamiento:** al menos 3,50 USD/mes por un volumen de red de 50 GB a 0,07 USD/GB-mes, y 10 USD/mes si es el volumen de un pod parado (a 0,20). Tarifa web; el tamaño real del volumen es desconocido.

### 5.3 Fases 0, 2, 3, 4 y 5 con los tamaños canónicos (RES-7, RC-2, RC-5)

| Fase | Partida | EST o fuente | Horas (L = 6.676 – 9.725) |
|---|---|---|---:|
| 0 | Sellar el snapshot con la corrección de dispositivo | Ingeniería | — |
| 0 | Sonda de colapso de W1-L en 2 checkpoints | 3,675 s × 333/24 ≈ 51 s por checkpoint en local | < 0,05 |
| 0 | Repetir la campaña del envoltorio de plazo y los 15 registros que faltan | La duración no consta en [PC_TIMING_REPORT.md](../evidence/E0/timing/pc/PC_TIMING_REPORT.md) | no verificable |
| 0 | Implementar el evaluador focal (§3) | HIP de R7 | 8–16 h-persona |
| 2 | Puerta A1 de 05: reproducción pública de E32. Faynt Arena **Yoshi** contra `fox_d18_vs_yoshi_v3`, 4 × 48 partidas (RES-6) | Incluida en el cribado de 05 | (en el cribado) |
| 2 | `cpu:9` solo en Dolphin (RC-2): 24 partidas de a′ y 24 de b-directo a D=12 ([05](05_PREREGISTRO_E3_BORRADOR.md) §4) | 48 × (L/60 + 20 s) | 1,8–2,4 en serie |
| 3 | **Cribado (05 §4): 3.264 partidas.** 6 brazos × 5 D × 2 rivales × 48 = 2.880, más d (96), la puerta A1 (192) y la puerta A3 (96) | Sin multiplicador, a 3.700 frames/s: 1,6–2,4 h. Con K=4 de Faynt en b-directo K4 y en b-exacto (6.144 partidas equivalentes) a 650 frames/s: 17,5–25,5 h. Rollouts de b-exacto: 0,76 h-núcleo | **1,6–25,5** |
| 3 | **Confirmación (05 §7.1): 1.200 por brazo**, 6.240 por D y **12.480 en dos D** | Sin multiplicador a 3.700 frames/s: 6,3–9,1 h. Con K=4 en b-directo y b-exacto (26.880 equivalentes) a 650 frames/s: 76,7–111,7 h | **6,3–111,7** |
| 3 | Réplica en Dolphin `RT-slow` (05 §7.4): a′ y b-directo, 200 por brazo, 2 D, contra `plat` | a′: 800 × (L/60 + 20 s). b-directo: `RT-slow` espera a Faynt × K=4 en CPU, 4 × 8,1–11,5 ms por frame | a′: 14,6–20,2 en serie. b-directo: 26,3–51,9 en serie |
| 3 | Brazo c: 1.200 por brazo y D en la confirmación, más el entrenamiento del alumno con demora (RES-9, R8) | El entrenamiento no tiene evidencia de coste en el proyecto | no presupuestable aquí (ver 08) |
| 4 | RL con demora | El autor documenta 1.000 pasos PPO, 131 M frames, en 25,5 h en **una RTX 3090** (E32 L19 y L55). Con la ISO vetada en terceros (§1) tiene que ir en máquina propia. Si se alquilara, cosa hoy vetada: 22,7 USD por run, y una 4090 debería rendir al menos como una 3090 (INFERIDO) | ≥ 25,5 h por run |
| 5 | Contra el titular, en Dolphin con plazo estricto. Con RC-5/RES-9, `gm` solo juega a su demora nativa (21) y la única igualdad de demora es D=18 contra `fox_d18_ditto_v4`. Son 200 + 200 = 400 partidas, no 600 | 400 × (L/60 + 20 s) | 14,6–20,2 en serie; 3,6–5,1 con 4 en paralelo |

### 5.4 Sensibilidad prudente de la fase 3

| Supuesto | Puntual | Prudente | Efecto |
|---|---|---|---|
| Longitud de partida | 6.676 frames (E31) | 28.800 (tope de las reglas) | ×4,3 |
| Ritmo de la granja | 3.700 frames/s | 650 | ×5,7 |
| Multiplicador de Faynt en b-directo y b-exacto | 1 | 4, con K=4 cachés (C-13, [05](05_PREREGISTRO_E3_BORRADOR.md) §7.1) | ×1,9 en el cribado y ×2,15 en la confirmación |
| Dolphin en paralelo | 4 | 1 si el plazo no tolera carga ([performance.md](../sources/mateo19182__melee-llm/docs/performance.md) L28) | ×4 |

Con todos los supuestos prudentes, el cribado sale en 75,6 h y la confirmación en **330,8 h de pared** (anexo §6). La confirmación con 1.200 por brazo es el componente más caro de toda la ruta, el triple por brazo de lo que habría sido con las 400 que proponía la ruta. **Antes de sellar E3-2 hay que medir en esta máquina los frames/s por brazo**: Faynt × K, predictor y rival (B4).

## 6. Comprobación una por una de las estimaciones de la ruta

Fuente de los recálculos: [`anexos/R7_checks_output.txt`](anexos/R7_checks_output.txt).

| # | Cifra de la ruta (línea) | Fórmula | Fuente primaria | Recálculo R7 | Veredicto |
|---|---|---|---|---|---|
| 1 | 57 min para validar los seis checkpoints de una semilla en 333 partidas ([RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md) L28) | 246,85 × 333/24 | [result.json](../evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json) `total_seconds` | 3.425,0 s = 57,08 min | **Matizada (C-10).** Es una cota superior para un conjunto de métricas que ya no se quiere. La aritmética es correcta, pero (a) **el 93 % del tiempo es W0-S-AR**: 86,6 % de `present_q` y 6,7 % de `oracle_u`, sumando los dos encoders. W0-S-AR es justo el brazo que la ruta abandona, y lo mismo pasa con el encoder alternativo. Sin W0-S-AR, la misma medida da 3,8 min por semilla con los dos encoders y el arranque incluidos (R10 §1.6), y 1,5 min con solo q y W1-L base. (b) Las anclas son de paso 1 con h ≤ 13, y el contrato nuevo necesita h=19. (c) Se midió en la GPU local con `present_q` a batch 64. (d) El contrato nuevo **no está medido**: solo hay NLL de q, y faltan h19, `I_human`, ECE, riesgo y cobertura, q-act y q-seq, el predictor directo con q y la curva de datos. (e) Solo cubre el 10,6 % de las anclas (85.248 de 805.808). (f) Escalar los 2,57 s fijos también por 333/24 sobrestima en ~33 s |
| 2 | 4,8 h para las cinco semillas (L28) | 5 × 57,08 min | ídem | 4,757 h | **Matizada** por las mismas razones. Para q, W1-L y directo en una pasada son unos 15–30 min |
| 3 | «246,85 s medidos para 24 partidas» (L28) | — | ídem | 246,850 s, 24 partidas, 256 anclas, `cuda`, batch 512 | **Confirmada** |
| 4 | «La proyección anterior asignaba 35,6 horas remotas a la validación» (L28) | `probe_s × 805.808/4.179`, sumado sobre 125 runs | [VALIDATION_COST_PROJECTION.json](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.json) | 35,603 h | **Confirmada.** No es comparable con los 57 min: aquella cifra cubre 125 runs, todas las anclas y todas las variantes |
| 5 | 18 min por ejecución de q en la 4090 (L36) | 45,064/2000 × 48.828,125 | [RUNPOD_4090_CAL_SUMMARY.json](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.json) `total_seconds` | 1.100,2 s = 18,34 min. Separando lo fijo de lo variable, 7,48 + 37,588/2000 × pasos = 15,42 min. Con el throughput de bloque p10–p90, 14,1–16,0 min de entrenamiento puro | **Confirmada como cota conservadora.** No incluye la sesión de pod (0,32 h), la evaluación final ni la variabilidad térmica. Vale para el encoder base; el alternativo sale ×1,25 |
| 6 | 1,5 h para las cinco semillas de q (L36) | 5 × 18,34 min | ídem | 1,528 h; 1,285 h separando lo fijo | **Confirmada** |
| 7 | «45,064 s por 2.000 pasos de 1.024» (L36) | — | ídem | `total_seconds` 45,064; `train_seconds` 37,588 | **Confirmada.** Es el tiempo de proceso completo, no el de entrenamiento. La tabla de [RUNPOD_4090_CAL_SUMMARY.md](../evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) da 37,59 |
| 8 | «50 M de muestras del preregistro original» (L36) | — | [PREREGISTRATION.md](../evidence/E1/PREREGISTRATION.md) L51 | 50 M por modelo de puerta | **Confirmada.** El contrato reducido usaba 5,0 M ([CONTRACT.md](../evidence/E1/reduced_predictability/CONTRACT.md) L13) |
| 9 | La curva de q al 10 y al 30 % cuesta «menor que la fila anterior» (L37) | — | — | 0,611 h si los pasos son proporcionales a los datos; 3,06 h (2 × 1,528) si se mantienen los pasos | **Falsa con el preregistro vigente (RC-8).** El preregistro fija 50 M de muestras por modelo, así que cada run de la curva cuesta lo mismo que uno al 100 %. Con el inventario de 06 (6 runs) son 1,834 h, más que los 5 runs de q. Solo sería más barata con otra política de pasos, que habría que enmendar y preregistrar. En la primera pasada lo di como «matizada»: lo corrijo |
| 10 | Predictor directo «sin perfilar en la 4090» (L38) | — | [compute_log.jsonl](../evidence/E1/compute_log.jsonl) | No hay perfil en la 4090. Sí hay humo local: 63,3 s frente a 28,0 s de q, cociente 2,26 | **Confirmada.** EST de R7: 34,7 min por run y 2,9 h las cinco semillas, INFERIDO |
| 11 | W1-L, «139,7 s por 2.000 pasos, medido» (L39) | — | RUNPOD json | `total_seconds` 139,674; `train_seconds` 131,79 | **Confirmada.** Con 50 M: 56,8 min por run y 4,74 h las cinco semillas |
| 12 | Alquiler de 0,89 USD por hora (L41) | — | RUNPOD json; web, 2026-11-22 | 0,89 USD/h | **Confirmada.** Secure Cloud sigue a 0,89 y Community Cloud está a 0,34 (web) |
| 13 | La GPU local es «entre 6,6 y 13,5 veces más lenta según la familia» (L41) | cociente de muestras/s | RUNPOD json `portable_speedup` | 6,58–13,54×; q base 8,42× | **Confirmada.** Es un cociente entre entornos distintos (Windows con Torch 2.10 frente a Linux con Torch 2.9.1). El intervalo térmico conservador es 5,65–18,72× |
| 14 | «Todo el bloque cabe también en la GPU local» (L41) | horas de la 4090 × cociente | ídem y [CALIBRATION_RESULTS_LOCAL.json](../evidence/E1/reduced_predictability/CALIBRATION_RESULTS_LOCAL.json) | q 11,45 h, curva 4,58 h, directo 24–39 h, W1-L 57,7 h | **Matizada.** Cabe en dinero, pero son más de 95 h con W1-L, en un portátil que llegó a 86 °C con throttling |
| 15 | «Frente a un 0/48 basta un 8/48 para descartar la igualdad» (L63) y «p < 0,01» ([RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) L38) | Fisher exacto bilateral | cálculo | 8/48: p = 0,0057. 7/48: 0,0124. 6/48: 0,0265 | **Confirmada.** Con α = 0,05 ya bastan 6/48. Ojo: frente a 42/48, ni 36/48 se distingue (p = 0,19) |
| 16 | Fase 3, «coste HIP: entre 30 y 60 horas de núcleo por demora» (L68) | — | [DECISION.md](../decision/DECISION.md) L82 | La HIP existe, pero era para E3 con unas 2.000 partidas y una sola D. Con los tamaños canónicos de 05 (RES-7), el cribado tiene 3.264 partidas y la confirmación 12.480 (1.200 por brazo). En la granja eso son 1,6–25,5 h y 6,3–111,7 h de pared (§5.3) | **Matizada / no verificable.** La HIP no incluye el multiplicador K de Faynt ni la confirmación de 1.200 por brazo, que es lo que domina el coste |
| 17 | Fase 0.4, «256 anclas fijas por partida en vez de las 805.808 de la validación completa» (L25) | — | §4 | 805.808 es el total, no una cifra por partida; 333 × 256 = 85.248 es el 10,6 %. El IC de la cobertura se ensancha de 0,0023 a 0,0028 y el del riesgo de 0,0006 a 0,0016 | **Matizada.** 256 sirve para dinámica y acierto; para riesgo y cobertura conviene 1.024 |
| 18 | Validar W0-S-AR suponía «24 de las 35,6 horas» ([RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) L71) | — | VALIDATION_COST_PROJECTION.json | 23,953 h | **Confirmada** |
| 19 | Fase 4: «requiere GPU durante días y no está presupuestado» (L80) | — | E32 del autor | 25,5 h por 1.000 pasos PPO en una RTX 3090 (E32 L19 y L55) | **No verificable.** Es coherente con «días» si hacen falta varias etapas de demora. Además necesita la ISO, así que no puede ir en GPU alquilada (§1) |
| 20 | T-04 / decisión 1: «Las puertas offline no pueden confirmarse dentro del presupuesto» ([RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md) L11) | — | §5.2 | Con los recortes de la propia ruta (sin W0-S-AR ni el encoder alternativo), la fase 1 offline cuesta 6,7–21,4 h, muy por debajo de las 75/80 h globales y dentro de las 22/25 h de 06, salvo si x ≥ 0,15 en `q_route` | **Falsa (C-11).** Las puertas offline sí caben. El argumento coherente para pedir la ISO ya no es de coste: A0/A1 contestan antes y con menos supuestos si a Faynt le sirve el presente (RES-1) |
| 21 | Fase 3, «Confirmación: 400 partidas por brazo» (L64) | — | [05](05_PREREGISTRO_E3_BORRADOR.md) C8 y §7.1; D-7 sellada | 1.200 por brazo y 12.480 partidas en dos D | **Falsa (RES-7).** Rebaja un mínimo sellado de 1.000 por brazo. Las horas de §5.3 usan 1.200 |

`RUTA_SOTA_HALLAZGOS.md` no marca ninguna cifra como EST. Sus cifras numéricas que tocan coste o potencia son las filas 15 y 18.

### 6.1 Cifra de la ruta que es falsa tal como está escrita (RC-1, C-1)

**«Faynt gana 48/48 sin demora y 0/48 con un frame. Con su último mando propio recupera 42/48 a un frame, 20/48 a dos y 0/48 desde cuatro»** ([RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) L29). Y en la fase 2.3: **«Faynt sin demora, con un frame y con `own=1` […] Deben salir resultados del orden de 48/48, 0/48 y 42/48»** ([RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md) L51).

La fuente primaria dice otra cosa.

- **Quién juega.** Son partidas del checkpoint `yoshi-rl-1`, paso 1000: un **Yoshi** entrenado con PPO por Mateo a partir de Faynt-10M-Arena. Ese checkpoint no está publicado (RC-1).
- **Contra quién y dónde.** Contra `phillip:fox_d18_vs_yoshi_v3`, en la granja.
- **Qué daba el modelo publicado.** El Faynt Arena de partida, en Yoshi, ganaba **11/48** sin demora y 0/48 a 1 y a 10 frames.
- **Fuente.** [E32-yoshi-rl.md](../sources/mateo19182__melee-llm/docs/experiments/E32-yoshi-rl.md) L6 y L115-122, en el clon `f274f930508af32498912d4583ed6040c7d196b9` (RC-3). DOCUMENTADO POR EL AUTOR.
- **De dónde viene el error.** De [research/landscape_2611/SYNTHESIS.md](../research/landscape_2611/SYNTHESIS.md) L22-23.

Nadie ha medido Faynt Fox contra Fox con demora ni con `own=1`. Consecuencias para el presupuesto:

1. La prueba de cordura es la puerta A1 de 05: Arena Yoshi contra `fox_d18_vs_yoshi_v3`, con 11/48 → 0/48 → 0/48 como expectativa (RES-6). Ya está contada en el cribado de 3.264 partidas.
2. La línea base Fox se mide en A0 (2.016 partidas, §5.1) antes de dimensionar el cribado. Si `own=1` a D=4 gana ≥ 24/48 contra `plat`, el cribado pasa a 200 partidas por celda (RES-7, PROPUESTA de R10). Con 200 por celda, el cribado de 05 pasa de 3.264 a unas 13.600 partidas (3.264 × 200/48), es decir, de 1,6–25,5 h a 6,7–106 h (EST lineal).

## 7. Supuestos sobre otros roles

- **SUPUESTO sobre R6** ([06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §3.3 y RES-4): G1-q (ii) se lee sobre la acción futura del rival, con q-act o con el predictor directo más q-seq, frente a la tabla recalculada sobre las mismas anclas, con el umbral en V_a (163 partidas) y la evaluación en V_b (170). El evaluador de §3 lo soporta con `q_act_rc`, `direct_qseqK`, `table_rc` y el campo `games` dividido.
- **SUPUESTO sobre R2** ([02](02_MODELO_DEL_RIVAL_Q.md)): `q_route` con q-seq y q-act sobre el encoder base, muestreador Q-OPEN-SEQ y 11 runs (5 + 3 + 3), igual que el inventario de 06. El sobrecoste x de las cabezas no está perfilado. Lo trato como parámetro (§5.2).
- **SUPUESTO sobre R5** ([05](05_PREREGISTRO_E3_BORRADOR.md)): cribado de 48 por celda y 3.264 partidas, confirmación de 1.200 por brazo y 12.480 partidas en dos D, Dolphin `RT-slow` con 200 por brazo. Las horas de §5.3 escalan linealmente si cambian.
- **SUPUESTO sobre R4**: Phillip `plat` y `gm` juegan Fox en la granja con `DelayedAgent` (05 lo marca NO VERIFICADO). `cpu:9` solo juega en Dolphin (RC-2).
- **SUPUESTO sobre R8**: el coste del entrenamiento del brazo c y del RL está en [08](08_AJUSTE_DE_POLITICA_Y_RL.md). Aquí solo doy la cifra del autor como orden de magnitud.

## 8. Backlog y decisiones del usuario

| # | Tarea | Depende de | Coste (EST/HIP) |
|---|---|---|---|
| B0 | Comprobar si la granja corre en una máquina Linux con GPU propia (¿WSL2 en el portátil?) con la ISO local | ISO | Horas-persona; es el primer riesgo de A0 |
| B1 | Implementar `focal_plan.py`, `focal_eval.py` y `focal_aggregate.py` según §3, con las pruebas de aceptación (a)–(c) | Sello del snapshot con la corrección de dispositivo | 8–16 h-persona (HIP); prueba (c): < 1 min de GPU local |
| B2 | Bloques `q_act_rc`, `q_seq_chain` y `direct_qseqK`, más riesgo, cobertura y ECE para q y para el directo | B1 y `q_route` (R2) | Incluido en B1 |
| B3 | Perfiles de 2.000 pasos del predictor directo y de `q_route` en la 4090; reproyectar §5.2 y aplicar S1 de 06 si x ≥ 0,15 | Que A1 muestre efecto y el contrato de la fase 1 esté sellado | 0,04 h + 0,32 h de sesión ≈ 0,32 USD |
| B4 | Medir en esta máquina los frames/s por brazo de Faynt × K, predictor y rival. Lo mide A0 de paso | B0 | Incluido en A0 |
| B5 | A0: 2.016 partidas | B0 | 0,9–5,9 h de pared (EST) |
| B6 | A1: 1.152 partidas, con perfil previo de la imitación con K=4 | B5 | 3,1–7,4 h de pared (EST) |
| B7 | Decidir si se conserva el volumen de red de RunPod | — | ≥ 3,5 USD/mes según la tarifa web |

Decisiones del usuario:

1. ¿Orden A0 → A1 → A2 (RES-1) o fase 1 offline primero, que no necesita ISO?
2. ¿A2 en la 4090 (6–19 USD) o en local (0 USD y 50–64 h de GPU, que no caben en las paradas de 06 contadas en horas de reloj)?
3. ¿Se mantiene la regla de no subir la ISO a terceros? Si se relaja, A0, A1, E3 y el RL podrían ir a GPU alquilada.
4. ¿m=1.024 para riesgo y cobertura y m=256 para el resto?
5. ¿Conservar o borrar el volumen de RunPod?

## Reconciliación con R10 y con otros roles

| Elemento | Estado en 07 |
|---|---|
| RC-1 / C-1 (E32 es de un Yoshi) | Incorporada en §6.1 y en la cabecera |
| RC-2 / C-9 (`cpu:9` solo en Dolphin; Linux y CUDA para la granja) | Incorporada en §1 y §5.3 |
| RC-3 / C-17 (clon de melee-llm en `f274f930`) | Incorporada: todas las citas de melee-llm son del clon `f274f930`. RES-8 (fijar `ef8ff4ac`) no cambia ninguna cifra mía |
| RC-4 (granja con CUDA y Linux; simulador con ISO) | Incorporada en §1: A0, A1, E3 y RL no van a GPU alquilada mientras rija la regla de la ISO |
| RC-5 / RES-9 / C-8 (Phillip a 21 frames; igualdad de demora solo a D=18) | Incorporada en §5.3, fase 5: 400 partidas, no 600 |
| RC-7 / C-7 (q da marginales de mandos y la tabla acciones) | Incorporada en §3.2: bloques `q_act_rc` y `direct_qseqK`, horizontes según RES-2 |
| RC-8 (la curva de datos no es más barata) | Incorporada en §5.2 y §6, fila 9. Corrige mi primera pasada |
| RES-1 (orden A0 → A1 → A2) | Incorporada en §5, §5.1 y §8 |
| RES-2 (convención de demora) | Incorporada en §3.2 |
| RES-4 (V_a = 163, V_b = 170, `q_route`) | Incorporada en §3.2 y §4.2 |
| RES-6 (cordura del arnés) | Incorporada en §6.1 y §5.3 |
| RES-7 (48 por celda, 3.264; 1.200 por brazo) | Incorporada en §5.3, §5.4 y §6, filas 16 y 21 |
| RES-10 (21,4 h frente a 15,8 h) | Incorporada en §5.2. Tras aplicar RC-8 y el inventario de 06, mi cifra prudente baja de 15,8 a 14,3 h. La diferencia con 21,4 h es de convención: evaluación local frente a la 4090, y cota W0-S-AR frente al cociente medido. Propongo mantener las paradas de 06 y añadir el perfil de `q_route` antes de F1-QC. **Desacuerdo menor:** 06 no cuenta la sesión de pod |
| RES-11 (idioma) | Cumplida |
| RES-3, RES-5 (brazos e ítems) | No aplica a las cifras de 07, salvo por los multiplicadores de K (§5.4) |
| C-10 (57 min) | Incorporada en §6, fila 1: 93 % W0-S-AR, contrato nuevo sin medir y 10,6 % de las anclas |
| C-11 (T-04) | Incorporada en §6, fila 20 |
| C-12 (multiplicidad y potencia del cribado) | No aplica: es de R5. Las horas escalan con sus tamaños |
| C-13 (coste de K hipótesis con Faynt) | Incorporada en §5.3 y §5.4 (multiplicador ×4 y `RT-slow` a 4 × 8,1–11,5 ms) |
| C-6 (sonda de W1-L) | Incorporada en §3.2, bloque `w1_probe`, con las métricas de C-6 |
| C-2, C-3, C-4, C-5, C-14, C-15, C-16 | No aplican a 07 |

**Un matiz sobre R10 §1.6.** R10 da 3,8 min «sin W0-S-AR» para 333 partidas. Esa cifra cuenta los dos encoders y el arranque. Con solo los modelos base que conserva la ruta salen 1,5 min. Las dos son correctas; miden cosas distintas.

## Qué no se pudo verificar

- El tamaño real del volumen de red conservado y su coste acumulado: la API no lo expuso ([VALIDATION_COST_PROJECTION.md](../evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md) L78).
- El coste del predictor directo y de `q_route` en la 4090, y el coste de evaluarlos con K cadenas. Solo hay un cociente sacado del humo local en otra caché.
- La duración de la campaña de latencia que hay que repetir en la fase 0.
- El ritmo de partidas en una máquina propia. Todas las tasas de la granja y del simulador son del autor, en su hardware (RTX 3090 en E32). Tampoco sé si la granja corre en WSL2.
- La longitud media de una partida Fox contra Fox entre bots. Uso la de E31, que es de Yoshi contra Fox, y la humana como alternativa.
- El coste de bifurcar el simulador por frame en A1 y si Faynt se evalúa una vez o K veces por frame en b-exacto-imitación.
- Que Community Cloud a 0,34 USD/h cumpla los requisitos de `pod_create.sh`.
- La varianza dentro de partida de la NLL de q: no hay datos por ancla en la evidencia.
- No abrí ningún split de test ni la reserva. Tampoco abrí `evidence/E1/splits.jsonl` ni `parsed_index.jsonl`, porque contienen metadatos de test; los frames por partida salen de `per_game_reliability.csv`, que es solo val.

## Qué cambiaría esta conclusión

- Si el perfil de `q_route` da un sobrecoste x ≥ 0,15, la proyección de 06 supera su stop S1 y hay que recortar F1-QC. Con x ≥ 1 supera también el tope de 25 h.
- Si el perfil del predictor directo en la 4090 supera unos 185 s por 2.000 pasos, el escenario prudente de R7 se queda corto.
- Si A0 muestra que `own=1` a D=4 gana ≥ 24/48, el cribado sube a 200 partidas por celda (×4,2) y E3 pasa a cientos de horas.
- Si la granja no corre en una máquina propia, A0 y A1 no tienen coste estimable hasta portarla. O el usuario relaja la regla de la ISO.
- Si Faynt con K=4 corre por debajo de 650 frames/s, la confirmación de 1.200 por brazo supera las 330 h y habrá que recortar D o rivales antes de sellar E3-2.
- Si el contrato nuevo exige `I_human` en todos los bloques, el coste de evaluación se duplica, aunque sigue siendo pequeño.
