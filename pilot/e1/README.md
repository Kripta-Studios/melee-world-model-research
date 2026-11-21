# E1 · Entrenamiento y evaluación offline

Los replays, cachés y checkpoints viven fuera del repo, bajo `$E0_DATA`. El piloto GPU usa
20 partidas de entrenamiento y 6 de validación. La calibración de q usa las 2.199 partidas
de entrenamiento y 333 de validación del corpus ampliado. Las cuatro puertas confirmatorias siguen pendientes.

Preregistro sellado: `evidence/E1/preregistration.json` y `PREREGISTRATION.md`. El código no los toca. Sus
hiperparámetros fijos ya son los valores por defecto de `train.py` y están en `configs/*.json`: batch 1024, FP32
con TF32 apagado, SDPA MATH, AdamW (wd 0,01) + OneCycle con pico 1e-3 y 2 % de calentamiento, recorte 1,0, H = 16,
un modelo por brazo con token de régimen y máscara del rival con p = 0,5, K = 8 y checkpoint con menor pérdida en
val (evaluada cada 10 % de los pasos). Las métricas usan las anclas preregistradas cada 4 frames, tanto en suelos
como en modelos.

Entorno usado: `ebook-to-audio/.venv` (Python 3.12.13, torch 2.10.0+cu128, sin Triton, así que no hay
`torch.compile`), RTX 5070 Ti Laptop de 12 GB. Siempre con `-X utf8`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `e1common.py` | Rutas, split `A6-split-v1-E1`, **guarda anti-test**, disposición de filas y utilidades de run. Fija el protocolo de evaluación de E1 sobre el código de E0: horizontes de dinámica de E0 + {6, 12, 18, 19}, q en {1, 7, 13, 19}, anclas con historia 16 |
| `build_cache.py` | `.npz` → caché memmap con el **mismo formato que la de E0** (`export_cache.convert`) + `vocab.json` (solo train). Admite varios directorios de `.npz` (`$E0_DATA/parsed`, `$E0_DATA/e1/parsed`) y de `splits.jsonl` |
| `data.py` | Carga a tensores, ventanas sin fuga, perspectiva, régimen por muestra, objetivos, recompensa y retornos de V̂ (receta slippi-ai sin términos de modelado) |
| `models.py` | Encoder E común y los brazos W0-S, W0-S-anc (directo P2), q, BC, V̂ y W1-L; incluye `prereg16`, alternativa aislada para q con atención causal sobre H=16 y cuatro proyectiles |
| `lewm_module.py` | Copia MIT de le-wm `8edfeb33` (SIGReg, Attention, ConditionalBlock, Transformer, ARPredictor, MLP, Embedder) con su aviso de licencia. Único cambio: `einops` → reshape |
| `probes.py` | Sonda de colapso (f, erank, coseno medio, varianza por dimensión, clase C/D/OK) y SADL fiel al Algoritmo 1/apéndice B, desactivado por defecto |
| `train.py` | Entrena un brazo y lo evalúa en val. Escribe `config.json`, `train_log.jsonl`, `timing.json`, `metrics*.csv`, `eval_info.json`, `probe.jsonl` y `ckpt.pt` (el mejor en val; también `ckpt_last.pt`) |
| `evaluate.py` | Métricas **idénticas a E0** (`metrics.Acc`, `common.event_masks`, mismo formato de filas) + desglose comprometido / de decisión |
| `floors_e1.py` | Suelos de E0 (`floors.fit` / `floors.evaluate`, sin cambios) sobre el split de E1 |
| `report.py` | Comparaciones con IC95 bootstrap por partida (10.000 réplicas, semilla 20261121), según las definiciones del preregistro. Calcula las cantidades; no aplica umbrales |
| `final_eval.py` | Verifica el sello de la cohorte independiente y los hashes de los checkpoints antes de la evaluación confirmatoria |
| `e1b_throughput.py` | E1b: transiciones/s de π0 + W0-S en GPU, con y sin CUDA graphs, FP32 y BF16 |
| `smoke_all.sh`, `smoke_summary.py` | Humo completo y su tabla de costes |
| `configs/*.json` | Valores del preregistro por brazo (pasos = 50 M muestras / 1024 = 48.828; cabezas sobre encoder congelado: 9.766) |
| `tests/` | Suite CPU de formas, fugas, protocolo y regresiones de `prereg16`/proyectiles |

## Guarda anti-test

- `e1common.assert_split_allowed` recalcula el split de cada partida a partir del hash de su sha1. No se fía del
  índice: una partida de test etiquetada como val también lanza error. Lo contrasta además con los `splits.jsonl`.
- `build_cache.py` y `data.load_cache` llaman a esa guarda. Sin `--allow-test`, cualquier partida de test lanza
  `TestSplitAccess`.
- `train.py` no tiene `--allow-test`: argparse lo rechaza.
- La reserva A6 original está retirada. `final_eval.py` exige `--allow-test`, el sello del test independiente y que
  `evidence/E1/frozen_models.sha256` cubra los checkpoints. Cada acceso por esta vía se registra en
  `evidence/E1/test_access.jsonl`. El inventario previo de puertos está en `evidence/E1/administrative_access.jsonl`.
- `assert_no_test` de `pilot/e0/models/common.py` sigue intacto; hay un test que lo comprueba.
- Aviso: la caché de E0 (`e0_floors_v1`) contiene partidas que son test en E1 (D-3). E1 no la usa: construye su
  propia caché.

## Brazos y cómo lanzarlos

Todos con `PY=<python con torch>`, `E0_DATA=D:/melee-data` y `$PY -X utf8 pilot/e1/...`. Las cachés de E1 se
construyen una vez:

```bash
$PY -X utf8 pilot/e1/build_cache.py --out $E0_DATA/cache/e1_v1_trval          # train + val
$PY -X utf8 pilot/e1/floors_e1.py --cache $E0_DATA/cache/e1_v1_trval --name floors
```

| Brazo | Comando (además de `--cache $E0_DATA/cache/e1_v1_trval --seed S`) |
|---|---|
| q (G1-q) | `train.py --config pilot/e1/configs/q.json` |
| q prereg16 (comparación solo en val) | `train.py --config pilot/e1/configs/q_prereg16.json --projectiles <projectiles.npy>`; usa la misma caché base y sidecar `[N,4,7]` |
| W0-S-AR (G1-dyn, encoder E1-S) | `train.py --config pilot/e1/configs/w0s_ar.json --q-run <run q de la misma semilla>` |
| W0-S-anc (P2, directo) | `train.py --config pilot/e1/configs/w0s_anc.json` |
| W1-L (encoder E1) | `train.py --config pilot/e1/configs/w1l.json [--sigreg-lambda λ_E1-P] [--sadl]` |
| BC E-rand | `train.py --config pilot/e1/configs/head_frozen.json --arm bc --label bc_Erand` |
| BC E0 | `train.py --config pilot/e1/configs/bc_e2e.json` |
| BC E0b | `train.py --config pilot/e1/configs/bc_e2e.json --label bc_E0b --match-flops-of <run W1-L> --match-head-flops-of <run BC E1 congelado>` |
| BC E1 | `train.py --config pilot/e1/configs/head_frozen.json --arm bc --label bc_E1 --init-encoder <run W1-L>` |
| BC E1-S | `train.py --config pilot/e1/configs/head_frozen.json --arm bc --label bc_E1S --init-encoder <run W0-S-AR>` |
| q / V̂ sobre E1, E1-S | igual que BC con `--arm q` o `--arm vhat` |
| E2 (ajuste fino) | `--init-encoder <run W1-L> --encoder-lr-mult 0.1` (sin `--freeze-encoder`) |
| Fracción de datos | `--data-frac 0.1` / `0.3` (subconjunto determinista por hash del sha1; mismas muestras vistas) |
| Barrido de λ (E1-P) | `--sigreg-lambda {0.01,0.03,0.09,0.2,0.5}`; sonda en `probe.jsonl` |
| Flash (diagnóstico de E1-P) | `--attn flash --precision bf16` (Flash no admite FP32) |
| Informe | `report.py --floors <suelos> --runs <semillas> --model "w0s@I_full_present_q_mix" --spec g1dyn` (también `g1q_total` para la NLL conjunta, `g1q_nll` por componente, `g1q_act` y `commit`; o `--runs-b ... --model-b ...` para A frente a B, con `--confidence 0.9875` en G1-rep) |
| E1b | `e1b_throughput.py --cache ... --bc-run <BC E0> --w0s-run <W0-S-AR> --out evidence/E1/e1b.json` |
| Test final | Véase la secuencia sellada siguiente. `final_eval.py` exige tanto `--independent-test-seal` como `--final-run-plan`; repetir `--q-run` una vez por cada semilla de W0-S que use `present_q` |

E0b confirmatorio exige los dos `timing.json`: el del preentrenamiento y el de su cabeza congelada emparejada.
Calcula `ceil((FLOPs_pretraining + FLOPs_cabeza) / FLOPs_por_paso_E0b)`. Una llamada antigua con solo
`--match-flops-of` se rechaza; `--allow-legacy-e0b-match` la habilita exclusivamente para reproducir evidencia
histórica y registra `legacy_nonconfirmatory`, por lo que no puede alimentar G1-rep.

## Secuencia sellada de evaluación final

Esta secuencia se ejecuta una sola vez cuando el inventario independiente esté cerrado. Crear el sello de cohorte
no abre los NPZ: valida el plan fijado, el lock de los tarballs y los inventarios metadata-only, y genera también
`independent_test_seal.json.sha256`.

```bash
$PY -X utf8 pilot/e1/independent_test.py \
  --plan evidence/E1/independent_test_plan.json \
  --inventory evidence/E1/independent_test_inventory.jsonl \
  --historical evidence/E1/splits.jsonl \
  --out evidence/E1/independent_test_seal.json
```

Antes de cualquier acceso a la reserva hay que congelar **todos los checkpoints que se pasarán mediante
`--runs` y `--q-run`**. La guarda comprueba ese conjunto solicitado; no afirma que el sello enumere cualquier otro
modelo posible. No existe un comando `freeze_models.py`: el contrato es el archivo de texto
`evidence/E1/frozen_models.sha256`, una línea `sha256  ruta_absoluta_al_ckpt.pt` por checkpoint, sin duplicados.
En PowerShell puede generarse así, después de definir explícitamente la lista:

```powershell
$ckpts = @('D:\...\run_q_s0\ckpt.pt', 'D:\...\run_w0s_s0\ckpt.pt')
Get-FileHash -Algorithm SHA256 $ckpts |
  ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" } |
  Set-Content -Encoding ascii evidence/E1/frozen_models.sha256
```

El plan de corrida final también se prepara antes de abrir test y lleva un sidecar
`final_run_plan.json.sha256`. Su schema es `E1-final-run-plan-v1` y fija la lista exacta de runs, seeds, hashes de
checkpoints y muestras; el vocabulario train; y `train_layout` con `index_path`, `index_sha256`,
`layout_sha256`, `train_layout_sha256`, `n_train_games` y `n_val_games`. Las puertas base usan seeds 0..4; los
reemplazos 5/6 requieren motivo y evidencia sellada. Si se selecciona W0-S-anc, `w0s_selection` debe referenciar
evidencia val sellada cuyo `delta` supere su `threshold`; sin ella se usa W0-S-AR. El sidecar tiene el formato
`sha256  final_run_plan.json`.

Con cohorte, plan y checkpoints ya sellados:

```bash
$PY -X utf8 pilot/e1/final_eval.py --allow-test \
  --independent-test-seal evidence/E1/independent_test_seal.json \
  --final-run-plan evidence/E1/final_run_plan.json \
  --cache-out $E0_DATA/cache/e1_independent_eval \
  --parsed-dir <parsed_train> \
  --parsed-dir <parsed_train_ampliado> \
  --parsed-dir <parsed_reserva_independiente> \
  --runs <run_confirmatorio_1> <run_confirmatorio_2> ... \
  --q-run <run_q_de_seed_0> --q-run <run_q_de_seed_1> \
  --out $E0_DATA/e1_final
```

`final_eval.py` verifica y carga en CPU todos los `state_dict` antes de tocar la reserva. Al primer acceso crea
`evidence/E1/independent_test_opening.json` y su sidecar: una reanudación solo se admite con la misma cohorte,
plan, sello de modelos, vocabulario, layout train y ruta de caché. Desde ese momento `train.py` bloquea nuevos
entrenamientos. Si se reutiliza una caché ya construida, puede indicarse su manifiesto con `--cache-integrity`;
el índice train efectivo debe coincidir fila por fila con el layout congelado. La reserva A6 anterior no participa
en ninguno de estos pasos.

Nombres de fila en `metrics.csv`: `<label>@<régimen>_<variante>[_self|_opp|_mix]`, con la semilla en la columna
`seed`. Mismas columnas que E0 (`metrics.COLS`). Variantes de mandos:

- `oracle_u`: cota ORACLE.
- `persist_u`: misma información que los suelos.
- `shuffled_u`: control de acciones barajadas.
- `unk_opp`: O1, rival UNK.
- `present_persist`: mandos propios reales y rival persistente.
- `present_q`: mandos propios reales y rival muestreado de q en bucle cerrado, K = 8. `_mix` es el argmax de la
  mezcla de las K distribuciones, con ambos puertos: es la métrica primaria de G1-dyn del preregistro.

**Desglose comprometido / de decisión** (pedido tras E0c, `pilot/e0/predictability.py`):

- Definición idéntica a E0c. Contexto = (acción, bin de action_frame, airborne, hitlag > 0, hitstun > 0). Un frame
  está comprometido a horizonte h si en train P(acción mayoritaria en f+h | contexto) ≥ 0,95 con n ≥ 20.
- Añade los subconjuntos `committed`, `decision`, `event_committed` y `event_decision`, en modelos y suelos.
- No cambia ninguna fila existente ni ninguna métrica decisora.

## SADL opcional

`--sadl` añade a W1-L/SIGReg la Supply Regularizer del [Algoritmo 1 y apéndice B de
SADL](https://arxiv.org/html/2611.21596v1). Sin esa bandera no se instancia el término ni cambia la ruta de
entrenamiento. La implementación aplana `H` y `Z` en el mismo orden batch–tiempo, calcula capacidades en FP32,
usa covarianza `1/N`, `logdet` normalizado y CCA regularizada mediante Cholesky, y detiene el gradiente de la
demanda y del endpoint solo dentro de la Supply Regularizer. SIGReg conserva su gradiente normal en la pérdida
de demanda.

Los valores por defecto proceden de la Tabla 7: `--sadl-alpha 0.5`, `--sadl-gamma 9`, `--sadl-rho 1e-3`,
`--sadl-eps 1e-6` y `--sadl-lambda 0.01`. `--sigreg-lambda` sigue siendo el valor propio de E1-P (0,09 por
defecto), no el 0,03 del experimento robótico del paper. `D(0)` se evalúa una vez sobre un tensor nulo de igual
forma sin avanzar el RNG. El paper dice que se cachea para la configuración actual, pero no especifica la clave o
la invalidación de esa caché: aquí la caché es por instancia de `Stepper/SADL` y un cambio posterior de forma del
endpoint produce un error explícito. El alcance es diagnóstico; no modifica el preregistro ni activa SADL en los
entrenamientos existentes.

## Evidencia del humo en GPU

Con batch 1.024 se midieron 766 muestras/s para W0-S y 1.551 para W1-L. Las diez corridas de entrenamiento produjeron resultados. El script agregado terminó con código 127 en E1b y una segunda ejecución de E1b terminó con código 0. Los tiempos por brazo, el alcance de las pruebas y las hipótesis de la extrapolación se recogen en [el informe](../../evidence/E1/code_smoke/ANALYSIS.md) y [la tabla generada](../../evidence/E1/code_smoke/summary.json).

## Desviaciones y simplificaciones declaradas (también en `config.json` → `simplifications`)

- **Encoder.** Es el del preregistro: MLP por entidad → 1 capa de atención entre entidades (d = 64) → transformer
  causal temporal de 2 capas, d = 128, 4 cabezas. Pero el transformer temporal recorre **bloques de k = 4 frames**,
  y los 4 bloques de H = 16 se combinan en el tronco MLP; no recorre los 16 frames de una vez. Motivo: E es el
  mismo módulo para W1-L, cuyo paso es un bloque (contrato A4: `z (B, H/k, D)`). **Queda por decidir** si esto vale
  como lectura del preregistro o si hay que pasar el transformer a los 16 frames para los brazos no latentes.
- **Alternativa prereg16 (no sustituye el prototipo).** `configs/q_prereg16.json` habilita primero solo q: dos
  jugadores + cuatro proyectiles por frame, atención entre las seis entidades y transformer causal sobre H=16.
  Conserva `k = 4`, cuatro vectores z (frames 4/8/12/16), la misma dimensión de cabeza y solo los últimos cuatro
  mandos crudos que el prototipo, para que la comparación aísle el encoder y los proyectiles.
  Los proyectiles llegan en un sidecar con campos `(active, owner, type, pos_x, pos_y, vel_x, vel_y)`; `owner` se
  hace relativo a la perspectiva, `type` usa embedding y posición/velocidad escalas fijas 100/20. Esta variante es
  para comparación en validación y no modifica `configs/q.json` ni la calibración en curso.
- Sin las 4 ranuras de proyectil (no están en la caché de E0) ni Randall. Sin espejo. Contadores como Δ continuos
  (sin cabeza de modo). Sin ensamble de 5. Two-hot con 41 bins symlog en [−5, 5] (Huber con `--cont-head huber`).
- **W1-L.** Decodificador de campos sobre sg(z), con oculta de 256, para quedar en +7 % de parámetros frente a W0-S
  (2,32 M frente a 2,16 M, dentro de ±10 %). Sin cabezas de r, V o eventos. Solo se evalúa a h múltiplo de 4
  (4, 8, 12, 16 y 32). `present_q` no está implementado para W1-L ni para el directo: necesita el estado frame a
  frame; esos brazos tienen `present_persist` y `unk_opp`.
- **q.** Entrada residual del mando actual (copia de bits y celdas con un peso aprendido por horizonte; preregistro
  "u^riv_f como entrada residual"). En I_human ese término se anula.
- **SADL.** Reimplementación del Algoritmo 1/apéndice B contrastada contra la fuente primaria. Se limita a
  W1-L/SIGReg, queda desactivada por defecto y no constituye una enmienda del preregistro.
- **E1b.** Gatillos a 0 (π0 no los modela) y pesos de los runs de humo.
# RunPod

Offline staging, S3 preloading, immutable image/profile checks, extraction, and
the GPU smoke gate are documented in [runpod/README.md](runpod/README.md).

