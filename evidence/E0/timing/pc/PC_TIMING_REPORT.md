# E0 timing · campaña turbo en PC

Auditoría de solo lectura, 2026-11-21. No se relanzó ningún benchmark ni se modificaron los JSONL crudos.

## Resultado

La campaña lanzó **99 procesos** (21 de wrapper y 78 de predictor), todos con `rc=0`; `stderr.log` está vacío y
`commands.log` termina en `CAMPAIGN DONE`. Esto confirma el fin del driver, pero no una matriz íntegra: nueve
ejecuciones del predictor alcanzaron su límite interno de 160 s (`truncated=true`), por lo que faltan 15 de los
396 registros `present` esperados y otros nueve tienen `n=38–109`, no 150.

La conclusión de latencia es nítida:

- **Ruta rollout completa:** ninguna configuración CPU o CUDA cabe en **10 ms p99**, para ninguna demora
  `D={6,12,18}`. Incluso la mejor configuración de cada grupo queda entre 14,2 y 71,7 ms p99 según repetición.
- **Predictor directo P1:** sí puede caber, pero no equivale al rollout. En CPU a dos hilos, las tres
  configuraciones probadas cumplen en las tres repeticiones; en CUDA, GRU cumple. Las variantes CPU a un hilo y
  `tx_kv` CUDA quedan `LIMITE` por anomalías grandes en la repetición 0.
- **Wrapper sintético a 10 ms:** `zero` y `const4` cumplen p99. `heavytail`, `exceed14`, `anytime13` y `pycpu` no.
  El wrapper usa fallback, pero en este PC la aceptación del fallback ocurre después de 10 ms con suficiente
  frecuencia como para dejar p99 entre 10,65 y 16,07 ms.

## Predictor: comparación con 10 ms p99 por demora

Cada celda es una configuración `(core, impl, hilos, q)` agregada sobre repeticiones. `SI` exige que la peor
repetición sea ≤10 ms; `NO`, que incluso la mejor sea >10 ms; el resto es `LIMITE`.

| dispositivo / ruta | configuraciones por D | D=6 (SI/LIM/NO) | D=12 | D=18 |
|---|---:|---:|---:|---:|
| CPU rollout | 32 | 0 / 0 / 32 | 0 / 0 / 32 | 0 / 0 / 32 |
| CUDA rollout | 4 | 0 / 0 / 4 | 0 / 0 / 4 | 0 / 0 / 4 |
| CPU direct | 6 | 3 / 3 / 0 | 3 / 3 / 0 | 3 / 3 / 0 |
| CUDA direct | 2 | 1 / 1 / 0 | 1 / 1 / 0 | 1 / 1 / 0 |

Mejor configuración de cada familia; p99 **mínima / mediana / máxima** entre repeticiones, en ms:

| familia | D=6 | D=12 | D=18 |
|---|---|---|---|
| CPU rollout | `tx_kv fast, 2h, open`: 14,19 / 15,37 / 17,03 | `gru fast, 2h, open`: 25,17 / 26,71 / 28,35 | `tx_kv fast, 1h, open`: 28,58 / 30,24 / 31,90† |
| CUDA rollout | `gru fast, open`: 19,25 / 20,61 / 24,18 | `gru fast, open`: 29,91 / 32,80 / 36,03 | `gru fast, open`: 41,41 / 45,44 / 71,74 |
| CPU direct | `mlp fast, 2h`: 3,58 / 4,36 / 4,76 | `mlp fast, 2h`: 3,58 / 4,21 / 5,69 | `mlp fast, 2h`: 3,72 / 3,95 / 4,99 |
| CUDA direct | `gru fast`: 6,15 / 6,32 / 6,69 | `gru fast`: 6,53 / 6,67 / 7,96 | `gru fast`: 6,56 / 6,60 / 6,75 |

† Solo dos repeticiones: el registro D=18 de `rep=0` falta. En total hay **132 configuraciones únicas**:
117 registros en `rep=0` y 132 en cada una de `rep=1,2` (381 registros, 56.478 decisiones). Los nueve registros
parciales son ocho rollouts CPU de un hilo y un rollout `tx_kv` CUDA, todos de `rep=0`. El p99 guardado se
recalculó desde cada `raw_total_ms`: error máximo absoluto **0 ms**.

## Wrapper sintético

Tres repeticiones y 1.800 decisiones por repetición/configuración: 21 runs, 37.800 decisiones, sin líneas JSON
inválidas ni errores del agente. La demora objetivo procede de `synthetic_agents.py`; el p99 es el de
`ready -> accepted`, no solo cómputo.

| agente (demora artificial) | p99 latencia min / med / max (ms) | p99 cómputo min / med / max (ms) | fallos de plazo / 5.400 | fallback principal | ≤10 ms en las 3 reps |
|---|---:|---:|---:|---:|---:|
| `zero`, hilo (0 ms) | 0,199 / 0,945 / 1,220 | 0,015 / 0,057 / 0,096 | 0 | — | SI |
| `zero`, inline (0 ms; referencia sin enforcement) | 0,139 / 0,215 / 0,249 | 0,079 / 0,090 / 0,123 | 0 | — | SI |
| `const4` (4 ms, libera GIL) | 5,837 / 6,057 / 6,198 | 5,270 / 5,271 / 5,389 | 1 (0,019 %) | — | SI |
| `heavytail` (4 ms + 2 % picos 12–30) | 10,652 / 10,725 / 11,079 | 18,760 / 21,809 / 22,296 | 198 (3,667 %) | 179 `repeat_last` | **NO** |
| `exceed14` (14 ms) | 11,389 / 11,404 / 11,468 | 14,681 / 15,373 / 15,505 | 5.400 (100 %) | 5.223 `repeat_last`, 177 neutral | **NO** |
| `anytime13` (13 ms, publica cada 1 ms) | 11,467 / 11,873 / 12,026 | 13,969 / 14,158 / 14,571 | 5.400 (100 %) | 5.397 `best_so_far` | **NO** |
| `pycpu` (5 ms + 3 % picos 12–20; retiene GIL) | 15,713 / 15,783 / 16,069 | 16,350 / 16,576 / 17,684 | 297 (5,5 %) | 86 `repeat_last` | **NO** |

`pycpu` muestra la limitación más importante del backend de hilo: si la política retiene el GIL, el hilo del
wrapper no puede imponer con precisión el plazo. `anytime13` conserva una respuesta parcial casi siempre, pero
la acepta tarde. En `exceed14`, la primera racha usa neutral hasta que existe un mando que repetir. Hay 21
`send_ts=null`, exactamente la última decisión de cada run, porque no existe un siguiente frame que la vacíe;
es un efecto de borde, no corrupción.

## Errores y límites de interpretación

- Plataforma observada: Windows 11, AMD64 Family 26 Model 68, PyTorch 2.10.0+cu128; GPU NVIDIA GeForce RTX
  5070 Ti Laptop. Pesos aleatorios: solo se mide coste, no calidad.
- No hubo Dolphin: el wrapper usa un bucle falso a 60 Hz y simula 3,3 ms de emulador con `sleep`.
  `applied_frame` es inferido y `applied_ts_ns` no existe.
- Esta campaña turbo solo ejecutó agentes sintéticos en modo `thread` y el baseline `zero inline`: no probó
  backend `process` ni un modelo `present:*` dentro del wrapper. Por tanto, predictor y overhead no constituyen
  una medida end-to-end conjunta.
- La ruta `direct` es P1, una sola pasada y solo `q=open`; su coste casi independiente de D no valida la calidad
  a esa demora ni sustituye el resultado del rollout.
- La repetición 0 contiene dos familias de outliers completos, no truncados: CPU-direct a un hilo da p99
  57,3–79,6 ms (reps 1–2: 4,0–7,7 ms), y `tx_kv` CUDA-direct da 85,3–93,6 ms (reps 1–2: 7,4–8,4 ms).
  Windows no aporta `loadavg`, así que la causa no puede aislarse con esta evidencia. No se descartaron.
- Nueve ejecuciones terminaron limpiamente después de truncar su barrido por el límite interno; sus nueve celdas
  parciales y las 15 ausentes impiden llamar “3 repeticiones completas” a todo el banco.

## Reproducción de la auditoría

El analizador usa solo la biblioteca estándar, lee los JSONL sin escribirlos y aplica interpolación lineal en
`(n-1)q` (la misma que los p99 almacenados):

```powershell
python evidence/E0/timing/pc/analyze_pc.py --wrapper $env:E0_TIMING_WRAPPER
```

Entradas fijadas por SHA-256:

- `commands.log`: `57562b29d533573116d0a48a3a9cc07978d507427e3852bf174611949a350182`
- `stderr.log`: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `present_raw.jsonl`: `4b32eac92913659f12c500b5d828cdf601f5e2852b48e1e1f1854a2136d02c59`
- raw externo `wrapper.jsonl` (`wrapper_raw_external`):
  `af1b50fea8eea93db134f288174cd6a4db8e3965d0e406bfe7ed252b7dfa8d87`
