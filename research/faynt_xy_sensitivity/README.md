# Diagnóstico Faynt Arena: sensibilidad a `p1.x,y`

Este directorio mide una sola pregunta offline: cuánto cambia Faynt-10M-Arena al conservar íntegro el estado y la
caché histórica de un replay, pero sustituir las coordenadas observadas del rival en el frame F por las coordenadas
verdaderas del frame F+1.

> **SENSIBILIDAD CON ORÁCULO; NUNCA DESPLEGABLE.** La rama intervenida lee el futuro realizado.

No es el experimento del predictor directo ni el del modelo del rival: no entrena ni evalúa ninguno de ellos. Es un
límite diagnóstico sobre si dos campos, por sí solos, pueden cambiar la salida de la política.

## Ejecución reproducible

Desde WSL, con el entorno ya instalado de Faynt Tournament:

```bash
cd /mnt/c/Users/Álvaro\ Schwiedop/Desktop/KriptaStudios/melee-world-model-research
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/.venv/bin/python \
  research/faynt_xy_sensitivity/run.py
```

El script rechaza datos `test`/independientes, exige CPU, comprueba Fox–Fox, limita PyTorch a dos hilos y escribe
únicamente agregados en `results.json` y `SUMMARY.md`; no guarda frames ni identificadores de replay.

Diseño por defecto: ocho partidas `val` elegidas sin reemplazo con semilla fija, calentamiento de 256 frames (la
capacidad completa de la caché de Faynt) y un ancla cada ocho frames. En cada ancla se clona la caché justo antes de
F, se verifica su igualdad tensor a tensor y se comprueba estructuralmente que sólo `p1.x,y` puedan diferir.

## Resultado cerrado (2026-11-28)

En 9.181 anclas de ocho partidas Fox–Fox de validación, la sustitución oráculo cambió la acción greedy en 41
casos (**0,447%**, IC 95% por bootstrap de partidas: 0,306%–0,559%) y la muestra acoplada en 53
(**0,577%**, IC 0,383%–0,754%). La distancia de variación total media fue 0,002062 para botones y 0,002815
para stick principal. `SUMMARY.md` contiene la lectura breve y `results.json` todos los agregados y cuantiles.

La corrida procesa 75.467 frames. La partida de Yoshi's Story requiere inyectar `melee.randall_position`: el
adaptador devuelve NaN deliberadamente si no recibe esa función, y esos NaN contaminan encoder, caché y logits.
El script ahora comprueba finitud del batch, encoder, hidden, caché KV llena y logits, además de comparar el clon de
la caché byte a byte (para no confundir payloads NaN idénticos con una clonación distinta).

## Ejecución reanudable

Para repartir las ocho partidas sin alterar la selección ni las semillas globales, cada proceso puede escribir un
shard temporal anónimo con `--game-index I --rows-out shard_I.json`. El script deriva el offset de muestreo de los
recuentos de anclas de las partidas anteriores, por lo que la aleatoriedad acoplada coincide con la corrida
monolítica. Tras completar exactamente los índices 0–7:

```bash
python research/faynt_xy_sensitivity/run.py \
  --merge-shards /ruta/a/shards --out research/faynt_xy_sensitivity
```

La fusión rechaza shards ausentes, duplicados, con diseño distinto, game index incorrecto o un número inesperado de
anclas, y escribe cada artefacto final mediante reemplazo atómico. Los shards contienen sólo métricas por ancla y el
índice 0–7 de la partida; no contienen frames, rutas, hashes ni identificadores de replay y no forman parte del
resultado versionable.

