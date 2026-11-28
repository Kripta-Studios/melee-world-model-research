# W0-S Direct h=1: puerta offline

Estado: **STOP antes de juego**. No se lanzó ninguna partida ni se reservó hardware de granja para este brazo.
La prioridad de granja queda en el candidato Fox-Fox top-1.

## Variante fijada antes de medir

- Checkpoint: `direct_s0_20261121-150944`, paso 300, SHA-256
  `f49ebf6cc19a881fc5c90eb94e9d7b6c4cea84f140a12db04a43f9bd93064675`.
- Cabeza: h=1.
- Historia: 16 frames hasta F.
- Mando propio: `u_self(F+1)` ya decidido en la cola.
- Mando rival: `present_persist`, `u_opp(F+1) := u_opp(F)`.
- Los pasos posteriores de la entrada de controles se fijan a cero. La GRU causal de h=1 no puede leerlos.
- Intervención sobre Faynt: exclusivamente `p1.x` y `p1.y`.

## Puerta ejecutada

Comando, en WSL y CPU estricta con dos hilos:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/.venv/bin/python \
  research/yoshi_present/w0_parity.py \
  --checkpoint /mnt/d/melee-data/e1_runs_smoke/direct_s0_20261121-150944/ckpt.pt \
  --cache /mnt/d/melee-data/cache/e1_smoke \
  --faynt /home/alvaro/projects/ai/weights/faynt/Faynt-10M-Arena \
  --samples 64 --threads 2 \
  --out research/yoshi_present/w0_parity_result.json
```

La ejecución abrió una partida `val` (Dream Land), 64 anclas y cero datos `test`. No abrió la reserva independiente,
no ejecutó el simulador y no jugó partidas.

| Condición fijada | Resultado |
|---|---:|
| Identidad del checkpoint | PASS |
| Cabeza h=1 presente | PASS |
| Solo `val`, sin test | PASS |
| Invariancia al modificar toda la cola posterior al primer paso | PASS, máximo 0 |
| Máscara estricta `p1.x/y` | PASS, 0 violaciones |
| Salida real de Faynt entre las dos construcciones | PASS, máximo 0 (bit a bit) |
| Streaming frente a referencia batched, tolerancia 1e-6 | **FAIL**, máximo 3,8146973e-6 |

El fallo numérico supera el umbral fijado antes de la ejecución. Aunque la salida muestreada de Faynt coincidió
exactamente, no se relaja la tolerancia después de observar el dato. Por contrato, el resultado agregado es `STOP`.

### Paridad técnica suplementaria

El contraste original mezclaba un forward de referencia con batch 64 y 64 forwards streaming de batch 1. Ese
detalle puede cambiar el orden de reducción de los kernels CPU. Se ejecutó por separado una comparación con el mismo
batch 64, `float32`, tensores contiguos y construcción causal idéntica: diferencia máxima **0,0** (`PASS`). Por tanto,
el delta histórico de 3,8e-6 no demuestra fuga causal ni inestabilidad. Esta comprobación no reescribe el umbral ni
el veredicto histórico; solo separa paridad técnica de reproducibilidad numérica entre tamaños de lote.

Como diagnóstico no decisorio, el RMSE de coordenada a un frame fue 1,1913 para W0 y 1,4000 para persistencia
(`W0 - persistencia = -0,2087`) sobre estas 64 anclas Fox-Fox. El checkpoint fue entrenado en Fox-Fox; esta cifra no
establece comportamiento en Yoshi-Fox ni compensa la puerta fallida.

## Artefactos

- `w0_adapter.py`: construcción causal y adaptador streaming, sin código de granja.
- `w0_parity.py`: puerta offline CPU con guardas anti-test.
- `test_w0_adapter.py`: seis pruebas del contrato y de la puerta.
- `w0_parity_result.json`: evidencia máquina legible de la ejecución.
- `w0_technical_parity.py` y `w0_technical_parity_result.json`: control suplementario mismo batch/dtype.

La primera invocación de la puerta terminó antes de medir por una ruta de importación incompleta del helper de
Faynt. Se corrigió añadiendo explícitamente la raíz del repositorio al camino de importación, se añadió una prueba de
regresión y se repitió la puerta completa. El JSON corresponde únicamente a la repetición completa.
