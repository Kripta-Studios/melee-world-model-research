# Viabilidad de la granja Fox en Mac mini arm64

Prueba privada realizada por SSH el 28 de noviembre de 2026, en un directorio aislado del Mac mini. No se copió la
ISO ni se publicó ningún dato. Se transfirieron directamente 300 archivos ya extraídos (118 MiB; tar comprimido de
64.342.170 bytes, SHA-256 `4c8a049a…ed7ac99e`) para poder ejecutar el simulador real.

## Veredicto

- **Simulador/granja CPU: viable sin cambios de fuente.** `melee-brute` en la revisión fijada `090e54b…` compiló
  `libmelee_core.so` como Mach-O arm64 con Apple clang mediante `make -j4 python-release HOST_CC=clang`. La
  compilación tardó 0,63 s, usó como máximo 32,5 MB RSS y dejó el checkout limpio. El binding cargó por `ctypes`.
- **Dependencias Python: viables.** `uv sync --no-dev` de `melee-llm@ef8ff4a…` creó Python 3.12.16 e instaló
  `melee==0.47.6` y `melee-brute@090e54b`; `melee`, `melee_brute` y `melee_sim` importaron en arm64.
- **MPS existe, pero Faynt no es todavía un backend intercambiable.** PyTorch 2.15 detectó MPS y ejecutó un matmul,
  pero `train/farm/faynt.py` fija CUDA en el modelo, estados, caché, generador, streams y graphs, incluso en
  `EagerStep`. Portarlo exige un cambio separado con prueba de paridad; no conviene mezclarlo con esta habilitación.

La reproducción mínima del core ejecutó dos veces 8 carriles Fox-Fox × 600 pasos con idéntico digest
`85025280…d37cd`, a 7.988 y 8.241 frames/s. Los detalles estructurados están en [`viability.json`](viability.json).

## Comparación causal habilitada

[`causal_compare.py`](causal_compare.py) ejecuta una traza Fox-Fox con semillas, escenarios y mandos fijados; mide
el predictor causal congelado de desplazamiento frente a persistir el último desplazamiento y frente a cero. Corre
dos veces y exige igualdad exacta del digest y de todas las métricas. En el Mac (8 carriles × 1.200 pasos):

| método | RMSE de desplazamiento a 1 frame |
|---|---:|
| predictor causal Fox | 3,728167 |
| último desplazamiento | 3,729480 |
| cero | 3,775519 |

Las 9.600 anclas y la traza completa se reprodujeron exactamente; el resultado legible por máquina está en
[`result.json`](result.json). Es una comparación causal sobre una política de mandos guionizada, no una medida de
victorias de Faynt ni una sustitución del experimento controlado de juego.

Comando usado en el Mac, con rutas abreviadas bajo el directorio privado de la prueba:

```bash
python causal_compare.py \
  --weights fox_dxdy_1f.npz --predictor-module fox_displacement.py \
  --core melee-brute/build/melee_core/python-release/libmelee_core.so \
  --data msl-data --out result.json --batch 8 --steps 1200 --seed 10000
```

El archivo de prueba [`test_causal_compare.py`](test_causal_compare.py) valida que los tres RMSE se calculen sobre
los mismos targets. Ningún archivo de `pilot/e1` ni gate fue modificado.
