# Faynt Arena con Yoshi bajo demora

Prueba local del 24 de noviembre de 2026. Faynt-10M-Arena juega Yoshi contra el Fox congelado de Phillip `fox_d18_vs_yoshi_v3`. La referencia de cordura del proyecto fija 11 victorias en 48 partidas sin demora y cero con uno y diez frames. Recuperamos las dos primeras celdas de WSL y ejecutamos la de diez frames en la RTX 5070 Ti Laptop. [Protocolo de referencia](../../ruta_sota/04_ARNES_DE_JUEGO_Y_DEMORA.md)

| Frames adicionales de demora | Victorias | Margen medio de stocks de Yoshi | Cambio medio frente a D=0 | Semillas con peor margen / igual / mejor |
|---:|---:|---:|---:|---:|
| 0 | 11/48 | −1,31 | referencia | 0 / 48 / 0 |
| 1 | 0/48 | −3,65 | −2,33 | 44 / 4 / 0 |
| 10 | 0/48 | −3,96 | −2,65 | 48 / 0 / 0 |

Las tres celdas reproducen los conteos de referencia. Cada una usa las semillas 10000–10047, ocho partidas por cada uno de los seis escenarios y ambos puertos. El análisis comprueba que cada semilla conserva escenario y puerto entre condiciones. Todas terminaron antes del límite de tiempo. En el arnés, D es la demora adicional de aplicación del mando de Faynt. Phillip mantiene su configuración en todas las partidas.

## Control exploratorio con el último mando propio

A D=1 repetimos las 48 semillas con `own=1`. En cada decisión, Faynt recibe como mando propio el último que eligió. Con la configuración habitual recibe el último que ya aplicó el juego. Conservamos el checkpoint Arena, el rival, la demora de ejecución y la asignación de escenarios y puertos.

Con `own=1`, Yoshi ganó **4/48** frente a **0/48**. El margen medio pasó de −3,65 a −1,94 stocks, **+1,71 stocks por partida**. El margen mejoró en 41 semillas y quedó igual en siete. Ninguna acabó por tiempo. El resultado sin demora fue 11/48 en las mismas semillas. La lectura competitiva se limita a este cruce y este checkpoint. Para atribuir una mejora a un predictor habría que compararlo directamente con el control que recibe su mando propio. [Resultados del control](own.json)

## Reproducción

Desde la raíz del repositorio, `bash ops/wsl/12_sanity.sh yoshi` en el entorno WSL configurado ejecuta las celdas de cordura que falten. El siguiente comando reproduce los conteos, los márgenes y las huellas SHA-256 a partir de los JSONL de esta carpeta.

```sh
python ops/wsl/summarize_yoshi.py research/yoshi_delay
python ops/wsl/summarize_yoshi.py research/yoshi_delay --own --delays 1
```

[Configuración y pesos](../../ops/route_lock.json) · [Resumen por celda](sanity.json)

Para repetir la partida exploratoria desde `melee-llm/train`, con las rutas y el entorno WSL de `12_sanity.sh`, cuatro hilos de Phillip y un directorio de salida nuevo:

```sh
PYTHONPATH=. ../vendor/Faynt-Tournament/.venv/bin/python -m farm.run \
  faynt:10M-Arena,delay=1,own=1/YOSHI phillip:fox_d18_vs_yoshi_v3/FOX \
  --games 48 --lanes 48 --seed 10000 --out ~/melee-data/r4/repeticion_y_d1_own1
```
