# Regresión de la granja · G-HIST-FARM

El 13 de diciembre de 2026 se reprodujeron las **11 victorias de 48** de Yoshi, con saldo de −63 stocks y media de −1,3125. Los tres controles de T-F0-14 pasaron en 638,20 segundos sobre la revisión `baba0580d0e1ac65181f1ff75dbeca0ead517b5d5378cfe1409ba7ae4363f672`. Esta comprobación establece la compatibilidad con los resultados publicados por el barrido. Ninguna partida de estos bloques interviene en la selección de modelos.

| Bloque | Árbol | Jugadores | Semillas | V–E–D | Stocks netos | Frames | Segundos de juego y carga |
|---|---|---|---|---:|---:|---:|---:|
| [B](../../registry/baselines/B.history.json) | Base | Arena Fox / Base Fox | 20144–20191 | 48–0–0 | +187 | 177067 | 124,74 |
| [P1](../../registry/baselines/P1.history.json) | Parcheado | Arena Fox / Base Fox | 20144–20191 | 48–0–0 | +187 | 177067 | 141,64 |
| [P2](../../registry/baselines/P2.history.json) | Parcheado | Arena Fox / Base Fox | 20144–20191 | 48–0–0 | +187 | 177067 | 141,65 |
| [P0](../../registry/baselines/P0.history.json) | Parcheado | Arena Yoshi / Phillip fox_d18_vs_yoshi_v3 | 10000–10047 | 11–0–37 | −63 | 393355 | 217,91 |

Todas las partidas concluyeron antes del límite de tiempo. El [protocolo previo](../../registry/baselines/G-HIST-FARM.json) fija un proceso de granja, grafo CUDA, 48 carriles, UCF, temperatura 1 y el orden B, P1, P2, P0. Se verificaron los pesos y perfiles del [inventario de rivales](RIVALS.md). Cada lanzamiento tiene una reserva exclusiva en disco. Solo hay una entrada de lectura del bloque histórico para T-F0-14.

## Comportamiento por defecto

T-REG-04 exigía igualdad exacta de B y P1. Tras ordenar por semilla y retirar únicamente `time` y `telemetry`, todos los bytes y la huella SHA-256 coincidieron. Las filas de la granja histórica contienen la puntuación y el desenlace, incluida la duración de cada partida. No incluyen la secuencia completa de mandos. T-DET-02 comprueba por separado la repetibilidad de la trayectoria con cinta.

T-DET-03 compara P1 y P2. El [registro de ruido](../../registry/baselines/T-DET-03.json) muestra cero cambios en las 48 filas y cero puntos porcentuales de diferencia. La observación se limita a estas dos ejecuciones y este emparejamiento, en el que Arena ganó todas las partidas.

## Referencia histórica T-REG-01

| Escenario | Victorias de Yoshi / 8 | Stocks netos |
|---|---:|---:|
| Battlefield | 1 | −12 |
| Final Destination | 2 | −11 |
| Yoshi’s Story | 2 | −9 |
| Dream Land | 3 | −8 |
| Fountain of Dreams | 1 | −11 |
| Pokémon Stadium | 2 | −12 |

Los ocho casos por escenario describen el desglose del único bloque autorizado. La demora propia de Phillip corresponde al rival de referencia. El jugador de interés usa la ruta de Arena de fábrica. Este resultado no prueba una mejora frente a los modelos de Mateo.

## Comprobación posterior sin repetir partidas

Se recalcularon las cuatro huellas desde las filas archivadas y se verificó el registro de acceso. El bloque está cerrado.

| Evidencia | SHA-256 |
|---|---|
| Protocolo en disco | `76e64ad8c6df5f18c6a755d410de43e13da6c6f12e432c366490b2b5df7fe3b9` |
| Filas canónicas B, P1 y P2 | `d44a78b9210ed20c96af475e16dd80d8dcd5e195a3e06653452935b635acd3d5` |
| Filas canónicas P0 | `634701d6aa322318694d201c0787f80c599ae0848a11ed205d9a25ccb1698045` |
| Línea base de ruido | `ccd7540b56930d8ec8f4e7565b8a9c1e1d1ac9ea0dcbd7f7ed6bcd75bf473d80` |
| `$DWM_DATA/technical/test-F0-14.hSUQ2URc` | `237d517d53104ca53d9d3e59f8cc84c517278ff4ae2873fade63b01e41eb8e43` |
