# Diagnóstico observacional de gameplay del Fox propio

Fecha: 2026-11-29. Se leyeron exclusivamente los ocho replays autorizados bajo `own_fox_game/scored_release/games/<cell>/replays/`, y sólo después de existir el `result.json` de cada celda. No se modificaron partidas ni se usó GPU.

## Resultado principal

El candidato perdió las ocho partidas por 0–4. En las 32 pérdidas de stock:

- **7/32 (21,9 %) ocurrieron a 0 % y sin incremento de daño desde el respawn**.
- Esas mismas siete cumplen la etiqueta operacional `inferred_unassisted_death`: no recibieron daño en ese stock y el Fox estaba fuera del escenario en el último frame o durante al menos la mitad de los 60 frames previos.
- Esto es compatible con muertes no asistidas, pero **no prueba intención, causa ni un fallo concreto de recuperación**. Las otras 25 muertes acumularon daño y no se etiquetan como suicidios.
- La concentración fue 6/16 stocks en Battlefield y 1/16 en Final Destination. Con cuatro partidas por escenario es una descripción, no un efecto causal del escenario.

La exposición fuera del escenario no basta por sí sola para explicar las muertes a cero: el candidato estuvo offstage el 24,0 % del tiempo vivo en Battlefield y el 22,7 % en Final Destination, pese a la diferencia 6 frente a 1. Hace falta analizar secuencias concretas de recuperación, no sólo tiempo offstage.

## Por celda

Los "golpes" son clusters de frames consecutivos con aumento positivo de porcentaje; son un proxy y no el contador interno de impactos.

| celda | frames | daño causado / recibido | proxy golpes causados / recibidos | offstage vivo | offstage proxy accionable | muertes 0 % / sin daño / inferidas |
|---|---:|---:|---:|---:|---:|---:|
| cpu9_bf_p1 | 1.802 | 15,00 / 41,20 | 1 / 7 | 28,4 % | 29,9 % | 3 / 3 / 3 |
| cpu9_bf_p2 | 3.462 | 44,00 / 130,29 | 5 / 28 | 15,9 % | 14,3 % | 1 / 1 / 1 |
| cpu9_fd_p1 | 4.668 | 22,80 / 184,14 | 5 / 57 | 13,0 % | 13,0 % | 0 / 0 / 0 |
| cpu9_fd_p2 | 3.114 | 29,00 / 107,49 | 3 / 45 | 22,2 % | 21,9 % | 1 / 1 / 1 |
| faynt_bf_p1 | 2.439 | 14,00 / 160,15 | 2 / 17 | 24,2 % | 23,8 % | 0 / 0 / 0 |
| faynt_bf_p2 | 1.841 | 0,00 / 66,01 | 0 / 10 | 35,3 % | 34,5 % | 2 / 2 / 2 |
| faynt_fd_p1 | 2.633 | 0,00 / 219,90 | 0 / 33 | 33,0 % | 37,0 % | 0 / 0 / 0 |
| faynt_fd_p2 | 2.186 | 13,46 / 122,49 | 3 / 25 | 31,7 % | 35,6 % | 0 / 0 / 0 |
| **total** | **22.145** | **138,26 / 1.031,67** | **19 / 222** | **23,2 %** | **23,5 %** | **7 / 7 / 7** |

Contra CPU 9 causó 110,80 y recibió 463,12 de daño; contra Faynt causó 27,46 y recibió 568,55. En `faynt_bf_p2` y `faynt_fd_p1` no produjo ningún aumento de porcentaje al rival.

## Movimiento y mando

Sobre 22.137 frames vivos:

- El 23,23 % fue offstage. Entre frames del proxy accionable fue 23,46 %. El proxy significa vivo y sin hitstun/hitlag medido; **no es actionability exacta del motor**.
- La mediana de desplazamiento por frame varió entre 0,22 y 1,13 unidades según celda; la trayectoria acumulada fue 30.417,2 unidades. Incluye transiciones de muerte/respawn y es descriptiva, no velocidad voluntaria pura.
- Stick principal: neutral 33,7 %, derecha 19,4 %, izquierda 12,4 %, abajo 10,4 %; las cuatro diagonales sumaron 19,6 % y arriba 4,5 %.
- C-stick neutral 92,6 % de los frames vivos. El uso direccional restante fue escaso.
- Botones mantenidos: L 23,4 %, B 6,4 %, X 4,8 %, A 3,8 %, Z 0,7 %. Y, R y d-pad arriba fueron 0 % en estos juegos. Son fracciones de frames mantenidos, no conteos de pulsaciones.
- Los estados de acción más frecuentes varían por celda; los JSON conservan los 12 principales con ID crudo. No se asignan nombres ni causas sin una tabla de estados congelada.

## Definiciones y límites

- `death_at_zero_percent`: porcentaje del último frame antes de bajar el stock igual a cero.
- `no_damage_since_spawn`: suma de incrementos positivos de porcentaje durante ese stock igual a cero.
- `inferred_unassisted_death`: `no_damage_since_spawn` y offstage en el último frame o en ≥50 % de los 60 anteriores. Es una etiqueta conservadora y observacional.
- Offstage: vivo y `abs(x)` más allá de la cornisa principal (68,4 Battlefield; 85,5657 Final Destination), o `y < 0`.
- Daño: suma de deltas positivos de porcentaje sin cruzar un cambio de stock. No atribuye quién causó cada delta.
- Ocho partidas, una por celda: no permiten estimar tasas estables ni separar escenario, puerto, semilla y rival.

## Reproducción

[`analyze_replays.py`](analyze_replays.py) valida `result.json`, exige exactamente un replay por celda cerrada, aplica deduplicación rollback `LAST` mediante el parser E0 y escribe [`metrics/summary.json`](metrics/summary.json) más un JSON por celda. Los archivos fuente sólo se leen; ninguna ruta WSL se publica en los resultados.
