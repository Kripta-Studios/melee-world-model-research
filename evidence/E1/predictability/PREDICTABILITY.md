# E1: réplica de predecibilidad mecánica E0c

Tabla mecánica ajustada en train y evaluada en val; test no fue leído. IC95 percentil con bootstrap por partida.

| h | cobertura val | acierto comprometido | acierto decisión | diferencia | IC95 diferencia |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.1586 | 0.9852 | 0.5706 | +0.4146 | [+0.4126, +0.4166] |
| 13 | 0.0846 | 0.9867 | 0.4244 | +0.5623 | [+0.5599, +0.5646] |

## Alcance

- Caché verificada: `D:/melee-data/cache/e1_v1_trval`; 2199 train y 333 val.
- Contexto y umbral idénticos a E0c: acción, bin de action_frame, airborne, hitlag/stun; P(moda) >= 0,95 y n >= 20, con tabla independiente por puerto.
- Acierto de decisión usa el back-off E0c (acción actual y, si falta soporte, persistencia).
- Los estimadores agregan numeradores y denominadores por partida (ponderación por frames); los IC remuestrean partidas completas y mantienen juntos sus dos puertos.
- Pico RSS total observado: 1008.3 MiB; solo CPU/NumPy.
- `per_game.csv` expone los conteos que alimentan el bootstrap.

## Lectura

En E1 val, la tabla train etiqueta como comprometido el 15,86 % de los frames-puerto a h=7 y el 8,46 % a h=13. En esas ventanas el estado acierta ~98,6 %, muy por encima del resto, y por tanto replica la separación prioritaria de E0c.

La cobertura estima la frecuencia de contextos empíricamente comprometidos bajo esta distribución de partidas; no demuestra por sí sola que sean mecánicamente forzados ni se extrapola fuera de los personajes, niveles de habilidad y escenarios de E1.
