# Legibilidad de la animación actual en W1-L

La sonda MLP recuperó la animación del jugador propio desde H en el 14,84 % de los casos con W1-L y en el 98,61 % con la inicialización aleatoria. La ventaja del control fue de 83,76 puntos porcentuales, con un intervalo del 95 % de 82,52 a 84,99. La pérdida de legibilidad aparece en ambos jugadores y también tras la proyección. Esta comparación mide cuánto puede recuperar una sonda con un presupuesto fijo. El rendimiento en partidas sigue sin estimarse.

Las sondas se ajustaron en 512 partidas de R-PAR train y se evaluaron en las primeras 128 de V_a por SHA1. Se tomaron 16 anclas de cada partida y ambas perspectivas. Las 60 partidas de R-PAR ∩ V_a constituyen una lectura descriptiva del mismo panel. Los recuentos de aciertos coincidieron partida por partida en las 16 combinaciones de cada una de esas 60 partidas. Cada intervalo percentil usa 10.000 remuestreos pareados por partida. Se conservan juntas todas las anclas, cabezas, perspectivas y variantes de la partida. Los intervalos son condicionales a estos pesos y a esta inicialización.

| Panel | Código | Sonda | Jugador | W1-L, % [IC95] | Aleatorio, % [IC95] | Aleatorio − W1-L, pp [IC95] |
|---|---|---|---|---:|---:|---:|
| V_a-128 | H | Lineal | Rival | 12,33 [11,30, 13,40] | 87,87 [86,82, 88,87] | 75,54 [74,19, 76,86] |
| V_a-128 | H | Lineal | Propio | 12,28 [11,28, 13,33] | 87,57 [86,43, 88,67] | 75,29 [73,90, 76,66] |
| V_a-128 | H | MLP | Rival | 14,82 [13,67, 15,94] | 98,41 [97,95, 98,83] | 83,59 [82,42, 84,77] |
| V_a-128 | H | MLP | Propio | 14,84 [13,65, 16,06] | 98,61 [98,22, 98,97] | 83,76 [82,52, 84,99] |
| V_a-128 | Z | Lineal | Rival | 11,33 [10,40, 12,30] | 77,44 [76,12, 78,76] | 66,11 [64,65, 67,55] |
| V_a-128 | Z | Lineal | Propio | 10,30 [9,42, 11,21] | 78,20 [76,71, 79,64] | 67,90 [66,33, 69,38] |
| V_a-128 | Z | MLP | Rival | 10,77 [9,77, 11,79] | 95,85 [95,14, 96,51] | 85,08 [83,86, 86,30] |
| V_a-128 | Z | MLP | Propio | 11,45 [10,40, 12,55] | 94,75 [93,99, 95,48] | 83,30 [82,06, 84,57] |
| R-PAR ∩ V_a | H | Lineal | Rival | 12,34 [10,73, 13,96] | 88,59 [87,03, 90,05] | 76,25 [74,17, 78,33] |
| R-PAR ∩ V_a | H | Lineal | Propio | 11,88 [10,26, 13,49] | 87,40 [85,52, 89,11] | 75,52 [73,18, 77,86] |
| R-PAR ∩ V_a | H | MLP | Rival | 14,74 [13,07, 16,41] | 98,75 [98,18, 99,27] | 84,01 [82,34, 85,73] |
| R-PAR ∩ V_a | H | MLP | Propio | 14,74 [12,86, 16,67] | 98,65 [98,07, 99,17] | 83,91 [81,98, 85,83] |
| R-PAR ∩ V_a | Z | Lineal | Rival | 10,99 [9,64, 12,34] | 77,03 [74,95, 79,01] | 66,04 [63,80, 68,28] |
| R-PAR ∩ V_a | Z | Lineal | Propio | 10,21 [9,01, 11,46] | 77,97 [75,73, 80,26] | 67,76 [65,26, 70,26] |
| R-PAR ∩ V_a | Z | MLP | Rival | 11,35 [10,05, 12,71] | 96,25 [95,21, 97,19] | 84,90 [83,23, 86,56] |
| R-PAR ∩ V_a | Z | MLP | Propio | 12,03 [10,42, 13,70] | 94,58 [93,49, 95,68] | 82,55 [80,68, 84,38] |

H es el estado oculto que corresponde al final del bloque de cuatro frames. Z es el código después del proyector. Los modelos recibieron las mismas filas NC33 hasta F. No intervino la dinámica de W1-L. La cola humana es un proxy offline y queda fuera de las sondas. Se usaron 178 animaciones de ajuste y una clase adicional OTHER. Ninguna regla de selección depende de estos resultados.

Las métricas desglosadas y los estadísticos por partida están en `probes_l0.json`, `probes_l0.by_game.npz`, `probes_l0_rpar_va.json` y `probes_l0_rpar_va.by_game.npz`. Las listas de anclas se registran en `registry/baselines/probe_anchors_*.json`. Los criterios y la procedencia de la semilla 0 se describen en `AMENDMENTS.md`. La réplica de la ronda 2, que requiere partidas de V_b, permanece aplazada.
