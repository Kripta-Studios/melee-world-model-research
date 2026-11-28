# Auditoría complementaria de cobertura y precisión

Análisis descriptivo reproducido a partir de los conteos por partida de validación ya existentes. No abre replays, no toca la reserva independiente y no usa GPU.

Los IC de cobertura y precisión proceden de la fuente (semilla 20261121). El IC de retención se recalcula sobre pares de la misma partida (semilla 20261124).

## Puntos operativos

| h | umbral | cobertura (IC95) | precisión (IC95) | cobertura retenida vs h=4 | errores / millón elegible |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.95 | 0.2476 [0.2450, 0.2502] | 0.98446 [0.98403, 0.98488] | 1.000 [1.000, 1.000] | 3847.2 |
| 4 | 0.99 | 0.1189 [0.1169, 0.1210] | 0.99817 [0.99800, 0.99835] | 1.000 [1.000, 1.000] | 217.2 |
| 7 | 0.95 | 0.1586 [0.1563, 0.1609] | 0.98520 [0.98462, 0.98576] | 0.640 [0.637, 0.644] | 2347.0 |
| 7 | 0.99 | 0.0863 [0.0846, 0.0881] | 0.99869 [0.99848, 0.99888] | 0.726 [0.723, 0.729] | 113.1 |
| 13 | 0.95 | 0.0846 [0.0831, 0.0863] | 0.98670 [0.98596, 0.98744] | 0.342 [0.339, 0.345] | 1125.8 |
| 13 | 0.99 | 0.0538 [0.0526, 0.0551] | 0.99896 [0.99874, 0.99916] | 0.453 [0.449, 0.456] | 56.1 |

## Heterogeneidad mecánica al umbral 0.95

| h | fase | cobertura | precisión | errores |
|---:|---|---:|---:|---:|
| 4 | grounded | 0.2691 | 0.9831 | 13859 |
| 4 | airborne | 0.2022 | 0.9860 | 6872 |
| 4 | hitstun | 0.2704 | 0.9872 | 2334 |
| 4 | hitlag | 0.3360 | 0.9834 | 1842 |
| 7 | grounded | 0.1730 | 0.9826 | 9174 |
| 7 | airborne | 0.1225 | 0.9911 | 2657 |
| 7 | hitstun | 0.1665 | 0.9864 | 1526 |
| 7 | hitlag | 0.2736 | 0.9797 | 1833 |
| 13 | grounded | 0.0854 | 0.9844 | 4059 |
| 13 | airborne | 0.0725 | 0.9951 | 866 |
| 13 | hitstun | 0.0592 | 0.9808 | 767 |
| 13 | hitlag | 0.2187 | 0.9780 | 1590 |

## Lectura

- El umbral 0.99 mantiene una precisión conservadoramente superior al 99% en los tres horizontes: el límite inferior del IC95 supera 0.998.
- La precisión alta se conserva al aumentar el horizonte, pero la cobertura cae. La columna de retención cuantifica esa pérdida con bootstrap pareado por partida.
- La fase mecánica importa: hitlag ofrece mucha cobertura a h=13, pero con menor precisión que airborne. Por tanto, una sola cifra agregada oculta perfiles de error distintos.

## Limites

Los umbrales no se optimizan aquí: se auditan dos puntos ya calculados. Las cifras son frame-ponderadas; los intervalos remuestrean partidas completas. Es validación secundaria, no una estimación independiente ni una medida de intención del jugador.
