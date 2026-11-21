# Fiabilidad fuera de muestra de la tabla mecánica

Extensión descriptiva CPU: tabla ajustada en train y evaluada solo en val. Los IC95 remuestrean partidas completas; test no fue abierto.

| h | umbral | cobertura | IC95 | acierto | riesgo |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.70 | 0.6162 | [0.6138, 0.6186] | 0.8980 | 0.1020 |
| 4 | 0.80 | 0.4728 | [0.4698, 0.4759] | 0.9419 | 0.0581 |
| 4 | 0.90 | 0.3767 | [0.3736, 0.3798] | 0.9655 | 0.0345 |
| 4 | 0.95 | 0.2476 | [0.2450, 0.2502] | 0.9845 | 0.0155 |
| 4 | 0.99 | 0.1189 | [0.1169, 0.1210] | 0.9982 | 0.0018 |
| 7 | 0.70 | 0.4058 | [0.4027, 0.4088] | 0.9004 | 0.0996 |
| 7 | 0.80 | 0.3444 | [0.3414, 0.3474] | 0.9284 | 0.0716 |
| 7 | 0.90 | 0.2200 | [0.2175, 0.2226] | 0.9682 | 0.0318 |
| 7 | 0.95 | 0.1586 | [0.1563, 0.1609] | 0.9852 | 0.0148 |
| 7 | 0.99 | 0.0863 | [0.0846, 0.0881] | 0.9987 | 0.0013 |
| 13 | 0.70 | 0.2496 | [0.2467, 0.2526] | 0.8808 | 0.1192 |
| 13 | 0.80 | 0.1753 | [0.1728, 0.1778] | 0.9308 | 0.0692 |
| 13 | 0.90 | 0.1196 | [0.1177, 0.1217] | 0.9691 | 0.0309 |
| 13 | 0.95 | 0.0846 | [0.0831, 0.0863] | 0.9867 | 0.0133 |
| 13 | 0.99 | 0.0538 | [0.0526, 0.0551] | 0.9990 | 0.0010 |

## Calibración

`ECE10` pondera frames de val dentro de bins fijos de anchura 0,1. Los bins, sus aciertos, confianza media e IC por partida están en `reliability.json`.

- h=4: ECE10=0.00072, IC95 [0.00053, 0.00188].
- h=7: ECE10=0.00075, IC95 [0.00065, 0.00239].
- h=13: ECE10=0.00063, IC95 [0.00068, 0.00271].

## Estratos mecánicos

La fase se define operacionalmente, sin metadatos de hitboxes: prioridad hitlag > hitstun > airborne > grounded. No se interpreta como startup/active/recovery de cada movimiento. Las curvas e IC por estrato están en el JSON.

## Alcance

- Probabilidad modal = frecuencia train de la acción futura modal en el contexto exacto; se exige soporte train n>=20.
- Cobertura y acierto agregan conteos por frame; la incertidumbre agrupa los dos puertos y remuestrea partidas, preservando su tamaño.
- Es diagnóstico secundario de train/val; no altera el protocolo, no prueba causalidad ni equivale a una evaluación independiente.
- Pico RSS total observado: 1005.0 MiB; CPU/NumPy.
