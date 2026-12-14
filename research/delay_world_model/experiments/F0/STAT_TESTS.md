# Comprobación estadística de R3

T-F0-06 · Datos sintéticos. Revisión ce34d134ec7646320c4635002b5a3f6c1323f26f088b1b5019dd825c0d91acf7.

Cada escenario utiliza 4.000 campañas completas y 10.000 réplicas de Rao-Wu por campaña. Se cuenta el rechazo de al menos una hipótesis nula verdadera. La puerta falla si el extremo inferior unilateral del 95 % supera 0,05. Los intervalos son binomiales exactos.

| Escenario | Errores | Tasa | IC95 Monte Carlo | Límite inferior unilateral |
|---|---:|---:|---:|---:|
| global | 89 | 0.02225 | [0.01791, 0.02731] | 0.01855 |
| global_negative_ports | 87 | 0.02175 | [0.01746, 0.02676] | 0.01809 |
| H1_score_only_null | 108 | 0.02700 | [0.02220, 0.03251] | 0.02292 |
| H1_margin_only_null | 91 | 0.02275 | [0.01836, 0.02786] | 0.01901 |
| H3_control_null | 97 | 0.02425 | [0.01971, 0.02950] | 0.02038 |
| H4_only_null | 211 | 0.05275 | [0.04603, 0.06014] | 0.04706 |
| H5_rival_null | 205 | 0.05125 | [0.04462, 0.05854] | 0.04563 |
| NI_boundary | 59 | 0.01475 | [0.01125, 0.01899] | 0.01176 |
| saturation | 87 | 0.02175 | [0.01746, 0.02676] | 0.01809 |
| H3_primary_null | 103 | 0.02575 | [0.02107, 0.03114] | 0.02176 |

En las nulas parciales de H4 y H5 las tasas puntuales superan 0,05. Los límites inferiores unilaterales no superan el umbral registrado. Estos resultados no garantizan el control exacto con todas las distribuciones posibles.

La potencia conjunta de H1 fue 0,3403 en 10.000 simulaciones, frente a la referencia analítica 0,3447745. En 2.000 campañas con siete entrenamientos por signo, la cobertura jerárquica fue 0,9535 y 0,9585. La cobertura de la t emparejada fue 0,9425 y 0,9505.

Estos controles validan el procedimiento. La potencia del diseño definitivo se mide en T-F6-01.
