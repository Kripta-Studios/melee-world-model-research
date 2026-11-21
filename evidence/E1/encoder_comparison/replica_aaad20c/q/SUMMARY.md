# Resultado exploratorio: q `prereg16+items` frente a `prereg`

Contraste reportado: **prereg16+items − prereg** en NLL total; negativo favorece al alternativo.

| Régimen | Δ NLL | IC95 por partida | IC95 jerárquico |
|---|---:|---:|---:|
| I_full (primaria) | -0.015475 | [-0.045045, +0.007978] | [-0.047656, +0.010638] |
| I_human (secundaria) | -0.004263 | [-0.028149, +0.016016] | [-0.037640, +0.028087] |

Primaria por horizonte: h7 -0.017325; h13 -0.013625.
Primaria por semilla: {'0': -0.005839750000000181, '1': -0.014452499999999794, '2': -0.02613258333333342}.

Primaria por componente (media h7/h13): buttons -0.008457;
stick -0.006486; cstick -0.000532.

Diagnóstico exploratorio sobre 6 partidas de val y 3 semillas. Estos procesos cargaron exclusivamente la caché
experimental con 20 partidas train, 6 val, 0 test y `contains_test=false`; no decide puertas. Los costes entre
brazos no son comparables: durante `prereg` s2 hubo un salto de reloj/suspensión y toda la campaña base se midió
en un estado de potencia distinto; se conservan los valores instrumentados en `costs.csv` con esta advertencia.
