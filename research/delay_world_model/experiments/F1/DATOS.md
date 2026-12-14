# Datos de desarrollo de F1

Comprobación de T-F1-01 en 2026-12-13T03:29:43Z. La cola de mandos humanos es un proxy offline. Las pruebas verifican alineación, soporte y separación de datos. No estiman victorias.

| Conjunto | Partidas | Frames | Función |
|---|---:|---:|---|
| R-FOX train | 2199 | 21514870 | Normalización de referencia y vocabulario completo |
| R-PAR train | 512 | 4916363 | Ajuste de F1 y estadísticas propias |
| V_a | 163 | 1584279 | Validación de desarrollo |
| V_a-128 | 128 | 2048 anclas | Panel de sondas a ambas perspectivas |
| R-PAR ∩ V_a | 60 | 960 anclas | Subconjunto descriptivo que solapa con el anterior |

## Alineación

En 180 partidas de entrenamiento y 10 de V_a, 21006 de 21378 flancos elegibles coincidieron con el inicio del salto en el mismo frame (98.260 %). Se observó un caso en +6 y 371 sin transición en la ventana. La prueba compara cada histograma con el código de E0. La referencia excluye las 14 partidas de V_b y las 84 retiradas.

Las 1.000 ventanas contrastadas con la transformación de E1 coincidieron de forma exacta, incluido el cambio de perspectiva de las ranuras de objetos. La historia termina en F, el último estado supervisado es F+D y el mando objetivo corresponde a F+D+1.

## Memoria e integridad

El recorrido final duró 401.04 s. El pico RSS fue 117.7 MB, con límite de 6.000 MB. Esta cifra corresponde al lector de datos. El vocabulario completo de entrenamiento contiene 179 animaciones. La frecuencia de OTHER en V_a con ese vocabulario fue 0.000000 %.

Los índices de los dos ficheros mixtos se contrastaron por partida, inicio, longitud, split y escenario. Se ha calculado la huella de cada tramo autorizado para las dos cachés de desarrollo. La huella íntegra de los originales mixtos queda pendiente de la pasada de cierre de V_b. No hay lecturas de conjuntos reservados en el registro de acceso.

| Artefacto | SHA-256 |
|---|---|
| Validación ordenada por SHA1 | `15efad42b7d34f4d23923f17c0cf32015cd65314385e24454b5a461a05b5417c` |
| Correspondencia de índices | `dbe83427ec1b0f81eeaa918fbc8f2f16d6517bd5d52e5751c012e7ec66b42472` |
| rpar_train · derivado | `9554d447870771e27313e8cb9bc65ca76ee5499b27c9e50513615c8f44a7ad26` |
| rpar_train · manifiesto | `02406f9bf8f76cc8f2f4970a2abf702a08d834dc5a896114a1285b6b0e5206c9` |
| rpar_train · anclas | `fe8a02a74f2a7dc43b62804441f41130e3669ef92bea6619d4467e44cb36be50` |
| val_a · derivado | `6b16577a7a28321744c98453f444b8ef9450de1eff19a03ea22222ea853fdb2c` |
| val_a · manifiesto | `4480c3e56e516530d16233e828c703ac58515337582c2d045bb30a7ee76227b3` |
| val_a · anclas | `ef77b018c1febfbd23f0195df9cb38e66f99ed446cecf5eaefa8ee21e930cf3a` |
| jump_e0_train_va.contract | `8db533c221b9a8a3b9a4b876ee6f475d13c0f0e65dfa21b4cd0ba6a2bce46491` |
| rfox_train_stats | `c544447b857440e85d8d1d138431ab80c406393dcaad6740f80074da813e1e03` |
| development_v1 | `8a2629eef8e57443b843b245c693b67d9cae87ab0bfb8c672602ffcec8fa401b` |
