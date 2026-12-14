# Revisión pública del protocolo de Mateo

T-F0-18 · 13 de diciembre de 2026 · 02:08 UTC

El fork se basa en `b35e35e49cd49d50d4a35799e0d5eea9f37c6e3b`. La [revisión pública de Mateo](https://github.com/mateo19182/melee-llm/commit/ad90304efeb48e5d0b52a0fed23ceb0515957e99) consultada es `ad90304efeb48e5d0b52a0fed23ceb0515957e99`, del 12 de diciembre. El clon superficial ocupa 57 MiB en `$G/dwm-data/upstream/melee-llm`. Se leyó la documentación y se compararon objetos Git sin ejecutar código del clon.

## Qué cambió

E40 a E44 y E46 coinciden tras normalizar los finales de línea. [E45](https://github.com/mateo19182/melee-llm/blob/ad90304efeb48e5d0b52a0fed23ceb0515957e99/docs/experiments/E45-own-rl-0-d2.md) ya tiene resultados. [E47](https://github.com/mateo19182/melee-llm/blob/ad90304efeb48e5d0b52a0fed23ceb0515957e99/docs/experiments/E47-own-rl-2.md) es nuevo en relación con el fork y figura en curso. Los objetos de E45 y E47 coincidieron en GitHub y en el clon.

| Documento | SHA-256 del archivo público |
|---|---|
| E40-own-yoshi2.md | `69ab9f38d6381945e45d8b65e9d3e60c04447ba0ace17f6012408da33fbbdffe` |
| E41-own-rl-d2.md | `f00b9d8c950509c224484f7dfb5e414149bce40f8d0873d815f5c675ebc7f2d7` |
| E42-rl-control.md | `1c993aa0d4d7b8214e336d0624dc9dded8251b98b4ad7aa4e16fc6352891a4f4` |
| E43-own-rl-big.md | `a7cc944838ebf54449dce965fa81d392e2ae6e68047f30ef00d40d258c279ef5` |
| E44-own-rl-0.md | `53e55659a1522e15cb12c9fbd3a1624d4da64f743c0cbb462bcad1bf5e11a283` |
| E45-own-rl-0-d2.md | `a016a60e2cd81bb0e1399dc11334fce74f8eb6f7dda422434097597daeeb1b9e` |
| E46-own-rl-1.md | `328f536354b633d798441ed2b8a1b8428e46cc2468f32b2b3a6f88919d2d930e` |
| E47-own-rl-2.md | `bb12b07edff9c347bdb843bc02d939c05a15fea7c4c6f5ee807925cf39baa9ca` |

### E45 a D2

Cada rival se evalúa con 48 partidas en 48 carriles desde la semilla 10000. El paso 150 obtuvo 39, 45, 46 y 32 puntos contra Fox anti-Yoshi, Yoshi de Phillip, Master Fox y la línea Faynt D2 de Mateo. El paso 170 obtuvo 35, 42, 42 y 17. El mejor paso registró 1.259 Elo sobre 80 partidas de Dolphin. La misma tabla sitúa a la línea Faynt en 1.353. La liga no enfrentó directamente a ambos. Se añadió M-8 en B3. Se mantiene la referencia publicada de [E41](https://github.com/mateo19182/melee-llm/blob/ad90304efeb48e5d0b52a0fed23ceb0515957e99/docs/experiments/E41-own-rl-d2.md) para el protocolo de 64 partidas y 32 carriles.

### E47 a D0

El ciclo se observa entre checkpoints anteriores de E44. Contra `yoshi-rl-1`@1000 los pasos 1900 y 2000 obtuvieron 41/64 y 9/64. El 2000 venció al 1900 con 55/64. El paso 1900 registró 1.473 Elo en Dolphin sobre 80 partidas. La nueva mezcla de entrenamiento de E47 sigue sin veredicto. Preservamos el panel congelado de selección con rivales y versiones anteriores.

## Alcance de la comparación

Los archivos `train/farm/{rl,rl_eval,run,common,phillip}.py` y `train/own/eval-rl-d2.sh` coinciden por objeto Git entre los dos HEAD, antes de los parches locales. Ambos declaran `melee-brute` en `090e54b048b7d51e82f9f6b551046c2ca8b130c7`. Esto no comprueba el binario usado en cada partida. En el árbol público consultado no hay archivos versionados con extensiones .pt, .onnx, .ckpt o .safetensors. Se compararán las recetas y los rivales disponibles. Quedan sin verificar un duelo directo con los pesos de Mateo y la equivalencia del entorno de la liga.

## Actualización del 14 de diciembre de 2026 a las 09:39 UTC

En la [revisión 505346a](https://github.com/mateo19182/melee-llm/commit/505346a661d4e0cf2b4609f55adc5de4ab0110d9) hay cuatro commits nuevos. El cotejo de 357 y 358 entradas entre los dos árboles solo detecta cambios en E47, E48 y el índice de experimentos. Conservamos ambos clones por separado. El nuevo está en `$G/dwm-data/upstream/melee-llm-505346a661d4`. No se ejecutó código de ninguno. Tampoco se encontraron pesos con extensión `.pt`, `.pth`, `.safetensors` o `.ckpt` en la nueva revisión ni entregas en la lista pública de GitHub Releases.

| Serie | Demora | Último paso informado | Rival | Victorias |
|---|---|---|---|---|
| [E47](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E47-own-rl-2.md) | 0 | 1100 | yoshi-rl-1@1000 | 46/48 |
| E47 | 0 | 1100 | Arena Fox | 46/48 |
| E47 | 0 | 1100 | E44@2000 | 46/48 |
| E47 | 0 | 1100 | Anti-Yoshi Fox | 46/48 |
| E47 | 0 | 1100 | Phillip Yoshi | 48/48 |
| [E48](https://github.com/mateo19182/melee-llm/blob/505346a661d4e0cf2b4609f55adc5de4ab0110d9/docs/experiments/E48-own-rl-2-d2.md) | 2 | pendiente | Panel de E45 | sin resultados |

E47 publica doce cortes del simulador, uno cada 100 pasos desde el paso cero. Desde el paso 600 gana más de la mitad de las partidas contra cada uno de los dos primeros rivales en los seis cortes. El conjunto de rivales de entrenamiento cambia en los pasos 675 y 1200. El primer cambio cae dentro del intervalo de la tabla y el segundo queda fuera. La fila 1100 es una medición periódica y el veredicto sigue abierto. Los 1473 Elo de Dolphin de la sección anterior corresponden a E44@1900.

E48 arranca con E47@1100, usa nombre 37, cuatro objetos y tasa de aprendizaje de 0,00006. Planea 200 pasos, con 48 partidas por rival cada 25 pasos. Su evaluación posterior en Dolphin toma como referencias los 1259 Elo de E45 y los 1353 de la línea Faynt en esa liga. A esta fecha faltan los resultados de E48. El umbral D2 de M-6, el panel de selección y los criterios de comparación directa se conservan.

Se verificaron los objetos Git, los campos de los doce cortes, la ausencia de veredicto y la integridad de los documentos. Los [datos del cotejo](Mateo_20261214_f300b2e2dbc0a1c3.json) incluyen las huellas de los archivos. El [registro de comandos](mateo_actualizacion14_f9a5fec63df5037e.json) enlaza los dos registros de ejecución.
