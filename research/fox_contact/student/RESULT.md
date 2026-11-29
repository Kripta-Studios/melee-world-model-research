# Resultado del estudiante táctico

El estudiante se entrenó desde inicialización aleatoria en CPU, sin reutilizar
pesos del maestro. Tiene 4.146 parámetros. El corpus contiene 185.297 estados
de train y 34.734 de validación de desarrollo: replays públicos separados por
ID completo, perturbaciones off-policy de train y rejillas contrafactuales con
semillas distintas. `contains_test=false`; no se leyó ni empleó una reserva de
evaluación independiente.

La precisión de acción frente al maestro fijado por SHA-256 fue 81,87 % en
validación: 77,07 % approach, 90,25 % contacto y 81,39 % recuperación. La
precisión de segmento fue 97,01 %. En los estados naturales de replay la
precisión de acción fue 83,14 %; en la rejilla off-policy, 79,47 %. Estas cifras
miden destilación, no victoria.

El smoke test del adaptador procesó 1.000 estados con ABI real
`player.position.x/y` en 62,3 microsegundos por frame y todas las salidas
estuvieron en rango. Los pesos TorchScript tienen SHA-256
`dde172198e090fd347f798034165ab2552275cd3e9bd4770aa3166a2153b90ba`.
También se exporta un `.npz` equivalente para ejecutar sólo con NumPy en el
entorno Dolphin, sin instalar PyTorch.

La línea se iteró sin ocultar ocho derrotas. El árbol DAgger
`winner_tree_v4/winner_tree.npz` (SHA-256 `d774bbdc…`) finalmente ganó en
Dolphin real a CPU 9 por 2 stocks a 0 en Battlefield/P1: 11.359 frames, 140,22
% final del estudiante frente a 119,08 % del CPU. No hubo frames nulos ni
valores no finitos/fuera de rango. El replay ganador tiene SHA-256
`2fcec856…`; el bloque completo, incluidos los negativos, está resumido en
`dolphin/evaluation_summary.json`.

Después se destiló también el maestro v4 mejorado y ganador (`79909b…`), que
añade get-up de cornisa y contacto shine/up-smash. El estudiante resultante
está en `winner_tree_v5/winner_tree.npz` (SHA-256 `1b7c4738…`): 98,30 % de
fidelidad en replays val, 99,34 % en cornisa y 97,31 % en shine. En Dolphin
eliminó los hangs largos y volvió al suelo 7/7 veces, pero perdió 0–2 contra
Faynt Base; no pasó a Arena.

La promoción del modelo ganador `d774…` se detuvo en el gate siguiente: perdió
0–4 contra Faynt 10M-Base en 3.939 frames (27,70 % frente a 74,63 %). El
manifiesto congelado tiene SHA-256 `0593ef36…`, el replay `aafb760e…`, y no se
abrió el gate contra Faynt Arena. Esto acota la victoria: el estudiante puede
ganar CPU9, pero no demostró nivel Base.
