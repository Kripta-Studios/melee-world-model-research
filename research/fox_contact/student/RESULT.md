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

Queda pendiente la prueba causal standalone en Dolphin contra CPU 9,
contrabalanceando puerto y stage. No se lanzó aquí para no competir por la lane
de Dolphin compartida. El harness la acepta con `--policy student --selector
research/fox_contact/student/weights/student_policy.npz`.
