# Equivalencia con el candidato evaluado

## Veredicto

El participante entregable es conductualmente equivalente al adaptador
`neutral2` congelado que produjo la evidencia local. La comprobación usa los
pesos reales de Faynt 10M-Arena, CPU, un hilo y el core lógico 20. No lanza
Dolphin ni partidas.

La prueba reconstruye el adaptador previo mediante su instalador con hash gate
activo, partiendo del wrapper histórico `4e71803d…` que conserva los hashes
auditados y que seguía presente en el checkout de evaluación `ef8ff4ac…`.
Después carga por separado `bot_neutral2.py` desde el parche aplicado sobre el
upstream público `b905644c…`.

Resultados:

- acciones físicas idénticas en cinco estados inelegibles;
- acciones físicas idénticas en una abstención elegible (`same_proposal`);
- intervención positiva idéntica en seed 8: main-stick X muestreado
  `0.3562499881`, greedy/aplicado `0.5`, ventaja `5.5412897` nats;
- acciones físicas idénticas durante tres frames adicionales tras la
  intervención;
- estado del generador Torch idéntico después de cada frame comparado;
- hash exacto de todos los tensores del KV-cache idéntico después de cada frame;
- trayectoria posterior idéntica.

El registro completo, incluidos los 11 eventos por frame y los hashes de pesos,
configuración, selector, instalador y wrappers, está en
`real_weight_equivalence.json`. El script reproducible es
`verify_real_weight_equivalence.py`.

## Portabilidad del parche

`.gitattributes` declara `deliverables/neutral2_upstream/*.patch -text -eol`.
`verify_patch_autocrlf.py` crea un repositorio temporal, confirma esa regla,
hace un checkout nuevo con `core.autocrlf=true` y compara SHA-256. El resultado
queda en `patch_autocrlf_verification.json`.
