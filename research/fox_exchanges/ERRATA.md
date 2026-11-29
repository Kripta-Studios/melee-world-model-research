# Errata y trazabilidad

El primer resultado se ejecutó a las 14:52 CET antes de recibir la revisión
independiente. No es confirmatorio ni se usa para ninguna afirmación. Se
conserva como `result_exploratory_invalid.json` (SHA-256
`cfb0c10165d8917bfa6bc302d5de0f3226428e607d74e16b45b89c4582069ee2`).

El campo `frozen_at` del protocolo original no estaba respaldado por un sello
externo: el protocolo tenía SHA-256
`700dffaa503d0c3ab32dc83b2be7663971bef7086539bbefa9da7a75f54cca62` y el
código ejecutado SHA-256
`4bfce6e3bef50f70b19f6c139b7aa1657827caf80d9d661021f82d05d06b8191`.
Por ello no se describe el trabajo como prerregistrado.

La revisión detectó cuatro defectos antes de aceptar resultados: el texto decía
que los respawns eran resets pero el código no los implementaba; los trades en
el mismo frame se ordenaban arbitrariamente; no se verificaban orden y
personajes del control humano; y restringir a soporte común no balancea la
distribución de estratos. `protocol_amendment_1.json` documenta la corrección
antes de la repetición saneada. Esta enmienda es post-hoc respecto del primer
run y pre-run sólo respecto de la repetición. Ninguna diferencia se interpreta
causalmente.
