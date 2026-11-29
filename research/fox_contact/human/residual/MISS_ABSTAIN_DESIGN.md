# Variante futura: abstención tras hit/miss

No forma parte de la replicación V3 congelada.

En el primer par, el residual encadenó golpe en 5/8 aperturas. CPU9 castigó 29/37 normales fallados usando un
proxy de 60 frames. En el intercambio 1–1, el candidato empezó con 73,3 % frente a 94,58 %, causó sólo 6,02 %
durante 746 frames y recibió 39,64 % antes de perder. La telemetría también mostró 343 propuestas residuales,
pero sólo 102 macros ofensivas realmente iniciadas: contar logits por frame sobreestimaba la intervención.

`MissRecoveryConditionalPolicy` separa propuesta e inicio real del executor. Sólo sustituye el ataque cuando el
rival está en hitstun, endlag o shield; registra el override al iniciar la macro. Si no aumenta el daño rival en
60 frames, declara miss y conserva durante 60 frames todas las decisiones del Duelist. Un hit cancela la espera.

Hipótesis: esta restricción debe reducir normales especulativos castigables y conservar las conversiones de uair,
que fueron la familia más limpia del primer tratamiento. Requiere un nuevo freeze y un par separado después de
cerrar las réplicas V3; sus resultados no pueden mezclarse retrospectivamente.
