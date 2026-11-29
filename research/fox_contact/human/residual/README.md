# V2: residual humano de oportunidades de ataque

V1 intentaba elegir toda la macro y en Dolphin colapsó a `SHIELD`. V2 mantiene congelado al Duelist ganador
para acercamiento, recuperación, defensa y ejecución. Sólo cuando el Duelist ya abre una decisión ofensiva,
un MLP puede sustituir el tipo de ataque; si predice `ABSTAIN` o no supera el umbral, conserva exactamente la
decisión del Duelist.

El target procede del teacher congelado sobre 96 replays train humanos, perturbaciones off-policy y una rejilla
contrafactual; la validación usa 24 replays val completos más su rejilla, nunca test. Con pérdida no ponderada y
umbral 0,56, emitió 84/26.942 propuestas: 86,90 % coincidieron exactamente con el ataque teacher y 89,29 % eran
oportunidades ofensivas teacher. La cobertura es 0,312 % y el recall de ataques 3,05 %: buena abstención, pero
señal muy escasa.

Esto separa los dos fallos: la ventana V1 sí era mala para controlar defensa/navegación, porque el balanceo de
clases promovió `SHIELD`; aprender sólo el residual de oportunidad elimina ese colapso y alcanza el umbral de
precisión, pero no descubre suficientes oportunidades como para esperar una mejora grande. El piloto causal
debe comparar control Duelist y residual con la misma seed, stage y puerto antes de cualquier réplica.

V2 global queda **NO-GO exploratorio offline** por su cobertura de 0,312 %. La variante V3 condicionada sí
se ejecutó en tres pares CPU9 preregistrados: el residual ganó 0/3 y el control 1/3; los deltas emparejados
de margen de stocks fueron +1, -2 y 0 (media -0,333). No se promociona. El recibo saneado está en
`dolphin_replications/result.json`; los replays no se publican aquí.

ABI: `float32[26]` en el orden de `weights/abi.json`, MLP NumPy de seis clases. La clase cero o confianza menor
que el umbral almacenado significa abstenerse y conservar la salida teacher.

## Prueba informativa condicionada

El análisis de extremos mostró por qué V1 se atascó: en validación, el 94,28 % de las predicciones `SHIELD`
tenía `SHIELD` como mando previo. La persistencia se autoamplificó al cerrar el bucle: 16,43 % de predicciones
offline frente a 93 % de decisiones dentro de alcance en Dolphin. En V2, el detector de oportunidad duplicaba
al teacher: sólo emitía en 3,05 % de sus oportunidades confirmadas.

La variante condicionada elimina ese detector y aprende únicamente cuál de cinco conversiones ejecutar cuando
el Duelist ya decidió atacar. Sobre 12.774 estados de ataque train y 2.459 val alcanzó 91,75 % y 90,77 % de
elección exacta, respectivamente, con 100 % de cobertura al umbral elegido. Es evidencia a favor del aprendizaje
específico de conversión/castigo, no prueba de mejora competitiva. La pausa inicial con seis AppRuns fue sólo
de capacidad. Tras ejecutarse tres pares, la evidencia competitiva es negativa.

El contrafactual en sombra encontró 102 intervalos donde V3 habría cambiado el ataque y 52 con valor proxy
positivo a 60 frames. Es diagnóstico observacional, no causal: mezcla estados de ambos brazos y no demuestra
que el ataque alternativo causara el intercambio posterior. Por ello no se convierte esa etiqueta retrospectiva
en un fallback permanente ni se lanza otra partida.
