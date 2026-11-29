# Diagnóstico focal de cornisa y recuperación

## Diagnóstico, sin intervención

En la derrota `d774…` contra Faynt Base, las vidas 2–4 llegaron a
`EDGE_CATCHING` y permanecieron en estados de cornisa 403, 121 y 647 frames.
El árbol escogía `recover`; el maestro v4 congelado `79909b…` escogía
`ledge/getup`. El rival estaba a 86,6, 2,0 y 66,5 unidades al entrar. La vida 1
no tocó cornisa, por lo que esta hipótesis no la explica.

## Intervención aprendida y controles

`winner_tree_v5` se entrenó desde cero con el maestro v4 y estados
contrafactuales de cornisa. Sobre los 3.939 frames del replay anterior alcanzó
99,21 % de acuerdo shadow: 1.171/1.171 frames de cornisa correctos, 98,88 %
fuera de cornisa y cero falsos `ledge`. Una rejilla de 16 casos que cruza lado,
distancia del rival y `EDGE_CATCHING`/`EDGE_HANGING` frente a
`FALLING`/`STANDING` pasó 16/16 sin falsos positivos.

## Resultado causal y límite

En un nuevo juego congelado contra Faynt Base, v5 ejecutó 20 decisiones
`ledge`; las siete estancias llegaron de nuevo al suelo en 22–52 frames tras
soltar la cornisa, con hangs de nueve frames. El fallo concreto quedó
corregido, pero el modelo perdió 0–2 en 9.928 frames. Como cambió la semilla,
la mejora frente al 0–4 es evidencia de desarrollo, no una estimación causal
pareada ni autorización para Faynt Arena.

Las cuatro vidas de v5 se perdieron sin alcanzar cornisa. En la salida al 0 %
(frames 3118–3278), v5, v6, el maestro v1 y el maestro v4 escogieron `recover`
en toda la ventana. Fox saltó desde y≈−55, inició up-B bajo el escenario y
acabó en `DEAD_FALL`. Por tanto, cambiar sólo el selector v5→v6 no corrige esa
trayectoria: la divergencia está dentro de la ejecución/aim del macro de
recuperación, no en la acción de alto nivel.

La victoria 2–0 del maestro v1 contra Faynt Base se incorporó únicamente como
desarrollo DAgger de `winner_tree_v6_base_dagger`; nunca se cuenta como
victoria del modelo. V6 tiene SHA-256 `eef02d37…`, 98,74 % en replays val y no
dispone aún de evidencia causal que justifique otra promoción.

## v7: corrección dentro del ejecutor aprendido

Los pesos v5 (`1b7c4738…`) se conservan sin cambios. `StudentRecoveryExecutor`
reemplaza sólo el apuntado de Firefox mientras Fox carga bajo Battlefield:
usa las velocidades reales de `PlayerState` y obliga a que la recta de salida
cruce el plano inferior `y=-12` por fuera de la raíz de cornisa nativa de
libmelee (`|x|=71,30785`). En los 42 frames de carga relevantes de la salida
3118–3278, el apuntado anterior proyectaba 0/42 cruces libres y v7 proyecta
42/42. Son **proyecciones geométricas de una sola recuperación**, no 42
regresos observados ni evidencia causal de partida. La repetición física queda
congelada con la misma celda BF/P1, seed 20261151 y puerto 52641.

La repetición física v7 perdió 0–4 en 11.183 frames. Registró 28 macros de
recuperación, 15 segmentos offstage retornados y tres perdidos, pero **cero**
frames que satisficieran la frontera nueva. Por tanto la partida no contrasta
causalmente el aim corregido; sí rechaza promocionar la política completa.
Student queda cerrado sin evaluación Arena y sin ocultar este resultado.
