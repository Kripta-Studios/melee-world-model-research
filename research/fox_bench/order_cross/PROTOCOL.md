# Piloto cruzado de orden `risk1`, 12 seeds x 3 condiciones

Piloto diagnóstico acotado, ejecutado sólo en el Mac mini. Seeds congeladas: 15200–15211. Cada condición usa
12 lanes, BF/FD, FOX/FOX, CPU eager, UCF y un worker. En cada condición hay 3 juegos por celda etapa × puerto raw A.

Condiciones, siempre con dos grupos de brain separados y en el mismo orden de construcción:

1. `risk_a`: raw A `tactical=risk1,temperature=1.0`; raw B vanilla `temperature=1.00`.
2. `risk_b`: raw A vanilla `temperature=1.0`; raw B `tactical=risk1,temperature=1.00`.
3. `vanilla`: raw A vanilla `temperature=1.0`; raw B vanilla `temperature=1.00`.

`1.0` y `1.00` son funcionalmente iguales, pero las strings distintas impiden que `farm.play` fusione ambos
jugadores en un único grupo. Cada grupo recibe el mismo seed y conserva posición/orden entre condiciones.

La inversión raw A/B cambia conjuntamente asiento y puerto del candidato. Por ello el contraste interpretable es
pareado contra el control en el mismo slot: `risk_a.A - vanilla.A` y `risk_b.B - vanilla.B`, por seed. El score
combinado del candidato cruzado se reporta sólo descriptivamente. Vanilla/vanilla mide el sesgo/ruido raw A del
mismo montaje, no una supuesta identidad trayectoria a trayectoria.
