# ¿Qué pasó al quedar un stock por jugador?

En Battlefield contra CPU 9, el árbol V3 entró al último stock con **0 % propio y 114,92 % rival**. Durante 636 frames hizo 7,46 puntos de daño y recibió 16. A lo largo de la partida encadenó otro golpe en cuatro de quince aperturas. [Replay y resultado](replays/students_and_contact_02/manifest.json)

En el frame 9.642 Fox agarró la cornisa izquierda. En el 9.649 entró en el estado de espera en cornisa. En el 9.702 pasó a daño aéreo. En el 9.739 usó un salto aéreo desde aproximadamente (−68,8, −38,0). Seis frames después chocó con la parte inferior del escenario en (−63,8, −23,4). En el 9.844 cayó en caída especial y en el 9.866 perdió el stock por abajo al 16 %. Los tres stocks anteriores los había perdido con 109 %, 156 % y 130 %. Este replay permite probar dos intervenciones concretas por separado: cuánto espera Fox para salir de la cornisa y dónde empieza a desplazarse hacia dentro durante una recuperación baja. Por sí solo no establece la frecuencia poblacional del fallo.

El selector de conversión entrenado con aperturas humanas llegó al 1–1 con **73,30 % propio y 94,58 % rival**. En los siguientes 746 frames infligió 6,02 y recibió 39,64. En toda la partida encadenó otro golpe en cinco de ocho aperturas. Tras 29 de sus 37 ataques normales fallados recibió daño dentro de la ventana de 60 frames. Su control registró 28 castigos en 39 fallos. La medida temporal incluye intercambios en los que el fallo podría no haber causado el contraataque. [Replays del par](replays/students_and_contact_02/)

Para reproducir el análisis de las catorce partidas, con los archivos públicos y las dependencias del parser:

```sh
python research/fox_contact/game/closeouts.py research/fox_contact/game/replays/students_and_contact_02/manifest.json research/fox_contact/game/replays/selector_v4/manifest.json research/fox_contact/game/replays/duelist_cpu9_4/manifest.json
```

[Eventos por stock, porcentajes y posición](closeouts.json) · [Definición de apertura y castigo](../../fox_exchanges/REPORT.md)

En dos partidas adicionales del árbol congelado en Final Destination se repitió el 1–1 con desenlaces distintos. Desde el puerto 2 empezó con 127,93 % propio frente a 226,67 % rival, añadió nueve puntos y recibió 38,13. Desde el puerto 1 empezó con 29,91 % frente a 158,28 %, añadió 108,36 puntos y perdió igualmente. Acumular daño ofrece una medida incompleta de la capacidad de rematar. [Dos replays y desglose del último stock](replays/student_v3_fd/)

## Primera prueba de la corrección de cornisa

Revisamos también todas las salidas del escenario en las tres partidas del árbol V3 contra CPU 9. Contamos una salida después de que Fox hubiera pisado el escenario, si sobrepasaba su borde horizontal en más de dos unidades o descendía por debajo de −5. La secuencia termina al pisar de nuevo el escenario o perder un stock. Agarrar la cornisa no finaliza la secuencia. Con esta definición, Fox volvió en 44 de 52 salidas y perdió ocho stocks. Sólo una de las ocho pérdidas incluyó el estado de colisión con el techo. En sus cuatro partidas contra CPU 9, `neutral2` volvió en 36 de 37 salidas. La frecuencia depende también de la posición y el daño al salir del escenario. Las dos políticas llegaron a situaciones distintas. [Eventos por partida](recovery_events.json) · [Método reproducible](recovery_audit.py)

Duelist V4 añadió una orden de salida al agarrar la cornisa y cambió también sus decisiones de ataque. En una partida de desarrollo en Battlefield desde el puerto 1 ganó a CPU 9 y conservó un stock al 9,41 %. La orden se activó seis veces. El estado de cornisa se despejó en nueve frames en cinco casos y en diez en el restante. Este resultado verifica que el cambio se ejecutó. Para atribuirle la victoria hace falta comparar la misma política con esa única orden encendida y apagada. La corrección pertenece al controlador táctico propio. [Replay, manifiesto y seis activaciones](replays/duelist_v4_bf/)

Contra Faynt Base en Battlefield, Duelist V1 (puerto 2) y V4 (puerto 1) perdieron 0–2. V4 volvió a pisar el escenario en cinco de nueve salidas. En las cuatro que terminaron con la pérdida de un stock, tenía salto al salir y nunca llegó a agarrar la cornisa. Salió con 41,43 %, 140,66 %, 12,65 % y 26,35 %. Esto sitúa el siguiente diagnóstico antes del agarre: revisar dónde y cuándo gasta el salto y apunta la recuperación. En cambio, en la victoria del selector aprendido Student V4 contra CPU 9 en Battlefield, sus dos salidas mortales empezaron al 154,40 % y al 198,78 %. Son rivales y políticas distintos. [Partidas completas contra Base](replays/duelist_base/) · [Eventos de los cuatro replays](recovery_v4_comparison.json)
