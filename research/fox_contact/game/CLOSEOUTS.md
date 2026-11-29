# ¿Qué pasó al quedar un stock por jugador?

En Battlefield contra CPU 9, el árbol V3 entró al último stock con **0 % propio y 114,92 % rival**. Durante 636 frames hizo 7,46 puntos de daño y recibió 16. A lo largo de la partida encadenó otro golpe en cuatro de quince aperturas. [Replay y resultado](replays/students_and_contact_02/manifest.json)

En el frame 9.642 Fox agarró la cornisa izquierda. En el 9.649 entró en el estado de espera en cornisa. En el 9.702 pasó a daño aéreo. En el 9.739 usó un salto aéreo desde aproximadamente (−68,8, −38,0). Seis frames después chocó con la parte inferior del escenario en (−63,8, −23,4). En el 9.844 cayó en caída especial y en el 9.866 perdió el stock por abajo al 16 %. Los tres stocks anteriores los había perdido con 109 %, 156 % y 130 %. Este replay permite probar dos intervenciones concretas por separado: cuánto espera Fox para salir de la cornisa y dónde empieza a desplazarse hacia dentro durante una recuperación baja. Por sí solo no establece la frecuencia poblacional del fallo.

El selector de conversión entrenado con aperturas humanas llegó al 1–1 con **73,30 % propio y 94,58 % rival**. En los siguientes 746 frames infligió 6,02 y recibió 39,64. En toda la partida encadenó otro golpe en cinco de ocho aperturas. Tras 29 de sus 37 ataques normales fallados recibió daño dentro de la ventana de 60 frames. Su control registró 28 castigos en 39 fallos. La medida temporal incluye intercambios en los que el fallo podría no haber causado el contraataque. [Replays del par](replays/students_and_contact_02/)

Para reproducir el análisis de las catorce partidas, con los archivos públicos y las dependencias del parser:

```sh
python research/fox_contact/game/closeouts.py research/fox_contact/game/replays/students_and_contact_02/manifest.json research/fox_contact/game/replays/selector_v4/manifest.json research/fox_contact/game/replays/duelist_cpu9_4/manifest.json
```

[Eventos por stock, porcentajes y posición](closeouts.json) · [Definición de apertura y castigo](../../fox_exchanges/REPORT.md)
