# Primera victoria de desarrollo contra CPU 9

El archivo contiene ocho partidas de desarrollo de varias políticas propias. En Battlefield, Fox Duelist ganó desde el puerto 2, acabó con dos stocks y causó el primer daño observable. En la partida de desarrollo anterior, desde el puerto 1, perdió dejando al rival con un stock. La primera prueba contra Faynt Arena acabó 0–4. Son versiones, semillas y rivales de desarrollo. El resultado de Duelist pertenece a su controlador de macros tácticas escrito a mano.

Los tres modelos aprendidos de este bloque perdieron contra CPU 9. El estudiante causó el primer daño e infligió unos 145 puntos en total. El selector de cuatro opciones infligió unos 80 y la política entrenada sobre aperturas humanas, ocho. Ninguno quitó un stock. En esta versión del selector la telemetría de partida no contó sus intervenciones. El resultado mide al agente completo.

El empaquetador contrasta el resultado del runner con los campos post-frame y el cierre del replay. El manifiesto conserva el hash del recibo crudo y los hashes de lanzamiento disponibles para cada fila. Los recibos privados con rutas de ejecución quedan fuera del repositorio. Las primeras partidas tienen información parcial sobre la versión exacta del runner.

```sh
python research/fox_chunks/game/verify_public.py --manifest research/fox_contact/game/replays/development_01/manifest.json
```

[Manifiesto y medidas por partida](manifest.json) · [Ocho replays Slippi](games.zip)
