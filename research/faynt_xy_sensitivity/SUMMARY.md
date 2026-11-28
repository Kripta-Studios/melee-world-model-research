# Sensibilidad x/y de Faynt-10M-Arena

> **SENSIBILIDAD CON ORÁCULO; NUNCA DESPLEGABLE.** Se usa la posición verdadera del rival en F+1.

## Resultado

En 9,181 anclas de 8 replays reales de validación Fox–Fox, cambiar únicamente `p1.x,y` de F por sus valores realizados en F+1 cambió la acción greedy en **0.447%** de los frames (IC 95% por bootstrap de partidas: 0.306%–0.559%). Con muestreo acoplado —la misma aleatoriedad en ambas ramas— cambió **0.577%** (IC: 0.383%–0.754%).

El desplazamiento realizado del rival tuvo mediana 0.927 unidades y p99 4.400. La distancia de variación total media de los logits fue 0.002062 para botones y 0.002815 para stick principal. Los detalles y cuantiles completos están en `results.json`.

## Muestreo y control

- 8 partidas escogidas sin reemplazo con semilla 20261124 entre las 333 partidas `val`; todas son Fox–Fox.
- Se recorrieron 75,467 frames y se evaluó una ancla cada 8 frames tras 256 frames de calentamiento.
- CPU WSL, dos hilos, CUDA oculto y comprobado como no disponible para el proceso.
- Antes de cada par se clonó y verificó la igualdad exacta de la caché KV histórica. Una guarda estructural comprobó que no cambiara ninguna hoja salvo `p1.x` y `p1.y`; mando actual, jugadores, acciones, daño, escenario, ítems y el resto del estado permanecieron iguales.

## Limitaciones

- Es un diagnóstico contrafactual con información futura, no un predictor causal ni una intervención jugable.
- Mide sensibilidad de una decisión offline; no mide stocks, victorias ni respuesta del rival en bucle cerrado.
- Las anclas dentro de una partida están correlacionadas; por eso el intervalo remuestrea partidas, aunque ocho partidas siguen dando un intervalo exploratorio.
- El adaptador A6 conserva la semántica validada de Faynt, pero el formato fuente no guarda la altura dinámica de plataformas de Fountain of Dreams ni Nana; esas limitaciones son idénticas en ambas ramas.
- El efecto pertenece a Faynt-10M-Arena en Fox–Fox y no debe extrapolarse a Yoshi ni a otro checkpoint.
