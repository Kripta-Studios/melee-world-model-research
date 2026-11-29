# Elegir el mando cuando el rival entra en alcance

## Referencias antes de entrenar

Volvimos a leer los replays públicos de la campaña anterior. En las ocho partidas principales de los dos modelos propios contra CPU 9, el rival causó el primer aumento de porcentaje ocho veces. Siete partidas acabaron con cero daño infligido por el Fox propio y en la octava infligió cinco puntos. En las cuatro de `neutral2`, el candidato causó el primer daño las cuatro veces. Se incluyen los frames negativos de Slippi, en los que Dolphin ya puede registrar daño. La primera extracción empezó en el frame cero. Al corregirla, las cuentas de primer golpe y las victorias de ambos grupos se mantuvieron y dos totales de daño de neutral2 aumentaron tres puntos. Se cuentan los aumentos positivos de porcentaje entre frames consecutivos dentro del mismo stock. Si se pierde un stock antes del primer daño observable, se registra aparte. [Fox propios](reference_chunks.json) · [Control neutral2](reference_neutral2.json) · [Medición desde los replays](replay_metrics.py)

También calculamos cuánto se podía mejorar cambiando sólo la elección entre los cuatro mandos de la prueba anterior de E1. De las 256 posiciones de evaluación, en 50 todas las alternativas produjeron el primer golpe propio y en 172 ninguna lo consiguió. Sólo en las 34 restantes podía cambiar ese resultado al elegir otra alternativa. Un selector con acceso a los resultados futuros tendría un máximo de 84 aciertos. La política de imitación consiguió 60 y el control aprendido de estado y acción, 74. Esta observación motivó ampliar las acciones disponibles y probar el acercamiento y la recuperación en partidas. [Cálculo por distancia y partición](support.json) · [Ensayo original](../fox_e1_firsthit/latent/README.md)

Para reproducir la medición con los datos públicos:

```sh
python research/fox_contact/support.py
python research/fox_contact/replay_metrics.py research/fox_chunks/game/replays/manifest.json
python research/fox_contact/replay_metrics.py research/fox_neutral2/cpu9_control/replays/manifest.json
```

## Resultados locales en Dolphin

Un segundo modelo propio, un árbol entrenado para elegir acciones a partir de 55 predicados observables del juego, ganó 1–0 contra CPU 9 en Battlefield desde el puerto 1. Su maestro táctico V4 también ganó 1–0 en su partida de referencia. [Pareja de replays](game/replays/predicate_cpu9_bf/)

Como referencia externa, el 29 de noviembre el repositorio de Mateo publicó E37. Su Yoshi con 12 frames de demora ganó 24 de 24 contra CPU 9 en Dolphin y perdió las 32 partidas de granja contra Faynt Arena Fox sin demora. E38 plantea un currículo con los niveles de Phillip. Estas cifras permiten distinguir cuánto progresa el agente frente a oponentes intermedios de cuánto le falta para alcanzar al Fox de Arena. Nuestros resultados aquí son de un Fox propio y se informan por rival. [Resultado de E37 y diseño de E38](https://github.com/mateo19182/melee-llm/commit/b95417a0d7696819e99de75bc5ddc693cc441572)

El controlador táctico Duelist V1 ganó **2–0 contra Faynt 10M-Base** en Battlefield desde el puerto 1. El selector contextual aprendido perdió 0–2 en la misma configuración. Faynt perdió su último stock al 0 % en la victoria de V1. [Partida ganada y secuencia de stocks](game/replays/macro_base_control/) · [Partida del selector](game/replays/macro_base_learned/)

El selector propio Student V4, entrenado por imitación de nuestro controlador táctico, ganó 2–0 en Battlefield desde el puerto 1 contra CPU 9. Con exactamente los mismos pesos perdió 0–1 en Final Destination desde el puerto 2. Causó el primer daño en ambas partidas. [Manifiesto con resultados y hashes](game/replays/student_v4_first_win/manifest.json) · [Ambos replays Slippi](game/replays/student_v4_first_win/games.zip)

Duelist, el controlador táctico propio, ganó su primera partida de desarrollo en Battlefield. Con la política congelada jugó cuatro partidas adicionales, una por combinación de escenario y puerto. Ganó en Final Destination desde el puerto 2 con un stock de margen. Perdió por un stock en Final Destination desde el puerto 1 y en Battlefield desde el puerto 2, y por dos en Battlefield desde el puerto 1. El bloque suma **1 victoria en 4 partidas y 12 stocks rivales quitados**. Un cambio del runner registró la reutilización del puerto de comunicación en una partida. Se conservan los dos runners por hash. En las cuatro partidas Duelist causó el primer daño durante los frames negativos que ya registraba Dolphin. La partida de desarrollo queda fuera de ese recuento. [Replays del bloque de cuatro](game/replays/duelist_cpu9_4/) · [Desarrollo y modelos aprendidos](game/replays/development_01/)

El selector aprendido V4 y su control usan el mismo acercamiento, remate y recuperación. En su pareja de desarrollo en Final Destination, ambos perdieron por tres stocks. El selector intervino 339 veces e infligió 155 puntos de daño, frente a 59 con el control. CPU 9 perdió un stock en cada partida. En la del control perdió ese stock sin un aumento de porcentaje registrado desde la reaparición; en la del selector sí recibió daño. Sólo hay una partida por brazo y la semilla del juego de Dolphin puede diferir. [Manifiesto y replays del par](game/replays/selector_v4/) · [Detalle del selector](selector/README.md)
