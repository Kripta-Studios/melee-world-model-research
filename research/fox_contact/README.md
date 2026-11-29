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
