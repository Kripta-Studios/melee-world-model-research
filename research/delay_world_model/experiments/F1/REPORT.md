# F1 · Qué información conservan los encoders

**Diagnóstico provisional, sin selección.** Todos los encoders nuevos permiten recuperar la animación actual con mucha más precisión que W1-L. También lo permiten los controles aleatorios. La diferencia entre los objetivos de entrenamiento depende de qué campo se intente leer. Falta medir cómo influyen esas diferencias en las decisiones y en los resultados de partidas.

El [visor de replays](GIMNASIO.html) permite comparar dos variantes en un paso de entrenamiento y consultar los campos por jugador. Funciona sin red. La selección de la inversa y de `W-cand` corresponde a **T-F2-09a**, después del banco y el cruce de cachés.

## variants · Arquitecturas y semillas

El piloto de 200 actualizaciones fijó el presupuesto antes de la comparación. Se hicieron 14 entrenamientos de 5.000 actualizaciones, con lotes de 128 posiciones, y se conservaron los dos controles de cero pasos. La matriz suma 8.960.000 posiciones de entrenamiento. Las dos referencias de L0 completan los 18 casos del diagnóstico. Se retienen todas las variantes y todas las semillas.

| Variante | Semillas | Objetivo |
|---|---|---|
| `noinv` | 0, 1, 2 | Predicción latente de un frame |
| `inv` | 0, 1, 2 | Añadir la predicción inversa del mando |
| `invperm` | 0, 1, 2 | Control con etiquetas de mando permutadas |
| `rec` | 0 | Reconstrucción supervisada |
| `sig` | 0 | Regularización SIGReg de la variante con inversa |
| `inv64`, `sup64`, `rnd64` | 0 | Residuos de 64 dimensiones con inversa, supervisado y aleatorio |
| `inv_k4` | 0 | Cambiar el horizonte del objetivo de uno a cuatro frames |
| `rnd128` | 0 | Control congelado de 128 dimensiones |
| `l0`, `rnd_l0` | 1 y 0 respectivamente | W1-L histórico y su inicialización de control |

Las configuraciones y los pesos de [runs.json](runs.json) conservan la revisión de entrenamiento. El [acta de recuperación](RECUPERACION_MATRIZ.md) detalla el fallo de coordinación del primer lote, las comprobaciones del prefijo y las cuatro ejecuciones que faltaban. El [registro de cómputo](COMPUTO_4bc5ef4af135.md) incluye ambos lotes.

## hashes · Datos, código y resultados

En [manifest.json](manifest.json) se relacionan los ficheros, las variantes y las huellas individuales. Las comprobaciones de [datos y alineación](DATOS.md) incluyen la correspondencia por partida, los tramos autorizados de las cachés, la orientación de ambos jugadores y el instante de aplicación de los mandos. Los ensayos de separación y el registro de accesos acotan este informe a entrenamiento y validación de desarrollo.

| Evidencia | SHA-256 |
|---|---|
| Código de entrenamiento | `1a0fc856a2c603296e7bfd35fab66129828fca2b6f06ea35a8bd2feca7048587` |
| [runs.json](runs.json) | `c276318df9ffe05e582af8010bc4f4db0d15f0f3f06cd4e9a34f29f875ca7e74` |
| [probes.json](probes.json) | `673c29d95f85bd663adb17686d5a51b0e48d90b1a3347f987c4cf95de9c6e4b5` |
| [perm_obs.json](perm_obs.json) | `481d35044810be45501bf65c1c335b6ee86fbe3996ca46929b9dfe5803ab2fea` |
| [gym.json](gym.json) | `539a03cb1e2a608dd75f2e1c3d016322a83022b8556820ca7f29c2139ae6b7fc` |

## probes · Animación propia y campos rápidos

Se ajustaron 72 conjuntos de sondas en 512 partidas de R-PAR y se midieron en las primeras 128 partidas de V_a por SHA1. Se tomaron 16 anclas por partida y las dos perspectivas. Esto da 16.384 observaciones de ajuste y 4.096 de validación. El vocabulario de salida contiene 178 animaciones y una categoría adicional. El remuestreo emparejado agrupa ambas perspectivas y todas las anclas de cada partida en 10.000 réplicas. Las bandas del 95 % son condicionales a estos pesos.

| Modelo | Animación propia, MLP sobre H | Animación propia, MLP sobre Z |
|---|---:|---:|
| W1-L | 14,84 % | 11,45 % |
| Aleatorio de W1-L | 98,61 % | 94,75 % |
| Aleatorio de 128 dimensiones | 97,71 % | 91,24 % |
| Con inversa, media de tres semillas | 99,80 % | 99,55 % |
| Sin inversa, media de tres semillas | 99,84 % | 99,72 % |
| Etiquetas permutadas, media de tres semillas | 99,84 % | 99,76 % |

H es el estado previo a la proyección y Z el posterior. Sobre Z la diferencia con inversa menos sin inversa fue de −0,171 puntos porcentuales, con IC del 95 % de −0,293 a −0,057. La animación roza la saturación. La sonda MLP en H de la variante con inversa recupera mejor la posición horizontal propia y peor el escudo que la variante sin ella. Los valores por campo, jugador y sonda se pueden consultar en [la matriz](SONDAS_MATRIZ.md) y en [la réplica de L0](SONDAS_L0.md). Las 60 partidas del panel R-PAR de validación están incluidas en las 128 anteriores.

## perm_obs · Permanencia de las variables

La explicación por pérdida de variables rápidas es compatible con W1-L e incompatible con un patrón universal. Para las nueve familias principales, los 40 intervalos de correlación entre persistencia y pérdida de legibilidad fueron negativos en L0. Fueron positivos los 40 de cada media de `inv`, `noinv` e `invperm`. Son comparaciones dependientes entre sí.

Al pasar de uno a cuatro frames con el mismo presupuesto e inicialización, 11 intervalos fueron negativos, 24 incluyeron el cero y 5 fueron positivos. La intervención es ambigua. El consejo descartó el **M-PERM sintético** opcional en esta campaña. La [auditoría de permanencia](PERM_OBS.md) detalla las 3.520 estimaciones y el alcance de esta decisión.

## gym:replays · Qué cambia durante el entrenamiento

Se midieron por separado información, intensidad, suavidad predictiva, alineación y plausibilidad. Las instantáneas de la matriz corresponden a los pasos 0, 500, 1.000, 2.000, 4.000 y final. Con L0 y su control hay 98 entradas. La reutilización de evaluaciones idénticas deja 80 mediciones distintas. Se contrastaron las 2.160 lecturas finales con las sondas anteriores.

En H al final del entrenamiento, la correlación media de distancias con los botones de Faynt fue de 0,1442 con inversa y 0,0479 sin ella. A doce frames, el RMSE de la predicción lineal de posición horizontal propia fue de 32,34 y 40,30 respectivamente. La referencia cinemática obtuvo 12,54. La representación más alineada en este contraste aún deja margen en el pronóstico. Las [medidas de representación](GIMNASIO.tsv) y [de pronóstico](GIMNASIO_FUTUROS.tsv) se presentan por separado.

## Qué no se pudo verificar

- gym:simtraj pendiente hasta T-F2-06.
- gym:bank pendiente hasta T-F2-06.

Los replays humanos aportan una aproximación a la cola de mandos. Aún falta medir la política en bucle cerrado, la incidencia de los errores sobre sus decisiones y la diferencia de victorias frente a rivales. Este informe tampoco permite establecer una clasificación frente a los modelos de Mateo. Los conjuntos reservados continúan cerrados. La verificación íntegra de los originales que mezclan particiones queda aplazada hasta la apertura autorizada de la partición correspondiente.
