# Qué significa un 99,8 % de acierto en animación

14 de diciembre de 2026 · Comprobación descriptiva del [informe provisional de F1](../F1/REPORT.md)

**Con la cabeza inversa, la sonda que lee H comete 8 errores de media en 4.096 observaciones.** Son 9, 8 y 7 errores en las tres semillas. Sin esa cabeza son 6, 7 y 7. El control de etiquetas permutadas tiene 8, 6 y 6. El control aleatorio de 128 dimensiones comete 94 errores. Con la cabeza inversa, la ventaja descriptiva sobre esa única inicialización aleatoria es de 2,10 puntos porcentuales en H y 8,32 en Z.

El indicador mide la facilidad de recuperar **la animación que está ocurriendo en el último frame de entrada**. Esa misma fila aporta la etiqueta y forma parte de lo que recibe el encoder. La red de entrada codifica la animación mediante un vector. Incluso una representación aleatoria puede conservar buena parte de esa señal. Estos datos dejan abierta la pregunta de si la representación permite anticipar una transición, emitir el mando adecuado o ganar una partida. Para decidirlo hacen falta las pruebas posteriores de R3.

## Cuántas partidas explican la diferencia

En cada partida sumé los aciertos de las tres semillas de entrenamiento para cada modelo sobre los mismos 16 instantes y las dos perspectivas. Se comparan 96 lecturas por modelo y partida. Las columnas «más», «igual» y «menos» cuentan partidas según los aciertos de `inv` frente al control de la segunda columna. La diferencia es la media de `inv` menos la media del control, en puntos porcentuales. Las dos últimas columnas usan la misma unidad.

| Estado | Control | Más | Igual | Menos | Diferencia | IC 95 % nominal | Rango al excluir una partida |
|---|---|---:|---:|---:|---:|---:|---:|
| H | `noinv` | 3 | 119 | 6 | −0,033 | [−0,090 a 0,016] | [−0,041 a −0,016] |
| H | `invperm` | 4 | 117 | 7 | −0,033 | [−0,098 a 0,024] | [−0,041 a −0,016] |
| Z | `noinv` | 7 | 101 | 20 | −0,171 | [−0,293 a −0,057] | [−0,189 a −0,156] |
| Z | `invperm` | 4 | 104 | 20 | −0,203 | [−0,326 a −0,090] | [−0,221 a −0,180] |

En H, con y sin inversa, coinciden los recuentos en 119 de las 128 partidas. La diferencia de cuatro aciertos en 12.288 lecturas da un intervalo que incluye el cero. Coincidir en recuento permite fallar en instantes distintos. En Z, la sonda con inversa pierde 21 aciertos frente a la variante sin ella. Al retirar una partida cada vez, la diferencia en Z se mantiene entre −0,189 y −0,156 puntos. Es un resultado estable frente a la omisión de una partida para estos pesos. No permite atribuir esa precisión a todas las posibles inicializaciones de cada receta.

## Desglose de la sonda MLP de animación propia

Cada fila incluye 4.096 lecturas y 128 partidas. «Partidas» cuenta las que aportaron al menos un error. H se obtiene antes de la proyección y Z después. El sufijo indica la semilla. Cada observación pesa lo mismo, por lo que las animaciones frecuentes pesan más que las raras.

| Variante | Errores H | Partidas H | Acierto H (%) | Errores Z | Partidas Z | Acierto Z (%) |
|---|---:|---:|---:|---:|---:|---:|
| `inv_s0` | 9 | 6 | 99,780 | 17 | 13 | 99,585 |
| `inv_s1` | 8 | 7 | 99,805 | 19 | 17 | 99,536 |
| `inv_s2` | 7 | 7 | 99,829 | 19 | 18 | 99,536 |
| `noinv_s0` | 6 | 5 | 99,854 | 13 | 11 | 99,683 |
| `noinv_s1` | 7 | 6 | 99,829 | 8 | 7 | 99,805 |
| `noinv_s2` | 7 | 6 | 99,829 | 13 | 12 | 99,683 |
| `invperm_s0` | 8 | 6 | 99,805 | 10 | 9 | 99,756 |
| `invperm_s1` | 6 | 6 | 99,854 | 9 | 8 | 99,780 |
| `invperm_s2` | 6 | 5 | 99,854 | 11 | 10 | 99,731 |
| `rnd128_s0` | 94 | 62 | 97,705 | 359 | 115 | 91,235 |
| `inv_k4_s0` | 6 | 5 | 99,854 | 13 | 12 | 99,683 |
| `rec_s0` | 5 | 4 | 99,878 | 7 | 6 | 99,829 |
| `sig_s0` | 12 | 10 | 99,707 | 27 | 23 | 99,341 |
| `inv64_s0` | 9 | 7 | 99,780 | 20 | 18 | 99,512 |
| `sup64_s0` | 6 | 5 | 99,854 | 9 | 8 | 99,780 |
| `rnd64_s0` | 94 | 62 | 97,705 | 893 | 128 | 78,198 |
| `l0_s1` | 3488 | 128 | 14,844 | 3627 | 128 | 11,450 |
| `rnd_l0_s0` | 57 | 43 | 98,608 | 215 | 100 | 94,751 |

La categoría residual `OTHER` aparece cero veces. Tres observaciones tienen una etiqueta del vocabulario que faltaba en las anclas de ajuste de la sonda. Los agregados no permiten reconstruir la exactitud equilibrada por clase. El [resultado completo](comprobacion_e40a4ca9575072bd.json) conserva por semilla el Brier multiclase, el rendimiento relativo a la referencia de entrenamiento, el máximo de errores por partida y las diferencias publicadas de aleatorio menos modelo con sus intervalos.

## Alcance de la comprobación

Se usaron exclusivamente los [estadísticos por partida](../F1/probes.by_game.npz) y la [matriz de sondas](../F1/probes.json) del [manifiesto original](../F1/manifest.json). El [código de extracción](../../dwm/eval/probes.py) y el [cálculo de las pérdidas](../../dwm/eval/field_scores.py) documentan la definición de las etiquetas y de la sonda. Las 512 partidas de ajuste y 128 de validación tienen identificadores distintos, ordenados y sin intersección. Esto comprueba la separación por identificador de partida. La posible relación entre partidas de un mismo origen no se determina con estos agregados.

Se reconstruyeron 2.160 filas, 1.800 diferencias con el control aleatorio apropiado, 360 medias y 1.080 contrastes. Coincidieron los **24.480** valores centrales e intervalos, con sus recuentos de réplicas válidas e indefinidas. La suma mantiene juntas ambas perspectivas de cada partida. Se usaron 10.000 remuestreos emparejados de partidas con semilla 0. La tolerancia numérica para comparar dos órdenes de acumulación fue de 2 × 10⁻¹¹ absoluta y 2 × 10⁻¹⁰ relativa.

Los intervalos son descriptivos, sin corrección por multiplicidad. Mantienen fijos los encoders, las sondas, las anclas y los controles aleatorios. El análisis de omisión se añadió después de conocer las medias. Se conservaron todos los modelos y el estado provisional de F1. La comprobación no reconstruye los pesos desde cero ni vuelve a acceder a los replays.

## Reproducción sin GPU

En el árbol aislado de WSL, con el entorno de R3 cargado, se pueden ejecutar las [seis pruebas](test_comprobar_sondas.py) y el [verificador](comprobar_sondas.py). El [diario](replica_sondas_14_15bfb057d058665d.json) contiene la invocación completa y los códigos de salida.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B "$DWM_EXP/F1-auditoria/test_comprobar_sondas.py"
"$PY" -B "$DWM_EXP/F1-auditoria/comprobar_sondas.py" --guardar
```
