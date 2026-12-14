# F1-2 · Permanencia de las variables de juego

**La hipótesis es compatible con el W1-L histórico e incompatible con una explicación universal de los encoders JEPA.** En L0, la pérdida respecto al control aleatorio es mayor en los campos menos persistentes. Para la media de las tres semillas de `inv` la asociación cambia de signo en las 40 combinaciones de representación, sonda, jugador y desfase de la lectura principal. Una asociación positiva puede deberse a que las variables rápidas ganan más frente al control aleatorio. Por sí sola no implica que se descarte una variable lenta.

## Medición

Se tomaron 4.916.363 filas de las 512 partidas de R-PAR de entrenamiento. Se emparejó el mismo puerto físico dentro de cada partida. Los desfases son diferencias de índices locales de la caché, que no conserva un tiempo físico por fila. Cada estadística usa ambos puertos. Para campos continuos se calculó la autocorrelación con signo y para discretos la fracción de entropía futura explicada por el valor actual. El fichero de resultados contiene también la entropía condicional normalizada. Las diferencias de sondas se midieron en las 4.096 observaciones de las mismas 128 partidas de V_a de F1-3.

| Desfase | Pares | Animación | Fase | Hitlag | Hitstun | Orientación | Saltos | Escudo | Posición | Velocidad |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.831.702 | 0,893 | 0,905 | 0,770 | 0,971 | 0,899 | 0,867 | 0,999 | 0,997 | 0,929 |
| 2 | 9.830.678 | 0,829 | 0,819 | 0,554 | 0,941 | 0,825 | 0,773 | 0,997 | 0,992 | 0,855 |
| 4 | 9.828.630 | 0,733 | 0,670 | 0,225 | 0,881 | 0,706 | 0,633 | 0,993 | 0,982 | 0,721 |
| 8 | 9.824.534 | 0,591 | 0,456 | −0,018 | 0,766 | 0,576 | 0,447 | 0,983 | 0,954 | 0,543 |
| 16 | 9.816.342 | 0,399 | 0,191 | −0,021 | 0,570 | 0,429 | 0,235 | 0,956 | 0,886 | 0,334 |

Se conservó la puntuación de F1-3, uno menos el cociente entre pérdida de la sonda y pérdida del predictor constante de entrenamiento. La diferencia es aleatorio menos modelo. Se recalculó la proporción tras sumar las pérdidas de cada réplica. Se remuestrearon partidas 10.000 veces por panel, con perspectivas emparejadas, pesos fijos y flujos independientes entre entrenamiento y validación. Cada intervalo del 95 % es exploratorio y condicional a los pesos. Los recuentos que siguen describen resultados muy dependientes entre sí. No son réplicas independientes ni pruebas ajustadas por multiplicidad.

## Resultados principales sobre nueve familias

| Representación o diferencia | Rango de ρ | IC negativo | Incluye 0 | IC positivo |
|---|---:|---:|---:|---:|
| L0, semilla 1 | −0,883 a −0,367 | 40 | 0 | 0 |
| inv, media de tres semillas | 0,217 a 0,867 | 0 | 0 | 40 |
| noinv, media de tres semillas | 0,333 a 0,867 | 0 | 0 | 40 |
| invperm, media de tres semillas | 0,333 a 0,867 | 0 | 0 | 40 |
| rec, semilla 0 | −0,133 a 0,633 | 2 | 10 | 28 |
| Diferencia de pérdida k = 4 menos k = 1 | −0,500 a 0,283 | 11 | 24 | 5 |

Con los 14 campos por separado y con las seis familias continuas se repiten los 40 signos negativos de L0 y los 40 positivos de la media de inv. La sensibilidad sobre solo tres discretas es menos estable. Para L0 da 8 intervalos negativos, 8 que incluyen cero y 24 positivos. Los controles aleatorios comparados consigo mismos tienen diferencia constante y correlación indefinida. Se conservan las 3.520 entradas, incluidas las indefinidas, en [la tabla de correlaciones](PERM_OBS.tsv) y los valores por campo en [los resultados sellados](perm_obs.json).

## Intervención y decisión

Se compararon exclusivamente `inv_s0` e `inv_k4_s0`. Coinciden la inicialización, la primera extracción, los datos, los 1.487.270 parámetros entrenables, las 5.000 actualizaciones y las 640.000 posiciones. Se verificaron todas las configuraciones. El horizonte es el del objetivo latente. La diferencia de pérdida equivale a la puntuación de k = 1 menos la de k = 4.

Hay resultados discordantes. Al desfase 4, la MLP sobre la representación propia previa a la proyección da ρ = −0,47 [−0,70, −0,20] para el cambio de pérdida. La sonda lineal sobre la representación proyectada del rival da 0,27 [0,07, 0,80]. La MLP sobre la representación proyectada propia da −0,20 [−0,55, 0,12]. El cambio de horizonte no identifica una explicación común. No se concluye causalidad, transferencia a juego ni una ventaja competitiva de la inversa.

**Decisión del consejo.** La intervención es ambigua. El ensayo sintético opcional queda fuera de esta campaña. Aislar una correspondencia artificial no resolvería la diferencia entre roles y sondas en juego ni alteraría la regla que exige el banco y el cruce de cachés. Se mantienen los controles y la vía estructurada hasta T-F2-09a. Un ensayo sintético posterior requeriría su propia enmienda antes de medir.

El auditor independiente reconstruyó puntos, signos y conteos de réplicas a partir de las sondas y rangos medios. La huella SHA-256 de `perm_obs.json` es `481d35044810be45501bf65c1c335b6ee86fbe3996ca46929b9dfe5803ab2fea`.
