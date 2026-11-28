# pilot/e3 · Análisis preregistrado de las partidas (T-07)

Script de análisis de las etapas de juego A0, A1 y E3 de [05_PREREGISTRO_E3_BORRADOR](../../ruta_sota/05_PREREGISTRO_E3_BORRADOR.md) §3 y §7-§11, sobre filas de «una fila por partida» de [04](../../ruta_sota/04_ARNES_DE_JUEGO_Y_DEMORA.md) §8. Solo CPU, numpy y scipy. No hay ninguna partida real todavía: todo lo que se ha ejecutado es sintético.

| Fichero | Qué hace |
|---|---|
| `schema.py` | Validador de la fila (tipos, enumerados, rangos, coherencia de `pair_id`, `stock_margin`, `score` con el desempate de la granja, reglas de brazo) y de un conjunto de filas (duplicados, `seed = seed_base + game_index`, celdas homogéneas, pares rotos) |
| `prereg_config.json` | El preregistro en forma de datos: todos los umbrales, diseños y familias, con la sección de 05 de la que salen. `analysis.py` no tiene constantes de decisión (lo comprueba una prueba) |
| `analysis.py` | Estimadores, bootstrap, Holm, Fisher, criterios de paso, de «sin efecto» y de parada, reestimación del tamaño. CLI |
| `tests/synth.py` | Generadores sintéticos: modelo normal de R5 (margen continuo) y filas válidas (margen entero) |
| `tests/power_mc.py` | Monte Carlo que compara las tasas del análisis con las de `ruta_sota/anexos/R5_power_*.json` |
| `tests/test_schema_analysis.py`, `tests/test_power_reproduction.py` | Pruebas |

## Uso

```sh
# desde la raíz del repositorio (Windows: el intérprete del venv con -X utf8)
python -X utf8 pilot/e3/analysis.py --rows filas_A0.jsonl --stage A0 --out a0.json
python -X utf8 pilot/e3/analysis.py --rows filas_A1.jsonl --stage A1 --n-per-cell 48
python -X utf8 pilot/e3/analysis.py --rows filas_E3.jsonl --stage E3_cribado        # exige b_star en la config
python -X utf8 pilot/e3/analysis.py --rows filas_E3.jsonl --stage E3_confirmacion --confirmed-D 12,6
python -X utf8 -m unittest discover -s pilot/e3/tests -p "test_*.py" -v
```

`--replicas` existe solo para las pruebas: el preregistro fija 10.000.

## Qué calcula

- **Métricas** (05 §9): primaria `stock_margin` y coprimaria `score`, macropromediadas con igual peso por estrato (rival × escenario). En los Fisher de A0 y A1, victoria = `score == 1` (el empate es no victoria).
- **Contraste**: Δ = macro(tratamiento) − macro(control) sobre los estratos comunes. Un estrato que falta en un brazo hace que el contraste de A1 no se evalúe (p = None, nunca se rechaza).
- **Bootstrap** (05 §10, EXPERIMENT_PLAN §7): bloques `pair_id` (el par con cambio de puerto), estratificado por (rival × escenario), independiente por brazo (ρ_x = 0, como en R5). Esquema de Rao-Wu: en cada estrato se extraen m − 1 de los m bloques con reemplazo y peso m/(m − 1). Con 48 partidas por celda hay 4 pares por estrato y el bootstrap ingenuo infraestimaría la varianza en un 25 % (lo comprueba `test_rao_wu_variance_is_unbiased`); Rao-Wu la deja insesgada. p unilateral = (1 + #{Δ* ≤ 0}) / (B + 1).
- **EST-R** (HP-2): unidad el checkpoint (`ckpt_id`), t con df = 8 sobre las medias por checkpoint, bootstrap jerárquico (checkpoints y bloques) y sensibilidad «sin la semilla extrema».
- **A0** (05 §3.1): tabla por celda, criterio «a′ a D = 4 ≥ 24/48 contra `plat` → 200 por celda» (exige la celda completa con 48 partidas válidas; si no, `no_evaluable`), S-1 (d − a′ con d = brazo `a` a D = 0) y las puertas del arnés de Arena Yoshi con sus rangos de Fisher. σ̂ y ρ̂_b para dimensionar A1 y E3.
- **A1** (05 §3.2): 6 contrastes unilaterales de margen y 6 Fisher de victoria, cada familia con Holm al 0,05. `pasa` si hay algún rechazo; `muerte` solo sin rechazos, con todas las celdas a ≥ 200 partidas válidas y sin brazos inválidos; si no, `inconcluso`. Si la puerta del arnés (E-real frente a d) no pasa, `no_interpretable`.
- **Cribado de E3** (05 §7): b\* − a′ por D, D = 12 siempre y como mucho una de {4, 6, 18} (la de menor p si p < 0,10 y Δ̂ > 0); S-2 con b-oráculo-L.
- **Confirmación de E3** (05 §8, §11): HP-1a, HP-1, HP-2 (y HP-18) por cada D confirmada, Holm al 0,05 sobre el margen; veredictos `mejora`, `mejora_solo_en_margen`, `sin_efecto` (IC95 dentro de ±0,5 stocks y ±10 pp), `inconcluso`; HP-2 «mata la línea» y «b no peor que c».
- **Paradas** (05 §11): `stops_summary` reúne S-1, la muerte de A1, S-2, las puertas del arnés y los brazos con más del 2 % de fallos. La integridad (abrir la reserva, cambiar un checkpoint) no se puede ver en las filas.

## Desviaciones e interpretaciones (todas conservadoras o declaradas)

1. **Brazos y campos añadidos al esquema de 04 §8.** `arm` admite `b_exact_q` y `c` (brazos de E3 en 05 §4). Campos opcionales: `block` y `ckpt_id` (05 §8 los necesita para EST-R y no están en 04 §8) y `cmd_concordance` (la puerta de A1 exige concordancia de mandos ≥ 99 %, que tampoco está en 04 §8). Sin `cmd_concordance` la puerta queda `incompleta` y A1 sale `no_interpretable`.
2. **Campos desconocidos se rechazan** (modo estricto). Con `status` distinto de `ok` los campos de resultado pueden ser null.
3. **Pares rotos** se informan y no se excluyen: el bloque queda con una partida.
4. **Rao-Wu** en lugar del bootstrap ingenuo (ver arriba). La semilla del bootstrap (20261122) es una decisión de implementación.
5. **Lado de las hipótesis de la confirmación**: HP-1a y HP-18 bilaterales y solo cuentan mejoras; HP-1 y HP-2 bilaterales en cualquier sentido. Es la regla del Monte Carlo de R5 (`R5_power_e3.py` L259-265) con la que se obtuvo la FWER de 0,041.
6. **HP-2 «mata la línea»** (05 §11 dice «c − b\* ≥ 10 pp de victoria con Holm» sin precisar el paso): se exige Δ̂_w ≥ 10 pp y p de victoria por semillas ≤ α/m con el m de la familia (cota de Bonferroni, más estricta que cualquier paso de Holm).
7. **d en A0 y en la puerta de A1** = brazo `a` a D = 0 de A0 (05 §3.1: a D = 0 los dos brazos coinciden).
8. **A1 por estratos de rival × escenario** (05 §9) aunque 05 §3.2 dice «macro sobre los dos Phillip»: con el diseño equilibrado (8 partidas por escenario y rival) dan el mismo estimador.
9. **`b_star` es null** en la configuración: se fija en el sello E3-0 y el cribado se niega a correr sin él.

El fichero de configuración es un borrador (`status: BORRADOR_PENDIENTE_DE_APROBACION`). Ningún valor se ha fijado a la vista de resultados: no hay partidas.
