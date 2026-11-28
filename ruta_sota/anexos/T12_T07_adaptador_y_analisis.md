# T-12 y T-07 · Adaptador caché ↔ Faynt y script de análisis de partidas

**Estado.** T-12 hecho en CPU: el adaptador reproduce, campo a campo, todo lo que Faynt lee de los jugadores, los mandos y el escenario, sin ningún error en 598.828 frames de 30 partidas de train y 30 de val, en las dos perspectivas. Además, T1 se validó con libmelee 0.47.6 y 3.000 frames de un replay real: 0 discrepancias frente al `Parser` que consume Faynt. Esa prueba descubrió y corrigió el nombre del temporizador de proyectiles (`expiration_frames`, no `frame`). La pérdida restante se concentra en los ítems reconstruidos desde la caché. T-07 hecho: esquema, análisis y configuración del preregistro, con pruebas sintéticas; el análisis reproduce las tasas de R5 dentro del error de Monte Carlo (§4.3).

Replay de T1: SHA-1 `fff56e6acd4d3df15511a4676534e5e264d55c00`, SHA-256 `905070e316ca9017af1a0ded725b9ee6167b9a741f8cd97049dce51dc4289b7e`. La pertenencia se verificó solo en el índice permitido `e1_v1_trval_items/index.json`: `split=val`, `contains_test=false`; no se leyó la reserva.

No se ha jugado, entrenado ni descargado nada. No se abrió ningún split de test ni la reserva independiente. Las partidas se eligieron desde el índice de la caché `e1_v1_trval_items` y pasaron por `e1common.assert_split_allowed`, que recalcula el split con el hash del sha1; no se leyó `splits.jsonl`. Ningún sha1 ni identificador de jugador aparece en el repositorio: las salidas con agregados están en `D:/melee-data/adapter_parity/`.

Entorno de la paridad masiva A6: `ebook-to-audio/.venv` (Python 3.12, numpy y scipy), `E0_DATA=D:/melee-data`, Windows 11, solo CPU. Entorno de T1 real: WSL2, Faynt-Tournament `d2096176` y su `.venv`, slippi-ai `5ada33e9`, `melee==0.47.6`, Python 3.12.3, solo CPU.

## 1. Ficheros y símbolos (todos nuevos)

| Fichero | Símbolos principales |
|---|---|
| `pilot/e1/adapter_faynt.py` | Espejos de `slippi_ai.types` (`Game`, `Player`, `Nana`, `Controller`, `Stick`, `Buttons`, `Randall`, `FoDPlatforms`, `Item`, `Items`), `to_slippi`, `flatten`, `leaf_values`. Fila → Faynt: `game_from_row`, `player_from_row`, `controller_from_ctrl14`, `present_game` (03 §4.3), `PresentStats`, `other_mask_from_vocab`. Frame → fila: `a6_frame_to_row` (A6/peppi) y `gamestate_to_row` (libmelee, duck typing, sin verificar). Referencia directa: `a6_frame_to_game` (semántica de `parse_peppi.py`). Mandos: `processed_buttons`, `processed_trigger`, `stick_libmelee`, `ctrl14_from_faynt_packed`. Escenario: `stage_value`, `randall_of`. Ítems: `ItemObs`, `ItemAssigner` (copia de `parsing_utils.py` L60-86, más `clone`), `items_to_faynt`, `items_I0`, `items_I1`, `ITEM_POLICIES`, `present_items`, `a6_items_by_row`, `gamestate_items`, `CacheItemTracker` |
| `pilot/e1/adapter_parity.py` | `select_games`, `run_game`, `FieldAcc`, `compare_items`, `item_cat`, `finish_items`, `main` |
| `pilot/e1/ADAPTER.md` | Tabla campo a campo, reglas de mandos procesados, pérdidas y pendientes del arnés |
| `pilot/e1/tests/test_adapter_faynt.py` | 18 pruebas |
| `pilot/e3/schema.py` | `validate_row`, `validate_rows`, `farm_score`, `read_jsonl`, `SchemaError` |
| `pilot/e3/prereg_config.json` | Umbrales de 05 con su sección de origen (`status: BORRADOR_PENDIENTE_DE_APROBACION`) |
| `pilot/e3/analysis.py` | `Group` (bloques y bootstrap Rao-Wu), `contrast`, `fisher_greater`, `holm`, `est_r`, `analyze_A0`, `analyze_A1`, `A1_harness_gate`, `analyze_E3_screen`, `select_D`, `analyze_E3_confirm`, `p_effective`, `confirm_family`, `verdict_E3`, `reestimate_n`, `noise_estimates`, `operational`, `cell_table`, `iqm`, `prob_superiority`, `stops_summary`, `run_stage`, CLI |
| `pilot/e3/README.md` | Uso, método y desviaciones |
| `pilot/e3/tests/synth.py`, `power_mc.py`, `test_schema_analysis.py`, `test_power_reproduction.py` | Generadores, Monte Carlo de reproducción y pruebas |

## 2. T-12: correspondencia y dónde se inyecta

La tabla completa está en [pilot/e1/ADAPTER.md](../../pilot/e1/ADAPTER.md) §2. En resumen:

- **Sustitución.** En la granja, el `Game` que guarda `self.last_read[i]` en `train/farm/faynt.py` L247 (tras L244-246); en el bot en vivo, `bot_faynt.py` L109-112, antes de `_tensors`. La clase que hay que instanciar es `slippi_ai.types.Game`, con `to_slippi(present_game(...), slippi_ai.types)`.
- **Sin correspondencia en la caché.** Son `character` y `nana`, que llegan por contexto; `randall`, que se deriva de `frame_id` con `melee.randall_position` inyectado; `fod_platforms`, que falta incluso en A6; y, de los ítems, `state`, los ítems sin dueño, más de 4 ítems y el `spawn_id`.
- **No predichos por el encoder base.** Ítems (`next_raw` los anula), mandos (son entrada), `character`, `stage`, `randall` y `nana`. El encoder predice acción, facing, airborne, saltos, stocks, hurtbox, `hitstun_flag` y los 12 continuos.
- **Mandos.** La caché guarda botones y gatillos físicos; Faynt lee los procesados. Reglas medidas sin excepción en 782.780 frames de train:
  - A procesado = A ∨ Z; el resto de botones, igual;
  - gatillo lógico = 49/140 con Z; si no, 1 con L o R digital; si no, max(L, R) si ≥ 43/140; si no, 0.
- **Vocabulario.** Ninguno de los 6.476.776 frames de val tiene una acción fuera del vocabulario de train (179). OTHER solo puede salir de un error del modelo.

## 3. T-12: paridad y error de ítems

Comando (Git Bash, raíz del repositorio; 17 min):

```sh
E0_DATA=D:/melee-data "../ebook-to-audio/.venv/Scripts/python.exe" -X utf8 pilot/e1/adapter_parity.py --n-train 30 --n-val 30 --stride 2 --seed 0
```

Salida: `D:/melee-data/adapter_parity/parity_20261122-183417.json`, solo con agregados. Los `Game` se comparan cada 2 frames; los asignadores de ítems recorren todos los frames.

### 3.1 Frame → caché y frame → caché → `Game` frente a frame → `Game` directo

| Comprobación | Train (30 partidas, 324.081 frames) | Val (30 partidas, 274.747 frames) |
|---|---|---|
| `a6_frame_to_row` frente a la caché en disco: celdas distintas | 0 | 0 |
| `build_cache.extract_projectiles` frente a `projectiles.npy` | idénticos | idénticos |
| `frame_id` = índice local de la caché | 100 % | 100 % |
| Personaje constante en la partida | 30/30 (todo Fox) | 30/30 |
| Campos de jugador (`percent`, `facing`, `x`, `y`, `action`, `invulnerable`, `character`, `jumps_left`, `shield_strength`, `on_ground`) | tasa de error 0, error máximo 0 | 0, 0 |
| Mandos (`main_stick`, `c_stick`, `shoulder`, los 8 botones) | 0, 0 | 0, 0 |
| `nana`, `stage`, `fod_platforms` | 0 (por construcción: Nana vacía; `fod` = 0 en los dos caminos) | 0 |
| `randall` | no comparado: NaN en los dos caminos sin libmelee; depende solo de `frame_id`, que coincide | ídem |
| `items.exists` / `type` / `state` / `x` / `y`, por ranura y frame | 7,78 % / 7,91 % / 7,61 % / 7,94 % / 7,93 % | 3,70 % / 3,78 % / 3,71 % / 3,80 % / 3,80 % |

Las dos perspectivas (p0 = puerto bajo y p0 = puerto alto) dan las mismas tasas. El error de los ítems vía caché se debe a lo que la caché no guarda: los ítems sin dueño (tipo 210, sobre todo en Yoshi's Story; hay 14 partidas de ese escenario en la muestra de train y 9 en la de val), `state` y el orden de ranuras sin `spawn_id`. **No afecta al arnés**, que lee los ítems de s_F de su propio `Parser`. Sí afecta a cualquier historia de Faynt reconstruida desde la caché, como M2 de 03 §8.

### 3.2 Error de I0 e I1 frente a los ítems reales en F + D

Las políticas se aplican a los ítems reales de s_{F−1} y s_F, que es lo que el arnés tiene de su `Parser`. Se comparan con los ítems reales en F + D, por identidad (`spawn_id`) y por ranura de Faynt. Hay un ancla cada 4 frames: 80.890 en train y 68.555 en val. «Recall» es la fracción de ítems reales en F + D que existen en la predicción. «Nuevos» son los nacidos en F+1…F+D, que ninguna política de 03 puede recuperar.

**Láser de Fox (tipo 54), val** (train entre paréntesis):

| D | Láseres reales en F + D | Nacidos dentro de la ventana | Recall (I0 = I1) | Precisión I0 | Precisión I1 | Error de posición de I0 en los que sobreviven (todos los percentiles) | Error de posición de I1, p50 / p90 / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 3.873 (4.414) | 25,3 % (24,3 %) | 0,747 (0,757) | 0,738 (0,748) | **0,839** (0,847) | 42 (= 6 × 7) | **0 / 0 / 0** |
| 12 | 3.877 (4.433) | 44,1 % (43,5 %) | 0,559 (0,565) | 0,553 (0,560) | **0,755** (0,768) | 84 | **0 / 0 / 0** |
| 18 | 3.844 (4.386) | 62,0 % (61,4 %) | 0,380 (0,386) | 0,373 (0,379) | **0,674** (0,685) | 126 | **0 / 0 / 0** |

**Todos los ítems, val** (train entre paréntesis). Incluyen los sin dueño (tipo 210, 34.634 de 41.401 en val), que se mueven despacio y no en línea recta:

| D | Recall | Precisión I0 → I1 | Error I0, p50 / p90 | Error I1, p50 / p90 / p99 |
|---|---:|---:|---:|---:|
| 6 | 0,944 (0,972) | 0,943 → 0,957 (0,971 → 0,978) | 4,04 / 6,16 | 0,42 / 0,85 / 3,35 |
| 12 | 0,901 (0,949) | 0,900 → 0,926 (0,948 → 0,961) | 8,05 / 12,03 | 1,64 / 3,10 / 10,85 |
| 18 | 0,864 (0,929) | 0,863 → 0,904 (0,928 → 0,948) | 11,85 / 17,31 | 3,68 / 6,60 / 21,44 |

Unidades de mundo. Ningún ítem que sigue vivo en F + D se pierde por una caducidad errónea de I1 (1 caso en val y 2 en train a D = 6, de unos 40.000). Los otros ítems con dueño (tipos 74 y 56, inmóviles y de vida corta) tienen error 0, pero el recall es de 0,60, 0,30 y 0,07 por los nacidos en la ventana.

**Lectura.**

- **Lo que sobrevive, I1 lo sitúa exactamente.** El láser de Fox va a velocidad constante: el error de I1 es 0 hasta el p99 en los tres D. Queda verificado lo que 03 §4.3 daba por INFERIDO.
- **Lo que no se puede recuperar.** La pérdida de I1 son los láseres nacidos en F+1…F+D (25 %, 44 % y 62 % de los presentes en F + D) y los que chocan antes de caducar (16 %, 25 % y 33 % de los que I1 predice).
- **La caducidad por temporizador** elimina el 46 %, el 60 % y el 71 % de los falsos láseres de I0 en val (precisión de 0,74 → 0,84 a D = 6, y de 0,37 → 0,67 a D = 18).
- **Siguiente paso.** Los láseres propios nacidos en la ventana serían previsibles desde la cola de mandos, pero no se modelan en v0 (03 §4.3). Si M2 muestra que pesan, ese es el siguiente paso barato antes de I2.

## 4. T-07: esquema y análisis

### 4.1 Pruebas

| Prueba | Comando (raíz del repositorio) | Resultado |
|---|---|---|
| Adaptador, 20 pruebas (incluye libmelee real y replay opcional) | `python -X utf8 -m unittest pilot.e1.tests.test_adapter_faynt -v` | OK; las pruebas dependientes de datos/entorno se saltan si no se proporcionan |
| Esquema y casos límite de T-07, 26 pruebas | `"../ebook-to-audio/.venv/Scripts/python.exe" -X utf8 -m unittest discover -s pilot/e3/tests -p "test_schema*.py" -v` | OK, 26 en 25 s |
| Reproducción de R5 (escala 0,15) | `"../ebook-to-audio/.venv/Scripts/python.exe" -X utf8 -m unittest discover -s pilot/e3/tests -p "test_power*.py" -v` | OK en 434 s: los 13 objetivos con \|z\| ≤ 1,86 (criterio \|z\| ≤ 4) |
| Reproducción de R5 (escala 1,0, para este informe) | `"../ebook-to-audio/.venv/Scripts/python.exe" -X utf8 pilot/e3/tests/power_mc.py --R-scale 1.0 --B 1000 --out power_mc_full.json` | tabla §4.3 |

Casos límite cubiertos:

- **Rechazo de filas mal formadas**, en 17 variantes: campo ausente o desconocido, tipo, enumerado, `pair_id`, `stock_margin`, `score` frente al desempate de la granja, `a_port`, `own` frente al brazo, NaN, `ereal_mismatch_frames` fuera de `e_real`, `k_rule` sin K y `missed_pct`.
- **Reglas entre filas:** duplicados, semilla base, celdas mezcladas, y pares rotos de los tres tipos (sin compañero, mismo puerto, escenarios distintos).
- **Celdas incompletas:** el criterio 24/48 da `no_evaluable` con 47 partidas o con una partida fallida.
- **Empates:** margen 0 y `score` 0,5 dan Δ = 0, P(X > Y) = 0,5, el empate no cuenta como victoria en el Fisher, y Holm funciona con p empatadas.
- **Bloques y estratos:** estratos con un solo bloque o ausentes; la varianza de Rao-Wu es insesgada y la ingenua sale 0,75 de la teórica.
- **A1:** `muerte` solo con 200 por celda (con 48 sale `inconcluso`). Un brazo con más del 2 % de fallos queda inválido y bloquea la muerte. La puerta del arnés tiene los estados `pasa`, `falla` (concordancia, frames desincronizados) e `incompleta`.
- **Cribado:** se niega a correr sin `b_star`; la selección da [12, 6]; S-2 se comprueba.
- **Confirmación:** veredictos `mejora` y `sin_efecto`; EST-R exige `ckpt_id`.
- **Umbrales:** cambiar `min_wins` en una copia de la configuración cambia el resultado, y `analysis.py` no contiene literales de umbral (se comprueba con `ast`).

### 4.2 Qué reproduce el Monte Carlo

Las partidas sintéticas siguen el modelo de R5: margen normal con σ = 2 (σ = 3 en el TOST), ρ_b = 0 y victorias binomiales. Pasan por las mismas funciones que usará el análisis real (`contrast` con bootstrap de bloques, `holm`, `fisher_greater`, `select_D`), con B = 1.000 réplicas bootstrap. La lógica de dos fases se comprueba con p analíticas, como hace R5, porque correr el bootstrap con 1.000 partidas por brazo × 40.000 réplicas no cabe en CPU. Margen y victoria se simulan por separado, como en R5.

### 4.3 Resultado

Corrida a escala 1,0 (B = 1.000, semilla 20261122; 2.648 s). z = (obtenido − R5) / sd de Monte Carlo con las réplicas de esta corrida.

| Objetivo (anexo de R5) | R5 | Obtenido | Réplicas | z |
|---|---:|---:|---:|---:|
| A1: FWER bajo el nulo, 48 por celda | 0,0493 | 0,0505 | 2.000 | +0,25 |
| A1: muerte errónea con 0,5 stocks en una celda, 48 por celda | 0,7155 | 0,7270 | 2.000 | +1,14 |
| A1: ídem, en tres celdas, 48 por celda | 0,4035 | 0,4155 | 2.000 | +1,09 |
| A1: ídem, en una celda, 200 por celda | 0,1219 | 0,1420 | 1.000 | +1,94 |
| A0: Fisher unilateral α = 0,10, n = 48, p₀ = 0,25, δ = 0,20 | 0,721 | 0,7157 | 4.000 | −0,74 |
| A0: ídem, p₀ = 0, δ = 0,15 | 0,943 | 0,9447 | 4.000 | +0,48 |
| Cribado: P(seleccionar la D con 0,5 stocks), σ = 2 | 0,674 | 0,6687 | 1.500 | −0,44 |
| Cribado: P(alguna D de {4, 6, 18} seleccionada \| nulo) | 0,271 | 0,2667 | 1.500 | −0,38 |
| Confirmación: P(«sin efecto» ±0,5), σ = 3, Δ = 0 | 0,966 | 0,9400 | 400 | **−2,87** |
| Confirmación: ídem, Δ = 0,25 | 0,532 | 0,5525 | 400 | +0,82 |
| Dos fases: FWER, nulo global | 0,0411 | 0,0388 | 40.000 | **−2,32** |
| Dos fases: P(rechazo de HP-1a en D = 6), 0,5 stocks solo en D = 6 | 0,6373 | 0,6372 | 40.000 | −0,04 |
| Dos fases: FWER, ídem | 0,0435 | 0,0448 | 40.000 | +1,30 |

**Las dos desviaciones de más de 2 σ son ruido de Monte Carlo, no defectos del análisis.** Las corridas a escalas 0,05, 0,15 y 1,0 usan la misma semilla y son prefijos de una misma secuencia: no se confirman entre sí. Se repitieron con semillas nuevas, con las mismas funciones del análisis y sin cambiar nada:

- **FWER de dos fases.** El valor exacto bajo el nulo global es 1 − (1 − α/6)(1 − α/3)² = 0,04111 con m = 3 y 0,04096 con m = 6 (Holm solo rechaza bajo el nulo global si rechaza en el primer paso; HP-1a, al contar solo mejoras, tiene probabilidad α/2m). Con las semillas 31337 y 4242, de 100.000 réplicas cada una, sale 0,04075 y 0,04081 (sd 0,0006): z ≈ −0,7 frente al exacto de 0,0411.
- **«Sin efecto» con Δ = 0 y σ = 3.** Con la semilla 987654 y 1.200 réplicas, P = 0,969 (sd 0,005), z = +0,6. La se bootstrap media es 0,12242, frente a la teórica σ√(2/1.200) = 0,12247; el semiancho medio del IC, 0,2389 frente a 0,2400.
- **Guiones de comprobación.** Están en el directorio temporal de la sesión (`check_two_stage.py` y `check_tost.py`) y no forman parte del repositorio. Su lógica es la de `power_mc.py` con otras semillas.

Diferencias de diseño que el Monte Carlo deja ver y que **no** se ajustan:

- en A1 el control a′ de cada D es común a los dos brazos, mientras R5 suponía contrastes independientes;
- con 200 por celda, la muerte errónea sale algo por encima de R5 (0,142 frente a 0,122; z = +1,9, dentro del criterio).

## 5. Desviaciones y decisiones conservadoras

1. **Dos validaciones complementarias.** La paridad masiva usa el NPZ A6 que pilot/e0 parseó con peppi y reproduce `slippi_db/parse_peppi.py`. T1 usa un `.slp` real, las clases de `melee==0.47.6` y `slippi_db.parse_libmelee.Parser`: 3.000 frames, 0 hojas distintas. El test opcional y su comando reproducible están en `pilot/e1/ADAPTER.md` §5.
2. **Escenario y Randall.** El valor numérico de `melee.Stage` es INFERIDO (no está en `sources/`); en el arnés se pasa `stage_value_fn`. Randall necesita `melee.randall_position`; sin ella el adaptador devuelve NaN a propósito.
3. **Ítems: todos, como `parse_peppi.py`** (también los sin dueño). La estructura y las ranuras de los proyectiles entregados por libmelee coincidieron con el Parser en el replay de T1; ese replay no contenía evidencia suficiente para cerrar aparte el caso de los ítems sin dueño.
4. **Caducidad de I1.** 03 §4.3 no menciona caducidad por tiempo; el encargo sí. I1 caduca un ítem cuando su temporizador (Item 0x1E), que en los datos baja 1 por frame y vale 1 en el último frame visible, llegaría a 0 en F + D. Sin dos lecturas del temporizador no caduca. Se informa también `I1_sin_caducidad`. Velocidad: la de 03 (diferencia de las dos últimas posiciones); si el ítem nace en F, la velocidad informada.
5. **Muestra de la paridad.** 30 partidas de train y 30 de val elegidas con semilla 0, y los `Game` cada 2 frames, por coste (unos 17 min). `--n-train -1 --n-val -1 --stride 1` recorre todas.
6. **T-07**, todo documentado en [pilot/e3/README.md](../../pilot/e3/README.md):
   - el esquema admite `b_exact_q`, `c` y los campos opcionales `block`, `ckpt_id` y `cmd_concordance` (los exigen 05 §3.2 y §8 y no están en 04 §8);
   - es estricto con los campos desconocidos;
   - los pares rotos se informan y no se excluyen;
   - el bootstrap usa Rao-Wu;
   - el lado de las hipótesis de la confirmación sigue a R5 (HP-1a y HP-18 solo cuentan mejoras; HP-1 y HP-2 son bilaterales);
   - HP-2 «mata la línea» se interpreta con la cota de Bonferroni sobre la p de victoria por semillas;
   - d = brazo `a` a D = 0 de A0;
   - A1 se macropromedia por rival × escenario, que con el diseño equilibrado equivale a «macro sobre los dos Phillip».
7. **Sin cmd_concordance en la fila,** la puerta de A1 queda `incompleta` y A1 sale `no_interpretable`. Es la lectura más conservadora de 05 §3.2.
8. **El fichero de configuración no es el sello.** Copia los valores del borrador 05 sin cambiar ninguno; `b_star` queda null hasta E3-0. No se ha fijado ni propuesto ningún umbral a la vista de resultados (no hay partidas).
9. **Ficheros existentes.** No se editó ninguno: solo se importan `e1common`, `build_cache`, `export_cache` y `common`.
