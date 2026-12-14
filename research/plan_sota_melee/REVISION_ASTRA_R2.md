# Revisión Astra R2 — cierre del plan Melee

**Veredicto: NO APTO todavía para entregarlo a un agente autónomo sin contexto.** Sí lo considero suficientemente maduro para cerrar el diseño científico mediante una última enmienda, sin necesidad de otra reescritura completa.

Fable ha resuelto buena parte de R1. Las deficiencias restantes afectan principalmente a la ejecución del protocolo, la validez de algunos contrastes y la separación efectiva de los datos reservados. Hay además varios errores que se pueden demostrar directamente leyendo el código existente.

El más grave es que **seguir literalmente el roadmap vulneraría las reservas de `V_b` y D18 antes de sus STOP correspondientes**.

He revisado los doce documentos, `REVISION_ASTRA_R1.md`, `RESPUESTA_FABLE_R1.md`, el resumen de Fable, las implementaciones locales relevantes, los índices de datos y los resultados nuevos de Push-T. Última comprobación de Push-T el **12 de diciembre de 2026 a las 23:49 UTC**.

Revisión exclusivamente de lectura. No he modificado archivos, ejecutado programas de investigación, lanzado partidas, accedido al contenido de los conjuntos sellados ni intervenido en procesos de Push-T o de la granja. Tampoco he verificado el HEAD remoto de Mateo.

Uso `00:143` para `00_INDICE.md:143`, y análogamente para los demás documentos. `R1` y `F` designan las dos revisiones anteriores. Las demás abreviaturas de rutas son las de `00:19–28`.

---

# 1. Comprobación de los hallazgos de R1

## 1.1. Correcciones que doy por buenas

He comprobado que están incorporadas al plan propiamente dicho.

| Corrección | Evidencia |
|---|---|
| Resultado científico garantizado sin prometer un agente superior | `00:10–13` |
| Índices temporal lógico y físico, cola comprometida y objetivo de actuación | `00:73–86`, `03:118–129`, `04:86–98` |
| Clasificación de oráculos y simuladores con información ampliada | `00:115–127`, `04:164–176` |
| Separación conceptual de `E-full`, `E-matched` y `A0w` | `04:167–169,203`, `07:70,78` |
| Copias del ring, cursor, máscaras, carriles terminados y comprobación de la sombra | `04:103–110,203–208,223–235`, `07:68,84–89` |
| `Checker` antes de transformar la lectura y prohibición de aprobar con cero comparaciones | `04:194`, `05:73`, `07:73` |
| Control positivo de causalidad y envenenamiento posterior a construir la cola | `07:95–105` |
| Encoder por frame, LayerNorm y separación de objetivos futuros | `02:76–89`, `04:326–327`, `07:104` |
| Distinción entre test retirado y cohorte independiente sellada | `00:203–205`, `03:19–25,90–102` |
| Admisión de la cola humana como proxy y necesidad de SIM-TRAJ | `03:147–153`, `05:162,167` |
| F0a homogéneo y F0c sin D18 | `05:92–97` |
| Inclusión de `A0` en F3a y de F4b-min antes de F3b | `05:183,204,209–210`, `10:128–129` |
| Separación E37/E38/E41 y réplica histórica con 64 partidas, 32 carriles y semilla 0 | `01:172–205`, `06:39–42` |
| Distinción entre superar una proporción publicada, reproducir competitivamente y vencer al agente | `01:199–205` |
| Conservación de partidas con fallos del predictor y de celdas saturadas | `06:160–161,198–209`, `07:190,196` |
| Concordancia SIM–Dolphin mediante diferencia de efectos y margen prefijado | `01:220–225`, `09:109–113` |
| PPO fuera de las dependencias obligatorias del predictor | `02:297`, `04:549–555`, `07:277` |
| Informe inconcluso como resultado válido | `05:325`, `09:191` |

Estas correcciones merecen conservarse.

## 1.2. Hallazgos bloqueantes e importantes que siguen abiertos

Uso los identificadores de la tabla de Fable para facilitar la integración.

| Estado | Hallazgos de R1 | Dónde persiste el problema |
|---|---|---|
| **Bloqueante** | B00-4, B05-7, B05-12, B10-12/13 | `03:99–101`, `04:499`, `05:115–120,161`, `07:145–146,255`, `10:85,100,111`. Lecturas anticipadas de `V_b` y D18. |
| **Bloqueante** | B02-15/16/17, T-MODEL-03 | `02:182–194,208`. La recurrencia devuelve información estructurada a `L2-Z`. El muestreo programado contradice la invariancia a las etiquetas omitidas. |
| **Bloqueante** | B00-3, B02-2, B05-23 | `02:164`, `04:426`, `05:247,299`, `09:198`. `H−S` puede confundir geometría y representación. El control de igualdad informativa de F6 sigue siendo opcional en otros documentos. |
| **Bloqueante** | B03-5, B02-23, B04-9/24, T-DATA-05 | `04:94–98,117–125,176,198–199`, `07:118`. Falta transportar el mando empaquetado exacto y verificar la emisión física después de ensamblar los inputs. |
| **Bloqueante** | B04-2, B10-2 | `04:39–48,356`. El `rsync` propuesto excluye el propio paquete Python `dwm/registry`. La protección del segundo destino tampoco es simétrica. |
| **Bloqueante** | B02-19, B03-10, B04-21 | `02:227`, `04:328`. Se pide D+1 a un decodificador cuyo máximo es 12. Recortar después llega tarde. |
| **Bloqueante** | B03-13/14/15, B05-15 | `03:202–205,220–249`, `05:166`, `07:126–129`. Faltan reglas completas de generación, partición y puntuación del banco. |
| **Bloqueante** | B06-8, T-RNG-02, T-PAR-02/03 | `04:281–291`, `06:87–92`, `07:69,170,175`, `09:42`. Tres políticas incompatibles para el backend confirmatorio. |
| **Bloqueante** | B06-16, B09-2 | `00:171–179`, `06:180–192`, `07:194–195`, `09:186–192`. Multiplicidad y veredictos parcialmente incompatibles. |
| **Bloqueante** | B10-3/9/15/16, división de puertas de R1:1172 | `07:240–275`, `10:74–85,99–119`. Varias puertas requieren módulos, resultados o fixtures posteriores. |
| **Bloqueante** | B04-27, B10-15/17 | `04:418–430`, `10:113–117,126–128`. Faltan tareas efectivas de entrenamiento, creación de manifiestos y comprobación de entradas. |
| **Bloqueante** | B06-25, B10-21 | `04:478–480`, `07:178–179`, `10:119,142–144,159`. Congelaciones incompletas, orden de apertura incorrecto y réplicas posteriores sin definición de autoridad. |
| **Importante** | B02-9/11, B04-20/25 | `02:86–89,120`, `04:120–122,299–314,327–331`. Contratos de dimensiones, encoder y códec incompatibles. |
| **Importante** | B01-9/10, B06-10/21/23 | `01:82,160–164`, `06:125,220,251`, `09:199`. Umbrales de H4, disponibilidad de R(D), estimador Dolphin y nombre del contador. |
| **Importante** | B05-13/14/16/21/24 | `05:163–172,212,233–241`, `10:113–119,131–135`. Controles y análisis descritos sin recorrido completo de ejecución. |
| **Importante** | B05-30 | `01:197–212`, `05:284–287`, `06:104`. Yoshi tiene panel, pero todavía faltan la generación de ciertos modelos, las demoras exactas por rival y su asignación completa. |
| **Importante** | B08-3/7/8, B10-8/24 | `08:43–54,71–94,115–128`, `10:15,83,112,179–180`. Presupuesto, RAM, duración, almacenamiento y camino crítico. |
| **Importante** | T-ALIGN-01, T-PAR-06, T-MODEL-02, T-RL-01 | `07:74,111,139,218`. Las aserciones siguen necesitando precisiones de implementación o de datos. |

La propuesta de cinco brazos de B05-31 queda aceptada con la condición del apartado siguiente.

---

# 2. Arbitraje de los seis desacuerdos

## 2.1. F6 con cinco brazos frente a cuatro

**Decisión: acepto los cinco brazos de Fable.**

Mi propuesta de R1 permitía que la selección del mejor WM eliminase precisamente el latente puro. Fable ha identificado correctamente esa debilidad en `F:414`.

Mantendría siempre `A`, `S`, `H`, `L2-Z` y `C*`. El incremento de 576 partidas está científicamente justificado.

Queda una contradicción importante. `00:136` y `05:247` hacen obligatorio el control informativamente equivalente cuando gana otro generalista. `00:225`, `08:77` y `10:157` lo hacen opcional.

**Texto para sustituir `00:225`, propagado a `05:299–313`, `08:73–77`, `10:155–157`:**

> F6-1 incluye obligatoriamente A, S, H, L2-Z y C*. C_info es el mejor de CQ-full y CQ-full-DAG según el mismo panel y desempate utilizados para elegir C*. Si C_info difiere de C*, entra como sexto brazo obligatorio en el primer bloque de todas las celdas. F6-1 cuesta 3.648 partidas con cinco brazos y 4.224 con seis. H3 exige también superioridad frente a C_info cuando sea distinto de C*. Los bloques adicionales de D18 corresponden a W* y C*. H2b se ejecuta en F6-2 únicamente si quedó incluido en el prerregistro firmado antes de F6-1. En otro caso se informa como no evaluado.

H2b cuesta otras 384 partidas. `H-SUP` se mantiene como control offline. Sin compararlo también en juego, la atribución específicamente al objetivo JEPA tendrá alcance limitado.

## 2.2. Reflexión izquierda-derecha en `S-geo`

**Decisión: acepto la canonicalización como ablación. Rechazo declarar una simetría física exacta general.**

`02:158` afirma exactitud física. `02:162` exige comprobar transiciones en SIM. `07:150` comprueba otra cosa, que una red produzca predicciones iguales al reflejarla.

Una transformación reversible de las coordenadas, una simetría de las transiciones y la equivariancia de un predictor entrenado son tres propiedades distintas.

**Sustituir `02:158,162,164` y `07:150` por:**

> geo-R utiliza un marco fijado por el facing propio en F para toda la historia, la cola y el despliegue. Refleja posiciones, velocidades horizontales, facing, ambos sticks, proyectiles y geometría del escenario. Los ejes centrados cambian de signo y los normalizados a [0,1] se transforman mediante 1−x. La salida vuelve al marco original.
>
> T-GEO-01a verifica que aplicar dos veces la transformación recupera los campos originales, con igualdad discreta y tolerancia numérica de 10⁻⁵. T-GEO-01b comprueba por separado la correspondencia física de prefijos y transiciones reflejados en SIM, por escenario y condición. El aumento de datos queda desactivado donde falle esta prueba. No se exige equivariancia a una red sin esa restricción.
>
> En los contrastes H−S, H−H-RND y H−H-SUP todos los brazos comparten exactamente la misma geometría estructurada. El factorial geo-T × geo-R se informa por separado. La geometría principal se fija antes de comparar las representaciones.

Así se conserva la lección útil de Push-T sin contaminar H2.

## 2.3. Estrés como formato principal del mecanismo

**Decisión: acepto el formato de estrés en F3a.** Mantendría F3b en los dos formatos.

La diferencia histórica de aproximadamente 56 pp a D2 es prometedora, aunque está confundida por `own` y la agrupación de cerebros. El propio plan lo reconoce en `00:245,256`.

Hay dos errores adicionales en `05:185,194`. `E-matched` tiene como referencia determinista a `A0w`. Una igualdad entre `Xp` y `Xz` tampoco permite concluir que Faynt ignore el mando rival.

**Sustituir `05:184–185,194` por:**

> F3a utiliza Arena D0 como formato principal de diagnóstico. El hueco recuperable se remide con own=1, agrupación homogénea y los mismos bloques de partida. R(D) solo se interpreta si el límite inferior del IC95 de A0−A es al menos 10 pp. E-full se compara determinísticamente con A0 y E-matched con A0w. En ausencia de hueco estable, el resultado del mecanismo se declara inconcluso para ese formato. La semejanza de Xp y Xz no identifica por sí sola el uso del mando rival. F3b conserva estrés y duelo a igual demora con independencia de este resultado.

En `09:99,103` debe desaparecer la conclusión general sobre tres formatos derivada de un experimento que únicamente juega uno.

## 2.4. M-PERM sintético opcional

**Decisión: acepto que sea opcional. M-PERM-obs y la intervención k=1/k=4 quedan obligatorios.**

El argumento de Fable en `F:415` es razonable. La dificultad está en que `05:127` convierte una correlación observacional en confirmación causal.

Además, cambian el signo de la métrica, los retardos y el split entre `05:126`, `04:460,500`, `10:103` y `11:142`.

**Sustituir esos protocolos por:**

> M-PERM-obs calcula la persistencia de cada campo en train para Δ∈{1,2,4,8,16}, mediante autocorrelación en continuos y entropía condicional normalizada en discretos. La pérdida de legibilidad se define como rendimiento de la sonda aleatoria menos rendimiento de la sonda JEPA, sobre las mismas anclas de V_a-128. Se informa la correlación de Spearman con IC por partida y se compara k=1 frente a k=4 manteniendo arquitectura, datos y presupuesto. El resultado constituye evidencia compatible o incompatible con la hipótesis de permanencia. El ensayo sintético queda condicionado a ambigüedad y enmienda previa.

## 2.5. Curva contra `fox_d18_ditto_v4`

**Decisión: acepto realizarla después de completar F6-1. Es obligatoria.**

`F:416` resuelve correctamente la tensión entre reservar al rival y entregar la curva.

**Sustituir `01:129`, `00:194`, `06:74` y precisar `10:158`:**

> F5-3 juega contra gm con semillas 36000–36911. F6-C juega contra fox_d18_ditto_v4 con semillas 37000–37911. Para la demora D se utiliza el bloque de 48 semillas que comienza en base+48·D, común a todos los brazos. F6-C comienza después de cerrar y registrar el análisis de F6-1, con idénticos checkpoints y sin selección adicional. Ambas curvas se publican incluso cuando el resultado principal sea negativo.

En `01:225` y `08:167` cambiar «solo tras STOP-10» por «tras STOP-6 y el cierre de F6-1» para el Dolphin contra ditto.

## 2.6. Eliminación de neutral2 multidemora

**Decisión: acepto eliminar las 1.536 partidas. Conservo las dos excepciones ya presupuestadas.**

La evidencia disponible justifica bajar la inversión. El 3/48 frente a 11/48 de Yoshi es descriptivo y tampoco aísla por sí solo el efecto del selector.

**Sustituir `00:134`, `02:36,305`, `05:104,279` por:**

> N2 se desarrolla para Fox D0. Se permiten exclusivamente dos diagnósticos con demora. F0b juega 144 partidas a D∈{0,1,2}, emparejadas con las celdas own=1 de F0a. F5-N2 juega 96 partidas a D2, W* frente a W*+N2, después de STOP-5. Ninguno selecciona checkpoints ni interviene en la confirmación científica. Se eliminan las 1.536 partidas multidemora y toda aplicación de N2 a Yoshi.

Acepto también mantener T1–T3 como hipótesis del investigador principal. La prioridad de inversión en `S` y políticas directas es compatible con confirmar la tesis latente.

---

# 3. Coherencia interna y errores demostrables

## 3.1. Reservas de datos — bloqueante

### `V_b` se abre anticipadamente

- `00:205`, `03:101`, `06:266` prescriben una única lectura en STOP-B.
- `05:119` exige las 128 partidas de validación de R-PAR.
- `04:499`, `10:100` ejecutan `--split rpar_val` durante F1.
- `07:145,255`, `10:85` incluyen esa réplica incluso en G-HIST de F0.

He comprobado el reparto mediante los índices locales.

| Inventario | Resultado comprobado |
|---|---:|
| R-FOX train | 2.199 |
| R-FOX val | 333 |
| `V_a` | 163 |
| `V_b` | 170 |
| R-PAR val incluido en `V_a` | 60 |
| R-PAR val incluido en `V_b` | **68** |

La excepción histórica consume material reservado aunque luego se excluya del informe de selección.

### D18 también se abre anticipadamente

`07:146` autoriza expresamente la lectura histórica antes de STOP-5. `10:111` la exige. `07:177` permite omitirla del detector mediante la etiqueta `hist`.

Esto contradice `00:143,206`, `05:11` y la afirmación del resumen de Fable.

### E0 contiene datos retirados

He cruzado por metadatos `W/evidence/E0/splits.jsonl:1–288` con `W/evidence/E1/splits.jsonl:1–3660`.

| Partidas de E0 | Clasificación posterior |
|---|---:|
| Train | 180 |
| `V_a` | 10 |
| `V_b` | 14 |
| Test retirado | **84** |

Por tanto, reproducir literalmente la cifra histórica 32.616/33.186 de `W/evidence/E0/E0_DATA_REPORT.md:69–74` recorriendo E0 entero incumpliría `03:22,102`.

**Parche obligatorio para `03:31,99–101,118`, `05:119`, `07:111,145–146,177,255`, `10:85,100,111`:**

> F0 ejecuta únicamente G-HIST-FARM. F1 y F2 utilizan train y V_a hasta STOP-B. La elección de candidatos y sus hashes se registran antes de acceder a V_b. En STOP-B se realiza una única pasada conjunta sobre V_b que produce las tablas de cierre y los agregados históricos de R-PAR por sha. Se conservan esos agregados para cualquier comprobación posterior. La cifra histórica D18 se cita desde su informe existente y no se remide antes de STOP-5. La etiqueta hist nunca concede permiso de lectura. T-ALIGN-01 reproduce los filtros de E0 sobre una fixture y el subconjunto permitido, con una línea base propia. La cifra original se conserva como antecedente. Ninguna prueba recorre el test retirado.

Añadir una guarda de acceso **antes de leer las filas**, además del detector de informes.

## 3.2. Aislamiento y comandos — bloqueante

### El sincronizador elimina el paquete de registros

`04:46` contiene:

```bash
--exclude registry --exclude experiments
```

Ese patrón también excluye `dwm/registry/`, que contiene `access.py`, `frozen.py` y `pusht_watch.py` según `04:356`.

**Reemplazo literal:**

```bash
--exclude=/registry/ --exclude=/experiments/ --exclude=__pycache__/
```

En `04:39–42`, validar con `realpath` ambos destinos, `dwm-code` y `melee-llm-dwm`, antes de cualquier sincronización con borrado.

### Entorno incompleto

`04:65` define un `PYTHONPATH` insuficiente para ejecutar las pruebas desde ambos árboles, y `04:78` utiliza una variable que `env.sh` nunca exporta.

**Sustituir `04:65` por:**

```bash
export PYTHONPATH="$DWM:$MD/train:$MD:$MELEE_SIM:$G/w/pilot/e1"
export DWM_EXTRA_PYTHONPATH="$DWM:$G/w/pilot/e1"
export PYTHONDONTWRITEBYTECODE=1
export UV_OFFLINE=1
```

`M/train/farm/phillip.py:28–38` invoca `uv run --with onnx --with numpy` si tiene que convertir el modelo. Puede provocar una descarga inesperada. Si faltan dependencias locales, corresponde STOP-12.

También hay que añadir `import os` al parche propuesto para `phillip.py:10–20`.

### Receta de campaña que puede continuar tras fallar una comprobación

`10:24–35` ofrece comandos secuenciales sin terminación obligatoria ante error. El fallo de `sha256sum` no impide por sí mismo ejecutar la línea siguiente.

Además, `configs/campaigns/ID.json` vive dentro del destino que `rsync --delete` vuelve a sincronizar.

**Sustituir `10:24–35` por el contrato siguiente:**

> CAMP es un script versionado scripts/camp.sh ID JOBS, con set -euo pipefail. Genera el contrato de campaña y el prerregistro en $DWM_EXP/ID, valida sus hashes, las autorizaciones, las puertas y la memoria antes de lanzar. El supervisor consume exactamente el contrato sellado. Espera al estado complete o failed, termina con error ante failed, verifica, recoge, analiza y genera REPORT.md. Los contratos ya firmados nunca se regeneran durante un relanzamiento. Todas las rutas de informes son absolutas respecto a DWM_EXP.

Añadir `camp.sh` y los generadores de `prereg.json`, `PREREG.md` y `PREREG.sha256` a `04:339–361` y T-F0-05/06.

### Autoridad de E1

`04:31` dice correctamente que una segunda copia debe hacer fallar el arranque. `07:178` exige que importar esa copia resuelva automáticamente la misma autoridad.

`E1/e1common.py:25–27,44–46` deriva la raíz a partir de su ubicación. No tiene ese comportamiento.

**`07:178` →**

> T-SEAL-01 comprueba antes de importar y usar E1 que la ruta real de e1common coincide con la autoridad W/pilot/e1. Una segunda copia provoca un error de arranque. La comprobación de sellos usa exclusivamente metadatos y una autoridad de juguete para las pruebas negativas.

## 3.3. Predictor y contratos de información — bloqueante

### `L2-Z` todavía recibe una vía estructurada

`02:38` promete un latente puro. `02:190` inicializa `ŷ₀` con los campos observados en F. `02:193` introduce además una copia del valor anterior.

Esto invalida la interpretación de H2z.

**Sustituir `02:190–194` por:**

> S y H inicializan ŷ₀ desde el estado estructurado autorizado. L2-Z inicializa ŷ₀ exclusivamente mediante decode(z_F). En L2-Z la realimentación, las copias discretas y los residuos continuos solo pueden depender de estados previamente decodificados o predichos. El adaptador común puede usar los campos de su lista blanca después de la predicción. Ningún valor estructurado observado se introduce directamente en la transición latente. La inicialización de copia usa α=5, residuo continuo cero y desempate a favor del valor anterior.

### `sparse` incumple su propia prueba

En `02:191`, la verdad entra durante el entrenamiento con probabilidad entre 100 % y 50 %. `07:140` exige que modificar etiquetas omitidas no cambie la actualización.

Además, `E1/models.py:316–338` utiliza `prev` para el cambio de animación y el residuo continuo. Aunque se elimine el teacher forcing, esos términos pueden introducir dependencia de objetivos omitidos.

**`02:191,208` →**

> La comparación principal dense12/sparse utiliza despliegue autorregresivo predicho en ambas condiciones. En sparse se anulan todas las pérdidas directas de pasos omitidos, incluidas las auxiliares. Los residuos y pesos de cambio se calculan respecto al estado desplegado anterior. Las etiquetas de eventos admitidas se construyen y congelan antes de la prueba de perturbación. El muestreo programado queda como ablación separada.

### `q-lim` falla en D12

`E1/models.py:601–607` ejecuta `L=D+1`. El límite del muestreador está en `E1/models.py:530`.

**`02:227`, `04:328` →**

```python
if D == 0:
    return empty_chain()
L = min(D, 12)
u = q.sample_chains(win, stage, regime, D=L-1, K=K, gen=gen)
return repeat_last_to_length(u, D)
```

Las dos funciones auxiliares del ejemplo deben implementarse en `dwm/models/rival.py`. Para lotes multidemora, agrupar por longitud o aplicar máscaras.

### Otras inconsistencias verificadas

| Referencia | Texto a reemplazar → texto nuevo |
|---|---|
| `02:86`, `04:327` | Dos órdenes de argumentos → `encode_last(win61, history_mask, stage)` |
| `02:89`, `04:314–317` | H=64 frente a H=188 y S=0 frente a `None` → `latent_dim` mide exclusivamente el residuo aprendido, S=0, H=64, L2-Z=128. `rep_dim` mide la representación completa. |
| `04:120–122,208,299–300` | Historia contractual fija de 16 → `hist_len=16` salvo L0, que admite `16+r`, con `r=(-D) mod 4`. |
| `04:404–406`, `07:99` | `sample_windows` sin `oracle` y dimensiones fijas de 12 → añadir `oracle=False`, `Dmax`, máscaras por muestra y objetivos limitados a `i≤D`. |
| `02:120`, `04:331` | «gatillos analógicos se discretizan con el códec de q» → «q predice ocho bits y dos sticks. Los analógicos se copian del mando anterior y no tienen término de pérdida». Véase `E1/models.py:444–477`. |
| `02:138,198`, `04:396` | Reutilizar literalmente cuatro eventos → `StateHeads` existente dispone de tres eventos. Añadir y contar una cabeza propia de primer contacto. `E1/models.py:37,317`. |
| `02:63,253` | «la pérdida de stock ... dispara» → «la probabilidad predicha de pérdida de stock superior a 0,5 dispara el fallback». Nunca consultar la pérdida verdadera futura. |
| `02:251`, `04:169` | «ítems verdaderos en los oráculos» → `E-full/E-matched` usan parser verdadero. `Ea` usa I1 y el adaptador común. |
| `04:182–185,495` | Parser estricto que no enumera `own` ni `tape` → añadir `own=0|1`, `tape=0|1` y validar las combinaciones admitidas por brazo. |
| `04:167–172`, `06:15`, `07:59` | Alias `Efull`, `Ematched`, `M` → tabla única de conversión entre nombre científico y spec. En las filas se guarda siempre el nombre científico. |

## 3.4. Mandos y registro SIM-TRAJ — bloqueante

He verificado `E1/adapter_faynt.py:235–261,327–351`. La conversión del paquete de Faynt a 14 valores es aproximada. Además, `present_game` reconstruye el `controller` de ambos jugadores mediante el códec de las filas.

El camino original de Faynt utiliza `controller_of` directamente sobre el paquete de 13 componentes en `M/train/farm/faynt.py:283–284`.

Por tanto, la garantía de `02:241` todavía no está implementablemente cerrada.

**Inserción en `04:119–125,176`:**

> CausalBatch incluye last_chosen13[B,13], inicializado a NEUTRAL en reset. Después de present_game se reemplaza p0.controller mediante controller_of(last_chosen13), exactamente como FayntBrain. La cola del predictor utiliza el códec de entrada del motor. El mando lógico empaquetado se conserva independientemente de las conversiones físicas.

**Sustitución en `07:118`:**

> Para cada emisión física t con aplicación observada, applied_raw[t+1] coincide con sent_raw[t] y applied14[t+1] coincide con decode_raw(sent_raw[t]). La relación entre chosen13[F] y sent_raw[F+D] se contrasta mediante el mismo recorrido de generación del mando físico que usa el bot. Se verifican reset, máscaras, decisiones sin aplicación por terminación y mandos elegidos no disponibles del rival remoto.

Otra deficiencia está en el momento del registro. `M/train/farm/run.py:123–139` ensambla ambos inputs y ejecuta el paso después de `br.act`. Un `Observer` llamado exclusivamente dentro de `act`, como propone `04:199`, no puede observar toda esa información, especialmente en el último frame.

**Añadir a `04:249–253,441`:**

> La observación de la decisión y el registro físico son dos etapas. farm.run entrega al registrador copias del input ensamblado antes de env.step y del estado, input aplicado y terminal después del paso, antes de cualquier reinicio. SimLog empareja ambas etapas por partida, generación, jugador y frame. El registrador no devuelve información al cerebro.

## 3.5. Checkpoint histórico y datos locales

Buenas noticias. No hace falta descargar W1-L para T-F0-19.

He localizado y comprobado:

```text
D:\melee-data\e1_runs\w1_pair_seed1_local\
w1l_seed1_actions_auto_20261129-023407\ckpt.pt
```

SHA-256 completo:

```text
20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491
```

Coincide con `W/deliverables/runpod_w1_pair/TRACEABILITY.md:19`.

Su `config.json:4–5,27–29,61–63,137` utiliza `enc_kind=prereg`. Es `BlockEncoder`, NC33, sin sidecar de proyectiles. Véase `E1/train.py:274–277,533–535`.

**`05:163` →**

> L0 utiliza sin modificaciones el BlockEncoder NC33, la dinámica AR y el decodificador del checkpoint W1-L s1. La GRU común se aplica a los brazos nuevos. L0 alinea el ancla en F−r, incorpora los mandos observados hasta F y únicamente las hipótesis autorizadas hasta F+D.

El `rollout` correspondiente está en `E1/models.py:704–722`.

También he comprobado, mediante metadatos, la correspondencia completa de los dos índices `e1_v1_trval` y `e1_v1_trval_items`. Coinciden las 2.532 partidas en sha, split, escenario, longitud y desplazamiento, con 24.753.258 filas. Los NPZ originales referenciados están presentes.

Quedan dos precisiones:

- `03:42` debe llamar **desplazamiento en caché** a `start`. El índice no demuestra por sí solo la igualdad del identificador físico del primer frame.
- `04:410` debe especificar una implementación nueva de ventanas acotadas. `E1/data.py:85–106` construye un `Block` materializando datos. Reutilizarlo sobre el corpus completo no cumple la restricción de memoria.

## 3.6. RNG, emparejamiento y semillas

### Backend de confirmación

`04:291` exige cinta en confirmación y tolera grafo en cribado a partir del 25 % de sobrecoste. `06:91` permite grafo en confirmación. `09:42` usa el 20 %.

`07:69` tampoco demuestra equivalencia distributiva mediante un χ² con p>0,01 sobre cuatro partidas.

**Reemplazo común:**

> Toda comparación emparejada de DWM emplea TapeStep eager para los cerebros Faynt controlados, con campaign_seed común a los brazos comparados. El grafo queda como backend de rendimiento separado. Su equivalencia se evalúa sobre entradas fijas, logits condicionados y márgenes de equivalencia registrados antes de medir. Un resultado no significativo de χ² no demuestra equivalencia. La eventual falta de equivalencia del grafo no bloquea la cinta.

Para Phillip, `M/train/farm/phillip.py:93–100,115–126` entrega al agente ONNX una semilla de lote. El código actual no ofrece una cinta por asiento.

> Se registra por separado el RNG del rival remoto, su semilla, tamaño y orden de lote. T-RNG-04 solo afirma invariancia por permutación sobre componentes con cinta indexada. Cualquier afirmación equivalente sobre Phillip requiere instrumentación y prueba propias.

### Emparejamientos imposibles con el esquema actual

`06:22,83` incluye `exp_id` y `delay_D` en claves que impedirían algunos contrastes previstos.

Ejemplos:

- F0b frente a F0a.
- `A0` frente a `A(D)` en F3a.
- H2b entre F6-2 y F6-1.
- Contrastes entre demoras con bloques compartidos.

**`06:18–23,83` →**

> Añadir pair_group, design_D y rival_id. delay_D conserva la demora realmente aplicada al brazo. design_D identifica la condición experimental y permite que la referencia A0 tenga demora real cero. pair_id se deriva de pair_group, bloque y semilla. Cada contraste declara qué factores varían y qué factores se mantienen fijos. El emparejamiento conserva escenario, puerto, rival y todos los factores comunes. Los experimentos que comparten controles también comparten campaign_seed.

Conservar la orientación original AB/BA y guardar separadamente el puerto efectivo del bot. `07:185` no debe borrar la orientación original al normalizar.

### Semillas históricas omitidas

Se encuentran usos anteriores en:

- `S18/farm_scripts/07_smoke.sh:7–9` — 20000–20003.
- `S18/farm_scripts/08_scale.sh:6–8` — 30000–30031.

`04:496` propone además perfilado desde 20100, que colisiona con F0c.

Propongo la siguiente asignación concreta para `00:185–197`, `05:82–94,183,210`, `06:79` y `10:83,125`.

| Uso | Semillas |
|---|---|
| Humo nuevo | 20008–20015 |
| F0a/F0b | 20048–20095 |
| F0c | 20096–20143 |
| Perfilado común | 20144–20191 |
| F3b | 30096–30191 |
| F3a | 30192–30287 |
| Ampliación F3a | 30288–30383 |
| Ampliación F3b | 30384–30479 |
| Xq frente a Xp | 30480–30575 |

Estos solapes afectan al desarrollo. No he encontrado evidencia que permita declarar contaminadas por ellos las reservas F6.

### SIM-TRAJ no cabe en B48

`03:78` contiene 48 partidas train y 24 val por demora, repartidas entre dos rivales. Eso produce **24 y 12 partidas por rival**, respectivamente.

`05:8`, `06:92` y `07:170` no admiten esos tamaños.

**Añadir:**

> SIMTRAJ es un modo de recogida de datos independiente de los bloques de inferencia. Ejecuta 24 partidas train y 12 val por demora y rival, siempre con games=lanes, balanceando los seis escenarios y los dos puertos. No se utiliza para inferencia confirmatoria de score. T-RNG-02 admite explícitamente simtraj24 y simtraj12.

## 3.7. Banco contrafactual

El diseño ha mejorado considerablemente, pero todavía admite implementaciones incompatibles.

| Problema | Referencia |
|---|---|
| Se permite cambiar el multiconjunto cuando resulte conveniente | `03:203` frente a `07:126` |
| Se obtienen raíces desde validación para entrenar la cabeza de lectura | `03:204,233,249` |
| No queda establecido cómo restaurar al rival reactivo y sus estados internos | `03:205` |
| Daño con «umbral fijo» sin valor, recuperación y acción disponible sin definición operacional | `03:224–229` |
| 2.048 familias «por raíz distinta» frente a 4.096 raíces y 16.384 candidatas | `03:233`, `10:116` |
| Se exige azar a un modelo estado+acción que puede aprender interacciones | `03:247`, `07:129` |
| El orden fijo de las etiquetas proporciona un atajo trivial | `03:199–200`, `07:128` |
| L18 se genera antes del permiso en un documento y después en otro | `03:214`, `05:166`, `10:116` |

**Texto de sustitución para `03:202–255`, conservando las fórmulas existentes:**

> El banco utiliza hasta 4.096 raíces identificadas por partida original, semilla, prefijo y frame. La partición se hace por partida original antes de generar variantes. Todas sus raíces y ramas pertenecen a la misma partición. Las fuentes de entrenamiento proceden de SIM-TRAJ train y las de evaluación de SIM-TRAJ val o de escenas independientes.
>
> Se generan hasta 16.384 candidatas para obtener 2.048 familias informativas en total, 512 para ajuste de lectura y 1.536 para evaluación. A y B deben conservar exactamente el multiconjunto de mandos. El orden de presentación de estados y secuencias se aleatoriza después de establecer la verdad física. La orientación de la etiqueta permanece oculta al evaluador.
>
> La tarea primaria es el primer contacto favorable hasta L∈{6,12}, definido por el primer inicio de hitstun causado al rival antes de recibirlo. Empates simultáneos se excluyen y contabilizan. Las ramas utilizan la misma continuación de 30 frames y la misma secuencia abierta del rival. La modalidad reactiva requiere comprobar también la reproducción del estado interno y RNG de la política rival. Las demás tareas son secundarias hasta disponer de definiciones numéricas completas. L18 se genera y evalúa únicamente tras STOP-5.
>
> Se asigna 0,5 a empates de predicción. Los intervalos se agrupan por partida de origen. El banco exige acierto individual balanceado de al menos 60 %, límite inferior del IC95 de la ventaja sobre los controles triviales mayor que cero y límite inferior del IC95 del signo de interacción mayor que 50 %. Los controles conjuntos estado+acción se informan como competidores capaces de aprender interacciones. El requisito adicional de +5 pp frente a noINV pertenece exclusivamente a la decisión sobre la inversa.

`03:261` tiene la aritmética correcta. `05:166` debe sustituir «≈2,6 M frames» por «hasta 18.874.368 frames más restauración de prefijos para las dos modalidades previstas».

---

# 4. Estadística y alcance de las afirmaciones

## 4.1. El procedimiento confirmatorio no garantiza el error declarado

`06:180–181` asigna α=0,05 tanto a la secuencia fija como a la familia Holm independiente. `07:194` exige que el procedimiento conjunto mantenga una tasa de falsos positivos ≤0,05.

Dos familias independientes al 5 % pueden alcanzar conjuntamente:

\[
1-(1-0,05)^2=9,75\%.
\]

La independencia real tampoco está garantizada porque comparten controles.

**Sustituir `00:179`, `06:180–192` y ajustar T-STAT-09:**

> El presupuesto confirmatorio familiar total es 0,05. Se asigna 0,025 unilateral a la secuencia H1→H3→H4→H5 y 0,025 a la familia de representación mediante Holm. H1 exige superar simultáneamente sus dos coprimarias. H3 exige los controles directos prespecificados. H5 exige evidencia positiva en ambos rivales mediante una prueba de intersección. La familia de representación incluye H2, H2z de no inferioridad y, cuando se pretenda afirmar, H2z de superioridad y H2b. La pertenencia de H2b se firma antes de comenzar F6. Se informan los IC95 nominales y las decisiones corregidas por multiplicidad.

T-STAT-09 debe simular también nulas parciales y la frontera de no inferioridad −5 pp. Una simulación donde todos los efectos son cero no comprueba el error de una verdadera hipótesis nula de no inferioridad.

`07:194` exige además que el límite superior binomial del 95 % sea ≤0,05 en 4.000 simulaciones. Esa condición rechazará con mucha frecuencia un procedimiento correctamente calibrado cuya tasa verdadera sea exactamente 0,05.

Propuesta concreta para la prueba:

> Ejecutar al menos 4.000 simulaciones por escenario, publicar estimación e intervalo de error Monte Carlo y fallar si el límite inferior unilateral del 95 % supera 0,05. Verificar adicionalmente las reglas analíticas de reparto de α. La potencia definitiva se calcula por separado antes de STOP-10.

## 4.2. Los cuatro veredictos se solapan

Con un IC de `[+1,+3]` pp, `00:179` permite declarar simultáneamente superioridad, equivalencia y refutación práctica de T2.

**Reemplazo:**

> El informe distingue dirección estadística, equivalencia práctica y cumplimiento de la hipótesis. El resumen de cuatro estados aplica en este orden equivalencia si el IC completo pertenece a [−5,+5] pp, superioridad si el límite inferior supera cero, inferioridad si el superior es menor que cero e inconcluso en los demás casos. Los umbrales de relevancia específicos se comprueban separadamente. La no inferioridad de H2z demuestra únicamente sustitución dentro del margen admitido. Una hipótesis no superada queda inconclusa salvo que se cumpla su criterio explícito de refutación.

Para intervalos degenerados por saturación, un bootstrap que devuelve `[0,0]` al observar todos los scores iguales no debe acreditar automáticamente equivalencia. Exigir un intervalo conservador válido en la frontera o declarar insuficiencia de información.

## 4.3. Hipótesis que cambian entre documentos

| Referencia | Corrección exacta |
|---|---|
| `00:171`, `01:160`, `06:113` | H1 exige límites inferiores positivos en score y margen, con diferencias puntuales ≥10 pp y ≥0,5 stocks. |
| `01:162` | «lo mismo a D=18» → «H4 exige límite inferior positivo a D18 sin ajuste, sin requisito adicional de +10 pp». |
| `00:174`, `01:162` | «signo positivo» → «superioridad individual frente a cada reservado según la regla conjunta de H5». |
| `05:46` | «H−H-RND sin IC95>0 refuta» → «la ausencia de superioridad deja la especificidad del objetivo sin demostrar». |
| `05:48` | «la ventaja del WM era informativa» → «con información igualada no se demuestra una ventaja adicional del WM». |
| `09:84,192`, `06:192` | «T1 apoyada por S» → «S−A apoya exploratoriamente la predicción estructurada. El contraste confirmatorio de T1 sigue siendo W*−A». |
| `09:190` | «T2 no evaluable» → «T2 se evalúa en su familia independiente aunque falle H1». |
| `09:187` | «F6-R con S» → «F6-R mantiene la receta prerregistrada W* frente a C*. Confirmar S exigiría otra receta y presupuesto». |
| `09:199` | «H4 se lee junto a R(D) y los tres formatos» → «H4 se interpreta junto a las celdas reservadas y las curvas disponibles. R(D) requiere una referencia A0 comparable». |

F6-1 no incluye `A0` contra los dos reservados. Por tanto, **no puede proporcionar R(D) para ambos**. Mantendría R(D) como resultado de F3a y de las curvas donde esté disponible el denominador adecuado.

## 4.4. Qué puede afirmarse al final

Tres afirmaciones de `01:22–28,160–164` exceden la evidencia presupuestada.

- **S3.** H−S evidencia valor incremental del residuo. Para atribuirlo específicamente a JEPA hacen falta controles frente a H-RND y H-SUP en el dominio de la afirmación.
- **S7.** Superar el AUC de los controles propios no prueba ser el mejor Fox público a igualdad de demora. La curva contra gm llega a D18 y su demora prevista es 21. Si el campeón es `C*`, tampoco puede exigírsele superar su propio AUC.
- **F6-R.** `05:321` evalúa W* y C* a D12 y D18. No replica H1, H2 ni la totalidad de S1–S4.

**`01:164` →**

> F6-R permite una afirmación de estabilidad de la ventaja W*−C* a D12 y D18, sobre los dos rivales reservados y las semillas de entrenamiento estudiadas. La certificación de otras hipótesis como método requiere incluir sus controles y condiciones correspondientes.

En `00:48`, sustituir «Solo F6-1 es confirmatorio» por «Son confirmatorios F6-1 y las extensiones expresamente prerregistradas antes de acceder a sus resultados, incluida F6-R con protocolo propio».

---

# 5. Recorrido del roadmap para un agente sin contexto

He recorrido las 42 tareas comprendidas entre F0, F1, F2 y el cierre de Campaña 1, contando T-F0-15b.

**B** indica que la tarea puede bloquearse o producir un resultado inválido. **I** indica que falta una decisión operacional reproducible.

## 5.1. F0

| Tarea y línea | Estado | Qué tendría que adivinar el agente y corrección |
|---|---|---|
| F0-01 · `10:72` | B | Se exige cargar `env.sh` antes de que exista la copia WSL. Primera ejecución desde el árbol fuente montado, después `sync_wsl.sh`, `source` y `cd "$DWM"`. Aplicar las correcciones de aislamiento del §3.2. |
| F0-02 · `10:73` | B | La conversión de Phillip puede descargar dependencias. Exportar las rutas del subproceso, modo offline y protección de bytecode. Verificar los imports reales del trabajador remoto. |
| F0-03 · `10:74` | B | Exige FX-SYNTH y T-REG-02 antes de crear FX-TRACE. Crear FX-SYNTH aquí y trasladar T-REG-02 a F0-04. |
| F0-04 · `10:75` | B | `--collect-only` no prueba determinismo. Falta `scripted.py` en los ficheros de la tarea. Registrar las trazas y líneas base históricas antes de modificar el comportamiento que se compara, usando una copia aislada de la revisión original. Ejecutar dos veces el rival scripted. |
| F0-05 · `10:76` | B | G-SUPERVISOR incluye T-RIV-01, cuyos registros se crean en F0-07. Usar una puerta preliminar excluyendo `rivals_registry_delay` y repetir la completa al cerrar F0-07. Añadir la receta CAMP. |
| F0-06 · `10:77` | B | T-STAT-04 depende de un diseño F6 todavía inexistente. Crear un prerregistro sintético de referencia ahora y volver a medir con el definitivo en F6-01. Aplicar el esquema de pares y multiplicidad corregido. |
| F0-07 · `10:78` | I | El saludo se recibe en `M/train/farm/remote.py:61–64`, no en `run.py`. Añadir allí `self.delay`. Registrar los usos históricos de 20000 y 30000 y las reservas por identidad de modelo. |
| F0-08 · `10:79` | B | Añadir dependencias F0-05 y F0-07. G-RNG usa el supervisor y la granja. Fijar TapeStep y separar la certificación del grafo. |
| F0-09 · `10:80` | B | G-ARNES incluye T-PAR-06 antes de completar el adaptador de F0-10. Ejecutar la versión preliminar y cerrar G-ARNES completa en F0-10. Para T-D0-03 utilizar una factoría espía de predictor. |
| F0-10 · `10:81` | B | Falta establecer el recorrido exacto de `chosen13` y las máscaras de paridad de ítems, OTHER y FoD. Repetir G-ARNES y G-ORACULOS. |
| F0-11 · `10:82` | I | Ejecutar primero T-SHADOW-06 y después T-SHADOW-01…05. Unificar `es_mismatch_frames`. Conservar la comparación de estado nativo y observación canónica. |
| F0-12 · `10:83` | B | `05:83` exige dos perfiles y el roadmap cinco. Reservar un B48 común para A, E-full, E-matched, Es y Xp a D12, más A6 frente a Base D6. Medir también el perfil Phillip antes de F0c. |
| F0-13 · `10:84` | B | Falta el registro posterior al paso físico de `run.py`. Definir `DWM_SIMLOG_DIR`, el cierre terminal y la disponibilidad de mandos por jugador. Repetir T-LEAK-08 con el registrador real. |
| F0-14 · `10:85` | B | Sustituir G-HIST por G-HIST-FARM. Permitir explícitamente el bloque histórico 10000–10047 de T-REG-01. Separar la igualdad determinista de la medición del ruido del grafo. |
| F0-15 · `10:86` | I | Añadir al vigilante las rutas reales y profundidad de Push-T del §6. La prueba sobre copia de juguete es adecuada. |
| F0-15b · `10:87` | I | La primera lectura se hace al cerrar F0-15. Repetir antes de cada STOP exigido y cada 48 h. Registrar lectura sin cambios y última hora UTC. |
| F0-16 · `10:88` | B | F0a y F0b tienen `exp_id` diferentes. Añadir análisis conjunto por `pair_group` y un `campaign_seed` común. Mantener el contraste unilateral de F0c únicamente en D12. |
| F0-17 · `10:89` | B | Se espera un comando que termine con error mientras `10:12` exige código 0. Añadir `access check --phase F3a --expect-denied STOP-A`, que devuelve cero exclusivamente ante la denegación esperada. |
| F0-18 · `10:90` | I | `fetch --dry-run` no proporciona el clon ni los documentos del HEAD remoto. Comprobar primero la revisión local, después consultar o clonar la revisión pública en destino separado tras STOP-12. Dejar `BLOCKED` si falta autorización, sin bloquear F0 científico. |
| F0-19 · `10:91` | I | Sustituir el prefijo `20a93354` por el SHA completo y la ruta local verificada del §3.5. No requiere descarga. |

### Dos errores concretos adicionales en los tests de F0

`07:211` llama existente a:

```text
tests/test_neutral2.py::test_neutral2_select_boundaries
```

No existe en el fork revisado. El test real está en `M/tests/test_neutral2.py:23–28` y se llama:

```text
test_neutral2_gate_changes_only_eligible_low_confidence_disagreements
```

Debe añadirse el nuevo test de fronteras, incluyendo exactamente 2,0 nats y valores no finitos.

`08:173` cita `DWM/tests/test_no_llm_sdk.py`. El fichero previsto en el propio catálogo es `tests/test_env.py::test_no_anthropic_key_or_sdk`, `07:230`.

### Política única mientras siga vivo el barrido

`08:24`, `10:15,49,93` son incompatibles.

Mi elección conservadora para el texto normativo:

> Mientras siga activo el barrido, se permiten lectura, desarrollo y fixtures sin lanzar farm.run. Cualquier lanzamiento propio de la granja, incluidos los tests de integración, requiere STOP-0. Las tareas separan implementación y verificación de granja. Un proceso ajeno nunca se detiene ni se modifica. La ausencia de coincidencias de pgrep se interpreta como ausencia de procesos, distinguiéndola de un error del comando.

## 5.2. F1

| Tarea y línea | Estado | Corrección necesaria |
|---|---|---|
| F1-01 · `10:99` | B | G-DATOS requiere T-DATA-04/05, implementados en F0-13. Añadir dependencia o dividir en G-DATOS-OFFLINE y G-DATOS-SIM. T-LEAK-02 utiliza predictor de juguete hasta integrar los modelos reales. Corregir anclas de `07:116` según `03:157`. |
| F1-02 · `10:100` | B | Sustituir `--split rpar_val` por `--split val_a` y retirar `-m hist`. La réplica completa pasa a STOP-B. Elegir las primeras 128 partidas por sha de V_a y utilizar el RNG registrado únicamente para las 16 anclas por partida. |
| F1-03 · `10:101` | B | G-ENCODER exige gimnasio y M-PERM antes de F1-05/06. Crear G-ENCODER-BASE. Recorrer todas las variantes en el humo. Distinguir 50 pasos de funcionamiento y 200 pasos de perfilado. |
| F1-04 · `10:102` | B | Falta generar `runs.json`. Faltan noINV, INVperm y SIG. Aclarar los encoders de 64 dimensiones de H. Guardar snapshots individuales de los pasos 0, 500, 1000, 2000, 4000 y final. `last.pt` sobrescrito no permite el gimnasio. |
| F1-05 · `10:103` | I | Aplicar el protocolo M-PERM-obs del §2.4. Añadir la ejecución de T-PERM-01 y el entrenamiento k=4 de igual presupuesto. |
| F1-06 · `10:104` | B | El comando pide SIM-TRAJ y banco antes de existir. Ejecutar primero `--dists replays` y repetir con las tres distribuciones al cerrar F2-06. T-GYM-01 exigirá las tres en el cierre de F2. |
| F1-07 · `10:105` | I | Sustituir el simple `test -s` por verificación del manifiesto de variantes, hashes, resultados, ausencia de D_HELD y estado explícito de distribuciones pendientes. |

### Receta mínima que sigue faltando

`02:130–143`, `04:414–416` enumeran hiperparámetros y pérdidas, pero no fijan una receta completamente reproducible. Tampoco existe una correspondencia cerrada entre el catálogo de `02:97–107` y los JSON de `04:342`.

Propongo insertar en F1-03 el siguiente texto, como valores iniciales de diseño sujetos al perfilado:

> La matriz de F1 contiene inv, noinv, invperm, sig, rec, rnd128, inv64, rnd64 y sup64. inv, noinv e invperm se comparan con semillas 0, 1 y 2. Los controles restantes comienzan con semilla 0. Se declara por config el optimizador, LR, tamaño de lote, número de actualizaciones, horizonte, máscara, distribución de D, gradientes y pesos de pérdida. El piloto de 200 pasos congela una sola vez el presupuesto común antes del entrenamiento comparativo. El manifiesto de ejecuciones se genera automáticamente a partir de las configs y de los run.json. No se permite escoger una semilla por su puntuación.

Los valores numéricos exactos de LR, lote y actualizaciones deben quedar en los JSON antes de autorizar los entrenamientos comparativos. No hay evidencia local suficiente para presentar unos valores supuestamente óptimos como hechos.

## 5.3. F2

| Tarea y línea | Estado | Corrección necesaria |
|---|---|---|
| F2-01 · `10:111` | B | Cambiar «STOP-A no requerido» por STOP-A, conforme a `10:50`, `00:227`. Dos entrenamientos no cubren el factorial de cuatro geometrías × dos protocolos × tres semillas. Materializar la matriz o reducir expresamente la ablación. Retirar la lectura de D18. |
| F2-02 · `10:112` | B | Crear el modo de bloques 24/12. Sustituir «≈6 GB como máximo» por presupuesto basado en los primeros 24 juegos. Verificar manifiesto, campos crudos y compresión. |
| F2-03 · `10:113` | B | El comando solo evalúa `models.json`, que nadie ha generado. Añadir entrenamiento de L2-Z, H, H-RND, H-SUP, DYN-DIR y controles marginal/condicional. Integrar L0 sin reentrenarlo. Mover T-CQ-01 a F4-01 y diferir latencia a F2-08. |
| F2-04 · `10:114` | B | Depende de F2-03 porque consume `models.json`. Añadir entrenador, config y checkpoint de q-lim. Corregir D+1. Resolver circularidad de promoción Xq. |
| F2-05 · `10:115` | B | Antes de F3b solo hay trazas reales de A. SIM-TRAJ val contiene 24 partidas por D sumando ambos rivales. Ejecutar aquí el cruce 2×2 sobre esas 24 y repetir después sobre S, W-cand y CQ-full registrados en F3b, y P cuando exista. |
| F2-06 · `10:116` | B | Aplicar el protocolo del banco del §3.7. Ejecutar primero el evaluador sintético, después generar y verificar el banco, después la puerta completa. El comando necesita partición, fuente de raíces, máximo de candidatas y criterio de aceptación. |
| F2-07 · `10:117` | B | `models_2b.json` se consume sin entrenamiento previo. Añadir ajuste sobre SIM-TRAJ train más replays y un control exclusivo de replays de igual coste. Regenerar el manifiesto y repetir F2-05/06 para las dos variantes. |
| F2-08 · `10:118` | I | Precisar que los 10 ms p99 corresponden a predictor + adaptador, `04:547`. La política se mide aparte. `NO_EVALUABLE` bloquea una afirmación de tiempo real, no las partidas SIM sin plazo. |
| F2-09 · `10:119` | B | Registrar la elección antes de leer V_b. Añadir el comando efectivo de evaluación de cierre. Congelación provisional separada de STOP-5. Definir desempate entre H y L2-Z y el desenlace si falla la fiabilidad de ambos. |

### Promoción de Xq

`05:164` dice que Xq solo entra en juego si demuestra utilidad en F3a, pero F3a no contiene Xq.

**Texto nuevo:**

> Xq se evalúa, tras entrenar q-lim y validar la sombra, en F3a-q, extensión diagnóstica independiente de 192 partidas. Xp y Xq juegan B48 emparejados a D2 y D12. Se promociona q si el límite inferior del IC95 agregado de Xq−Xp supera cero. Pierde prioridad si el superior es inferior a +5 pp. En cualquier otro caso queda inconcluso. NLL y animación se registran por separado.

### Elección de W-cand y W*

`09:170–171` contiene una regla de reserva útil. `05:172` permite cambiar a W* después de F3b aunque solo se haya jugado uno de los dos candidatos.

**Texto nuevo:**

> Entre candidatos técnicamente válidos se elige primero el que supera la puerta del banco, después el mayor acierto individual balanceado del banco principal y después la menor divergencia de decisiones respecto a Faynt sobre las mismas trazas. Los empates favorecen H. Si ninguno supera el banco, H participa como diagnóstico siempre que sea técnicamente válido. Si ambos incumplen causalidad o integridad, se bloquea STOP-B. W*=W-cand en STOP-C. Cambiar al otro candidato requiere jugar previamente sus cuatro celdas de F3b, 192 partidas adicionales prerregistradas.

`09:66` debe decir que `L2-Z` llega siempre a F6-1 y llega a F3b cuando sea W-cand.

## 5.4. F3 y F4 hasta el cierre de Campaña 1

| Tarea y línea | Estado | Corrección necesaria |
|---|---|---|
| F3-01 · `10:125` | B | Aplicar los bloques nuevos y el contraste de estrés de §2.3. Dividir STOP-C en STOP-Ca, autorización de interpretación de F3a, y STOP-C, cierre final de campaña. |
| F4-01 · `10:126` | B | Añadir la extracción efectiva de entradas Faynt, la prueba de paridad, vocabulario, hashes y la comprobación de carga de adaptadores. Definir la misma representación adicional para CQ-full y los WM. |
| F4-02 · `10:127` | B | `04:422` juega C0 a D0, mientras `05:202` juega los tres brazos a D2. C0 se entrena con alineación D0 y se evalúa a D2. |
| F4-03 · `10:128` | I | Congelar el presupuesto de CD12 y CQ-full, verificar el checkpoint guardado y su recarga, y registrar su spec final antes de F3b. |
| F3-02 · `10:129` | B | Exigir STOP-Ca, STOP-B, CD2, CD12 y CQ-full. Activar telemetría reproducible para los cuatro generadores necesarios. Especificar la ampliación prevista en `05:212` y su bloque. |
| F3-03 · `10:130` | B | El informe debe incorporar los cruces posteriores a F3b, aplicar la regla W*=W-cand, escoger la rama del árbol y registrar los brazos opcionales omitidos. `test -s` no acredita ninguno de estos requisitos. |

### Entradas reales de Faynt

`03:46–51` todavía deja dos métodos a elección. Recomiendo adoptar el NPZ original para la ruta inicial.

Se han de resolver dos detalles reales:

1. Los índices utilizan rutas de origen procedentes de Windows en `D:/melee-data\parsed` y `D:/melee-data\e1\parsed`. El cargador debe convertirlas respecto de `E0_DATA`.
2. `E1/adapter_faynt.py:466` reconstruye las plataformas de FoD como `(0,0)` porque A6 no guarda el evento. Su `CacheItemTracker` también tiene información aproximada sobre ítems, `:639–643`.

**Añadir a T-F4-01:**

> Se construyen los ejemplos BC desde los NPZ originales de train, con traducción explícita de rutas y ficha de disponibilidad por campo. La paridad contra el parser real distingue campos reproducibles, campos aproximados y campos ausentes. FoD y la identidad de proyectiles se informan por separado. Una aproximación no se certifica como identidad exacta mediante el roundtrip del propio adaptador.

## 5.5. División de puertas que elimina los ciclos

En `07:240–275` y `10:41` añadir estas subpuertas:

| Puerta | Momento | Contenido |
|---|---|---|
| G-SUPERVISOR-BASE | F0-05 | G-SUPERVISOR sin T-RIV-01 |
| G-ARNES-BASE | F0-09 | G-ARNES sin T-PAR-06 |
| G-HIST-FARM | F0-14 | T-REG-01, T-REG-04, T-DET-03 |
| G-DATOS-OFFLINE | F1-01 | Ventanas, alineación y fugas independientes de SIM-TRAJ |
| G-ENCODER-BASE | F1-03 | T-LEAK-03/05/07, T-MODEL-07, T-DET-01 |
| G-DINAMICA-BASE | F2-01/03 | Tests de modelos disponibles, sin latencia ni alumnos |
| G-HIST-REP | STOP-B | Históricos autorizados en la lectura conjunta |
| G-TIEMPO-REAL | F2-08 | T-LAT-01/02 |

G-ENCODER completa se cierra al disponer de las distribuciones del gimnasio. Las puertas completas se ejecutan cuando existen sus dependencias.

En `07:272–274`, G-CONSUMIDOR debe exigirse únicamente si se ejecutó esa pista. G-HIST se valida por el registro histórico autorizado y no se vuelve a abrir en F6.

Faltan también las entradas explícitas de F5-Y y F5-N2 en la tabla de puertas.

---

# 6. Push-T después de las 21:20 UTC

**`11_LECCIONES_JEPA_PUSHT.md` ha quedado materialmente desactualizado.** Lo que decía sobre el factorial de ejes y el banco de contacto era correcto a su corte. Desde entonces han aparecido decisiones relevantes sobre capacidad, compresión, asignación de estructura, actores y transferencia.

## 6.1. Resultados nuevos que deben incorporarse

| Investigación | Resultado leído | Fuente |
|---|---|---|
| **PÚBLICAS** | SG termina con **0/80 T50**, 29/80 B50 y 31/80 con meta permutada. EMA obtiene 0/40 en su primera semilla. SVReg y Slow, 1/40 cada una. | `J4/PUBLICAS.md:26–43,54` |
| **TERCERA densa** | Predictor congelado y objetivo completo **0/120**, frente a 18/120 de la segunda etapa. Diferencia −15 pp, IC95 por tareas [−21,67,−9,17]. | `J4/COMPRESION.md:54–71`, `J4/tercera/decision.json` |
| **Tercera etapa estructurada** | La transición congelada sí transmite convenciones útiles, 88/120 frente a 27/120 desde cero. El control con compacidad alcanza también 88. No conserva los 95 de la referencia. | `JC/ARMONICOS.md:154–169` |
| **Capacidad** | Empezar con ancho 1.024 frente a 304 obtiene 104 frente a 103 tras el reajuste. +0,83 pp, IC95 [−5,+5,83]. Falla el contraste principal. | `JC/ARMONICOS.md:185`, `JC/capacidad/desarrollo/decision.json:68–89` |
| **Compresión estructurada** | 1.024→304, tras 15.000 pasos, alcanza 114/120 frente a 113. Cumple conservación. 1.024→88 obtiene 111/120 y su IC permite pérdidas superiores a 5 pp. | `JC/ARMONICOS.md:191–208` |
| **Partición aprendida** | A 15.000 pasos, predicción sola 18/120, compacidad 104, mando 108, ambas 110. El diseño ya proporciona centros y fase. | `JC/PARTICION.md:91–105` |
| **Varianza** | En el brazo mando, dos direcciones que contienen el 5,76 % de la varianza conservan el giro. El deterioro funcional principal queda en 9/120, por debajo de las 12 pérdidas exigidas. | `JC/PARTICION.md:73–85` |
| **Robustez del banco** | Al intercambiar tonos, fase 15.000 cae de 86,90 % a 49,66 %. El criterio principal de grupo tampoco se cumple. | `JC/TONOS.md:14–20,66–75` |
| **Actor en imaginación** | Llegada flexible protegida 109/120, imitación prolongada 92 y flexible sin protección 104. La diferencia de cinco respecto a esta última queda por debajo de las seis exigidas. | `JC/actor/FASE.md:3,17–28,34–40` |
| **Optimismo del actor** | Aumenta el optimismo y también mejora el coste real. El criterio registrado de explotación perjudicial no se cumple en este ensayo. | `JC/actor/FASE.md:58–66` |
| **Intercambio del encoder del actor** | Cámara original T25/T50 = 110/109. Sustitución principal = 102/103. El mínimo era 104/103. **Falla la conservación por T25.** | `JC/intercambio_actor/RESULTADOS.md:7,26`, `decision.json:10–26` |
| **Ramas supervisadas** | El cambio de lotes de referencia ofrece 58/120 frente a 82. Esto todavía no cierra todas las variantes de ramas. | `J4/RAMAS.md:11–20` |
| **Traducción entre representaciones y dinámicas** | Con el mismo lector neuronal, cambiar la dinámica lleva de 60 a 94 y de 67 a 103 en las condiciones comparadas. | `J4/TRADUCCION.md:14–29` |
| **Gimnasio y transferencia** | R² predictivo 0,9572→0,9573, mientras el control de la transición compacta pasa de 95 a 88 al sustituir la cámara. | `JC/GIMNASIO.md:148–167`, `JC/ARMONICOS.md:160–169` |
| **Élites** | La diferencia de optimismo +0,03838 se descompone en −0,00552 y +0,04390. La selección por error concentra 48 % más error y la selección por optimismo 95 % más optimismo. | `JC/elites/DIRECCION_RESULTADOS.md:11–17`, `JC/elites/MUESTRA_RESULTADOS.md:24,36` |
| **50 parejas públicas** | Fase 15.000 alcanza 142/150 y v12 149/150. Son 50 tareas, 45 orígenes, tres entrenamientos. v12 incorpora además propuestas. | `JC/publico_50/RESULTADOS.md:5–25,49–60` |

El último resultado de intercambio del actor apareció durante esta revisión, con decisión fechada a las 23:46 UTC e informe a las 23:47 UTC.

No he encontrado un veredicto definitivo del panel prospectivo de 400 episodios en el último corte. Sigue reservado.

## 6.2. Qué cambia en Melee

### A. Regularización

`11:189` afirma que `J4/PUBLICAS.md` todavía no existe. Ya existe.

**Reemplazo:**

> PÚBLICAS, estado parcial. SG queda descartado bajo la receta evaluada, con 0/80. EMA ya incumple la condición de acierto en ambas semillas al obtener 0/40 en la primera. SVReg y Slow tienen 1/40 en la primera semilla y permanecen pendientes. No se habilita ninguna receta adicional hasta que una satisfaga el criterio completo prerregistrado de 15.000 pasos.

### B. Compresión

`11:150,190,194,257,267` y `09:123` deben distinguir compresión densa de compresión estructurada.

**Reemplazo:**

> La compresión de la dinámica puede destruir control incluso cuando las sondas apenas cambian. En el código denso, la tercera etapa con predictor congelado fracasa. En el código estructurado, 1.024→304 conserva el rendimiento tras 15.000 pasos, aunque comenzar con una dinámica mayor no supera el contraste principal. Las reducciones más agresivas requieren comprobar por separado el margen de conservación. DYN-G1-c sigue fuera del camino principal y solo se ensaya después de disponer de un predictor útil en juego y detectar un problema medido de latencia.

### C. Geometría y controles de atajo

La partición aprendida aporta evidencia favorable a los mecanismos estructurados. La caída con cambios de tonos obliga a ser más cuidadoso al interpretar el 86,90 %.

**Añadir en `11:145–146,193,195`:**

> Un banco cruzado resuelto puede depender de convenciones perceptivas frágiles. En Melee se comprobará la estabilidad de la ventaja frente a cambios de puerto, perspectiva, escenario, codificación equivalente de mandos y distribución de rivales. Se separarán siempre la recuperación de información y el control funcional.

### D. Actor y explotación

`11:196` sigue diciendo «sin medida física». Esa frase ya es falsa.

**Reemplazo:**

> El actor de fase protegido supera a la imitación prolongada en desarrollo, pero incumple el tamaño mínimo frente al actor flexible sin protección. Además, sustituir el encoder del actor incumple la conservación por T25. Se mantiene P entrenado sobre SIM real. M-EXP incorpora obligatoriamente el intercambio de predictor, las trazas exógenas y la evaluación del rendimiento físico. Un incremento del optimismo se interpreta junto con el coste físico y los resultados cerrados.

No abriría todavía imaginación libre ni MPC en Melee.

### E. Vigilante de Push-T

`11:215` utiliza `-maxdepth 3`. No localiza decisiones como:

```text
JC/actor/desarrollo/fase/decision.json
```

Además, las rutas de TERCERA de `11:190` son incorrectas.

**Cambios literales:**

- `-maxdepth 3` → `-maxdepth 5`.
- `J4/TERCERA.md` → `J4/COMPRESION.md`.
- `J4/congelado/decision.json` → `J4/tercera/decision.json`.
- `JC/capacidad/decision.json` → `JC/capacidad/desarrollo/decision.json`.
- Añadir `JC/intercambio_actor/decision.json`, `JC/actor/desarrollo/fase/decision.json`, `JC/particion_larga/desarrollo/decision.json`, `JC/TONOS.md` y `JC/publico_50/RESULTADOS.md`.

Conservar el corte histórico de Fable en `11:4,185,249` y añadir la lectura posterior de Astra de las 23:49 UTC con las novedades anteriores.

---

# 7. Presupuesto, fases posteriores e identificadores

## 7.1. Suma real de días-agente

He sumado las 62 filas de tareas de `10` mediante extracción de sus estimaciones.

| Fase | Días-agente |
|---|---:|
| F0, excluyendo la relectura recurrente | 26,75 |
| F1 | 10,00 |
| F2 | 14,00 |
| F3 | 3,00 |
| F4 | 13,25 |
| F5 | 11,50 |
| F6 | 5,25 |
| **Total** | **83,75 + 0,25 × número de relecturas** |

Con una única relectura son **84 días-agente**. Habrá varias.

Descontando las tareas completas de Dolphin y Yoshi, quedan 76,75 días más las relecturas. Si también se elimina la tarea F5-N2 dependiente de Dolphin, quedan 75,25 más las relecturas.

**Sustituir `08:94` y `10:179` por:**

> La suma de las tareas actualmente enumeradas es 83,75 días-agente más 0,25 por ejecución de T-F0-15b, incluyendo las pistas y tareas opcionales. Sin las tareas completas de Dolphin y Yoshi es 76,75 días más relecturas. El calendario de 7–10 semanas es una hipótesis de planificación con tres pistas paralelas, pendiente de verificar con el perfilado y las dependencias reales. Las tareas y controles añadidos en cierre se presupuestarán explícitamente.

El margen de 60–75 días de `08` debe desaparecer.

## 7.2. Partidas y tiempo de granja

| Alcance | Partidas | Horas a 393 f/s | Horas a 700 f/s |
|---|---:|---:|---:|
| Campaña 1 base | 3.072 | 51,45 | 28,88 |
| Núcleo Fox con F4b/c y sin P, M-EXP, RL ni F5-N2 | 16.416 | 274,92 | 154,35 |
| Tabla completa de Fox sin F5-N2 | 16.944 | 283,77 | 159,31 |
| Tabla completa de Fox con F5-N2 | 17.040 | 285,37 | 160,22 |
| Solo F6-1 con seis brazos | 4.224 | 70,74 | 39,72 |
| Escenario ampliado de `08` | 23.600 | 395,23 | 221,90 |

Cálculos con 23.694 frames/partida. Los 700 f/s siguen siendo una previsión.

Correcciones:

- `05:347` denomina obligatorio al subtotal de 14.304, aunque incluye experimentos condicionales y omite F6-C.
- `08:71` atribuye 1.584 partidas a F4b–f «sin RL». Esa cifra incluye 192 de evaluación de RL. Sin su evaluación son 1.392.
- `08:72` debe decir 5.904.
- `08:75` debe decir 16.944 en ese escenario.
- `08:82` alcanza 23.600 con 2.000 de Yoshi y una curva opcional de S. Con 2.500 de Yoshi serían 24.100.
- `05:196,212` permiten ampliaciones sin reflejarlas en los totales.

Reservaría por separado 192 partidas para la extensión de Xq, 192 para la ampliación de `Xp−A` y 384 para un segundo bloque de `W-cand−CQ-full` en las cuatro condiciones de F3b, si se ejecutan exactamente esos contrastes.

**Las 3.072 partidas son el tamaño base de Campaña 1.** Excluyen pruebas de integración, históricos, humo, perfilado y ampliaciones.

## 7.3. RAM y almacenamiento

`08:43` define correctamente el criterio dinámico. `10:15,29` y `04:476` siguen empleando un umbral fijo de 3 GB.

**Reemplazo:**

> La memoria exigida antes del lanzamiento es el máximo RSS medido del perfil multiplicado por los procesos concurrentes, más 2 GB de reserva. El umbral inicial solo se utiliza hasta disponer de ese perfil. El disco requiere 20 GB libres antes de campaña y activa la alarma a 15 GB durante la ejecución.

`09:46` mantiene la estimación antigua de 2,59 GB de SIM-TRAJ.

Con los supuestos actuales:

\[
432 \times 23.694 \times 600 = 6.141.484.800\ \text{bytes}.
\]

Son **6,14 GB antes de incluir los inputs crudos, `chosen13`, máscaras y metadatos**. La aceptación de `10:112` como máximo de 6 GB es incompatible con el esquema.

## 7.4. Inconsistencias F4–F6 todavía pendientes

| Referencia | Corrección |
|---|---|
| `04:340–355`, `10:111,114` | Añadir `geo.py`, entrenador de q, generación de manifiestos y JSON de las variantes faltantes. |
| `04:346–347`, `10:37` | Incorporar desde el principio las campañas `F4e`, `F4f-eval`, `F5-N2`, `F5-Y` y `F3a-q`. |
| `04:252,453`, `06:27–29` | Usar `exec_mode=sim-tape`, `rng_sig` y los mismos identificadores del esquema normalizado. |
| `04:170`, `05:71`, `06:251`, `07:85`, `09:41`, `10:82` | Unificar en `es_mismatch_frames`. |
| `04:427–430`, `02:264` | Hacer que la spec de P cargue explícitamente `dwm_extra.pt` y su adaptador de incertidumbre. Fijar una sola arquitectura de compuerta. |
| `04:519`, `10:132` | Generar y sellar el contrato F4c antes de que `dagger.py` intente consumirlo. Separar recogida de entrenamiento y evaluación. |
| `05:238–240`, `10:132–134` | Añadir los controles de coste equiparado y las trazas W* necesarias para `P−W*`. Presupuestar sus evaluaciones si no existen en los mismos bloques. |
| `10:134` | `Wstar_s1`, `Wstar_s2`, `P_s1` y `P_s2` no tienen tarea de creación previa. Entrenar y congelar las tres réplicas antes del intercambio. |
| `07:218`, `10:135` | Especificar el ensayo PPO sintético completo. Para Bernoulli(0,5), recompensa igual a la acción aplicada y baseline independiente 0,5, el gradiente de logit es 0,25. El baseline que observa la acción lo anula. |
| `M/train/farm/rl.py:434,492–500`, `10:135` | Separar semilla del entrenamiento de la semilla inicial de entorno. `--seed 0` también produce partidas de entrenamiento desde cero y invade la réplica E41. Añadir `--env-seed0 1000000` para ambos brazos de RL. |
| `10:131,135` | F4b completo y las ramas opcionales posteriores deben depender de la decisión en STOP-C. |
| `04:478–480`, `10:142` | Orden obligatorio `frozen write → frozen verify → G-CONGELACION → apertura STOP-5`. |
| `10:119,142,144,159` | Crear manifiestos inmutables distintos para candidatos de STOP-B, núcleo de STOP-5 y réplicas posteriores. Las réplicas se incorporan antes de su primera partida sin modificar retrospectivamente el núcleo. |
| `01:82`, `06:220`, `07:191` | Estimador primario Dolphin por partida. Trayectorias únicas como sensibilidad. Mantener el requisito de diversidad de trayectorias. |
| `06:104`, `01:197` | Registrar la demora efectiva de cada rival Yoshi. El panel incluye modelos distintos y no comparte universalmente D18. |
| `05:284`, `10:148` | Añadir explícitamente la política y procedencia para D0 y D1 de Yoshi. Separar transferencia D4/D10, réplica histórica y evaluación nueva. |
| `10:160` | El informe final depende también de F5-3, F6-C y del estado `COMPLETED/SKIPPED` de todas las extensiones. |
| `06:258,262` | La orden de reproducción debe usar `$DWM_EXP/<id>/rows.jsonl` y `$DWM_EXP/<id>/prereg.json`, o cambiar antes al directorio del experimento. |

No he encontrado un problema general de IDs inexistentes entre las 62 tareas y las 17 puertas. El problema dominante es que **la tarea, su comando y las pruebas seleccionadas no siempre corresponden a la misma capacidad disponible**.

Por ejemplo, `05:61` pide la puerta «F0-A», que no existe con ese nombre en `07:240–256`. Debe citar las puertas concretas.

---

# 8. Lista mínima de parches para autorizar la entrega

Esta es mi lista de cierre. Las sustituciones detalladas de los apartados anteriores constituyen el texto de cada parche.

| Nº | Prioridad | Sustitución obligatoria |
|---|---|---|
| P01 | **B** | G-HIST único y lecturas anticipadas → G-HIST-FARM, lectura conjunta en STOP-B, D18 desde STOP-5, E0 sobre subconjunto permitido. |
| P02 | **B** | `--exclude registry --exclude experiments` → `--exclude=/registry/ --exclude=/experiments/`, con ambos destinos protegidos y entorno completo. |
| P03 | **B** | CAMP de comandos sueltos → script con terminación ante error, contrato persistente, prerregistro verificable y cierre efectivo. |
| P04 | **B** | Recurrencia universal `ŷ₀=s_F` y teacher forcing → `decode(z_F)` para L2-Z y despliegue compatible con sparse. |
| P05 | **B** | Conversión aproximada de `own` y observador previo al paso → paquete exacto de 13 valores y registro físico posterior al paso. |
| P06 | **B** | `sample_chains(...,D,...)` de q-lim → `sample_chains(...,min(D,12)-1,...)` para D>0, más persistencia. |
| P07 | **B** | B48 universal y RNG condicionado al coste → bloques SIMTRAJ24/12 explícitos, cinta en contrastes emparejados y `pair_group`. |
| P08 | **B** | Banco con definiciones abiertas → protocolo cerrado de raíces, particiones, etiquetas, continuaciones, métricas y controles del §3.7. |
| P09 | **B** | Puertas que dependen de tareas futuras → subpuertas y dependencias del §5.5. |
| P10 | **B** | Comandos que consumen manifiestos inexistentes → generación explícita de `runs.json`, `models.json`, `models_2b.json`, checkpoints y controles. |
| P11 | **B** | Selección ambigua de W* y sexto brazo opcional → reglas deterministas de W-cand, W*, C* y C_info. |
| P12 | **B** | Dos familias al 5 % y veredictos solapados → procedimiento conjunto del §4. |
| P13 | **B** | Apertura anterior a verificación y congelaciones reescritas → manifiestos inmutables por fase y verificación previa a cada apertura. |
| P14 | **I** | Umbrales, semillas, dimensiones, comandos y contadores divergentes → tabla única de contratos corregidos. |
| P15 | **I** | 60–75 días y costes ambiguos → 83,75 días más relecturas, escenarios presupuestarios separados y ampliaciones identificadas. |
| P16 | **I** | Push-T al corte de 21:20 → actualización del §6, rutas reales y vigilante de profundidad suficiente. |
| P17 | **I** | Alcance excesivo de S3, S7 y F6-R → limitar cada afirmación a los contrastes efectivamente jugados. |

## Dictamen final

**Cerraría el debate científico principal con Fable.** Sus decisiones sobre los cinco brazos, el formato de estrés, la prioridad de las políticas directas, las dos curvas y la reducción de neutral2 son defendibles con las precisiones anteriores.

La última enmienda debería concentrarse en los 17 parches anteriores. No introduciría nuevas familias de modelos.

La lectura posterior de Push-T refuerza tres decisiones del plan: mantener una referencia estructurada fuerte, comprobar la utilidad de la representación mediante intervenciones físicas y evaluar conjuntamente predictor y consumidor. También reduce la justificación para descartar categóricamente la compresión después de la convergencia.

**Entregaría el plan a un agente cuando P01–P13 estén incorporados y P14–P17 estén reflejados en los documentos normativos.** En su estado actual, un agente disciplinado podría obedecer literalmente las instrucciones y terminar con una reserva contaminada, un latente híbrido etiquetado como puro o una confirmación estadística incompatible con su propio prerregistro. Esos tres riesgos justifican el rechazo de cierre actual.