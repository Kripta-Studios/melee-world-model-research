# 11 · Lecciones de la investigación JEPA en Push-T y cómo gobiernan el plan de Melee

Versión R3 (2026-12-13; parche P16 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas como en [00_INDICE](00_INDICE.md) §2: `J/` = `…\KriptaStudios\investigacion-encoder-jepa-pusht\`, `J4/` = `J/jepa_pura/ronda4/`, `JC/` = `J/continuacion_12dic/`. **`J/` es de solo lectura**: no se escriben ficheros, no se lanzan sus programas ni se tocan sus procesos (§6).
**Lecturas directas**: (1) 12-dic-2026, **21:20 UTC** (Fable; corte histórico de §2 y de las marcas ⊕; la primera revisión de Astra se cerró a las 21:02 UTC); (2) 12-dic-2026, **23:49 UTC** (Astra, [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md) §6); (3) **13-dic-2026, 00:43 UTC** (Fable; marcas ⊕⊕). Lo aparecido después de la primera lectura está en §2.9 y resumido en §7.

## 1. Alcance

Push-T aporta evidencia sobre **mecanismos**: qué conserva y qué descarta un objetivo predictivo, cómo evaluar si un modelo distingue consecuencias de acciones y cómo un consumidor explota los errores del predictor. Sirve para decidir **qué hipótesis reciben prioridad y qué pruebas debe pasar un modelo**. Los tamaños de efecto no se trasladan.

| Aspecto | Push-T | Melee |
|---|---|---|
| Observación | imagen gris de 48² | estado estructurado ya disponible |
| Agentes | uno | dos, con decisiones del rival desconocidas |
| Estado | continuo (posiciones, ángulo) | continuo + animaciones discretas y cambios de régimen |
| Acciones | libres en cada paso | las de `F+1…F+D` ya están **comprometidas** |
| Consumidor | CEM sobre el predictor | Faynt autoregresivo preentrenado, **no planifica** |
| Requisito | éxito terminal | latencia por decisión; partidas de miles de frames |
| Simetrías | traslación y rotación | reflexión izquierda-derecha en escenarios simétricos; gravedad, bordes y plataformas rompen el resto |

## 2. Qué se demostró [H]

Todas las cifras son de **desarrollo** (40 tareas reutilizadas × 3 entrenamientos = 120) salvo indicación. T50 = éxito tras dos bloques de 25 acciones con reobservación.

### 2.1 La cabeza inversa y el tiempo — `J4/TIEMPO.md`

| Inversa activa | T50 /120 | Error del empujador al final, px |
|---|---:|---:|
| Siempre | **82** | 4,85 |
| Solo pasos 0–1.000 | 74 | 6,02 |
| Desde el paso 1.000 | 68 | 5,18 |
| Nunca | **0** | 29,54 |
| Solo 1.000–2.000 | 27 | 9,96 |
| Solo 29.000–30.000 | 2 | 20,28 |

La pérdida temprana es **reversible** en este montaje (activarla tras 1.000 pasos rescata 68/120); recuperar la legibilidad al final no recupera el control.

### 2.2 Qué combinación dispara la pérdida — `J4/TIEMPO.md` (factorial), `J4/factores/`

| Configuración a 2.000 pasos | Error empujador, px | Error pieza, px | Rango efectivo |
|---|---:|---:|---:|
| Predicción + VICReg | 50,24 | 6,47 | 18,34 |
| Predicción + VICReg + inversa | 9,54 | 10,35 | 19,38 |
| Predicción + SIGReg | 63,03 | 8,40 | 18,78 |
| Predicción + SIGReg + inversa | 9,77 | 11,70 | 18,48 |

La pérdida aparece en la **interacción predicción × regularizador sin señal inversa** (41,73 px con VICReg a 500 pasos; 52,39 px con SIGReg a 2.000). La inversa la elimina **con un coste en la otra entidad** (la pieza empeora). Ni el rango ni la varianza global lo detectan.

### 2.3 PERMANENCIA — `J4/PERMANENCIA.md`, `J4/permanencia/contrastes.csv`

Sin cambiar una sola imagen del lote (mismas 64 fotos, acción cero, sin inversa), cambiar **qué objeto conserva su posición en el tiempo** invierte qué factor ocupa el código: cuota del empujador +95,77 pp [95,47, 96,05] con VICReg y +95,23 pp [94,91, 95,53] con SIGReg, en las tres semillas de cada método. La varianza total de los dos modelos es parecida (37,13 frente a 36,60) con contenido opuesto. Límites: mundo visual controlado, sin física entre imágenes; no cuantifica cuánto explica el mecanismo en demostraciones naturales, ni si lo descartado es recuperable con una sonda no lineal; con ambos factores variables VICReg y SIGReg se comportan distinto.

### 2.4 VARIANTES 4B: leer no es controlar; R² no selecciona — `J4/VARIANTES.md`, `J4/variantes/decision.json`

| Variante | T50 | Δ frente a siempre [IC95] |
|---|---:|---|
| Siempre | 82 | — |
| Velocidad latente | 79 | −2,50 [−10,00, 5,00] |
| Contraste por permutación | 70 | −10,00 [−20,83, 0,00] |
| Velocidad y contraste | 67 | −12,50 [−22,50, −3,33] |
| Mayor peso del último horizonte | **64** | −15,00 [−26,67, −4,17] |
| Cuatro acciones en orden | 81 | −0,83 [−10,00, 8,33] |
| Cuatro copias de la media | 82 | 0,00 |
| Cuatro acciones barajadas | 76 | −5,00 |

- La inversa de cuatro acciones **lee el orden** (R² residual 0,2283; identifica el orden bajo intervención en el 69,35 % frente a ≈ 50 % de los controles) y **no** mejora el control; su modelo directo acierta el 48,31 %. `selected: null`.
- **El último horizonte tiene el mejor R² latente a 32 (0,887 frente a 0,859) y el peor T50.**

### 2.5 Estructura geométrica — `JC/ARMONICOS.md`, `JC/GIMNASIO.md`, `JC/armonicos/desarrollo/decision.json`

| Modelo | T50 /120 |
|---|---:|
| JEPA densa de referencia, 30.000 pasos | 82 |
| Cámara fija, transición densa global, 15.000 | 78 |
| Cámara fija, transición en ejes locales, 15.000 | 108 |
| Local con memoria, 15.000 | 106 |
| Corrección conjunta + local con memoria, 15.000 | **111** (+24,17 pp [12,70, 37,61] por origen) |

Gimnasio externo (128 tareas fuera de las demostraciones × 3 entrenamientos, T24): siempre@30k 198/384; conjunta@4k **338/384** (+36,46 pp [29,95, 42,71], criterio principal cumplido); conjunta@15k 362/384; B12 sin propuesta 104/128. Con las mismas fotos perfectamente codificadas, global frente a local da 56 frente a 96 a 4.000 pasos: **representar el estado no basta; hay que representar cómo cambia bajo las acciones**. Una señal puede ser precisa y ocupar poca varianza: podar al 90 % de varianza deja el R² de giro en −0,49.

**⊕ Factorial de ejes** (`JC/ARMONICOS.md` §«Qué parte del cambio de coordenadas ayuda», `JC/ejes/desarrollo/contrastes.csv`; ocho celdas, 4.000 pasos, intervalos al 98,33 %):

| Factor | Efecto medio en T50 | IC por tareas | Cumple |
|---|---:|---|---|
| T · posición relativa | **+11,88 pp** | [4,17, 19,79] | sí |
| R · ejes locales | **+18,96 pp** | [5,83, 31,25] | sí |
| A · imponer la rotación exacta | −0,63 pp | [−5,21, 3,75] | no |

Imponer la restricción exacta reduce la deriva radial a error numérico y **no** mejora el control. Interacciones no resueltas con 40 tareas.

Pendiente: panel prospectivo de 400 episodios (`JC/panel_fase/`; en la lectura del 13-dic sigue sin `decision.json`).

### 2.6 Compresión del predictor — `J4/COMPRESION.md`, `J4/compresion/decision.json`, `JC/ARMONICOS.md`

| Predictor (sobre el código denso, encoder congelado) | Parámetros | T50 @5.000 | T50 @30.000 |
|---|---:|---:|---:|
| Original conjunto | 99.392 | — | 82 |
| Nuevo, ancho 256 | 99.392 | 36 | 76 |
| Ancho 52 | 9.632 | **18** | 26 |
| Ancho 20 / 7 | 3.104 / 1.037 | 2 / 0 | 4 / 1 |

Prueba prerregistrada (ancho 52, 5.000 pasos): −53,33 pp [−65,00, −41,67], falla; frente al reajustado del mismo ancho original a igual presupuesto, −15 pp [−25, −5]. Solo el 11,42 % del error a 25 pasos queda fuera del subespacio de salida: el problema es la transición, no la capa final. Con el **código de fase** la reducción es más viable pero también incumple la conservación: 111 → 95 (9.388 parámetros, −13,33 pp [5,00, 22,50] de pérdida) → 88 (1.068). Una contracción de 0,0096 en R² del código coincide con el doble de error del pivote.

### 2.7 Distinguir consecuencias de acciones — `JC/CONTACTO.md`, `JC/GEOMETRIA_CONTACTO.md`

| Prueba (JEPA de referencia «siempre») | Resultado |
|---|---:|
| Banco natural, tercera meta, fotos observadas | 95,18 % |
| Banco natural, predicción | 83,17 % (−12,01 pp [9,54, 14,85]) |
| Reflejo, centroide fijo / pivote fijo | 51,95 % / 71,00 % |
| **Banco cruzado estado × orden**, acierto individual | **49,84 %** [49,19, 50,47] |
| Cruzado, signo de la interacción | 43,68 % [40,82, 46,62] |
| Contacto breve (choque en el primer paso) | 54,09 % [53,16, 55,00] |
| Con la foto real justo antes del choque | +2,33 pp [1,40, 3,30] sobre el inicio (B12: +37,16 sobre su copia) |
| Mismos 300 candidatos: futuro predicho → foto real | 66/384 → **211/384** (+37,76 pp [29,17, 46,35]); techo físico 264/384 |
| Mismos 9.000 candidatos: puntúa la JEPA → puntúa B12 | 67/384 → 338/384 (+70,57 pp [63,80, 77,08]) |

B12 (representación física explícita): 100 % en el cruzado. Ninguna variante de entrenamiento de la JEPA densa (inversa en cualquier calendario, VICReg, SIGReg) sale del 50 % en el cruce. Imponer reposo ante acción nula no mejora el cruce (+0,31 pp [−0,75, 1,35]) aunque sí T50 (89 frente a 76 del reajuste libre).

**⊕ El código de fase sí distingue** (`JC/GEOMETRIA_CONTACTO.md` §«¿Cambia la lectura del contacto con un eje visual explícito?», `JC/armonicos/sello_contacto.json`):

| Modelo | Cruce sin meta | Cruce con meta | Reflejo, centroide fijo | Tercera meta, predicho |
|---|---:|---:|---:|---:|
| Siempre (densa) | 49,84 % | 56,32 % | 51,95 % | 83,17 % |
| Conjunta 4.000 | 78,71 % | 87,22 % | 85,90 % | 85,50 % |
| Conjunta 15.000 | **86,90 %** | 99,30 % | 93,75 % | 92,98 % |
| Transición de 9.388 | 87,65 % | 99,97 % | 89,00 % | 87,92 % |
| B12 | 100 % | 99,66 % | 99,71 % | 94,79 % |

Elegir entre dos planes y **construir** un plan son preguntas distintas: la transición de 9.388 parámetros acierta el 99,97 % con meta y aun así planifica peor (95 frente a 111/120).

### 2.8 Búsqueda y explotación — `JC/GEOMETRIA_CONTACTO.md`, `JC/elites/NATURALES.md`, `JC/GIMNASIO.md`, `JC/elites/PAUSA.md`

- **Generar opciones frente a elegirlas.** Con candidatos corregidos (correlación temporal + retorno), B12 pasa de 3/128 a **117/128**; la JEPA de 25/384 a **72/384**, y en sus 312 fallos asigna mejor coste a su plan que a la demostración válida (había un éxito visitado en 305).
- **Explotación** (40 tareas naturales, 34 orígenes, 240 búsquedas, 223.560 desenlaces, 2.760 cotejados): el exceso de optimismo de la red que elige frente a las otras dos crece **+0,03838** [0,02314, 0,06174] de la población inicial a la solución de CEM (unidades de varianza latente normalizada; positivo en las tres semillas). El error cuadrático total de la red activa **no** crece (−0,00552 [−0,01440, 0,00411]): la búsqueda aprovecha **hacia dónde** se desvía el código. Sobre las mismas 901 secuencias: media de CEM 84/120, mínimo de coste predicho 80, **mínimo de coste observado 100**, techo 101.
- **Gimnasio**: de 10 a 30 iteraciones de CEM, en «siempre» el coste imaginado mejora en 384/384 búsquedas y la distancia física empeora en 208; inversiones frente a la solución conocida 137/186 fallos. Con el código de fase a 15.000: 17/22. La estructura reduce la frecuencia absoluta; entre los fallos que quedan la preferencia equivocada sigue siendo la norma.
- **⊕ PAUSA** (exploratorio, *post hoc*): el segundo CEM conserva 78 de 84 éxitos y recupera 4 (82); 25 acciones cero conservan los 84. La dinámica predice menor coste con el plan nuevo que con la pausa en **las 120** situaciones. La regla «tomar el plan nuevo solo si su coste predicho mejora el coste de la **foto actual**» da 85/120 (+2,5 pp, IC por origen [0, 6,8]).

### 2.9 ⊕⊕ Resultados posteriores a las 21:20 UTC (lecturas de Astra, 23:49 UTC, y de Fable, 13-dic 00:43 UTC)

Cifras de desarrollo (40 tareas × 3 entrenamientos = 120) salvo indicación. Las filas marcadas «F» solo constan en la tercera lectura.

| Investigación | Resultado leído | Fuente |
|---|---|---|
| **PÚBLICAS** | SG termina con **0/80 T50**, 29/80 B50 y 31/80 con la meta permutada. EMA obtiene 0/40 en su primera semilla; SVReg y Slow, 1/40 cada una. «F»: desconectar el encoder 2.000 pasos (SG2000) solo retrasa el deterioro y también da 0/80 | `J4/PUBLICAS.md`; `J4/desconexion/decision.json` |
| **TERCERA densa** | predictor congelado y objetivo completo: **0/120**, frente a 18/120 de la segunda etapa (−15 pp, IC95 por tareas [−21,67, −9,17]) | `J4/COMPRESION.md`; `J4/tercera/decision.json` |
| **Tercera etapa estructurada** | la transición congelada sí transmite convenciones útiles: 88/120 frente a 27/120 desde cero; el control con compacidad alcanza también 88; no conserva los 95 de la referencia | `JC/ARMONICOS.md` |
| **Capacidad** | empezar con ancho 1.024 frente a 304 da 104 frente a 103 tras el reajuste (+0,83 pp, IC95 [−5, +5,83]): **falla el contraste principal** | `JC/ARMONICOS.md`; `JC/capacidad/desarrollo/decision.json` |
| **Compresión estructurada** | 1.024 → 304, tras 15.000 pasos: 114/120 frente a 113 (**cumple conservación**). 1.024 → 88: 111/120, con un IC que admite pérdidas superiores a 5 pp | `JC/ARMONICOS.md` |
| **Partición aprendida** | a 15.000 pasos: predicción sola 18/120, compacidad 104, mando 108, ambas 110. El diseño ya proporciona centros y fase | `JC/PARTICION.md`; `JC/particion_larga/desarrollo/decision.json` |
| **Varianza** | en el brazo mando, dos direcciones con el 5,76 % de la varianza conservan el giro; el deterioro funcional principal (9/120) queda por debajo de las 12 pérdidas exigidas | `JC/PARTICION.md` |
| **Robustez del banco (tonos)** | al intercambiar tonos, fase 15.000 cae de **86,90 % a 49,66 %** en el cruce; el criterio principal de grupo tampoco se cumple | `JC/TONOS.md` |
| **Actor en imaginación, código de fase** | llegada flexible protegida **109/120**, imitación prolongada 92, flexible sin protección 104: la diferencia de cinco frente a esta última queda por debajo de las seis exigidas | `JC/actor/FASE.md`; `JC/actor/desarrollo/fase/decision.json` |
| **Actor en imaginación, código denso** «F» | flexible protegida 96/120 frente a 62 de la imitación prolongada (+28,33 pp [16,24, 40,54]); protecciones frente a sin protección −0,83 pp [−5,26, 3,33] (insuficiente). Selección conjunta: fase, `pronto_seguro` (109/120; T25 110), que pasa a una confirmación de 400 episodios aún sin decisión | `JC/actor/RESULTADOS.md`; `JC/actor/desarrollo/decision.json`; `JC/panel_actor/PRERREGISTRO.md` |
| **Optimismo del actor** | aumenta el optimismo y también mejora el coste real: el criterio registrado de explotación perjudicial **no se cumple** (en denso, cambio de optimismo −0,031 [−0,112, 0,061]) | `JC/actor/FASE.md`; `JC/actor/RESULTADOS.md` |
| **Cruce entre mundos del actor** «F» | la optimización en imaginación **acentúa** la diferencia de optimismo entre el mundo propio y los otros dos; entrenar con los tres la reduce en las dos familias; a la vez el coste observado mejora frente a la imitación. Especialización y perjuicio físico son preguntas distintas | `JC/actor/CRUCE.md` |
| **Llegada y freno del actor** «F» | en fase, la política flexible protegida entra antes que la demostración en 112/120 (criterio cumplido; en denso, 95: incumplido). Las reglas manuales de freno y corrección dejan 106/120 frente a 109 sin reglas: sin utilidad | `JC/actor/LLEGADA.md`; `JC/actor/freno/RESULTADOS.md` |
| **Intercambio del encoder del actor** | cámara original T25/T50 = 110/109; sustitución principal 102/103; el mínimo era 104/103: **falla la conservación por T25** | `JC/intercambio_actor/RESULTADOS.md`; `JC/intercambio_actor/decision.json` |
| **Ajuste con élites** «F» | reajustar la dinámica con las élites de mayor error da 87/120 frente a 82 con élites al azar (+4,17 pp, IC95 por origen [−1,71, +9,76]): **no supera** la regla (seis casos netos e IC positivo); frente a dedicar el mismo presupuesto a las demostraciones (86), +0,83 pp [−7,89, +8,33] | `JC/elites/RESULTADOS_AJUSTE.md`; `JC/elites/desarrollo/decision.json` |
| **Élites, dirección del error** | la diferencia de optimismo +0,03838 se descompone en −0,00552 y +0,04390; la selección por error concentra un 48 % más de error y la selección por optimismo un 95 % más de optimismo | `JC/elites/DIRECCION_RESULTADOS.md`; `JC/elites/MUESTRA_RESULTADOS.md` |
| **Ramas supervisadas 4C** | sustituir lotes de referencia por futuros alternativos da 58/120 frente a 82, pese a una concordancia similar al ordenar futuros previstos; no cierra todas las variantes de ramas | `J4/RAMAS.md` |
| **Traducción entre representaciones y dinámicas** | con el mismo encoder denso y el mismo lector neuronal, cambiar la dinámica lleva de 60 a 94 y de 67 a 103 | `J4/TRADUCCION.md` |
| **Gimnasio y transferencia** | R² predictivo 0,9572 → 0,9573 mientras el control de la transición compacta pasa de 95 a 88 al sustituir la cámara | `JC/GIMNASIO.md`; `JC/ARMONICOS.md` |
| **50 parejas públicas** | fase 15.000 alcanza 142/150 y v12 149/150 (50 tareas, 45 orígenes, tres entrenamientos; la lista ya se había utilizado; v12 incorpora propuestas). «F»: el actor, 129/150 = 86,00 % [78,01, 92,91], descriptivo; 0/150 con la meta permutada | `JC/publico_50/RESULTADOS.md`; `JC/actor/pares50/RESULTADOS.md` |

Sin veredicto en la tercera lectura: los dos paneles prospectivos de 400 episodios (`JC/panel_fase/`, `JC/panel_actor/`: sin `decision.json`), la calibración del actor (`JC/calibrar_actor/DISENO.md`, solo diseño) y los prerregistros nuevos de transferencia, olvido, latencia, silueta, monocromo y orientación libre.

## 3. Qué se transfiere a Melee y cómo [P]

| # | Lección | Cambio concreto | Dónde |
|---|---|---|---|
| L1 | Un objetivo predictivo regularizado puede **descartar selectivamente** las variables rápidas (§2.2, §2.3); encaja con W1-L (animación 12–18 % frente a 97 % aleatorio) | **M-PERM-obs** (F1-2), con sus dos partes **obligatorias**: por campo, persistencia temporal **en train** (autocorrelación y entropía condicional normalizada a Δ ∈ {1, 2, 4, 8, 16}) frente a la pérdida de legibilidad (sonda aleatoria − sonda JEPA) sobre las mismas anclas de `V_a`-128, con correlación de Spearman e IC por partida; y la comparación k = 1 frente a k = 4 a igual arquitectura, datos y presupuesto. El resultado es evidencia **compatible o incompatible**, no una confirmación causal. Vía estructurada en `H`. Riesgo en la matriz | [02](02_ARQUITECTURAS.md) §4; [05](05_EXPERIMENTOS.md) F1-2; [09](09_RIESGOS_Y_CASUISTICAS.md) |
| L2 | La inversa rescata lo que el agente controla, con coste en la otra entidad (§2.1, §2.2) | inversa de **un frame** en la receta base, con controles sin inversa y con etiquetas permutadas; vigilar la sonda del **rival** | [02](02_ARQUITECTURAS.md) §4.2 |
| L3 | Leer no es controlar; R² no selecciona (§2.4) | regla normativa: ninguna métrica offline promociona o descarta; prioridad de decisión en cinco niveles; inversa larga y peso del último horizonte aplazados | [02](02_ARQUITECTURAS.md) §0; [05](05_EXPERIMENTOS.md) |
| L4 | La estructura explícita y el marco de coordenadas dominan (§2.5); la partición aprendida (§2.9) apunta en la misma dirección | **`S-geo`** y vía estructurada de **`H`**: rasgos relativos (análogo de T) y marco canónico por reflexión (análogo de R) en la matriz F2-1; **no** se imponen restricciones físicas duras (A no cumplió) | [02](02_ARQUITECTURAS.md) §5; [05](05_EXPERIMENTOS.md) F2-1 |
| L5 | Un banco natural alto convive con un banco cruzado al azar (§2.7); y **un banco cruzado resuelto puede depender de convenciones perceptivas frágiles** (§2.9: 86,90 % → 49,66 % al intercambiar tonos) | **SIM-BANK-v2** con el protocolo cerrado de [03](03_DATOS.md) §6: dos estados × dos órdenes con exactamente el mismo multiconjunto de mandos, partición por partida de origen, presentación aleatorizada, desenlaces físicos verificados, métrica de **signo de la interacción**, controles triviales (deben dar azar) y controles conjuntos estado + acción (competidores), futuro observado frente a predicho; tests T-BANK-01/02. En Melee se comprobará además la **estabilidad de la ventaja** frente a cambios de puerto, perspectiva, escenario, codificación equivalente de mandos y distribución de rivales, separando siempre la recuperación de información y el control funcional | [03](03_DATOS.md) §6; [05](05_EXPERIMENTOS.md) F2-6; [07](07_TESTS.md) |
| L6 | Quien optimiza con el predictor explota sus errores sin que suba su error medio (§2.8); el actor se especializa en los errores de **su** predictor (§2.9, cruce entre mundos), aunque en ese ensayo el coste físico también mejora | **M-EXP** (F4e) incorpora obligatoriamente el **intercambio de predictor** (tres réplicas congeladas antes del intercambio), las **trazas exógenas** y la **evaluación del rendimiento físico**; un incremento del optimismo se interpreta junto con el coste físico y los resultados cerrados. `P` se entrena sobre **SIM real** (DAgger); imaginación libre y MPC siguen aplazados; test T-EXP-01 | [02](02_ARQUITECTURAS.md) §8; [05](05_EXPERIMENTOS.md) F4e; [09](09_RIESGOS_Y_CASUISTICAS.md) |
| L7 | Un presente aislado bueno no garantiza un consumo coherente (§2.7: elegir ≠ construir) | **cruce de cachés** 2 × 2 (presente verdadero/predicho × historia de la caché verdadera/predicha) sobre las mismas trazas | [02](02_ARQUITECTURAS.md) §8; [05](05_EXPERIMENTOS.md) F2-5, F3 |
| L8 | Comparar con la observación actual protege mejor que comparar dos predicciones (§2.8 PAUSA) | **regla de reserva** registrada: con incertidumbre alta el consumidor recibe `s_F`; se mide su activación y nunca se excluyen esas partidas. Exploratoria | [02](02_ARQUITECTURAS.md) §8; [06](06_EVALUACION_Y_ESTADISTICA.md) |
| L9 | La compresión de la dinámica puede destruir control incluso cuando las sondas apenas cambian (§2.6). En el código **denso**, la tercera etapa con predictor congelado fracasa (0/120). En el código **estructurado**, 1.024 → 304 conserva el rendimiento tras 15.000 pasos, aunque comenzar con una dinámica mayor no supera el contraste principal; las reducciones más agresivas requieren comprobar por separado el margen de conservación (§2.9) | `DYN-G1-c` sigue **fuera del camino principal** y solo se ensaya después de disponer de un predictor útil en juego y de detectar un problema **medido** de latencia | [02](02_ARQUITECTURAS.md) §6; [09](09_RIESGOS_Y_CASUISTICAS.md) §2.7 |
| L10 | Rango, varianza y sensibilidad relativa engañan (§2.3, §2.5; `JC/cambio_local/LECTURA.md`: la sensibilidad relativa cae porque crece la escala global) | **gimnasio de Melee**: cinco ejes × tres distribuciones, con sensibilidad **absoluta y relativa**; sin puntuación agregada | abajo; [05](05_EXPERIMENTOS.md) F1-4 |
| L11 | Las pruebas fuera de la distribución de demostraciones cambian el orden de los modelos (§2.5 gimnasio) | la selección usa tres distribuciones, incluidas trayectorias cerradas con demora e intervenciones de SIM, no solo replays humanos | [03](03_DATOS.md); [05](05_EXPERIMENTOS.md) |
| L12 | Ciclos y selección por un único contraste | selección de checkpoints por panel, no por duelo | [02](02_ARQUITECTURAS.md) §9; [09](09_RIESGOS_Y_CASUISTICAS.md) |

### Gimnasio del predictor de Melee (F1-4; diagnóstico, nunca selecciona)

| Eje | Prueba |
|---|---|
| Información | sondas lineal y MLP de animación, fase (`action_frame`), facing, posiciones, velocidades, escudo, hitlag, hitstun, estado de recuperación; propio y **rival** por separado |
| Intensidad | PCA al 90 % y 99 % reaplicando las sondas sin reentrenar; sensibilidad **absoluta** y **relativa** a cambios mínimos (un frame de fase, facing); ruido |
| Suavidad predictiva | error por horizonte frente a persistencia y cinemática sencilla; lecturas sobre futuro observado frente a imaginado |
| Alineación | distancia latente frente a similitud física y frente a similitud de **decisiones de Faynt** |
| Plausibilidad | vecino de entrenamiento más cercano, fracción fuera del p95 de observados, violaciones de restricciones físicas |

Tres distribuciones: (1) replays humanos Fox, (2) trayectorias cerradas de políticas con demora (SIM-TRAJ), (3) estados intervenidos de SIM-BANK-v2. Mediciones en los pasos **0, 500, 1.000, 2.000, 4.000 y final**.

## 4. Qué no se transfiere y por qué

| Elemento de Push-T | Por qué no |
|---|---|
| **Invariancia rotacional** y actualización de fase por rotación | Melee tiene gravedad, bordes, plataformas y *facing*. Solo existe la reflexión izquierda-derecha en escenarios simétricos, y con excepciones (Randall, transformaciones). Se usa como ablación, verificada en SIM escenario a escenario |
| **Tamaños de efecto** (+24 pp, +36 pp, −53 pp) | otra tarea, otro consumidor, 40 tareas de desarrollo reutilizadas. Solo se traslada el signo como *prior* de prioridad |
| **Cámara de dos bandas, momentos angulares, partición del contraste** | son hipótesis **visuales** para extraer estado de píxeles; Melee entrega el estado. Lo que se traslada es la conclusión (dar estructura explícita a la transición), no el mecanismo |
| **CEM y planificación libre** | Faynt no planifica; la cola `F+1…F+D` está comprometida y los primeros mandos modificables son los de `F+D+1`. Las cifras de CEM informan del riesgo de explotación, no de una técnica que usemos |
| **T25/T50 como métrica** | nuestro criterio es score y margen en partidas |
| **M-PERM sintético** (propuesto por Astra: correspondencias temporales artificiales en Melee que preserven marginales) | **opcional**, condicionado a que M-PERM-obs resulte ambiguo y a una enmienda previa. Las correspondencias sintéticas no son física válida, exigen construir un banco entero y solo demostrarían en Melee un mecanismo ya demostrado en Push-T. M-PERM-obs (observacional, más la intervención k = 1 frente a k = 4, ambas obligatorias) aporta evidencia compatible o incompatible con la hipótesis sin estados no físicos; una correlación observacional no es una confirmación causal |
| **Inversa de varias acciones, velocidad latente, contraste por permutación, peso del último horizonte** | no superaron su puerta funcional (§2.4) |
| **Restricción de reposo, rotación exacta** | mejoran una propiedad aislada sin mejorar la capacidad que importa (§2.5, §2.7) |
| **Compresión 10×** | §2.6 |

## 5. Dependencias de veredictos pendientes y regla de reacción

**Regla de dependencia.** F0, `S`/`S-geo`, las políticas directas (`CM`, `CQ-full`), SIM-TRAJ, SIM-BANK-v2, F3a y F3b **no esperan a ningún veredicto de Push-T**. Las extensiones de **compresión**, **imaginación libre**, **regularización alternativa** y **automatización temporal** solo se abren con una entrada fechada en `DWM/registry/pusht_watch.jsonl` (§6) que cite el fichero del veredicto. Un veredicto pendiente nunca bloquea indefinidamente: si no llega antes del STOP indicado, se aplica la columna «negativo o inconcluso».

Estado a las **00:43 UTC del 13-dic-2026** (tercera lectura). Las entradas que no cambiaron desde las 21:20 UTC del 12-dic conservan su texto.

| Investigación | Estado | Fichero que traerá el veredicto | Experimento Melee afectado | Si es favorable | Si es negativo o inconcluso | Límite |
|---|---|---|---|---|---|---|
| **PÚBLICAS** (SG, EMA, SVReg, Slow SVReg) | **Cerrado el 13-dic**. SG 0/80, EMA 0/80, SVReg 2/80 y Slow 1/80. Ninguna llega a los ocho aciertos prerregistrados. Mantener INV, noINV y SIG. | `J4/PUBLICAS.md`; `J4/publicas/seleccion.json`; `J4/desconexion/decision.json` | REP-Z/SG, REP-Z/EMA, REP-Z/SVReg ([02](02_ARQUITECTURAS.md) §4.1) | entrenar **un** brazo adicional con la receta que cumpla y compararlo con REP-Z/INV | no se entrena ninguno; quedan los controles INV/noINV/SIG | STOP-B |
| **TERCERA** (predictor congelado guía a un encoder menor) | ⊕⊕ **cerrado, negativo en el código denso** (0/120 frente a 18/120). En el código estructurado la transición congelada transmite convenciones útiles (88 frente a 27 desde cero) sin conservar la referencia (95) | `J4/COMPRESION.md`; `J4/tercera/decision.json`; `JC/ARMONICOS.md`; `JC/tercera_fase/desarrollo/decision.json` | reentrenar un encoder contra una dinámica congelada | — | se prioriza el entrenamiento conjunto; no se abre | tras F5 |
| **Panel de fase, 400 episodios** | **Cerrado, favorable**. En 400 episodios, 90,79 % frente a 59,42 % en T50, +31,375 pp [26,73, 36,10] por origen. S-geo y H mantienen prioridad con prueba de transferencia entre rivales. | `JC/panel_fase/decision.json`; `JC/ARMONICOS.md` | inversión adicional en `S-geo`/`H` | mantener `S-geo` y `H` como familia prioritaria; probar transferencia entre rivales | `S-geo` queda como una ablación más; la decisión la toman las partidas de F3b | STOP-B |
| **Factorial de ejes** | ⊕ **cerrado**: T y R cumplen; A no (§2.5). En 512 escenas, trasladar los dos cuerpos desplaza la fase densa 21,38° frente a 4,12° al girar solo la pieza. La posición absoluta explica parte de la señal. Se conservan las ablaciones y los controles de perspectiva. | `JC/ARMONICOS.md`; `JC/ejes/desarrollo/contrastes.csv` | factorial `geo-T`/`geo-R` | ya aplicado: ambos como ablaciones; sin restricciones duras | — | — |
| **Código de fase en bancos de contacto** | **Cerrado**. El acierto en el cruce sube de 49,84 a 86,90 % (§2.7). Cae a 49,66 % al intercambiar tonos (`JC/TONOS.md`). La ventaja depende de una convención perceptiva. En el banco con retorno, el plano de acción gana 9,13 pp. Con órdenes de demostración gana 0,70 pp, con intervalo que cruza cero. Se mantiene la validación por distribución. El coste robusto pierde 17,27 pp en la serie ampliada. La conclusión sobre el plano de acción queda acotada al banco y distribución originales. | `JC/GEOMETRIA_CONTACTO.md`; `JC/armonicos/sello_contacto.json`; `JC/TONOS.md`; `JC/tonos/decision.json` | expectativa sobre SIM-BANK-v2 | ya aplicado: `S`/`S-geo` son la referencia que `H` y `L2-Z` deben alcanzar en el banco; se añaden las comprobaciones de estabilidad de L5 | — | — |
| **Capacidad** (ancho 1.024 → 304 → 88) | ⊕⊕ **cerrado**: empezar grande no supera el contraste principal (104 frente a 103; +0,83 pp [−5, +5,83]); 1.024 → 304 conserva (114 frente a 113); 1.024 → 88 no acredita conservación. En el séptimo banco, 9.946 parámetros conservan los márgenes de control, aunque la reducción es de 9,85 veces. Con 1.242 se pierden 6,05 pp. El ensayo prospectivo de anchura 84 está pendiente. Se mantiene la condición de coste medido tras converger. | `JC/capacidad/desarrollo/decision.json`; `JC/ARMONICOS.md` | `DYN-G1-c`; «predictor grande al entrenar, pequeño al desplegar» | — | se conserva el predictor de referencia y se optimiza la implementación; una reducción moderada **tras la convergencia** solo se ensaya con un WM útil en juego y un problema medido de latencia, comprobando el margen de conservación | tras F5 |
| **Partición aprendida** (2 × 2 compacidad × mando) | **Cerrado**. En desarrollo a 15.000 pasos, predicción sola 18/120, compacidad 104, mando 108 y ambas 110. En el mismo panel de fase la compacidad obtiene 2.088/2.400, +27,58 pp frente a la densa. Se mantienen los controles geométricos. En 48 parejas el arranque neutro eleva las asignaciones útiles de 29 a 46 y gana 25,94 pp en desarrollo. En los 48 arranques la inversa dirigida rompe la simetría en el primer paso. Mantener el control permutado y la evaluación física. | `JC/PARTICION.md`; `JC/particion_larga/desarrollo/decision.json` | ninguno directo (hipótesis visual); evidencia favorable a los mecanismos estructurados | anotado; refuerza `H` con vía estructurada | sin cambio | — |
| **Actor entrenado en imaginación** | **Cerrado, mixto**. En 400 tareas el actor protegido gana 12,75 pp a la imitación y 3,00 pp al actor libre. El segundo contraste incumple el mínimo de 5 pp. Con ajuste terminal para ambos la diferencia es de 1,25 pp y el IC99 incluye cero. Mantener P en SIM real. El panel de doble corrección acredita no inferioridad frente a B12 con más observaciones. El contraste original de protección conserva su dictamen. En desarrollo, abreviar la imitación falla y las cuatro intervenciones sobre la respuesta no acreditan mejor recuperación. | `JC/actor/FASE.md`; `JC/actor/RESULTADOS.md`; `JC/actor/desarrollo/decision.json`; `JC/actor/desarrollo/fase/decision.json`; `JC/intercambio_actor/decision.json`; `JC/panel_actor/` | `P` entrenado en imaginación; RL con WM en el bucle | (solo con el panel de 400 favorable) ensayar **la** protección que demuestre utilidad física, como brazo adicional de F4d, con enmienda previa | **se mantiene `P` entrenado sobre SIM real**; no se abre imaginación libre ni MPC | tras F5 |
| **Cruce entre mundos del actor** | **Cerrado en desarrollo**. El actor se adapta a errores de su predictor. Entrenar con los tres mundos reduce la diferencia de optimismo y el coste físico mejora frente a la imitación. En el control de soporte aparecen más transiciones atípicas de fase con el actor, 12 frente a 1 de 120, pese a que el contraste de estados aislados incluye cero. | `JC/actor/CRUCE.md`; `JC/actor/cruce/fase/decision.json`; `JC/actor/cruce/densa/decision.json` | diseño de M-EXP | **aplicado**: M-EXP incorpora obligatoriamente intercambio de predictor, trazas exógenas y rendimiento físico, y lee el optimismo junto con el coste físico | — | F4e |
| **Ajuste de élites, parejas, muestreo exhaustivo** | **Cerrado, desfavorable**. Al resultado previo de 87 frente a 82/120 se añaden adaptación 166 frente a 173/240, pérdida de orden 86 frente a 85/120 y jueces externos 175 frente a 164/240. Los jueces ganan once casos y se exigían doce. A igual coste, una élite por iteración alcanza 167 frente a 175 de 240. El máximo de 179 con tres jueces y el archivo completo es secundario y triplica el coste. En doble búsqueda a igual coste, AB frente a BB gana 13 y pierde siete. El saldo de seis queda por debajo de los doce exigidos. El cruce de jueces con encoder común sigue siendo descriptivo. | `JC/elites/RESULTADOS_AJUSTE.md`; `JC/elites/desarrollo/decision.json`; `JC/elites/DIRECCION_RESULTADOS.md` | reentrenar la dinámica sobre sus errores explotados; pérdida de ranking | — | **solo evaluación cruzada, sin pérdidas nuevas** (F4e queda como está) | F4e |
| **Reobservación / inercia tras el primer plan** | **Cerrado, mixto**. Con inercia se reduce el error de la pausa en 0,02465 [0,01689, 0,03349] por origen. T50 da 89 frente a 88 de 120, sin ventaja acreditada. No se selecciona candidato. L8 permanece exploratoria. Dos tareas explican 55 de 70 recuperaciones de desarrollo tras la pausa. Tras corregir solo la meta al principio, corregir estado y meta en la segunda decisión gana 64 y pierde 9 frente a continuar igual. La afirmación temporal conjunta falla y falta la réplica de signo. L8 permanece exploratoria. | `JC/elites/` | regla de reserva (L8) | pasar la regla de reserva de exploratoria a brazo de desarrollo en F4d | queda exploratoria y registrada | F4d |
| **Ramas supervisadas 4C** | **Cerrado, negativo**. Ramas 58/120, delta 69 y orden 65, frente a 82 del control. Ninguna variante seleccionada en `J4/efecto_ramas/decision.json`. | `J4/RAMAS.md` | entrenar la dinámica con transiciones contrafactuales de SIM | mezcla limitada de ramas reales de SIM-BANK-v2 (partición de ajuste) + control de igual coste | **el banco queda solo como evaluación** | STOP-B |
| **Traducción entre representaciones y dinámicas** | **Informe**. Con el mismo encoder y lector, cambiar la dinámica lleva de 60 a 94 y de 67 a 103. En desarrollo, el contraste de entrada recupera la calibración de reparto hasta 106 de 120 frente a 36 con la base inicial. La diferencia con la original, 102, es inconclusa. En el gimnasio externo el contraste cumple las cinco condiciones y conserva frente a la base original. En una segunda fase sobre cámara fija, continuar mejora 9,11 pp a T50 respecto al paso 4.000. Frente a reiniciar gana 0,85 pp con intervalo que cruza cero. Al comprimir o cambiar el lector se mantiene la evaluación por consumidor y distribución. | `J4/TRADUCCION.md` | prioridad de la dinámica frente al lector; cruce de cachés | ya aplicado: predictor y consumidor se evalúan conjuntamente (F2-5, F3b) | — | — |
| **Híbrida, 4D–4G** | **Cerrada**. 4D, 4E y 4G sin selección. Solo Marco6 de 4F con poses calibradas y dinámica local cumple en desarrollo, 101 frente a 82/120. En 400 tareas nuevas confirma +19,25 pp [13,60, 24,94]. Mantener la geometría y los controles de H. | `J4/PRERREGISTRO_HIBRIDA.md` → informe | diseño de `H` | trasladar solo candidatos con ventaja funcional y controles | no enumerar variantes en Melee | STOP-B |
| **Cambio local** | **Cerrado, desfavorable para control**. El error de giro baja de 50,18° a 44,31°. Los éxitos bajan de 13 a 5 sobre 120 y la intervención pierde en las tres semillas. Se mantienen INV y REC. Los calendarios temprano y coseno de retención tampoco cumplen en desarrollo. En un banco nuevo se eliminaron los errores extremos de lectura del empujador. El control terminal ganó 0,78 pp [−0,46, 2,08] y no cumplió el criterio. Se separan las mediciones de lectura, control y colas de error. En un banco nuevo, Recorte mejora 51,37 pp en la banda y 69,92 pp en la curva frente a Amplia. Ninguno conserva el margen en empuje frente a blanco. Sigue siendo necesario medir el control y la estabilidad por distribución. | `JC/cambio_local/LECTURA.md` | pérdida auxiliar local; gradiente de horizonte largo | factorial pequeño si mejora información **y** control | receta INV/REC de referencia | tras F3b |
| **Selector de cuándo buscar / eventos** | **Cierre mixto**. Selector visual favorable con ahorro del 34,74 %, +3,625 pp T50 y +0,125 pp T25. Sin ganancia T50 en orígenes ausentes. El detector reactivo pierde en ambas familias frente al muestreo periódico. En CEM, la aceleración conserva la densa y falla en fase. Se mantiene la actualización por frame. Evaluación del ahorro tras F5. En el panel doble reutilizado, observar cada cinco pierde 1,40 pp a T50 dentro del margen de tres. Comprimir con calendario fijo de 25 a 13 consultas también cumple. Sin ventaja clara del detector. En la prueba de tramos con dirección aprendida mejoran once casos frente a los doce exigidos. La agrupación sigue sin sustituir el cálculo por frame en Melee. | `JC/seleccion/`, `JC/INFERENCIA.md` | inferencia adaptativa, auto-troceo | evaluar ahorro a igual rendimiento con salvaguarda de corto horizonte | actualización por frame | tras F5 |

## 6. Protocolo de relectura periódica (obligatorio para el agente)

**Cuándo.** (a) primera lectura al cerrar T-F0-15 y al empezar cada fase F0…F6; (b) antes de STOP-B, STOP-5 y STOP-10; (c) como mínimo cada 48 h de trabajo; (d) antes de abrir cualquier familia de la «regla de dependencia». Es la tarea recurrente T-F0-15b ([10](10_ROADMAP_AGENTE.md)): `$PY -m dwm.registry.pusht_watch --root <J> --maxdepth 5`; también se registra la lectura **sin cambios**, con la última hora UTC.

**Qué mirar** (solo lectura; desde Git Bash en Windows):

```bash
J="/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht"
LAST="2026-12-13 01:43"     # hora LOCAL de la última lectura; se toma de la última línea de pusht_watch.jsonl
# 1) informes y decisiones modificados desde la última lectura (profundidad 5: hay decisiones como
#    continuacion_12dic/actor/desarrollo/fase/decision.json que -maxdepth 3 no encuentra)
find "$J/jepa_pura/ronda4" "$J/continuacion_12dic" -maxdepth 5 -type f \
     \( -name "*.md" -o -name "decision*.json" -o -name "seleccion.json" \) \
     -newermt "$LAST" -printf "%TY-%Tm-%Td %TH:%TM %s %p\n" | sort
# 2) bitácora y tabla de conclusiones
tail -n 40 "$J/continuacion_12dic/BITACORA.md"
sed -n 1,40p "$J/continuacion_12dic/README.md"
# 3) huella de cada fichero que se cite
sha256sum "$J/continuacion_12dic/ARMONICOS.md"
```

Se leen enteros, como mínimo, los ficheros de la columna «Fichero que traerá el veredicto» de §5 que hayan cambiado, y cualquier `*.md` nuevo en la raíz de `J4/` o `JC/`. Rutas reales que el vigilante comprueba siempre: `J4/PUBLICAS.md`, `J4/COMPRESION.md`, `J4/tercera/decision.json`, `J4/RAMAS.md`, `J4/TRADUCCION.md`, `JC/ARMONICOS.md`, `JC/PARTICION.md`, `JC/TONOS.md`, `JC/GEOMETRIA_CONTACTO.md`, `JC/capacidad/desarrollo/decision.json`, `JC/particion_larga/desarrollo/decision.json`, `JC/intercambio_actor/decision.json`, `JC/actor/desarrollo/decision.json`, `JC/actor/desarrollo/fase/decision.json`, `JC/actor/RESULTADOS.md`, `JC/actor/CRUCE.md`, `JC/elites/desarrollo/decision.json`, `JC/publico_50/RESULTADOS.md`, y la aparición de `decision.json` en `JC/panel_fase/` y `JC/panel_actor/`. **No** se usa `find` sin `-maxdepth` sobre `J/` (hay cientos de miles de ficheros; tarda minutos); con `-maxdepth 5` sobre `J4/` y `JC/` tarda segundos.

**Cómo registrar.** Una línea por veredicto leído en `DWM/registry/pusht_watch.jsonl`:

```json
{"utc": "2026-12-12T21:20:00Z", "file": "continuacion_12dic/ARMONICOS.md", "sha256": "<64 hex>",
 "research": "factorial de ejes", "verdict": "T +11,88 y R +18,96 cumplen; A no",
 "status": "cerrado|parcial|pendiente", "melee_affected": ["F2-1 geo-T", "F2-1 geo-R"],
 "action": "ninguna|enmienda <ruta>|abre familia <id>|cierra familia <id>", "stop": null}
```

Si no hay novedades se escribe igualmente una línea `{"utc": …, "status": "sin cambios"}`. La tabla de §7 de este documento se actualiza con cada lectura (es el único contenido de `P/` que el agente puede editar sin STOP, y solo esa tabla y la columna «Estado» de §5).

**Qué hacer con cada veredicto.**

1. Clasificarlo: *cerrado* (hay decisión sellada o informe con criterio prerregistrado evaluado), *parcial*, *pendiente*.
2. Aplicar la columna correspondiente de §5. Si la acción **abre** una familia de experimentos o **cambia** un criterio, brazo o presupuesto del plan: escribir una **enmienda fechada** en `DWM/experiments/<fase>/AMENDMENTS.md` (qué cambia, por qué, fichero y sha del veredicto) **antes** de ejecutar nada, y presentarla en el siguiente STOP de la fase (STOP-B, STOP-C, STOP-5 o STOP-10 según corresponda). Nunca un cambio silencioso.
3. Si un veredicto **contradice** una decisión ya ejecutada del plan (por ejemplo, el panel de 400 episodios no reproduce la ventaja del código de fase), no se rehace nada por cuenta propia: se anota, se marca el riesgo afectado en [09](09_RIESGOS_Y_CASUISTICAS.md) y se lleva al siguiente STOP.
4. Los resultados de Push-T **nunca** sustituyen a una medida en Melee ni cambian un umbral confirmatorio ya firmado.

**Prohibiciones.** No escribir, mover ni borrar nada bajo `J/`. No ejecutar sus programas (`python -m continuacion_12dic…`, `jepa_pura…`). No abrir `*.pt`/`*.npz` con escritura. No usar el Mac mini (lo ocupa Push-T). No matar ni repriorizar sus procesos. Sus «sellos» son manifiestos de huellas, no secretos: pueden leerse.

## 7. Estado a fecha de corte

Lecturas: **12-dic-2026, 21:20 UTC** (Fable; 22:20 hora local); **12-dic-2026, 23:49 UTC** (Astra); **13-dic-2026, 00:43 UTC** (Fable; 01:43 hora local). Corte de la primera revisión de Astra: 21:02 UTC. Las horas de la tercera columna son UTC (hora local − 1).

| Investigación | Estado | Última modificación (UTC) | Lectura que lo recoge |
|---|---|---|---|
| Inversa y tiempo (4A) | cerrado | `J4/TIEMPO.md` | 1.ª |
| Factorial regularizador × predicción × inversa | cerrado | `J4/TIEMPO.md` | 1.ª |
| PERMANENCIA | cerrado, positivo | 12-dic 20:58 | 1.ª |
| VARIANTES 4B | cerrado, sin candidato | 12-dic 20:56 | 1.ª |
| COMPRESIÓN densa (segunda etapa) | cerrado, negativo | 12-dic 19:53 | 1.ª |
| ARMÓNICOS: desarrollo a 15.000 | cerrado (111/120) | 12-dic 21:12 | 1.ª |
| Gimnasio externo | cerrado (338/384) | 12-dic 20:53 | 1.ª |
| Explotación (NATURALES) | cerrado | 12-dic 20:52 | 1.ª |
| Factorial de ejes ⊕ | cerrado | 12-dic 21:12 | 1.ª |
| Código de fase en bancos de contacto ⊕ | cerrado (86,90 % en el cruce) | 12-dic 21:14 | 1.ª |
| PAUSA ⊕ | exploratorio | 12-dic 21:04 | 1.ª |
| **TERCERA densa** ⊕⊕ | **cerrado, negativo** (0/120) | 12-dic 21:54 | Astra |
| **Tonos** ⊕⊕ | cerrado: el cruce cae a 49,66 % | 12-dic 23:26 | Astra |
| **Capacidad y compresión estructurada** ⊕⊕ | cerrado: empezar grande no cumple; 1.024 → 304 conserva | 12-dic 23:21 | Astra |
| **Partición aprendida a 15.000** ⊕⊕ | cerrado | 12-dic 23:04 | Astra |
| **Actor de fase; intercambio del encoder** ⊕⊕ | parcial; el intercambio falla por T25 | 12-dic 23:47 | Astra |
| **Traducción; ramas 4C; élites (dirección)** ⊕⊕ | informes | 13-dic 00:28 (ramas) | Astra |
| **50 parejas públicas** ⊕⊕ | descriptivo (142/150 y 149/150) | 13-dic 00:43 | Astra / 3.ª |
| **PÚBLICAS** ⊕⊕ | **parcial**: SG descartado (0/80; SG2000 0/80), EMA incumple, SVReg y Slow pendientes | 13-dic 00:29 | Astra / 3.ª |
| **Actor denso y selección conjunta** ⊕⊕ | parcial: `pronto_seguro` de fase a confirmación de 400 episodios | 12-dic 23:54 | 3.ª |
| **Cruce entre mundos, llegada y freno del actor** ⊕⊕ | cerrados en desarrollo | 13-dic 00:15 | 3.ª |
| **Ajuste con élites** ⊕⊕ | cerrado, no supera su regla | 13-dic 00:36 | 3.ª |
| Panel de fase de 400 episodios, híbrida, selector y eventos, reobservación, transferencia y olvido | pendientes | — | 4.ª · 02:24:57 UTC |
| Gimnasio | cerrado · Ningún regularizador público satisface las tres lecturas. Mantener el gimnasio sin puntuación agregada. | 13-dic 02:00 | 4.ª · 02:24:57 UTC |
| Latencia del actor | cerrado · 5760 acciones idénticas. Mediana 0,678 ms en Mac. No se extrapola al p99 del predictor más adaptador de Melee. | 13-dic 01:16 | 4.ª · 02:24:57 UTC |
| Ajuste terminal | cerrado · tarde8 alcanza 118/120 y 143/150 en muestras reutilizadas. Señal en el consumidor. | 13-dic 00:54 | 4.ª · 02:24:57 UTC |
| Búsqueda de fase | cerrado · 34 a 297/384 con esa representación. No autoriza MPC en Melee. | 13-dic 00:44 | 4.ª · 02:24:57 UTC |
| Intercambio y calibración del actor | cerrado · 104/120 reentrenado, 103 al intercambiar y 109 original. Fallan recuperación y conservación. | 13-dic 01:17 | 4.ª · 02:24:57 UTC |
| Cámara binaria y tamaño inicial del predictor | pendiente · Prerregistro sin resultado. Sin cambios de compresión. | 13-dic 02:08 | 4.ª · 02:24:57 UTC |
| Cambio local | parcial · Primera semilla T50/40 de 3, 3, 4 y 0. La combinación incumple la mejora por semilla. Conservar INV y REC. | 13-dic 02:02 | 4.ª · 02:24:57 UTC |
| Ajuste terminal en el panel | cerrado · 1087 a 1149/1200, +5,17 pp en las mismas 400 tareas. Al ajustar controles, protección +1,25 pp con IC99 de −0,25 a +2,82. Sin apertura de imaginación. | 13-dic 02:12 | 4.ª · 02:24:57 UTC |
| Contacto cruzado | cerrado · Tres variantes sin evidencia funcional, 49,51, 50,26 y 49,27 %. Mantener la referencia estructurada y el banco de evaluación. | 13-dic 01:24 | 4.ª · 02:24:57 UTC |
| Soluciones ya visitadas | cerrado · 33 de 74 fallos con solución visitada y 29 inversiones estrictas. Muestra restringida a fallos. | 13-dic 01:37 | 4.ª · 02:24:57 UTC |
| Segunda recogida de élites | parcial · Contraste de preferencias +0,03126 en desarrollo. En la primera red de la segunda recogida +0,02923. Reobservación y efecto físico neto siguen pendientes. L8 permanece exploratoria. | 13-dic 02:20 | 4.ª · 02:24:57 UTC |
| Cruce de élites | cerrado · Saldo neto +0,00758 al replanificar, intervalo incluye cero. Mantener la evaluación cruzada sin añadir pérdidas. | 13-dic 00:59 | 4.ª · 02:24:57 UTC |
| Transferencia del actor | pendiente · Prerregistrada en 512 tareas externas. Sin resultado. | 13-dic 01:57 | 4.ª · 02:24:57 UTC |
| Objetos y cámara | cerrado · La calibración lleva la lectura de 40,33 a 85,13 % bajo sus condiciones. Sin simetrías rígidas. | 13-dic 01:08 | 4.ª · 02:24:57 UTC |
| Orientación libre | cerrado · 91/120 conserva frente a 89 y mejora frente a 59 de dirección fija. Mantener S-geo y H y las ablaciones geométricas. | 13-dic 01:44 | 4.ª · 02:24:57 UTC |
| Actor de fase protegido | cerrado · 1087, 1051 y 934 de 1200. Protegido gana 12,75 pp a imitación y 3,00 pp al libre, por debajo de los 5 pp exigidos. Mantener P en SIM real. | 13-dic 01:18 | 4.ª · 02:24:57 UTC |
| Parejas públicas | cerrado · Comparación descriptiva 129 y 132 de 150. Sin traslado de umbrales. | 13-dic 00:43 | 4.ª · 02:24:57 UTC |
| Reajuste de fase | cerrado · 116 frente a 113/120, +2,5 pp, IC de 0 a 6,67 pp. Incumple el criterio. | 13-dic 00:44 | 4.ª · 02:24:57 UTC |
| Silueta | cerrado · Resultado desfavorable, T50 8/120. Mantener pruebas de estabilidad frente a puertos y codificación. | 13-dic 00:47 | 4.ª · 02:24:57 UTC |
| Ramas 4C | cerrado · 58, 69 y 65 frente a 82/120. Todas pierden en todas las semillas y no hay selección. El banco se mantiene como evaluación. | 13-dic 01:57 | 4.ª · 02:24:57 UTC |
| PÚBLICAS | cerrado · SG 0/80, EMA 0/80, SVReg 2/80 y Slow 1/80. Ninguna alcanza ocho aciertos. Conservar INV, noINV y SIG. | 13-dic 01:14 | 4.ª · 02:24:57 UTC |
| Rango de salida | cerrado · 36 frente a 30. Ganancia neta 6 de las 9 exigidas, IC95 por origen de −1,67 a +12,20 pp. Conservar la dinámica de referencia. | 13-dic 00:54 | 4.ª · 02:24:57 UTC |
| Freno e intervención temprana | Cerrado en desarrollo. Combinados dan 106/120 frente a 109/120. Mantener P en SIM real. | 13-dic 02:25 | 5.ª · 02:29:48 UTC |
| Comparación de sistemas | Protocolo en 800 tareas y cinco condiciones. Sin tasas. | 13-dic 02:26 | 5.ª · 02:29:48 UTC |
| Panel de sistemas | pendiente · 800 tareas de 177 orígenes, sin tasas abiertas. Mantener P en SIM real. | 13-dic 02:39 | 6.ª · 02:52:13 UTC |
| Gimnasio público | cerrado · SV1 reduce el error de persistencia en 56,52 % pero la sonda de giro se desvía 80,46 grados. Conservar los ejes sin agregarlos. | 13-dic 02:35 | 6.ª · 02:52:13 UTC |
| Cámaras | pendiente · 30 ajustes, 78 ficheros de pesos verificados. Falta la medición del control. | 13-dic 02:36 | 6.ª · 02:52:13 UTC |
| Cambio local | parcial · Segunda semilla, empate 4/40. Ninguna intervención puede ya ganar en las tres semillas. Mantener INV y REC. | 13-dic 02:34 | 6.ª · 02:52:13 UTC |
| Segunda recogida de élites | parcial · Selección cerrada en la segunda red, recogida en curso en la tercera. L8 permanece exploratoria. | 13-dic 02:40 | 6.ª · 02:52:13 UTC |
| Regiones | parcial · Desbordamiento de la norma en 1646 y gradientes no finitos en 1696 de una réplica. Diagnóstico separado. Conservar el protocolo de fallos. | 13-dic 02:31 | 6.ª · 02:52:13 UTC |
| Reproducción de MARC | parcial · Dos construcciones alcanzan las lecturas. Arquitectura original por identificar y panel de sistemas pendiente. No cambia P. | 13-dic 02:57 | 7.ª · 04:08:31 UTC |
| Partición y panel de fase | pendiente · La combinación alcanza 110/120 en desarrollo. Panel secundario reservado a compacidad. Panel de fase sin decisión. Mantener las vías estructuradas y las ablaciones. | 13-dic 03:40 | 7.ª · 04:08:31 UTC |
| Freno del actor | cerrado · La intervención no alcanza su señal en 6.144 ensayos. Conservar P en SIM real. | 13-dic 04:03 | 7.ª · 04:08:31 UTC |
| Gradiente del actor | parcial · Una trayectoria concentra el 99,99982 % de la suma de normas cuadradas del pico analizado. Diagnóstico posterior, sin pasar a imaginación libre. | 13-dic 03:21 | 7.ª · 04:08:31 UTC |
| Riesgo y frecuencia de observación | parcial · Análisis retrospectivo a 24 pasos. Con 6,44 fotos, 1.061/1.200 frente a 1.070/1.200 observando a cada paso. No cambia la frecuencia de Melee. | 13-dic 04:07 | 7.ª · 04:08:31 UTC |
| Riesgo del actor | parcial · 3.960 filas y 10.000 remuestreos. No consta una regla de éxito físico conjunta en el acta. | 13-dic 04:03 | 7.ª · 04:08:31 UTC |
| Actor a largo plazo | pendiente · Nueva transferencia sobre tareas conocidas. Faltan resultados. | 13-dic 04:06 | 7.ª · 04:08:31 UTC |
| Cambio local | cerrado · Mejora la legibilidad, pero pierde 3, 2 y 3 aciertos a T50 en las tres semillas, total 5/120 frente a 13/120. Criterio conjunto fallido. Mantener INV y REC. | 13-dic 03:27 | 7.ª · 04:08:31 UTC |
| Catálogo de formas | cerrado · En formas nuevas la fase gana 33,875 pp, pero el 58,75 % de éxito incumple el nivel absoluto exigido. Conservar controles estructurados. | 13-dic 04:02 | 7.ª · 04:08:31 UTC |
| Contacto cruzado | cerrado · Solo B12 supera conjuntamente movimiento y criterio funcional. Mantener el contraste estructurado en el banco. | 13-dic 03:57 | 7.ª · 04:08:31 UTC |
| Reobservación e inercia | parcial · Completados 21 ajustes. Primer modelo 59/80 frente a 63/80 en desarrollo con dos semillas CEM. Pendientes las demás redes y el efecto físico de la reobservación. L8 permanece exploratoria. | 13-dic 04:07 | 7.ª · 04:08:31 UTC |
| Preferencia del predictor | parcial · En sus propuestas, el reajuste baja el error de 0,11080 a 0,08410 y sube el optimismo de 0,04277 a 0,05735. Mantener evaluación cruzada y medir coste físico. | 13-dic 03:46 | 7.ª · 04:08:31 UTC |
| Transferencia del actor | cerrado · Sobre 512 tareas, el actor protegido gana 10,48 pp a la imitación y 6,32 pp al libre. La ventana y el panel difieren de los 400 establecidos para autorizar el cambio de P. Mantener P en SIM. | 13-dic 04:04 | 7.ª · 04:08:31 UTC |
| Comparación de actores | cerrado · Tres pruebas favorables en el gimnasio de desarrollo con 4.608 casos nuevos y 1.536 reutilizados. El contraste del panel de 400 sigue siendo el aplicable. | 13-dic 04:03 | 7.ª · 04:08:31 UTC |
| Submetas largas | cerrado · En 300 tareas de 42 orígenes, 481/600 frente a 83/600 a +150, diferencia de 66,33 pp [61,43,71,14]. No se traslada la planificación con metas de demostración. | 13-dic 03:54 | 7.ª · 04:08:31 UTC |
| Regiones | cerrado · Ocho regiones con coste recuperan dos activas en 99,4–99,5 % de imágenes. En control dan 43/120 frente a 81/120 con dos. Una réplica no finita permanece separada. | 13-dic 03:06 | 7.ª · 04:08:31 UTC |
| Recorte de coste | cerrado · El recorte gana 6/120, cinco puntos, pero el límite por origen es cero. No cumple la regla conjunta. | 13-dic 03:38 | 7.ª · 04:08:31 UTC |
| Campo y dirección | cerrado · 81 y 84 aciertos frente a 82. Ningún brazo elegible. | 13-dic 04:03 | 7.ª · 04:08:31 UTC |
| Recursos de desarrollo compartidos | parcial · Cuatro lotes de Push-T imputan 5,200539 USD en su registro. El saldo puede incluir cargos de otros trabajos. Verificar holgura conjunta antes de otra asignación de Melee, sin operar fuera del proyecto. | 13-dic 07:08 | 8.ª · 08:18:15 UTC |
| Inferencia económica | cerrado · En 1.500 tareas conserva T50, −0,53 pp [−2,84, 1,80], pero pierde 3,40 pp T25 con margen de tres. Mantener salvaguarda de corto horizonte. | 13-dic 06:15 | 8.ª · 08:18:15 UTC |
| Identificación del mecanismo de MARC | parcial · El éxito de un sistema con ajuste final o de una cámara con simetrías impuestas no identifica la receta de un modelo privado. Evaluar predictor y consumidor por separado y juntos. | 13-dic 07:52 | 8.ª · 08:18:15 UTC |
| Corrección de meta con radio conocido | cerrado · En 300 tareas de radio de ruido conocido, 224→414 de 600, +31,67 pp [25,73, 37,86]. Empeora el p95 de error. Conservar mediciones por distribución y sin nueva corrección. | 13-dic 06:30 | 8.ª · 08:18:15 UTC |
| Sensibilidad de actor por origen | parcial · Al retirar cualquier origen se conserva el signo sin superar el mínimo frente al actor libre. En desarrollo +4,17 pp de fase limitada depende de cuatro orígenes. Mantener P en SIM. | 13-dic 06:05 | 8.ª · 08:18:15 UTC |
| Gimnasio de eventos | pendiente · Pendiente el descriptivo en 512 tareas. | 13-dic 07:49 | 8.ª · 08:18:15 UTC |
| Detector de eventos reactivo | cerrado · Con 13 de 25 observaciones, fase da 74/120 frente a 91 periódicamente y 109 siempre. Densa da 78 frente a 87 y 96. Se mantiene la actualización por frame. | 13-dic 07:42 | 8.ª · 08:18:15 UTC |
| Predicción por tramos | cerrado · Ambas familias conservan error y reducen CPU en lote de 192, sin mejorar el 5 % requerido y por detrás de saltos fijos de dos en 3.133 ventanas. Sin auto-troceo. | 13-dic 07:42 | 8.ª · 08:18:15 UTC |
| CEM por eventos, densa | cerrado · En 720 recorridos acredita ahorro de tiempo y conservación, sin mejora. No trasladar el detector reactivo. | 13-dic 08:17 | 8.ª · 08:18:15 UTC |
| CEM por eventos, fase | cerrado · En 720 recorridos acredita ahorro de tiempo sin conservación ni mejora. No trasladar el detector reactivo. | 13-dic 08:17 | 8.ª · 08:18:15 UTC |
| Gradientes del actor | cerrado · Fase protegida 109→114 de 120, cuatro orígenes y mínimo exigido de seis ganancias. Densa 96→95. Sin mejora conjunta o corrección concluyente del sesgo. | 13-dic 06:06 | 8.ª · 08:18:15 UTC |
| Olvido del actor | cerrado · Incumple los criterios de intercambio tardío, estabilización y promedio. Solo 1 de 138 intercambios al final, efecto del promedio de −2 a +2/120. | 13-dic 06:52 | 8.ª · 08:18:15 UTC |
| Márgenes de olvido | cerrado · 21 de 37 cruces tardíos cerca del margen y 47 de 66 pérdidas finales lejos del mejor punto previo retrospectivo. Descriptivo. | 13-dic 06:49 | 8.ª · 08:18:15 UTC |
| Gimnasio de riesgo | pendiente · Protocolo descriptivo de 512 tareas. Mantener L8 exploratoria. | 13-dic 04:09 | 8.ª · 08:18:15 UTC |
| Transferencia de submetas al actor | cerrado · Con presupuesto doble, fase 204 frente a 109 y densa 87 frente a 29/300. En origen ausente densa 11 frente a 11. Con 75 acciones fase cae a 16 frente a 100. Mantener P en SIM. | 13-dic 07:46 | 8.ª · 08:18:15 UTC |
| Actor a 150 | cerrado · Con 300 tareas, 697 frente a 247/900. Los 13 aciertos permutados exceden 9 y el IC frente a B12 admite pérdida mayor que cinco puntos. Conservar el fallo. | 13-dic 06:59 | 8.ª · 08:18:15 UTC |
| Margen secundario de borde | parcial · El margen primario de 10 píxeles gana un caso de 900. A 20 píxeles da 735 frente a 658/900 sin salida. Contraste secundario elegido para réplica, mantiene el fallo original. | 13-dic 08:11 | 8.ª · 08:18:15 UTC |
| Actor y borde | cerrado · Con margen de diez píxeles solo pasa terminal. Fallan ganancia, límite, salidas y mejora por semilla. Sin nueva intervención. | 13-dic 08:05 | 8.ª · 08:18:15 UTC |
| Actor con dos ventanas en desarrollo | cerrado · Panel reutilizado. T25 +7,25 pp, IC99 [5,21, 9,54], T50 −0,17 pp. Mantener P en SIM real. | 13-dic 06:35 | 8.ª · 08:18:15 UTC |
| Aporte de consenso y búsqueda | parcial · Consenso +15,46 pp a igual número de predicciones. La búsqueda adicional aporta +1,38 pp [−2,24, 5,04]. Sin MPC. | 13-dic 05:30 | 8.ª · 08:18:15 UTC |
| Arranque binario | parcial · 108 ajustes y 432 puntos de control. Faltan asignación y T50. | 13-dic 07:06 | 8.ª · 08:18:15 UTC |
| Filtro fotométrico | parcial · Conserva el 0,009 % de señal angular en gris crudo frente al 97,105 % con contraste. Mantener controles de estabilidad. | 13-dic 05:52 | 8.ª · 08:18:15 UTC |
| Bandas y supervisión | pendiente · Ocho condiciones y 24 ajustes previstos. Sin decisión. | 13-dic 05:55 | 8.ª · 08:18:15 UTC |
| Penalización del borde | cerrado · Confinamiento 334→469/600, +22,50 pp. Éxito terminal ordinario −1,17 pp. No transferir la penalización. | 13-dic 08:08 | 8.ª · 08:18:15 UTC |
| Búsqueda flexible | cerrado · T50 +2,96 pp [0,23, 5,76], por debajo de los diez exigidos. Sin cambios. | 13-dic 05:46 | 8.ª · 08:18:15 UTC |
| Búsqueda natural | cerrado · Fase pierde 17/420 en contacto y 1/120 en desarrollo. Mantener el cruce predictor-consumidor. | 13-dic 04:27 | 8.ª · 08:18:15 UTC |
| Cámara binaria | cerrado · 62 frente a 89/120 en gris. Incumple el criterio. Conservar controles INV. | 13-dic 05:27 | 8.ª · 08:18:15 UTC |
| Reducir la dinámica | cerrado · La reducción obtiene 62 frente a 61/120, +0,83 pp. Sin superioridad. Conservar la capacidad de referencia. | 13-dic 05:27 | 8.ª · 08:18:15 UTC |
| Localización y contacto | cerrado · Herradura 65→109/200, otras figuras 405→457/600. Conservar controles estructurados y de estabilidad. | 13-dic 06:13 | 8.ª · 08:18:15 UTC |
| Transferencia al contacto con giro | pendiente · Nueve condiciones con 3.780 búsquedas previstas. Mantener el banco como evaluación. | 13-dic 07:47 | 8.ª · 08:18:15 UTC |
| Compensación y predicción de incrementos | cerrado · Sin inversa, incrementos da 0 frente a 0. Con inversa, compensar por dimensión da 41 frente a 79/120. Ambos criterios negativos. Mantener INV, noINV, REC y SIG. | 13-dic 07:20 | 8.ª · 08:18:15 UTC |
| Corrección selectiva de meta | cerrado · Con umbral 0,25 gana 8,67 pp pero pierde 10 pp en limpio. Ninguno de cuatro cortes cumple protecciones. Mantener L8 exploratoria. | 13-dic 06:30 | 8.ª · 08:18:15 UTC |
| Coste blanqueado en búsqueda flexible | cerrado · 1.469 frente a 1.497/2.400, −1,17 pp [−2,86, 0,60]. No se cambia la métrica de selección. | 13-dic 06:05 | 8.ª · 08:18:15 UTC |
| Dinámica libre | pendiente · Ocho tratamientos sin decisión. Mantener la referencia establecida. | 13-dic 06:33 | 8.ª · 08:18:15 UTC |
| Reordenación y recogida con inercia | pendiente · Cierre de los 522 lotes. Se inicia la recogida con catorce ramas y una pausa inercial. Sin medición final de reobservación. | 13-dic 08:15 | 8.ª · 08:18:15 UTC |
| Jueces externos | cerrado · 175 frente a 164/240, +4,58 pp [1,75, 7,50]. Once ganancias netas cuando se exigen doce. En diagnóstico la mejora es +1,85 pp [−0,46, 4,63]. Conservar evaluación cruzada. | 13-dic 08:15 | 8.ª · 08:18:15 UTC |
| Reobservación e inercia | pendiente · La segunda recogida de élites no cierra el contraste entre reobservar y pausar. L8 permanece exploratoria. | 13-dic 04:57 | 8.ª · 08:18:15 UTC |
| Preferencia del generador | parcial · Los 42 signos de exceso específico son positivos y 13 de 14 intervalos individuales excluyen cero. Mantener el cruce y el coste físico. | 13-dic 04:56 | 8.ª · 08:18:15 UTC |
| Generador de élites reajustado | cerrado · 166 frente a 173/240, −2,92 pp [−7,41, 1,35]. Pierde en los tres modelos. Sin recogida adaptativa. | 13-dic 04:47 | 8.ª · 08:18:15 UTC |
| Pérdida de orden por parejas | cerrado · 86 frente a 85/120, +0,83 pp [−4,07, 5,83]. No cumple. Sin nueva pérdida. | 13-dic 06:33 | 8.ª · 08:18:15 UTC |
| Giros a 50 | pendiente · 2.550 trayectorias previstas. Sin contraste nuevo. | 13-dic 06:57 | 8.ª · 08:18:15 UTC |
| Sensibilidad al tamaño de la muestra | pendiente · Dos muestras previstas de 185 y una de 32, sin resultados. | 13-dic 07:57 | 8.ª · 08:18:15 UTC |
| Escala de los objetos | cerrado · 1.126→1.507 sobre 1.600, +23,81 pp [21,81, 25,81]. Mantener ablación del marco de coordenadas. | 13-dic 04:32 | 8.ª · 08:18:15 UTC |
| Panel prospectivo de bordes | pendiente · Cien identificadores previstos, control de meta incompatible y dos hipótesis. Sin resultado. | 13-dic 08:12 | 8.ª · 08:18:15 UTC |
| Prueba del actor de dos ventanas | pendiente · 500 tareas reservadas. No sustituye a la prueba de protección del actor. | 13-dic 06:47 | 8.ª · 08:18:15 UTC |
| Panel de fase de 400 episodios | cerrado · Confirmación de la receta conjunta frente a la densa sobre 156 orígenes, 2.179 frente a 1.426 de 2.400, +31,375 pp [26,73, 36,10]. Mantener prioridad de S-geo y H y medir transferencia entre rivales. Sin equivalencia con B12. | 13-dic 04:10 | 8.ª · 08:18:15 UTC |
| Panel de sistemas de 800 episodios | cerrado · El sistema ajustado conserva T50 frente a B12 con −0,15 pp [−1,78, 1,51]. El ajuste aporta 7,04 pp, con distinta frecuencia de observación y T25 inferior. Permutado 4/2.400. Mantener P sobre SIM real. | 13-dic 05:40 | 8.ª · 08:18:15 UTC |
| Partición aprendida en el panel de fase | cerrado · La agrupación obtiene 2.088/2.400, +27,58 pp sobre la densa, IC99 [21,58, 33,68]. Reutiliza el mismo panel. Refuerza el control estructurado. | 13-dic 04:10 | 8.ª · 08:18:15 UTC |
| Metas disjuntas a 150 | pendiente · Segundo control pendiente tras el fallo del primero. Conservar el contraste original. | 13-dic 07:12 | 8.ª · 08:18:15 UTC |
| Primera llegada y retención | parcial · El actor llega 8,70 órdenes antes que B12 pero pierde 7 pp T25. La llegada por sí sola no acredita retención. | 13-dic 06:21 | 8.ª · 08:18:15 UTC |
| Reproducción entre hilos | cerrado · En 6.000 trayectorias y 660.000 acciones, máxima discrepancia cero. Conservar las comprobaciones locales de determinismo. | 13-dic 05:16 | 8.ª · 08:18:15 UTC |
| Retirada de la compensación | pendiente · Quince intervenciones temporales. Mediciones pendientes. | 13-dic 07:24 | 8.ª · 08:18:15 UTC |
| Consistencia geométrica densa | pendiente · Doce tratamientos aún sin contraste funcional. | 13-dic 07:33 | 8.ª · 08:18:15 UTC |
| Dirección libre y giros | cerrado · La dirección aprendida da 84 frente a 57/120, +22,50 pp. El gris crudo cae de 99 a 31. Conservar ablaciones geométricas sin simetrías duras. | 13-dic 07:12 | 8.ª · 08:18:15 UTC |
| Correcciones con ruido variable | cerrado · B12 gana 11,67 pp en media, pierde 11,67 pp en limpio y 40/300 a 10 px. Mantener análisis por distribución. | 13-dic 06:17 | 8.ª · 08:18:15 UTC |
| Selector de cuándo buscar | cerrado · Omite 139 de 400 búsquedas y ahorra un 34,74 %. Gana +3,625 pp T50 [1,33, 6,16] y +0,125 pp T25. En 154 tareas de origen ausente la diferencia es cero. Habilita evaluar ahorro con salvaguarda tras F5. | 13-dic 05:07 | 8.ª · 08:18:15 UTC |
| Consistencia angular | cerrado · En 72 escenas de 11 orígenes, orden angular 2,93→97,03 %. El 100 % sin inversa convive con control pobre. Separar capacidad de lectura y control. | 13-dic 06:20 | 8.ª · 08:18:15 UTC |
| Campo 4G en contacto cruzado | cerrado · Con 84/120 y 50,10 % en movimiento cruzado, el aumento de 0,26 pp [−0,59, 1,12] frente a densa en cruce no acredita ventaja. Sin variante adicional de H. | 13-dic 04:43 | 8.ª · 08:18:15 UTC |
| Inversa tardía y nueva dinámica | cerrado · Reajustar la dinámica eleva T50 de 2 a 5/120. No alcanza los doce aciertos adicionales requeridos. Conservar controles INV y sin inversa. | 13-dic 04:37 | 8.ª · 08:18:15 UTC |
| Recursos de desarrollo compartidos | parcial · Ocho reservas de Push-T, incluidas dos sin entrenamiento, imputan 8,850233 USD. Con la provisión de Melee y 2 USD de reserva permanecen como máximo 9,198267 USD para otra sesión a esta fecha. | 13-dic 10:59 | 9.ª · 11:20:02 UTC |
| Portabilidad del actor | cerrado · Control técnico previo de 300 órdenes. El error máximo fue cero en Mac y 1,073 × 10⁻⁶ en Windows, inferior a 0,0002. | 13-dic 11:18 | 9.ª · 11:20:02 UTC |
| Efecto por componente | parcial · En el panel de 400, a T50 la práctica protegida gana 153 éxitos conjuntos frente a imitación y pierde 17 de pieza aislada. Ambos contrastes reutilizan las mismas tareas. | 13-dic 11:18 | 9.ª · 11:20:02 UTC |
| Dosis de imitación previa | pendiente · Se fijan prefijos de 200 y 2.000 pasos frente a 0 y 16.000. Se prevén 21 políticas y 3.360 recorridos. | 13-dic 10:10 | 9.ª · 11:20:02 UTC |
| Imaginación sin imitación inicial | cerrado · Ambas políticas desde cero pierden 62 aciertos T50. Dan 42 y 45 frente a 104 y 107 de 120 tras imitar. La duración total difiere. | 13-dic 10:20 | 9.ª · 11:20:02 UTC |
| Gimnasio de eventos | parcial · En 512 episodios los saltos de dos elevan R² en fase de 0,956 a 0,962. La densa cae de 0,692 a 0,637. Sin ventaja sobre saltos regulares. | 13-dic 09:21 | 9.ª · 11:20:02 UTC |
| Cambio de predictor del actor | cerrado · En 960 recorridos, con dos fotos fase pasa de 93 a 96 de 120 y la densa de 65 a 64, sin cambio concluyente. Conservar cruce de módulos y medición física. | 13-dic 10:04 | 9.ª · 11:20:02 UTC |
| Respuesta a la meta | parcial · En CEM de fase, la respuesta direccional a 50 es 1,007 para el empujador, 0,343 para el bloque y 0,325 para el giro. Reutiliza la permutación. | 13-dic 09:58 | 9.ª · 11:20:02 UTC |
| Frecuencia de observación en densa | cerrado · Con dos fotos T50 da 65 frente a 82/120 de CEM. Diez fotos dan 91 frente a 96 mirando siempre. Falla la conservación con dos fotos. | 13-dic 08:27 | 9.ª · 11:20:02 UTC |
| Frecuencia de observación en fase | cerrado · Con dos fotos T50 da 93 frente a 102/120 de CEM. Diez fotos dan 108 frente a 109 mirando siempre. Dos no conservan el rendimiento de CEM. | 13-dic 08:27 | 9.ª · 11:20:02 UTC |
| Meta permutada de CEM | cerrado · Doce métodos suman 0/1.440 en T50 genuino y 3/1.440 en T25. En la meta prestada logran de 4 a 23/120. | 13-dic 09:09 | 9.ª · 11:20:02 UTC |
| Caminos del gradiente | parcial · En una réplica y 16 grafos la orden previa domina 21 de 22 mediciones extremas. Omitir la muestra cambia el paso de AdamW en un 44,4 %. | 13-dic 10:45 | 9.ª · 11:20:02 UTC |
| Perturbación de la orden inicial | pendiente · Se separan recuerdo, motor y ambos con dos amplitudes. Se prevén 18.000 trayectorias imaginadas y 36.000 físicas. | 13-dic 10:29 | 9.ª · 11:20:02 UTC |
| Corte de la derivada de la última orden | cerrado · Al reconectar, el descenso de sensibilidad no se mantiene. T50 pasa de 104 a 105 y de 109 a 113 sobre 120, sin llegar a las seis ganancias necesarias. | 13-dic 11:07 | 9.ª · 11:20:02 UTC |
| Gimnasio de riesgo | parcial · En 512 tareas el corte 75 da 1.178/1.536 a T24 con nueve fotos frente a 1.199 mirando siempre. AUC de fallo 0,894 y de rescate entre fallos 0,348. L8 permanece exploratoria. | 13-dic 10:07 | 9.ª · 11:20:02 UTC |
| Proximidad de estados y transiciones | pendiente · Diseño para 40 tareas y tres semillas con 32.768 vecinos y 8.192 consultas de calibración del p95. Sin resultados todavía. | 13-dic 10:53 | 9.ª · 11:20:02 UTC |
| Permanencia del actor | parcial · En las mismas 3.600 trayectorias ambas formas de práctica superan imitación en 250/250 mediciones. Protegida frente a libre da 0/250 tras la banda común. Sigue P en SIM real. | 13-dic 10:06 | 9.ª · 11:20:02 UTC |
| Congelar o reiniciar | pendiente · Doce tratamientos y 36 ajustes. Se exigirán seis aciertos adicionales en 120, mejora en las tres redes e intervalo al 97,5 % positivo. | 13-dic 10:19 | 9.ª · 11:20:02 UTC |
| Asignación neutra | parcial · Secundario favorable. 17/18 asignaciones útiles frente a 12/18 y 461 frente a 313 de 720. Falta réplica independiente. | 13-dic 09:30 | 9.ª · 11:20:02 UTC |
| Gris inicial | cerrado · Falla el contraste con 275 frente a 313 sobre 720. Son 40 tareas únicas y 18 entrenamientos por condición. | 13-dic 09:27 | 9.ª · 11:20:02 UTC |
| Predicción fácil por omisión | cerrado · Gris filtrado evita 99,80 % del error frente a copiar a 32 pasos y logra 31/120. Contraste evita 93,92 % y logra 100/120. Mantener la validación física. | 13-dic 11:07 | 9.ª · 11:20:02 UTC |
| Filtro y ponderación temporal | cerrado · Fallan ambos criterios. Quitar el filtro da 29 frente a 31 de 120. Ponderar por cambio contiguo da 64, por debajo de 80. | 13-dic 09:59 | 9.ª · 11:20:02 UTC |
| Contacto con retorno controlado | cerrado · Las dos proyecciones cumplen en 512 familias. La aprendida gana 9,13 pp, de 5.467 a 6.028 de 6.144. Una red aporta 500 de 561 aciertos netos. | 13-dic 10:28 | 9.ª · 11:20:02 UTC |
| Contacto cruzado 4D | cerrado · Ninguno de los siete supera el recorrido largo ni la interacción. | 13-dic 09:38 | 9.ª · 11:20:02 UTC |
| Contacto cruzado 4E | cerrado · Solo siempre y coordenadas superan el recorrido corto. Ninguno supera recorrido largo e interacción. | 13-dic 09:30 | 9.ª · 11:20:02 UTC |
| Contacto cruzado 4F | cerrado · B12 y Marco6 son los únicos dos de siete que superan los cinco indicadores. Guía solo supera el movimiento corto. | 13-dic 09:18 | 9.ª · 11:20:02 UTC |
| Contacto cruzado hasta 4G | cerrado · Dos de 39 cumplen. Son los mismos B12 y Marco6 de F. Dirección y campo fallan los cinco indicadores. | 13-dic 09:38 | 9.ª · 11:20:02 UTC |
| Consistencia angular | cerrado · Falla el criterio conjunto. Cruce −2,16 pp y CEM +17,38 con intervalo que cruza cero. Binario a 15.000 llega al 81,98 % sin meta, con varios cambios simultáneos. | 13-dic 09:43 | 9.ª · 11:20:02 UTC |
| Transferencia del plano de acción | cerrado · Falla la regla conjunta. Movimiento +0,70 pp [−2,03, 3,48] sobre 334 tareas y destino +0,14 [−0,10, 0,41] sobre 364. | 13-dic 10:36 | 9.ª · 11:20:02 UTC |
| Sensibilidad temprana | parcial · La dominancia se invierte entre 100 y 500 actualizaciones. Con rangos efectivos de 35,71 y 36,04, los errores de posición difieren en 89 px. Conservar sondas separadas y utilidad física. | 13-dic 11:18 | 9.ª · 11:20:02 UTC |
| Plano de acción en búsqueda libre | pendiente · Ensayo sobre 384 tareas principales y 128 aparte. Exige +3 pp en T24 y reducción de fallos optimistas, entre otros controles. | 13-dic 11:02 | 9.ª · 11:20:02 UTC |
| Dinámica libre | parcial · Se conservaron 96 cortes de 24 entrenamientos y 228.000 actualizaciones. Falta veredicto físico. | 13-dic 10:52 | 9.ª · 11:20:02 UTC |
| Cobertura de élites | cerrado · Sobre 2.160.000 propuestas, escoger el mínimo predicho consigue 79 y 83 de 120 frente a medias de 84 y 82. Con desenlace observado llegan a 105 y 92. El segundo tramo parte del prefijo histórico. | 13-dic 10:35 | 9.ª · 11:20:02 UTC |
| Pausa y coste latente | cerrado · En entrenamiento, mover gana en 9.213 de 9.216 pares predichos y 3.305 observados. La imagen cambia en 9.003 pausas. Separar previsión, decisión y efecto físico. | 13-dic 11:16 | 9.ª · 11:20:02 UTC |
| Pausa, retención y origen | parcial · Usar la foto actual recupera 70 éxitos y pierde uno en desarrollo. Dos orígenes aportan 55 recuperaciones. Las 94 recuperaciones entre los dos conjuntos ya cumplían la tolerancia en T25. | 13-dic 11:16 | 9.ª · 11:20:02 UTC |
| Pausa con inercia | cerrado · Baja 0,02465 [0,01689, 0,03349] por origen el error de pausa. El contraste físico de 89 frente a 88 de 120 deja el intervalo de T50 cruzando cero. Sin candidato. L8 permanece exploratoria. | 13-dic 11:08 | 9.ª · 11:20:02 UTC |
| Eventos y coste amortizado | cerrado · El detector pierde 0,73 pp [−1,60, 0,07] frente al calendario periódico. Mirar cada cinco baja la mediana de CPU de 35,58 a 17,45 ms por 50 órdenes. Seguir por frame y evaluar ahorro tras F5. | 13-dic 09:56 | 9.ª · 11:20:02 UTC |
| Diez observaciones en 50 decisiones | cerrado · Cumple el margen de tres puntos en el panel reutilizado de 500 tareas. T25 de 1.367/1.500, −0,87 pp. T50 de 1.395/1.500, −1,40 pp [−2,43, −0,46]. | 13-dic 09:38 | 9.ª · 11:20:02 UTC |
| Giro en 50 parejas públicas | cerrado · Actor doble 141/150 a T25 y 143/150 a T50. Solo una réplica hace 50/50 en ambos. Binario a 15.000 da 141/150 en ambos. Tareas reutilizadas sin selección. | 13-dic 08:36 | 9.ª · 11:20:02 UTC |
| Escala de muestra | pendiente · Dos cohortes de 185 episodios con 89 y 97 orígenes. Paridad de cargas, horizontes y cuatro pasos por programa. Pendiente el resultado científico. | 13-dic 08:21 | 9.ª · 11:20:02 UTC |
| Bordes B12 | cerrado · 100 tareas nuevas, 38 orígenes. Acierto sin salida de 101 a 152 de 200, +25,50 pp IC97,5 [15,66, 35,00]. Éxito ordinario incierto. | 13-dic 10:34 | 9.ª · 11:20:02 UTC |
| Bordes del actor | cerrado · Mismas 100 tareas. Acierto sin salida de 189 a 228 de 300, +13,00 pp IC97,5 [4,39, 22,01]. Ambos sistemas alcanzan 76 %, sin equivalencia demostrada. | 13-dic 10:34 | 9.ª · 11:20:02 UTC |
| Frecuencia de reobservación | parcial · Mirar en cada paso aporta +7,27 pp T25 y +9,00 T50 respecto a dos fotos. Con dos fotos queda 6,40 pp por debajo de B12 a T50. L8 permanece exploratoria. | 13-dic 09:10 | 9.ª · 11:20:02 UTC |
| No inferioridad del actor doble | cerrado · 500 tareas nuevas y 168 orígenes. T25 92,00 % frente a 89,27 % y T50 94,40 % frente a 91,80 %. Cumple el margen −3 con frecuencias de lectura distintas. Mantener P sobre SIM real. | 13-dic 08:54 | 9.ª · 11:20:02 UTC |
| Réplica de la segunda ventana | cerrado · Mismo panel. T25 +97/1.500, +6,47 pp IC99 [4,45, 8,66]. Pieza −0,33 y T50 −0,20 pp. Cumple las salvaguardas sin demostrar mejora final. | 13-dic 08:54 | 9.ª · 11:20:02 UTC |
| Confirmación híbrida 4F Marco6 | cerrado · 400 tareas y 156 orígenes, cuotas 40/90/90/90/90 enmendadas antes de medir. T50 de 1.505 a 1.967 sobre 2.400, +19,25 pp IC99,1667 [13,60, 24,94]. T25 +13,79. Mantener H estructurada con controles. | 13-dic 10:00 | 9.ª · 11:20:02 UTC |
| Metas disjuntas a 150 | cerrado · En las 300 tareas anteriores, 0/900 éxitos ocultos y 630/900 visibles con metas incompatibles. Los trece fallos del control inicial mantienen su veredicto. | 13-dic 08:32 | 9.ª · 11:20:02 UTC |
| Plano robusto de acción | cerrado · Seis criterios cumplidos. Entre 526 tareas informativas, sin meta 88,29 %, +3,46 pp frente al lineal [2,15, 4,87]. Con meta +0,10 pp incierto. Mantener SIM-BANK-v2 como evaluación. | 13-dic 10:51 | 9.ª · 11:20:02 UTC |
| Llegada y retención | parcial · En los 12.000 recorridos del panel doble las 97 ganancias tempranas se reparten entre 81 recuperaciones y 16 llegadas nuevas. Mirar en cada paso añade 55 visitas netas y 80 pérdidas menos. | 13-dic 09:10 | 9.ª · 11:20:02 UTC |
| Réplica de la inicialización neutra | pendiente · 48 parejas nuevas, 96 redes y 7.680 recorridos previstos sobre las mismas 40 tareas. El cambio de 313 a 461 sobre 720 era secundario. | 13-dic 09:36 | 9.ª · 11:20:02 UTC |
| Estabilidad al intercambiar tonos | parcial · Sensibilidad en 512 familias. Doble cae 0,21 pp y binaria 1,48 frente a 37,24 en la cámara de fase. Mantener los controles de L5. | 13-dic 10:51 | 9.ª · 11:20:02 UTC |
| Segunda dinámica con encoder congelado | cerrado · Extensión del mismo panel doble. La mixta sube de 2.432 a 2.695 de 3.000, +8,77 pp [6,62, 11,00] a T50. Cambian arquitectura, exposición y objetivo. | 13-dic 09:56 | 9.ª · 11:20:02 UTC |
| Compresión temporal fija | cerrado · Pasar de 25 a 13 consultas con los mismos pesos cumple el margen de −3 pp. Pierde 1,13 en T25 y 0,73 en T50. Evaluar ahorro tras F5 con utilidad y latencia medidas. | 13-dic 09:56 | 9.ª · 11:20:02 UTC |
| Transferencia de tramos a dirección aprendida | pendiente · 30 ajustes previstos, diez condiciones y tres semillas. Pendiente el umbral +12/120 T50 y sus controles. | 13-dic 08:39 | 9.ª · 11:20:02 UTC |
| Comparación espacial 4G | cerrado · Campo contra giro lineal da +3,33 pp [−3,60, 11,40]. Ningún punto de las seis redes pasa la regla de asignación a la pieza. | 13-dic 09:44 | 9.ª · 11:20:02 UTC |
| Intercambio de módulos 4F | cerrado · En desarrollo, con Marco6 el predictor v12 lleva 101 a 117 de 120 y cambiar el lector da 103. Se conservan las pruebas de intercambio y el control supervisado. | 13-dic 10:05 | 9.ª · 11:20:02 UTC |
| Cierre de la ronda 4 | cerrado · Solo 4F calibrada pasa entre las seis series con opción de confirmación. La prueba no acredita un mecanismo latente sin estructura dada. | 13-dic 10:05 | 9.ª · 11:20:02 UTC |
| Estructura espacial 4E | cerrado · Ninguno de los seis diseños es elegible. El mejor control consigue 80 de 120 frente a 82. | 13-dic 09:18 | 9.ª · 11:20:02 UTC |
| Selección híbrida 4F | cerrado · Solo Marco6 cumple el desarrollo. T50 de 101 frente a 82, con ganancias de 5, 7 y 7. El profesor visual de pose y los ejes locales requieren controles. | 13-dic 09:12 | 9.ª · 11:20:02 UTC |
| Lectura inversa 4D | cerrado · Lineal y parcial logran 89 de 120 frente a 82. Sin los doce aciertos adicionales exigidos. Ninguna selección. | 13-dic 09:27 | 9.ª · 11:20:02 UTC |
| Recursos de desarrollo compartidos | parcial · Diez solicitudes cerradas imputan 11,060233 USD. Con la provisión de Melee y 2 USD de reserva, la holgura prudente conjunta es de 6,988267 USD en este corte. | 13-dic 13:29 | 10.ª · 13:39:50 UTC |
| Portabilidad del actor | cerrado · Control técnico previo de 300 órdenes. El error máximo fue cero en Mac y 1,073 × 10⁻⁶ en Windows, inferior a 0,0002. | 13-dic 13:32 | 10.ª · 13:39:50 UTC |
| Efecto por componente | parcial · En el panel de 400, a T50 la práctica protegida gana 153 éxitos conjuntos frente a imitación y pierde 17 de pieza aislada. Ambos contrastes reutilizan las mismas tareas. | 13-dic 13:32 | 10.ª · 13:39:50 UTC |
| Duración de la imitación | cerrado · Los prefijos breves incumplen conservación. Con 16.000 pasos se logran 104 frente a 92 de 120 al seguir imitando. Frente al inicio, 104 frente a 96, el límite inferior exacto vale cero. Prevalece el recuento entero corregido sobre la etiqueta histórica. | 13-dic 11:42 | 10.ª · 13:39:50 UTC |
| Composición del gradiente | cerrado · La componente reactiva en la segunda orden da −0,034 [−0,093, 0,028]. El reparto entre canales es inconcluso. | 13-dic 12:53 | 10.ª · 13:39:50 UTC |
| Control de la silueta | cerrado · En 1.600 cruces y su repetición cambiar la meta evaluada altera cero píxeles. En el control positivo cambian 1.558 de 1.560 puntuaciones con metas ajenas. | 13-dic 13:26 | 10.ª · 13:39:50 UTC |
| Respuesta del actor | cerrado · Cuatro intervenciones aumentan la reacción, ninguna demuestra mejor recuperación. El contraste principal con corte da 399 frente a 404 de 480, saldo de −1,88 pp [−4,27, 0,44]. | 13-dic 12:51 | 10.ª · 13:39:50 UTC |
| Visibilidad del impulso | cerrado · Con medio píxel, 297 de 317 códigos iguales ya coinciden al dibujar, 93,69 % [89,17, 97,28]. Es un diagnóstico de la cámara. | 13-dic 13:11 | 10.ª · 13:39:50 UTC |
| Latencia del actor | cerrado · Se repiten exactamente 5.760 órdenes. En fase gris con meta preparada, 1.424 de 1.440 tardan hasta 1 ms. El p90 sube de 0,595 a 1,063 ms al incluir la meta. | 13-dic 13:02 | 10.ª · 13:39:50 UTC |
| Estados y transiciones del actor | cerrado · En el paso 24, la densa libre excede el corte en 15 frente a 7 de 120 estados. La fase da 6 frente a 5 y en transiciones 12 frente a 1. Mantener el contraste físico. | 13-dic 12:53 | 10.ª · 13:39:50 UTC |
| Reproducción a 150 pasos | cerrado · El paquete reproduce 150.000 órdenes y estados de 500 recorridos. Actor y B12 aciertan el 76 % con sus respectivos presupuestos. La repetición técnica no amplía el panel ni demuestra equivalencia. | 13-dic 12:01 | 10.ª · 13:39:50 UTC |
| Estabilidad de la calibración | cerrado · En nueve redes se recupera el plano angular. En libre, perturbaciones radiales del 0,1 % superan 5° en 29 de 36 réplicas frente a ninguna con reparto o marco. | 13-dic 12:50 | 10.ª · 13:39:50 UTC |
| Calibración inicial | cerrado · Reparto recuperada da 36 frente a 75 y 102 de 120. Cumple uno de siete criterios. Mantener cruce de predictor y representación. | 13-dic 12:51 | 10.ª · 13:39:50 UTC |
| Calibración con contraste | cerrado · Se cumplen cinco criterios, con 106 frente a 36 de 120. Frente al original, 106 frente a 102, el intervalo incluye cero. | 13-dic 12:55 | 10.ª · 13:39:50 UTC |
| Jueces y evaluación física | cerrado · En 229 desenlaces discordantes, el juez original elige 214 aciertos, el robusto 15 y la foto 226. El oráculo físico recuperaría solo 15 de 116 fallos. | 13-dic 12:19 | 10.ª · 13:39:50 UTC |
| Sustitución del plano de acción | cerrado · La variante robusta falla los cuatro criterios. Obtiene 837 frente a 1.036 de 1.152, −17,27 pp [−20,49, −14,06]. Se mantiene la validación por distribución. | 13-dic 11:53 | 10.ª · 13:39:50 UTC |
| Reparto frente a libre | cerrado · Mejora de 33 a 66 de 120, +27,50 pp [11,59, 43,33] al 97,5 %. Libre explica el 97,28 % del error frente a copia y conserva poco control. | 13-dic 11:50 | 10.ª · 13:39:50 UTC |
| Conservación frente a marco | cerrado · Reparto consigue 66 frente a 110 de 120, −36,67 pp [−47,75, −26,02]. Incumple conservación. Sigue pendiente aislar el centrado con cámaras idénticas. | 13-dic 11:50 | 10.ª · 13:39:50 UTC |
| Atribución de la pausa | cerrado · Los 96 cambios ya cumplían T25. En desarrollo, dos tareas explican 55 de 70. Se mantiene L8 exploratoria. | 13-dic 13:34 | 10.ª · 13:39:50 UTC |
| Coincidencias y origen | cerrado · Frente a 4.121 episodios se repiten orígenes en 27 de 40 y 21 de 36 tareas. Se encuentran coincidencias de cámara en 2 y 4 tareas. Conservar separación por origen. | 13-dic 13:22 | 10.ª · 13:39:50 UTC |
| Jueces y archivo completo | cerrado · En desarrollo, tres redes con 9.001 alternativas alcanzan 179 frente a 164 de 240 con la media y 175 con dos jueces y el archivo final. El primer contraste cuesta unas tres veces más y es secundario. | 13-dic 13:33 | 10.ª · 13:39:50 UTC |
| Normalización de élites | cerrado · En desarrollo, error frente a azar obtiene 173 frente a 169 de 240. En diagnóstico, 167 frente a 169 de 216. Los intervalos incluyen cero. | 13-dic 13:19 | 10.ª · 13:39:50 UTC |
| Cobertura de élites | cerrado · En 2.160.000 propuestas, el mínimo predicho consigue 79 y 83 de 120 frente a medias de 84 y 82. Con desenlace observado llegan a 105 y 92. Los jueces externos dan 88 y 84 sin ventaja demostrada. | 13-dic 13:34 | 10.ª · 13:39:50 UTC |
| Optimismo en la población | cerrado · Sobre 7.200 poblaciones, el exceso relativo tiene bandas simultáneas positivas en 21 y 30 de 30 iteraciones. El absoluto solo en 3 y 0. Mantener la lectura física. | 13-dic 13:34 | 10.ª · 13:39:50 UTC |
| Doble búsqueda a igual coste | pendiente · Pendiente el contraste sobre 240 casos y 11.520 búsquedas con permutaciones. | 13-dic 13:38 | 10.ª · 13:39:50 UTC |
| Historia de élites | cerrado · En 2.880 decisiones sobre 480 casos, la regla externa con historia pierde ocho aciertos netos de 240 frente a la final, −3,33 pp [−6,95, 0,44]. Sin selección. | 13-dic 13:30 | 10.ª · 13:39:50 UTC |
| Señal visual con fondo 159 | pendiente · Se propone separar supresión al dibujar, cambio de luminancia y reducción en cinco instantes de 512 tareas. No mide control. | 13-dic 13:37 | 10.ª · 13:39:50 UTC |
| Sensibilidad al gris | parcial · El seguimiento informa de 1.307 a 43 de 1.536 a gris 223 y recuperación a 1.340 cambiando la mediana. Se espera el dictamen con intervalos. | 13-dic 13:31 | 10.ª · 13:39:50 UTC |
| Estimación con una foto | pendiente · Se fijan 15.552 planes nuevos sobre escenarios conocidos. Pendiente el resultado conjunto de Mapa en gris 223 y franjas. | 13-dic 13:31 | 10.ª · 13:39:50 UTC |
| Cambio de fondo | pendiente · Se fijan 15.552 recorridos para fragilidad ante gris y recuperación por mediana externa. Mantener controles de distribución. | 13-dic 13:00 | 10.ª · 13:39:50 UTC |
| Fusión de objetivos | pendiente · Superada la preparación de 30 ajustes. Pendientes CF frente a CC y FF y el control adicional frente a CC2 y FF2. Mantener INV, noINV y SIG. | 13-dic 11:22 | 10.ª · 13:39:50 UTC |
| Reducción a 185 demostraciones | pendiente · Muestra fijada en 512 episodios. Pendientes seis límites de lectura y cuatro de conservación física frente a 4.121 demostraciones. | 13-dic 11:43 | 10.ª · 13:39:50 UTC |
| Lectura en banco externo | cerrado · En 512 tareas el contraste con fondo fijo recupera 566 aciertos, de 741 a 1.307 de 1.536, +36,85 pp [33,53, 40,10]. Conserva frente a la base original. Se cumplen cinco criterios. | 13-dic 13:38 | 10.ª · 13:39:50 UTC |
| Control del rango efectivo | cerrado · La expansión gaussiana eleva el rango de 3,45 a 26 y conserva el orden de 540.000 candidatas. La monotonía se aplica a un coste basado exclusivamente en orden. | 13-dic 12:55 | 10.ª · 13:39:50 UTC |
| Aumento de rango | cerrado · Subir de 26 a 48 da 78 frente a 71 de 120, +5,83 pp [−2,90, 15,00]. No demuestra la mejora mínima. | 13-dic 13:09 | 10.ª · 13:39:50 UTC |
| Orientación de la métrica | cerrado · A rango 26, medio da 71 frente a 41 de 120 en inverso, +25 pp [13,01, 37,61]. Se acredita sensibilidad a qué errores se ponderan. El rango permanece descriptivo. | 13-dic 13:09 | 10.ª · 13:39:50 UTC |
| Compensación temprana | cerrado · Las primeras mil actualizaciones aportan 44 éxitos frente a cero al final, con 22, 0 y 22 por red. Falla el mínimo de 60 y la mejora en tres semillas. | 13-dic 12:51 | 10.ª · 13:39:50 UTC |
| Retirada gradual | cerrado · El coseno obtiene 37 frente a 41 de 120, −3,33 pp [−13,95, 6,84]. Se mantienen las pérdidas previstas. | 13-dic 12:51 | 10.ª · 13:39:50 UTC |
| Rotación densa | pendiente · Completado el ajuste de 36 modelos con 216 cortes. Falta la medida de control. | 13-dic 13:27 | 10.ª · 13:39:50 UTC |
| Lectura de dirección | cerrado · Cuatro de diez configuraciones a 4.000 pasos cumplen los tres límites de lectura en 512 trayectorias. La cámara gris consigue R² latente de 0,996 y localiza mal la pieza. | 13-dic 13:14 | 10.ª · 13:39:50 UTC |
| Ambigüedad de giro | cerrado · Con cuartos de vuelta sin aumento, 20° producen aproximadamente −60°. El aumento recupera el sentido. Sin inversa se supera el giro y solo se resuelven dos de 120 problemas. | 13-dic 12:02 | 10.ª · 13:39:50 UTC |
| Recursos de desarrollo compartidos | cerrado · Push-T informa de 15 solicitudes con 15,718576 USD atribuidos por recurso, sin altas pendientes. No se traslada saldo a Melee. La suma provisional por tiempo de pared de cada equipo incluía horas sin GPU y actividad ajena. | 14-dic 08:52 | 11.ª · 09:26:47 UTC |
| Portabilidad del filtro visual | cerrado · La versión 2 reproduce las 900 salidas en Mac y Windows. Las diferencias enteras se limitan a fronteras numéricas verificadas. | 13-dic 14:20 | 11.ª · 09:26:47 UTC |
| Portabilidad del filtro Amplia | cerrado · Las 900 transformaciones pasan en Mac y Windows. Tres de 2.073.600 píxeles difieren un nivel. El desempate de CEM puede cambiar. | 13-dic 18:00 | 11.ª · 09:26:47 UTC |
| Aislamiento de la segunda fase | cerrado · En desarrollo, continuar la dinámica llega a 119/120 y reiniciarla a 114/120. Congelar el encoder de tramos frente a ajustarlo da +0,83 pp. Ninguno de los dos contrastes principales cumple. | 14-dic 09:14 | 11.ª · 09:26:47 UTC |
| Dirección del código denso | cerrado · El par Móvil sigue el giro global en el 94,40 % y el giro aislado de la pieza en el 2,02 %. Falla el criterio de dirección relativa. La asociación más alta corresponde al radio hacia el pivote (0,911). | 13-dic 16:09 | 11.ª · 09:26:47 UTC |
| Dirección bajo traslación | cerrado · Se cumplen las cinco condiciones sobre posición absoluta. El par Móvil cambia 21,38° al trasladar ambos cuerpos, 21,24° al mover solo la pieza, 1,50° al mover el empujador y 4,12° al girar la pieza. | 13-dic 16:11 | 11.ª · 09:26:47 UTC |
| Reproducción de los ajustes de élites | cerrado · Se reprodujeron 264.000 actualizaciones. Se verificaron los 72 ajustes a 2.000 pasos y los 15 previstos a 10.000. El control técnico reutiliza la muestra de desarrollo. | 13-dic 14:04 | 11.ª · 09:26:47 UTC |
| Preferencia del juez con encoder común | parcial · En 137 de 240 decisiones iniciales los jueces discrepan y ambos eligen su propio plan. El éxito cambia en 22, con 16 a favor del reajustado y seis del original. Desglose posterior. Mantener el cruce y la evaluación física. | 13-dic 13:55 | 11.ª · 09:26:47 UTC |
| Doble búsqueda a igual coste | cerrado · En 11.520 búsquedas, AB frente a BB gana 13 casos y pierde siete. El saldo de seis queda por debajo de los doce exigidos. T50 +2,50 pp [−2,19, +8,33] por origen. Sin selección ni pérdidas nuevas. | 13-dic 13:51 | 11.ª · 09:26:47 UTC |
| Señal visual con fondo 159 | cerrado · Al omitir solo el dibujo de la pieza queda el contorno y un 10,66 % de contraste a 48 × 48, IC95 [10,27, 11,07]. Sustituye al 11,02 % del diagnóstico inicial. | 13-dic 17:10 | 11.ª · 09:26:47 UTC |
| Filtro bajo sombra móvil | cerrado · En 512 tareas nuevas, T50 pasa de 4 a 1.307 de 1.536. Frente a blanco en empuje, −3,65 pp [−5,86, −1,43]. Falla la conservación conjunta. Mantener los controles de L5. | 13-dic 16:00 | 11.ª · 09:26:47 UTC |
| Filtro con pares en fondo fijo | cerrado · Con 384 pares de calibración y las mismas 512 tareas, en gris 159 pasa de 611 con mediana a 1.298 de 1.536. Cumple el margen frente a blanco con supervisión visual adicional. | 13-dic 15:59 | 11.ª · 09:26:47 UTC |
| Filtro sin pares | cerrado · Borde cumple los 15 requisitos en dos bancos reutilizados. Conserva frente al filtro con pares con 1.293 de 1.536 en gris 159 y 1.292 en sombra. | 13-dic 16:49 | 11.ª · 09:26:47 UTC |
| Borde frente a blanco | cerrado · Falla uno de los seis contrastes adicionales. En empuje bajo sombra, −5,08 pp [−7,68, −2,60] frente al blanco del mismo banco. Mantener la lectura por distribución. | 13-dic 16:49 | 11.ª · 09:26:47 UTC |
| Fragilidad del actor doble | cerrado · En gris 159 el actor cae de 1.285 a 651 de 1.536, −41,28 pp a T50. La pérdida se observa en las tres inicializaciones. | 13-dic 16:01 | 11.ª · 09:26:47 UTC |
| Recuperación del actor doble | cerrado · El filtro eleva T50 a 1.234 de 1.536. Cumple rescate y conservación frente a blanco por margen estrecho, −3,32 pp con límite inferior de −4,948. | 13-dic 16:01 | 11.ª · 09:26:47 UTC |
| Fragilidad de B12 | cerrado · En gris 159 B12 cae de 411 a 4 de 512, −79,49 pp a T50. El contraste se limita a la semilla distribuida. | 13-dic 16:01 | 11.ª · 09:26:47 UTC |
| Recuperación de B12 | cerrado · El filtro recupera 336 aciertos en gris 159. Fallan los cuatro contrastes de conservación, con −13,87 pp a T50 frente a blanco. Mantener la evaluación por consumidor. | 13-dic 16:01 | 11.ª · 09:26:47 UTC |
| Estimación con una foto | cerrado · Mapa conserva en gris 223 con 1.336 de 1.536. En franjas da 1.207, −6,51 pp [−9,05, −4,04] frente a blanco. Incumple el criterio conjunto en el banco reutilizado. | 13-dic 15:59 | 11.ª · 09:26:47 UTC |
| Cambio de fondo | cerrado · Cumple los cinco criterios. En gris 223, de 1.307 a 43 de 1.536 con referencia fija y a 1.340 al actualizar la mediana, +84,44 pp con IC97,5 [81,18, 87,57] frente a la lectura directa. | 13-dic 17:10 | 11.ª · 09:26:47 UTC |
| Reducción a 185 demostraciones | cerrado · La muestra A falla la lectura conjunta y A y B no acreditan conservar el control a 25 y 50 frente a 4.121 demostraciones. | 13-dic 16:44 | 11.ª · 09:26:47 UTC |
| Bordes de iluminación | pendiente · Tras la caída a 501/1.536 con la banda se fijó un contraste de Recorte en 512 inicios nuevos ante sombras con bordes. El protocolo por sí solo no acredita robustez. | 14-dic 08:49 | 11.ª · 09:26:47 UTC |
| Compresión tras el aprendizaje | pendiente · Se prerregistró una transición de anchura 84 y 9.162 parámetros frente a dos referencias para 1.536 inicios. Una eventual compresión de Melee sigue condicionada a convergencia, utilidad en juego y coste de latencia medido. | 14-dic 09:17 | 11.ª · 09:26:47 UTC |
| Segunda etapa de la dinámica | cerrado · Continuar mejora 9,11 pp frente al paso 4.000, pero conservar o reiniciar el predictor queda inconcluso y falla la afirmación conjunta. | 14-dic 09:12 | 11.ª · 09:26:47 UTC |
| Compresión fuerte de la dinámica | cerrado · La red 78,86 veces menor pierde 6,05 pp y falla los márgenes. La red de 9.946 parámetros conserva los márgenes, pero la reducción es de 9,85 veces y se exigía un factor diez. | 14-dic 09:12 | 11.ª · 09:26:47 UTC |
| Recuperación ante sombra suave | cerrado · Amplia cumple la recuperación, conservación y mejora sobre Borde en 512 inicios nuevos. | 14-dic 08:59 | 11.ª · 09:26:47 UTC |
| Generalización a bandas de luz | cerrado · Amplia cae a 501 de 1.536 y pierde 54,56 pp frente a la luz original. La mejora con sombra suave no se conserva ante el borde marcado. | 14-dic 08:59 | 11.ª · 09:26:47 UTC |
| Lectura con umbral de contraste | cerrado · La corrección supera conjuntamente los mínimos de lectura en una muestra nueva y elimina los errores directos mayores de 60. | 13-dic 17:16 | 11.ª · 09:26:47 UTC |
| Control con umbral de contraste | cerrado · La corrección gana 4,04 pp a 25 acciones, pero sólo 0,78 pp [−0,46, 2,08] a 50 y falla el criterio principal. | 13-dic 17:47 | 11.ª · 09:26:47 UTC |
| Gradiente del arranque neutro | cerrado · En 48/48 inicios neutros solo la inversa dirigida rompe la simetría en primer orden. Frente a la permutación, la primera actualización mejora en 3,393×10⁻⁶ [2,594, 4,211]×10⁻⁶. Queda por medir el control atribuible a ese primer paso. | 14-dic 09:09 | 11.ª · 09:26:47 UTC |
| Variedad de iluminación y muestra | parcial · En el banco reutilizado de sombra, la luz regional aporta +3,125 pp a T50 y ampliar las fotos +0,716 pp. El intervalo de la interacción incluye cero. Factorial descriptivo. | 14-dic 08:56 | 11.ª · 09:26:47 UTC |
| Control con 185 demostraciones | cerrado · Con máscara en A los tres límites de lectura ya cumplen a 4.000 pasos. Al pasar a 15.000 sube de 71 a 102 aciertos de 120 en desarrollo. El panel no permite escoger un paso de Melee. | 13-dic 16:43 | 11.ª · 09:26:47 UTC |
| Sensibilidad a la muestra de entrenamiento | cerrado · En el primer banco la referencia a 4.000 pasos cumple las tres estimaciones puntuales en B y falla en A. El límite inferior del empujador en B tampoco alcanza 0,99. Una pasada de 251 lotes no cumple. | 13-dic 16:19 | 11.ª · 09:26:47 UTC |
| Oclusión y error de lectura | cerrado · En A, 74 de 101 y 72 de 96 errores grandes coinciden con menos de un cuarto de señal. Ambos límites inferiores superan el 50 %. El segundo banco reproduce la asociación. | 13-dic 17:06 | 11.ª · 09:26:47 UTC |
| Desplazamiento de la pieza | cerrado · Al apartar la pieza en la imagen, el error medio de las lecturas directas malas de A baja 149,29 y 158,35 unidades. Cumple en ambos bancos. El contraste está condicionado al error inicial. | 13-dic 17:06 | 11.ª · 09:26:47 UTC |
| Umbral de contraste en la lectura | parcial · Al retirar votos de contraste débil, los errores directos graves de A pasan de 102 y 96 a uno por banco. Es un diagnóstico exploratorio sin medida de control. | 13-dic 17:06 | 11.ª · 09:26:47 UTC |
| Réplica de las máscaras en B, C y D | pendiente · Interrupción de la descarga tras 37 de 78 capturas. No hay decisión de la réplica. Se ha definido una repetición íntegra en un único dispositivo. | 14-dic 08:51 | 11.ª · 09:26:47 UTC |
| Réplica de la inicialización neutra | cerrado · Se cumplen los cuatro requisitos en 48 parejas, con +25,94 pp a T50 [17,03, 35,16], 46/48 asignaciones útiles frente a 29/48 y cero aciertos con meta oculta. | 13-dic 17:45 | 11.ª · 09:26:47 UTC |
| Rotación densa | cerrado · Las dos variantes principales obtienen 70/120 frente a 79/120 y no cumplen. Imponer leyes de giro a pares del código denso no mejora las decisiones. | 13-dic 13:58 | 11.ª · 09:26:47 UTC |
| Lectura física de la rotación densa | cerrado · Las 36 redes tienen R² de orientación negativo. Combinada logra el mejor R² futuro (0,8902) y el peor control (27/120), separando predictibilidad interna y utilidad. | 13-dic 16:08 | 11.ª · 09:26:47 UTC |
| Compatibilidad de las dos lecturas del plan | pendiente · Se fijaron los doce cruces de primera y segunda decisión por episodio y red manteniendo el prefijo físico. Aún no se conoce su efecto sobre la segunda decisión. | 14-dic 09:01 | 11.ª · 09:26:47 UTC |
| Lectura geométrica y errores extremos | cerrado · En A la sonda rígida baja la mediana de 1,68 a 1,07, pero el R² del empujador cae en ambos bancos. El peor 1 % explica el 85,75 % y el 88,27 % del error cuadrático de la MLP. Se mantienen los diagnósticos por distribución. | 13-dic 16:44 | 11.ª · 09:26:47 UTC |
| Tramos con dirección aprendida | cerrado · La condición principal sube de 99 a 110/120, +9,17 pp [1,59, 17,09], pero gana once casos y exigía doce. El predictor por tramos no supera su regla de transferencia. | 13-dic 16:39 | 11.ª · 09:26:47 UTC |
| Umbral en el gimnasio conocido | cerrado · En A se cumplen los cinco requisitos y T50 mejora 2,47 pp [0,98, 3,97]. El efecto es pequeño o nulo con B y 4.121 vídeos. | 13-dic 17:57 | 11.ª · 09:26:47 UTC |
| Dirección de la corrección visual | cerrado · La corrección conjunta supera los controles inverso y lateral. Falla la comparación con el original al exigir límite inferior positivo en el banco principal. | 14-dic 09:11 | 11.ª · 09:26:47 UTC |
| Papel de la meta y el estado actual | cerrado · Corregir solo la meta ayuda a 25 acciones y perjudica a 50. Falla la ventaja terminal y aparece una interacción positiva con corregir el estado. | 14-dic 09:11 | 11.ª · 09:26:47 UTC |
| Visibilidad y utilidad física | cerrado · La corrección elimina 42 errores extremos con señal débil sin recuperar aciertos a 50. Las ganancias netas proceden de escenas visibles. | 13-dic 17:48 | 11.ª · 09:26:47 UTC |
| Compatibilidad de las dos lecturas del plan | parcial · Tras corregir solo la meta al principio, corregir estado y meta en la segunda decisión recupera 64 casos y pierde 9 frente a mantener la primera regla. Esta predicción se cumple en el quinto banco. Se rechaza la afirmación temporal conjunta y falta comprobar el signo en el segundo banco. | 14-dic 10:12 | 12.ª · 11:09:01 UTC |
| Portabilidad del filtro Recorte | cerrado · Las 1.200 salidas exportadas coinciden en la máquina de origen. En Windows hay cuatro redondeos distintos de 2.764.800 y ningún cambio de lado respecto al umbral. Esta comprobación técnica no mide control. | 14-dic 09:46 | 12.ª · 11:09:01 UTC |
| Coste de comprimir la segunda fase | pendiente · Se fija la comparación de latencias para siete condiciones, tres semillas y doce pilotos con un hilo y orden intercalado. Los tiempos se separan de la selección de anchura y del consumo energético. | 14-dic 10:44 | 12.ª · 11:09:01 UTC |
| Efecto de la luz en la segunda decisión | pendiente · Se han registrado dieciséis cruces de observación y meta sobre episodios ya conocidos. Está pendiente atribuir la pérdida de 58 aciertos al primer o al segundo tramo y separar el efecto de la meta. | 14-dic 10:02 | 12.ª · 11:09:01 UTC |
| Dos fases con 185 demostraciones | pendiente · La prueba de la cámara corregida y la dinámica de 9.162 parámetros exigirá superar los criterios de lectura, recuperación, tamaño y control en 1.024 tareas. Aún no hay veredicto. | 14-dic 10:14 | 12.ª · 11:09:01 UTC |
| Recuperación ante bandas de luz | cerrado · Recorte gana 51,37 pp frente a Amplia con banda, pero el límite en empuje es −6,51 pp frente a blanco y falla la regla conjunta. | 14-dic 10:01 | 12.ª · 11:09:01 UTC |
| Transferencia a un borde curvo | cerrado · Recorte gana 69,92 pp frente a Amplia con curva. Frente a blanco fallan los límites inferiores de conservación del total (−5,86 pp) y en empuje (−10,68 pp). | 14-dic 10:01 | 12.ª · 11:09:01 UTC |
| Coste de corregir una imagen limpia | parcial · En un resultado preliminar de B12, con fondo blanco la corrección fija da 400 aciertos de 512 frente a 421 sin filtro. Es un resultado parcial en una muestra conocida. | 14-dic 10:51 | 12.ª · 11:09:01 UTC |
| Corrección selectiva de la observación | pendiente · Se fija una prueba con 512 inicios nuevos y 1.024 fotos comunes. El control principal se realizará con v12 y el contraste del actor será secundario. Pendientes los efectos de la selección. | 14-dic 10:51 | 12.ª · 11:09:01 UTC |
| Sensibilidad a la referencia de entrenamiento | parcial · En desarrollo, el selector exacto activa el filtro en el 100 % de las fotos blancas del octavo banco. Se conserva la prueba principal. El margen tolerante añadido después del diagnóstico solo podrá contrastarse como secundario en el nuevo banco. | 14-dic 10:54 | 12.ª · 11:09:01 UTC |
| Transferencia de Recorte a otros controladores | pendiente · Se ha fijado una evaluación separada del actor y de B12 con 512 inicios conocidos, tres iluminaciones alteradas y controles de meta permutada. No se conoce todavía la respuesta de esos dos consumidores. | 14-dic 09:43 | 12.ª · 11:09:01 UTC |

Lectura de conjunto [I]. (1) Lo leído **refuerza** tres decisiones del plan: mantener una referencia estructurada fuerte (`S`, `S-geo`), comprobar la utilidad de la representación mediante intervenciones físicas (SIM-BANK-v2) y evaluar conjuntamente predictor y consumidor (cruce de cachés, F3b, M-EXP). (2) **Precisa** dos cosas: un banco cruzado resuelto puede apoyarse en una convención frágil (tonos), por lo que en Melee se exige estabilidad frente a puerto, perspectiva, escenario y codificación de mandos; y la compresión deja de descartarse de forma categórica **después de la convergencia** en un código estructurado, aunque sigue fuera del camino principal. (3) **No abre nada**: ninguna receta de PÚBLICAS cumple su criterio; el actor en imaginación sigue sin confirmación prospectiva y con el intercambio de encoder fallido; el ajuste con élites no supera su regla. `P` se sigue entrenando sobre SIM real, sin imaginación libre ni MPC. (4) Sigue sin existir en Push-T un resultado en el que una representación aprendida de extremo a extremo, sin estructura dada, distinga consecuencias de contacto cruzado: para T2 ([00](00_INDICE.md) §6.4), `L2-Z` parte con un *prior* desfavorable y el contraste con más probabilidad de sostener la parte latente de la tesis es `H − S`, cuya atribución específica al objetivo JEPA exige además `H-RND` (en juego solo si H2b se firma) y `H-SUP` (offline).
