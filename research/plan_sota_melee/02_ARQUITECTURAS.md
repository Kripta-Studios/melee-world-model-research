# 02 · Arquitecturas: variantes, hipótesis falsables y criterios de descarte

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y **canon** (nombres de brazos, demoras, hipótesis, fases) como en [00_INDICE](00_INDICE.md) §2 y §6, con los valores únicos de [00](00_INDICE.md) §6.8; si este documento y el canon discrepan, manda el canon. Las lecciones de Push-T que motivan varias decisiones están en [11](11_LECCIONES_JEPA_PUSHT.md). Los costes de GPU son estimaciones [P]; la única medida [H] es W1-L (2.326.468 parámetros, 4.883 pasos, lote 1024, 512 partidas) en 0,67 h de RTX 5070 Ti (`W/deliverables/runpod_w1_pair/README.md`). **Todo presupuesto se remide en los primeros 200 pasos de cada receta.**

## 0. Reglas de decisión que gobiernan todo el documento

1. **Ninguna métrica offline selecciona por sí sola** [H→P]. En Push-T, subir el R² latente a 32 pasos de 0,859 a 0,887 bajó el control de 82/120 a 64/120 (`J4/VARIANTES.md`), y un banco natural al 83,17 % convivió con un banco cruzado al 49,84 % (`JC/GEOMETRIA_CONTACTO.md`). R² latente, error de reconstrucción, rango efectivo, varianza global, NLL de imitación y recuperación inversa de acciones **diagnostican**; no promocionan ni descartan.
2. **Prioridad de decisión** [P]: (1) fiabilidad operativa y causalidad; (2) capacidad de distinguir consecuencias de acciones (SIM-BANK-v2, [03](03_DATOS.md)); (3) concordancia del presente con las decisiones de Faynt (cruce de cachés, §8); (4) juego cerrado contra el panel de desarrollo; (5) generalización con pesos congelados.
3. **Una intervención por brazo**: no se cambian a la vez regularizador, objetivo, arquitectura y tamaño.
4. **Descartar exige un límite superior**, no un «IC que incluye cero»: una variante se abandona cuando el límite superior del IC95 de su ventaja queda por debajo del efecto mínimo de interés (+5 pp de score en juego; el umbral offline declarado en cada fila). Lo demás es «inconcluso» y se decide por coste.
5. Las pruebas confirmatorias conservan los brazos científicos **con independencia** de cuál resulte mejor bot ([00](00_INDICE.md) §6.4, [05](05_EXPERIMENTOS.md) F6).

## 1. Mapa de brazos

Un brazo de juego = **representación** × **dinámica** × **modelo del rival** × **consumidor**. Clases e inventario de información: [00](00_INDICE.md) §6.1.

| Brazo | Representación | Dinámica | Rival | Consumidor | Pregunta que contesta |
|---|---|---|---|---|---|
| `A0` | — | — | — | Faynt congelado, D = 0, `own=1` | **referencia D0** (no es techo: un agente adaptado puede superarla) |
| `A` | — | — | — | Faynt congelado, D, `own=1` | control |
| `E-full` / `E-matched` | — | verdad | verdad | Faynt congelado | oráculos privilegiados: cuánto vale el presente verdadero ([04](04_IMPLEMENTACION.md)) |
| `Ea` | — | verdad + adaptador | verdad | Faynt congelado | coste del adaptador común |
| `Es` | — | simulador sombra | mandos reales | — | prueba técnica de la física del arnés |
| `Xp` / `Xq` / `Xz` | — | simulador exacto | persistente / q / neutro | Faynt congelado | **diagnóstico SIM con información ampliada**; no compite con brazos causales |
| `S` | REP-S | DYN-G1 | Q-P | Faynt congelado | ¿basta una dinámica estructurada sin JEPA? (**T1**) |
| `S-geo` | REP-S + rasgos geométricos (§5) | DYN-G1 | Q-P | Faynt congelado | ¿aporta la estructura geométrica explícita? |
| `L0` | W1-L publicado | DYN-B4 | desconocido | Faynt congelado | control histórico: lo publicado, sin tocar |
| `L2-Z` | REP-Z (código aprendido **puro**: la recurrencia se inicia con `decode(z_F)`, §6.1) | DYN-G1 | Q-P | Faynt congelado | ¿puede un estado aprendido **sustituir** al estructurado? (H2z) |
| `H` | REP-S ⊕ residuo JEPA | DYN-G1 | Q-P | Faynt congelado | ¿**añade** algo el latente aprendido? (H2) |
| `H-RND` | REP-S ⊕ residuo aleatorio congelado | DYN-G1 | Q-P | Faynt congelado | ¿la ganancia de `H` es del objetivo JEPA o de tener más rasgos? (H2b) |
| `H-SUP` | REP-S ⊕ residuo supervisado (sin objetivo JEPA) | DYN-G1 | Q-P | Faynt congelado | ¿aporta el objetivo predictivo algo que no dé la supervisión? |
| `C0`, `CD<d>`, `CM`, `CQ-pad`, `CQ-full`, `CDAG`, `CQ-full-DAG` | — | — | — | Faynt **ajustado** | políticas directas: adversario de T3 (§9) |
| `C18` | — | — | — | Faynt ajustado a D = 18 | pista especializada, fuera de los contrastes de generalización |
| `P` | la de `S`/`H`/`L2-Z` | ídem | ídem | Faynt **ajustado** sobre presentes predichos | consumidor adaptado (§8) |
| `R` | — | — | — | PPO a D | RL (§10) |
| `N2` | — | — | — | capa neutral2 | se desarrolla para Fox D = 0; solo dos diagnósticos con demora, F0b y F5-N2 (§11) |

Los tres contrastes de representación son preguntas distintas y se informan por separado: `H − S` (valor incremental), `H − H-RND` y `H − H-SUP` (especificidad del objetivo JEPA), `L2-Z − S` (sustitución). La versión R1 obligaba a una conexión residual estructurada en todo brazo latente y con ello convertía todos los latentes en híbridos; queda retirada: `L2-Z` **no** recibe el estado estructurado, **tampoco** en la inicialización de la recurrencia ni en las vías de copia (§6.1; test T-MODEL-15). En las filas de resultados se guarda siempre el nombre científico del brazo; la conversión a la spec `arm=` es la tabla única de [04](04_IMPLEMENTACION.md) §3.3.

## 2. Contrato de información

Al decidir tras observar `F` con demora `D`, un brazo **causal** puede usar solo:

```text
I_F = ( s_{≤F},  Q_F = (a_{F-D},…,a_{F-1}) = (u_{F+1},…,u_{F+D}),  mandos propios anteriores,  D,  máscaras )
```

- `s_{≤F}` incluye el mando del rival **hasta F** (régimen `I_full`; el bench entrega el `GameState` con el mando del rival [H], `W/research/landscape_2611/leaderboard.md` §1).
- Prohibido: cualquier dato del rival o del estado posterior a `F`. Tampoco entran en la **entrada numérica** de ningún modelo `lane`, semilla del simulador ni identificadores de partida (el arnés sí los usa para enrutar).
- Tres interfaces independientes ([04](04_IMPLEMENTACION.md)): `CausalArm.present(ctx)`, `OracleArm.present(ctx, truth)` y `Observer.observe(decision, truth)`. La telemetría corre después de congelar la decisión y no comparte tensores mutables, generadores, cachés ni referencias al entorno con la política.
- **Simetría de información con las políticas directas** [P]. Faynt no tiene entrada para la cola pendiente y no lee velocidades, hitlag, hitstun ni `action_frame` (§3); la dinámica sí recibe todo eso en `hist_rows`. Por eso `CQ-pad` (cola añadida al último oculto de Faynt) **no** iguala la información del WM; el control que sí la iguala es `CQ-full` (§9), con el test T-CQ-01 ([07](07_TESTS.md)) comprobando que recibe exactamente los mismos campos causales y máscaras. T3 exige ganar al mejor control directo **con información equivalente**.

## 3. Lo que Faynt lee y lo que hay que reconstruir

[H] (`W/ruta_sota/03_PREDICTOR_DEL_PRESENTE.md`, `E1/adapter_faynt.py:327-351`): por jugador `percent, facing, x, y, action, invulnerable, character, jumps_left, shield_strength, on_ground` (diez campos escalares) y su `controller`; además `nana`, `stage`, `randall`, `fod_platforms` y 15 ranuras de ítems `(exists, type, state, x, y)`. **No lee** velocidades, hitstun, hitlag ni `action_frame`.

| Campo por jugador | Tratamiento en el presente reconstruido |
|---|---|
| `x, y, percent, shield_strength` | **predichos** (continuos) |
| `action` | **predicho** (categórico: 179 clases de train + OTHER; campo crítico) |
| `facing, on_ground, jumps_left, invulnerable` | **predichos** (discretos) |
| `character` | **copiado**: conocido y constante |
| `stocks`, `nana` | copiados de `s_F`; una **probabilidad predicha** de pérdida de stock dentro de la cola superior a 0,5 dispara el *fallback* (§7.2). Nunca se consulta la pérdida verdadera futura |
| `p0.controller` | **exacto**: último mando elegido, reconstruido con el códec de Faynt (§7.1) |
| `p1.controller` | hipótesis del rival en el paso D (§6) |
| velocidades, `action_frame`, hitlag, hitstun | no los consume Faynt; son **estado necesario para desplegar** la dinámica y se predicen como auxiliares |
| `stage` | copiado; `randall` recalculado en `F+D`; `fod_platforms` de `s_F` |
| ítems | I1 persistencia balística; requiere el estado causal del asignador ([04](04_IMPLEMENTACION.md)) |

## 4. Representaciones

Fila de estado [H]: `[2 jugadores, NC = 33]` (12 continuos, acción, facing, airborne, saltos, stocks, hurtbox, 14 de mando, hitstun_flag); con proyectiles anexados, **NC61** = 33 + 4 ranuras × 7 campos (`E1/e1common.py:196-208`). `Feat` produce 62 dimensiones por jugador (30 de estado + embedding de acción de 32) y no incluye el mando (`E1/models.py:83-99`).

**Hechos del código existente que obligan a implementar interfaces nuevas** [H] (`E1/models.py:169-224`):

- `Prereg16Encoder` fija `hist = 16`, `k = 4`; `encode_frames` devuelve `[B,16,d]` y `forward` selecciona extremos de bloque: **no entrega directamente una Z final por frame**.
- `tpos` es una posición **absoluta** aprendida dentro de la ventana: al deslizar la ventana cambian todas las posiciones, así que una caché incremental no equivale sin más a recodificar ([04](04_IMPLEMENTACION.md) §8).
- Exige entrada NC61 (cuatro ranuras de proyectil anexadas).
- El proyector usa `BatchNorm1d` sobre posiciones agrupadas (`models.py:145,189`): mezcla estadísticas de origen y de objetivos futuros del mismo lote.
- `Feat.emb` es un `nn.Embedding` **aprendido** de 32 dimensiones (`models.py:91`): `Feat` no es una representación «fija».

Decisiones [P]:

| Punto | Decisión |
|---|---|
| Interfaz | `encode_last(win61, history_mask, stage) -> z_f [B, rep_dim]` (**único orden de argumentos**): una Z por frame, la del último frame de su ventana causal de 16. `encode_targets(...)` codifica cada objetivo con **su propia** ventana causal terminada en él; nunca entra una fila posterior al objetivo |
| Normalización | **LayerNorm** en el proyector nuevo. BatchNorm queda solo en `L0` (publicado). Tests T-LEAK-06/07: las entradas no cambian al modificar etiquetas futuras; la normalización del origen no depende de los objetivos del lote |
| Embedding de acción | **REP-S** (y la vía estructurada de `H*`): `Feat.emb` se **sustituye por categorías explícitas** (one-hot de 180 → proyección lineal entrenada con la dinámica, declarada y contada como parámetro de la dinámica). **REP-Z**: el embedding se entrena con el encoder (es parte del código aprendido). **H-RND**: embedding e inicialización congelados |
| `latent_dim` y `rep_dim` | `latent_dim` mide **exclusivamente el residuo aprendido**: `S` = 0, `H*` = 64, `L2-Z` = 128. `rep_dim` mide la representación completa que entra en la dinámica (campos estructurados más residuo en `H*`) y se lee del checkpoint; la interfaz de [04](04_IMPLEMENTACION.md) §4 no fija ninguna de las dos |
| Historia corta | `history_mask` para ventanas incompletas (inicio de partida, reaparición) |

### 4.1 Variantes

| ID | Qué es | Hipótesis falsable | Diagnóstico offline (no decide solo) |
|---|---|---|---|
| **REP-S** | sin encoder aprendido: campos estructurados + proyección entrenada con la dinámica (pérdidas supervisadas) | «no hace falta JEPA» | — (es el control) |
| **REP-RND** | encoder de un frame con pesos aleatorios congelados | control de las sondas. El 96,78 % [H] es de la arquitectura anterior: **se remide** para cada arquitectura nueva | — |
| **REP-L0** | W1-L publicado (bloque de 4 frames, SIGReg λ = 0,09; `enc_kind=prereg`: **`BlockEncoder` NC33**, sin sidecar de proyectiles; copia local con sha256 `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491`, [04](04_IMPLEMENTACION.md) §7) | «lo ya entrenado basta» | va a F3b como prueba literal aunque falle las sondas, con su encoder, su dinámica AR y su decodificador sin modificar. No se usa como inicialización: afinar desde W1-L empeora en las seis combinaciones ([00](00_INDICE.md) §7.3) |
| **REP-Z/INV** (base) | encoder de un frame + objetivo predictivo + VICReg + **cabeza inversa de un frame** (§4.2) | «la pérdida de variables rápidas es selectiva y la inversa la evita» (Push-T: 0/120 → 82/120; error del empujador 63,03 → 9,77 px con rango casi igual) | sondas de animación, fase, facing, hitlag frente a REP-RND |
| **REP-Z/noINV** | lo mismo sin inversa | control negativo de la anterior | ídem |
| **REP-Z/INVperm** | inversa con etiquetas permutadas, misma arquitectura, coste y número de actualizaciones | control de que el efecto es de la señal y no del gradiente extra | ídem |
| **REP-Z/SIG** | base con SIGReg en lugar de VICReg | control del regularizador (en Push-T ambos pierden el empujador sin inversa: 50,24 y 63,03 px) | ídem |
| **REP-Z/REC** | base + decodificador de campos **sin `detach`** con peso `λ_rec = 1` | «obligar a reconstruir conserva los campos» — es una **hipótesis**: la conservación depende de la optimización, no está garantizada por construcción | ídem |
| **REP-Z/SG**, **REP-Z/EMA**, **REP-Z/SVReg** | *stop-gradient* en los objetivos / encoder objetivo EMA (τ = 0,996) / la receta que seleccione PÚBLICAS, **cada uno en su brazo**, sin cambiar el regularizador | «el anticolapso por arquitectura basta» | **condicionadas a PÚBLICAS** ([11](11_LECCIONES_JEPA_PUSHT.md) §5): las 12 configuraciones SG/EMA/SVReg cribadas en Push-T dieron ≤ 2/40; estado **parcial** al 13-dic: SG descartado (0/80), EMA incumple en su primera semilla (0/40), SVReg y Slow pendientes. No están en la matriz F1; se entrena como mucho **un** brazo adicional, y solo si el veredicto completo a 15.000 pasos es favorable |
| **REP-H** | residuo de 64 d con la receta de REP-Z/INV, concatenado al estado estructurado | «el residuo añade lo que no está en la fila» | `H − S` en banco y juego |
| **REP-H-RND** | residuo aleatorio congelado de 64 d | control de H | — |
| **REP-H-SUP** | residuo de 64 d entrenado solo con pérdidas supervisadas de campos y eventos (sin objetivo JEPA ni regularizador) | control de H | — |

Correspondencia con las configs de la **matriz F1** (`configs/enc_*.json`, [05](05_EXPERIMENTOS.md) F1-3): REP-Z/INV = `inv`; REP-Z/noINV = `noinv`; REP-Z/INVperm = `invperm`; REP-Z/SIG = `sig`; REP-Z/REC = `rec`; REP-RND = `rnd128`; REP-H = `inv64`; REP-H-RND = `rnd64`; REP-H-SUP = `sup64`; y `inv_k4` (`inv` con objetivo a bloque de 4, la intervención de M-PERM-obs).

Reglas comunes [P]: mismos datos (las 512 partidas train de R-PAR para el cribado, **evaluación sobre `V_a`-128**; corpus completo solo para finalistas, [03](03_DATOS.md)), misma inicialización por semilla, mismos pasos y lote, sin búsqueda de hiperparámetros fuera de la lista. Los valores iniciales (AdamW, lr 1e-3) y el resto del presupuesto se escriben en cada JSON y un piloto de 200 pasos los congela **una sola vez** antes del entrenamiento comparativo. Semillas 0, 1 y 2 para `inv`, `noinv` e `invperm`; semilla 0 para los demás controles; **no se elige una semilla por su puntuación**. El gimnasio de cinco ejes se mide en los pasos 0, 500, 1.000, 2.000, 4.000 y final ([11](11_LECCIONES_JEPA_PUSHT.md) §3).

### 4.2 Cabeza inversa de un frame

```text
entrada:  (z_f, z_{f+1})                    # gradiente por ambas ramas
salida:   û_{f+1} por jugador: 8 bits + celda de stick (top-K + OTHER) + celda de C-stick
pérdida:  por jugador p,  outs_p = heads(x_p);  hi = índice de horizonte (0 aquí)
          L_inv = media_p CtrlHeads.loss(outs_p, hi, bits_p, st_p, cs_p)      # firma real: E1/models.py:415
```

- Las cabezas de mando (`CtrlHeads`, compartidas con q) predicen **ocho bits y dos sticks**. Los gatillos analógicos se copian del mando anterior y **no tienen término de pérdida** (`E1/models.py:444-477` [H]); se documenta la pérdida de resolución.
- Alineación [H]: el mando de la fila `f+1` es el que actuó para producirla (salto → KneeBend en k = 0 en el análisis condicionado de `W/evidence/E0/E0_DATA_REPORT.md`).
- **Enmascarado**: el encoder no recibe las columnas 18–31 (mando) ni derivados; lo fija T-LEAK-03. La cabeza se desecha en despliegue.
- Activa desde el paso 0 («siempre» 82/120; «solo los últimos 1.000» 2/120; activarla tras 1.000 pasos aún rescata 68/120: la pérdida temprana es **reversible** en ese montaje, `J4/TIEMPO.md` [H]).
- **Contrapartida conocida** [H]: en Push-T la inversa mejora lo que el agente controla y empeora la otra entidad (pieza 6,47 → 10,35 px con VICReg). En Melee el análogo es el **rival**: se vigila expresamente la sonda de animación y fase del rival al añadir la inversa.
- Solo **un frame**. La inversa de cuatro acciones lee el orden (R² residual 0,2283) pero no mejora el control (81 frente a 82/120) ni la predicción directa (48,31 %): queda como extensión aplazada, igual que dar más peso al último horizonte (64/120).

### 4.3 Receta de pérdidas (fijada antes de entrenar)

```text
L = L_estado + λ_z·L_z + λ_e·L_eventos + λ_inv·L_inv + λ_reg·L_reg (+ λ_rec·L_rec en REC)
```

| Componente | Especificación inicial |
|---|---|
| Animación | CE ponderada por cambio (`1 + 3·[cambia]`), con el control de persistencia explícito |
| Discretos | CE media por campo y jugador |
| Continuos | residuo normalizado, two-hot de 41 bins symlog fijados en train, máscara de jugador muerto |
| Eventos | BCE por evento, horizonte y jugador, con máscaras documentadas. `StateHeads` dispone de **tres** eventos (cambio de animación, inicio de hitstun, pérdida de stock; `E1/models.py:37,317` [H]); el cuarto, **primer contacto**, es una cabeza propia que se añade y se cuenta aparte |
| Latente | MSE de códigos normalizados; objetivo desacoplado según variante |
| Inversa | §4.2 |
| Regularización | VICReg (varianza 1, covarianza 0,04) o SIGReg (0,09), en brazos separados |

Pesos **unitarios** de partida. Antes de congelarlos, un piloto de 200 pasos mide la norma de gradiente de cada término sobre el tronco compartido; si alguno difiere en más de 10× de la mediana se reescala **una vez**, se anota y ya no se toca. No se barren.

### 4.4 Cuándo se elige la representación

No en F1. F1 produce sondas y gimnasio (diagnóstico). El candidato **`W-cand`** entre `{H, L2-Z}` se elige con la regla determinista de [00](00_INDICE.md) §6.1 y se registra por sha en T-F2-09a, **antes de STOP-B y de leer `V_b`**, tras entrenar la dinámica pequeña sobre cada representación y evaluar SIM-BANK-v2 y el cruce de cachés (F2); **`W* = W-cand`** en STOP-C (cambiar de candidato exige jugar antes sus cuatro celdas de F3b, siempre antes de STOP-5). `S`, `H`, `L2-Z` y `L0` van a juego en todo caso; las sondas no eliminan a ninguno.

## 5. Estructura geométrica (`S-geo` y vía estructurada de `H`)

Motivo [H]: en Push-T, dar a la transición una representación con estructura explícita llevó el control de 82/120 a 111/120, el gimnasio externo de 198/384 a 338/384 y el banco cruzado de 49,84 % a 86,90 % (`JC/ARMONICOS.md`, `JC/GIMNASIO.md`, `JC/GEOMETRIA_CONTACTO.md`). El factorial de ejes separó **qué** ayuda: posición relativa **+11,88 pp** [4,17, 19,79] y ejes locales **+18,96 pp** [5,83, 31,25] cumplen; imponer la rotación exacta **−0,63 pp** [−5,21, 3,75] no.

Traducción a Melee [P]:

| Factor de Push-T | Análogo en Melee | Estado |
|---|---|---|
| T · posición relativa | rasgos relativos añadidos (no sustituyen a los absolutos): `Δx, Δy` y velocidad relativa rival−propio, distancia horizontal y vertical, distancia a cada borde, altura sobre el suelo y sobre la plataforma más cercana, distancia a la zona de recuperación | ablación `geo-T` |
| R · ejes locales | **marco canónico por reflexión**: se refleja `x → −x` (posiciones, velocidades, eje X de los sticks, *facing*) para que el jugador propio mire siempre a la derecha, y se deshace en la salida. Es una simetría real de la física en escenarios simétricos | ablación `geo-R`, en dos formas: (a) canonicalización, (b) aumento de datos por reflexión |
| A · restricción exacta | integradores físicos codificados a mano | **no se hace**: el factor no cumplió; la dinámica predice incrementos libres |
| invariancia rotacional | — | **no se traslada**: gravedad, bordes, plataformas y *facing* rompen la simetría |

Cautelas de `geo-R` [I]: Randall (Yoshi's Story) y cualquier elemento con fase temporal no simétrica se reflejan con su posición, no se suponen simétricos; las transformaciones de Pokémon Stadium no son simétricas; T-GEO-01a (sintético) comprueba la involución del marco canónico y T-GEO-01b ([07](07_TESTS.md)) comprueba en SIM que reflejar estado y mandos produce el reflejo del estado siguiente, escenario por escenario; `geo-R` se desactiva donde T-GEO-01b falle.

Variables del estado estructurado (todas causales): coordenadas absolutas de ambos, los rasgos relativos anteriores, *facing*, animación y fase (`action_frame`), indicadores de hitlag, hitstun, invulnerabilidad, salto y escudo, proyectiles observados, identificador de escenario y geometría conocida. La dinámica usa incrementos de estado y cabezas específicas para los cambios discretos. **Matriz F2-1** (10 entrenamientos, [05](05_EXPERIMENTOS.md)): las cuatro geometrías `S` / `S+geo-T` / `S+geo-R` / `S-geo` (ambos) en `dense12` con semilla 0; después, `sparse` con semilla 0 y `dense12` con semillas 1 y 2 para `S` y para la **geometría principal** (por defecto `S-geo` donde T-GEO-01b pasa). `H` hereda la geometría principal.

## 6. Dinámica

Convención ([00](00_INDICE.md) §5.1): el paso `i = 1…D` produce el estado en `F+i` usando `u^self_{F+i}` (exacto: es `Q_F[i]`) y una hipótesis `û^opp_{F+i}`.

| ID | Qué es | Hipótesis | Descartar si |
|---|---|---|---|
| **DYN-G1** (principal) | GRU de un frame, compartida entre horizontes (§6.1) | «una transición recurrente compartida extrapola» (GRU-128 sobre estado estructurado superó a la persistencia a D = 18 entrenando hasta 12 [H]) | límite superior del IC de su ventaja sobre persistencia en animación < +1 pp a D ≤ 12 |
| **DYN-R1** | transición residual markoviana `x_i = x_{i−1} + f([x_{i−1}, u^self, û^opp])`, última capa a cero | «no hace falta memoria» | ídem frente a DYN-G1 con margen 2 pp |
| **DYN-B4** | `ARPredictor` de W1-L sobre bloques de 4 (`E1/models.py:673,704-722`) | lo publicado (brazo `L0`) | no se descarta. `L0` utiliza **sin modificaciones** el `BlockEncoder` NC33, la dinámica AR y el decodificador del checkpoint W1-L s1; la GRU común se aplica solo a los brazos nuevos. Para D no múltiplo de 4 alinea el ancla en `F − r`, con `r = (−D) mod 4`, incorpora los mandos observados hasta F y únicamente las hipótesis autorizadas hasta `F+D`: con historia de 16 hacen falta hasta **19 frames observados**, así que solo el búfer de `L0` es de `16 + r`. Requiere `tacts` históricos y futuros alineados (`nb + n_future − 1` bloques) |
| **DYN-DIR** | predictor directo no composicional con **D como entrada continua** (`D/18` + rasgos de Fourier) y una función compartida entre horizontes | control: «para extrapolar hace falta composición» | es control. Una cabeza o embedding **por horizonte** sin entrenar no sería un control válido de extrapolación (parámetros arbitrarios): por eso se condiciona de forma continua |

`DYN-G1-c` (predictor 10× menor) **sale del camino principal**: en Push-T, sustituir el predictor denso por uno de ancho 52 dio 18/120 frente a 82/120 (−53,33 pp), y aun con estructura geométrica la reducción costó −13,33 pp (`J4/COMPRESION.md`, `JC/ARMONICOS.md`). Se reabre solo si (a) hay un WM que funcione en juego, (b) la latencia medida lo exige y (c) el veredicto de «capacidad» lo apoya ([11](11_LECCIONES_JEPA_PUSHT.md) §5). Antes se reducen pasos redundantes, conversiones y transferencias a CPU.

### 6.1 Recurrencia exacta de DYN-G1

```text
x_0  = init(rep(s_{≤F}))                         # S: campos de s_F + historia; H: [campos, r_F]; L2-Z: solo z_F
ŷ_0  = campos de s_F (S, H)   |   decode(z_F) (L2-Z)
h_0  = MLP_init(x_0)
para i = 1…D:
    in_i = [ ctrl_feat(u^self_{F+i}),  ctrl_feat(û^opp_{F+i}),  vis_opp_i,  emb(ŷ_{i-1}) ]
    h_i  = GRU(h_{i-1}, in_i)
    ŷ_i  = cabezas(h_i)                           # animación, discretos, continuos, eventos (+ ẑ_i si hay latente)
```

- `emb(ŷ_{i−1})` es la **realimentación del estado predicho en el paso anterior** (animación y discretos por argmax, continuos por media): la GRU no recibe solo controles.
- **Inicialización de `ŷ_0`**: `S` y `H` inicializan `ŷ_0` desde el estado estructurado autorizado. **`L2-Z` inicializa `ŷ_0` exclusivamente mediante `decode(z_F)`.** En `L2-Z` la realimentación, las copias discretas y los residuos continuos solo pueden depender de estados previamente decodificados o predichos. El adaptador común puede usar los campos de su lista blanca **después** de la predicción. Ningún valor estructurado observado se introduce directamente en la transición latente (T-MODEL-15).
- **Despliegue en entrenamiento**: la comparación principal `dense12`/`sparse` utiliza despliegue autorregresivo **predicho** en ambas condiciones (sin *teacher forcing*). Los residuos y los pesos de cambio se calculan respecto al estado **desplegado** anterior. El **muestreo programado** (`ŷ_{i−1}` verdadero con probabilidad `1 − p`, con `p` creciendo de 0 a 0,5) queda como **ablación separada**, fuera de esa comparación.
- `vis_opp_i` = 1 si el mando del rival del paso es conocido (entrenamiento con oráculo), 0 si es hipótesis.
- **Vía de copia** en animación y discretos: `logit += α·onehot(valor anterior)` con `α` **inicializado a 5,0**, residuo continuo inicial cero y desempate determinista a favor del valor anterior, para que el modelo recién creado copie. Logits nulos no garantizan copia (T-MODEL-02). En `L2-Z` el «valor anterior» es siempre el decodificado o predicho.
- Las cabezas de campos se entrenan sobre el estado **desplegado**, no solo sobre el verdadero.

### 6.2 Parámetros: se cuentan construyendo el modelo

La cifra de 135–140 k de R1 correspondía a una prueba pequeña de animación. Con 180 categorías, cuatro eventos (los tres de `StateHeads` más la cabeza propia de primer contacto) y two-hot de 41 bins, las salidas por paso son `2·(180 + 22 + 12·41 + 4) = 1.396`; solo la proyección 128 → 1.396 cuesta **180.084** parámetros y la GRU (entrada 30, estado 128) **61.440**: más de **241 k** antes de contar inicializador, realimentación, encoder y cabeza latente. Norma [P]: `$PY -m dwm.models.count --config <cfg>` imprime los parámetros por módulo (entrenables y congelados) y esa salida es la que entra en `budget.json`. La igualdad entre brazos se exige en **dinámica + cabezas** (±10 %); encoder y preentrenamiento se registran aparte ([00](00_INDICE.md) §6.1).

### 6.3 Horizontes supervisados

| Protocolo | Pasos con pérdida directa | Afirmación que sostiene |
|---|---|---|
| `dense12` (**principal**) | 1…12 | extrapolación por encima de 12 (D = 18) |
| `sparse` (ablación) | 1, 2, 4, 6, 12 | interpolación de la dinámica a objetivos omitidos (3, 8) |
| `specialist18` | incluye 18 | solo pista `C18` |

Mismos datos, arquitectura y presupuesto, y **despliegue predicho en ambas condiciones** (§6.1). En `sparse` se anulan **todas** las pérdidas directas de los pasos omitidos, incluidas las auxiliares; las etiquetas de eventos admitidas se construyen y congelan antes de la prueba de perturbación. No se afirma que el modelo «no ha visto» los pasos 3 y 8 en `sparse`: participan en la recurrencia y reciben gradiente indirecto; lo que se garantiza (T-MODEL-03) es que su pérdida directa es cero y que cambiar solo sus etiquetas no altera la actualización. Se mide el coste de `sparse` frente a `dense12`.

### 6.4 Origen de las colas propias

- **Etapa 2a** (replays humanos): la «cola» son los mandos futuros reales del jugador. Es un **proxy offline**: esos mandos pueden incorporar reacciones a estados que un agente retrasado no conoce. Sirve para preentrenar la dinámica condicional; no es una réplica de la cola comprometida de una política con demora.
- **Etapa 2b** (SIM-TRAJ, [03](03_DATOS.md)): trayectorias del propio agente retrasado, con colas realmente comprometidas. **Parte esencial del diseño**, no un añadido: 48 partidas de train + 24 de val por D ∈ `D_TRAIN` = 432 (24 + 12 por rival, modo de recogida SIMTRAJ24/12). Se selecciona con los **dos** regímenes: un modelo que pierde 1 pp de animación en replays humanos pero gana en las trayectorias del bot no se rechaza.

## 7. Modelo del rival y decodificación

| ID | Qué es | Cuándo |
|---|---|---|
| **Q-P** | persistencia: `û^opp_{F+i} = u^opp_F` | por defecto en `S`, `S-geo`, `H*`, `L2-Z`, `Xp` |
| **Q-U** | desconocido: mando a cero y `vis_opp = 0` (la dinámica se entrena con `riv_unk_p = 0,25`) | `L0`; ablación. El controlador de salida de `p1` en este modo es el último observado |
| **q-lim** | cadena muestreada de `QSeqDecoder` de longitud `min(D, 12)` y **persistencia del último mando más allá**; cadena vacía a D = 0 | pista estricta; `Xq` |
| **q-ext** | cadena de 19 pasos | solo pista especializada (rompería la extrapolación estricta) |
| **Q-4R** | K = 4 hipótesis con decisión robusta | aplazado; requiere una valoración fiable |

Hechos y límites [H]:

- `QModel.sample_chains` ejecuta `L = D + 1` y el decodificador exige `1 ≤ L ≤ self.L` (`E1/models.py:530,601-607`): pedir `D = 12` a un q entrenado hasta 12 **falla**, y no puede muestrear 19 sin generalizar la recurrencia. `q-lim` llama por tanto a `sample_chains(…, D = min(D, 12) − 1, …)` para D > 0 y repite el último mando hasta la longitud D; a D = 0 devuelve la cadena vacía. Las auxiliares (`empty_chain`, `repeat_last_to_length`) viven en `dwm/models/rival.py`; los lotes multidemora se agrupan por longitud o usan máscaras (código en [04](04_IMPLEMENTACION.md) §4; test T-QLIM-01).
- Promediar las probabilidades de Faynt sobre K hipótesis y **muestrear** equivale en distribución a usar una hipótesis al azar (`W/ruta_sota/03_PREDICTOR_DEL_PRESENTE.md:212-230`). La equivalencia vale bajo muestreo lineal de una distribución conjunta y cachés equivalentes; **no** se generaliza a argmax, decisiones de riesgo ni historias divergentes.
- Dar a W1-L los mandos futuros reales del rival mejora su animación en 0,54 pp, IC [−0,05, +1,12]: describe **ese checkpoint y esa métrica**; no establece que el rival sea irrelevante para `S` o `H`.
- q se promociona a los brazos aprendidos solo si el límite inferior del IC95 agregado de `Xq − Xp` en **F3a-q** ([05](05_EXPERIMENTOS.md)) supera cero; pierde prioridad si el **límite superior** queda por debajo de +5 pp; en otro caso, inconcluso. Se registran NLL y animación por separado; ninguna de las dos decide.
- **Ablación marginal frente a condicional**: una dinámica entrenada con mandos rivales verdaderos y desplegada con mandos persistidos sufre una discrepancia entrenamiento-inferencia. Se entrena una variante **marginal** (nunca ve el mando futuro del rival, `vis_opp = 0` siempre) y se compara con la condicional + Q-P.

### 7.1 Tres mandos distintos

| Nombre | Qué es | Dónde |
|---|---|---|
| `chosen13` | mando **empaquetado** elegido por Faynt | salida de la política |
| `sent_raw` | entrada **cruda** enviada al motor | tras la cola |
| `applied_raw` / `applied14` | entrada que **produjo** el estado, en unidades del motor / del predictor | fila del estado |

`p0.controller` del presente se reconstruye desde `chosen13` con **el códec de Faynt** (`controller_of`, `M/train/farm/faynt.py:219-248,283-284`), no con el del adaptador (`E1/adapter_faynt.py:230-261`, cuya conversión a 14 valores es aproximada). Como `present_game` reconstruye el `controller` de ambos jugadores con el códec de las filas, el `CausalBatch` lleva `last_chosen13 [B,13]` (NEUTRAL en cada reset) y, **después** de `present_game`, se reemplaza `p0.controller` por `controller_of(last_chosen13)`, exactamente como hace `FayntBrain`. La cola del predictor utiliza el códec de entrada del motor; el mando lógico empaquetado se conserva con independencia de las conversiones físicas. `ctrl14`, `ctrl15_raw_visible` y `ctrl15_normalized` se separan para no normalizar dos veces sticks y gatillos ([04](04_IMPLEMENTACION.md) §3.2).

### 7.2 Decodificación al `Game` de Faynt

`present_game(...)` existe (`E1/adapter_faynt.py:327-351` [H]).

| Decisión | Valor [P] |
|---|---|
| Discretos | argmax; ablación con muestreo; nunca la media |
| Continuos | media del two-hot |
| Ítems | `item_mode=I1` (persistencia balística); I0 como ablación. `E-full` y `E-matched` usan el **parser verdadero** (ítems verdaderos); `Ea` usa I1 y el adaptador común: la diferencia `E-matched − Ea` mide el coste del adaptador, ítems incluidos |
| Animación OTHER | conserva la de `s_F` y lo cuenta |
| Muerte predicha | si la probabilidad **predicha** P(pérdida de stock en ≤ D) > 0,5 se entrega `s_F` (`fallback_death`). Nunca se consulta la pérdida verdadera futura |
| **Fallback registrado** | toda entrega de `s_F` en lugar del presente predicho se cuenta por causa y **se conserva en el análisis del sistema desplegado**; la caché del consumidor sigue siendo sintética y se registra el contexto acumulado ([06](06_EVALUACION_Y_ESTADISTICA.md)) |
| D = 0 | identidad exacta, resuelta **antes** de construir el predictor o indexar la cola |

Sustitución mecánica (ablación `+tabla`): tabla de compromiso con P ≥ 0,95 y n ≥ 20 para la animación.

## 8. Consumidores

| ID | Qué es | Hipótesis | Cuándo |
|---|---|---|---|
| **CON-F** | Faynt-Arena **congelado** sobre el presente decodificado, con una caché KV alimentada con presentes predichos | la tesis original | primero |
| **CON-P** (`P`) | Faynt **ajustado** (último bloque + cabeza, KL hacia Arena) sobre presentes predichos, con etiquetas del maestro Faynt D0 sobre el presente verdadero; adaptador FiLM de **incertidumbre** iniciado a identidad (entropía de la animación predicha, P(evento), D/18), cargado explícitamente por la spec (`unc=1`) | «la política debe aprender cuándo fiarse del predictor» | F4d |
| **CON-MPC** | candidatos + despliegue + valoración | requiere dinámica contrafactual fiable | **aplazado** hasta que SIM-BANK-v2 muestre signo de interacción correcto y M-EXP no detecte explotación |

**Cruce de cachés** (diagnóstico obligatorio, F2-5 y F3) [P]: sobre las mismas trazas, {presente actual verdadero, predicho} × {historia de la caché de Faynt verdadera, predicha}. Separa el error instantáneo del predictor del efecto acumulado de la historia sintética. Antes de F3b solo existen trazas reales de `A` (las 24 partidas val de SIM-TRAJ por demora); se **repite tras F3b** con CON-F sobre las trayectorias generadas por `A`, `S`, `W-cand` y `CQ-full`, y con `P` cuando exista. `Xp ≈ A` **no** prueba que q sea el cuello: también puede ser adaptador, caché, selección de acción o hipótesis rival mal especificada.

**Guarda de explotación** [H→P]. En Push-T, el optimizador que elige con el predictor prefiere los errores a su favor (exceso de optimismo +0,03838 [0,02314, 0,06174]; elegir por coste predicho 80/120 frente a 100/120 por coste observado, `JC/elites/NATURALES.md`). En Melee, Faynt congelado no optimiza sobre la dinámica; el riesgo aparece en `P`, DAgger y RL con el WM en el bucle. Reglas:

1. `P` se entrena **sobre SIM real** con DAgger (estados reales visitados, etiquetas del maestro sobre el presente verdadero). **No** se entrena en imaginación libre: aplazado hasta el veredicto del «actor en imaginación» de Push-T, hoy solo parcial ([11](11_LECCIONES_JEPA_PUSHT.md) §5).
2. **M-EXP** (F4e): tres réplicas del predictor y del consumidor, **entrenadas y congeladas antes** del intercambio (`frozen/replicas_F4e.sha256`); cada consumidor se evalúa con su predictor y con los otros dos, sobre sus trayectorias y sobre trayectorias exógenas de `A` y `CQ-full` ([05](05_EXPERIMENTOS.md)). Un incremento del optimismo se interpreta junto con el coste físico.
3. **Regla de reserva** (exploratoria, registrada): cuando la incertidumbre del predictor supera un umbral fijado en desarrollo, el consumidor recibe la **observación actual** `s_F` en lugar del presente predicho. Motivo: en Push-T, comparar la predicción del plan con la foto actual en lugar de con otra predicción pasó de 82 a 85/120 (+2,5 pp, IC [0, 6,8], *post hoc*, `JC/elites/PAUSA.md`). Se mide su tasa de activación; nunca se excluyen esas partidas.
4. La cola `F+1…F+D` está **comprometida**: intervenir sobre ella solo sirve para diagnosticar la dinámica. Cualquier búsqueda desplegable empieza en `F+D+1`.

## 9. Políticas directas (el adversario de T3)

Todas parten de Faynt-10M-Arena cargado con `AutoModel.from_pretrained` y conservan su contrato; no se usa `M/train/own/train.py --init` (su `build()` cambia la arquitectura [H]). Alineación [H] (`M/train/own/data.py:57-66`): entrada `(s_{≤F}, a_{F−1})`, objetivo `a_F`, que actuará en `F+D+1`.

| ID | Entrenamiento | Qué aísla |
|---|---|---|
| `C0` | ajuste sobre replays Fox con alineación D0 | efecto de especializarse en el corpus |
| `CD<d>` | alineación d, uno por d ∈ {2, 6, 12} | aprender una demora |
| `CM` | multidemora D ∼ U(`D_TRAIN`), con **D como entrada continua** (`D/18` + rasgos de Fourier → FiLM iniciado a cero); evaluable en cualquier D sin parámetros sin entrenar | generalización de la política directa a `D_HELD` |
| `CQ-pad` | `CM` + GRU pequeña sobre `Q_F` sumada (iniciada a cero) al oculto antes de `controller_head` | valor de ver la cola |
| `CQ-full` | `CM` + codificador lateral con **los mismos campos causales que el WM** (filas históricas con velocidades, hitlag, hitstun, `action_frame`, proyectiles, escenario, `Q_F`, máscaras), fusionado por FiLM/suma a cero; variantes recurrente y con destilación | **simetría de información** con el WM |
| `CDAG`, `CQ-full-DAG` | destilación en las trayectorias del propio alumno: juega con D, el maestro Faynt D0 etiqueta viendo el estado verdadero hasta `F+D`; KL **conjunta** con la categoría `buttons` compartida; 50 % de mezcla con BC humano | desplazamiento de distribución. `CQ-full-DAG` es el control más importante de T3 |
| `C18` | especialista a D = 18 | pista aparte |

Receta común [P]: tronco congelado salvo último bloque y cabeza; KL hacia Arena; lr 1e-5–3e-5; parada temprana por validación (`V_a`). Los logits del maestro se **recalculan por bloques** durante el aprendizaje (almacenarlos son 1,6–3,3 GB por millón de posiciones, [08](08_INFRA_Y_COMPUTO.md)). Riesgo [H]: E25 sobreajustó (0/64 a d10). `C*` y `C_info` se eligen con las reglas deterministas de [00](00_INDICE.md) §6.1, sobre el **panel F4 fijo y común**, nunca con `D_HELD`; si `C_info ≠ C*`, `C_info` es el sexto brazo obligatorio de F6-1. Selección de checkpoints por **panel** de rivales y versiones anteriores, no por un duelo: en E47 de Mateo (según Astra; no verificado por nosotros) un checkpoint gana 55/64 a su antecesor y pierde 9/64 contra un tercero.

**Paridad de presupuesto**: cada política directa recibe como máximo las mismas partidas de replay, transiciones de SIM, búsqueda de hiperparámetros y GPU-h que encoder + dinámica del WM con el que se compara; todo en `budget.json`.

## 10. RL a D (`R`)

- Base: `M/train/farm/rl.py`. Hiperparámetros de E32 [H]: lr 1e-4 (3e-5 si rompe la guarda), peso PG 3, β 0,3, KL 0,003/0,003, ε 0,01, 64 carriles × 2.048 frames por paso.
- El arreglo del crítico (el crítico lee el mando aplicado; la política, el elegido) es **dependencia exclusiva de F4f**: no bloquea ningún experimento del predictor congelado. Tiene un contraejemplo teórico válido; su impacto práctico no está cuantificado. El parche debe conservar el mando aplicado en columnas, historia inicial, copia entre rollouts, valores, *bootstrap*, reset/terminal y desplazamiento de ventajas, y comprobar el modelo de referencia contra una caché reconstruida de forma independiente ([04](04_IMPLEMENTACION.md), T-RL-05).
- `R-orig` cambia **solo** el mecanismo evaluado; rivales, referencia, decisiones, presupuesto y checkpoint de partida idénticos. `--publish 0`; `--seed 0 --env-seed0 1000000` en los dos brazos (las semillas de entorno de entrenamiento no invaden ningún bloque de evaluación).
- E33 [H] **sí** aprende a demoras altas con currículo; el problema es el coste (≈ 15 h por frame adicional desde d7 en una 3090) y el rendimiento residual (a D = 10: 0–4/48). D fijo por brazo.
- Papel: no es la tesis; es el techo práctico de adaptar la política y el candidato más probable a mejor bot competitivo (E41: 51/64 a D = 2). La comparación de `R` con `CD` se hace sobre un panel fijo de evaluación, no tasa de entrenamiento contra tasa de evaluación.
- `R` con el WM en el bucle: solo tras F5 y con M-EXP limpio.

## 11. neutral2 (`N2`)

[H] Selector: en neutral central con ambos en el suelo usa la propuesta greedy si su log-probabilidad conjunta supera en ≥ 2,0 nats a la muestreada (T = 1). Datos del barrido ([00](00_INDICE.md) §7.2): Fox D0 **34-13-1** (score 0,719; agregado con el previo 175-63-2, 0,733); con demora **0-48-0** a D = 1; Yoshi 3/48 frente a 11/48 del control (descriptivo). Decisión [P]: `N2` se desarrolla para **Fox D = 0** (Melee Bench oficial, [01](01_BENCHMARKS_Y_SOTA.md)). Se permiten exclusivamente dos diagnósticos con demora: **F0b** (144 partidas a D ∈ {0, 1, 2}, emparejadas con las celdas `own=1` de F0a) y **F5-N2** (96 partidas a D = 2, `W*` frente a `W* + N2`, después de STOP-5). Ninguno selecciona checkpoints ni interviene en la confirmación científica; sin multidemora y sin aplicación a Yoshi. Fuera de esos dos experimentos, `neutral2 = 0`.

## 12. Fuera del primer ciclo

Auto-troceo temporal (paso adaptativo 4/2/1), inferencia adaptativa por eventos, MPC, K = 4 robusto, RL con el modelo en el bucle, compresión del predictor. Cada una se abre con una entrada fechada en el registro de evidencia de Push-T ([11](11_LECCIONES_JEPA_PUSHT.md) §5–§6).

## 13. Orden y costes

| Etapa | Variantes | GPU-h locales [P] (remedir) |
|---|---|---:|
| F2-1 | matriz F2-1: 10 entrenamientos (`S`, `geo-T`, `geo-R`, `S-geo`; `dense12` y `sparse`; semillas 1 y 2 de `S` y de la geometría principal) | 2–4 |
| F1 | matriz F1: 14 entrenamientos (`inv`, `noinv`, `invperm` × 3 semillas; `sig`, `rec`, `inv64`, `sup64`, `inv_k4`) y 2 encoders aleatorios (`rnd128`, `rnd64`) | 8–14 |
| F2-3 | DYN-G1 sobre cada representación, DYN-R1, DYN-DIR, marginal | 5–8 |
| F2-7 | ajuste con SIM-TRAJ | 2–3 |
| F4a–c | `C0`, `CD2/6/12`, `CM`, `CQ-pad`, `CQ-full`, DAgger | 10–16 |
| F4d–e | `P` y M-EXP (tres predictores) | 6–10 |
| F4f | RL `R-fix` y `R-orig` (STOP-4) | ≈ 18 h de granja + GPU |
| **Total sin RL ni pista Yoshi** | | **≈ 33–55** |

El total de R1 (≈ 25 GPU-h) omitía `CQ-full`, los controles de `H`, las tres semillas y M-EXP. `S` va **primero** (días, no semanas): es el control más barato y el que más información da.
