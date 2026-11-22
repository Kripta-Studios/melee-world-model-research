# 05 · Preregistro de las etapas de juego A0, A1 y E3: BORRADOR PENDIENTE DE APROBACIÓN DEL USUARIO

**Conclusión.** El preregistro de juego tiene tres etapas, en este orden (RES-1, PROPUESTA):

1. **A0** mide la línea base de Faynt Fox con demora (2.016 partidas). Ese dato no existe: las cifras de E32 son de un Yoshi privado contra un Fox de Phillip.
2. **A1** prueba si devolverle el presente **exacto** a Faynt, sin ninguna pieza aprendida, mejora a `own=1`.
3. **E3** solo se juega si A1 muestra efecto y el modelo del rival y el predictor ya están entrenados (A2, fase 1). Es un cribado de 48 partidas por celda (3.264 partidas), que pasa a 200 por celda (12.688) si A0 da `own=1` ≥ 24/48 a D = 4 contra `plat`. Le sigue una confirmación de 1.200 partidas por brazo con Holm (FWER 0,041 en el Monte Carlo).

Hallazgo nuevo de esta pasada: **el criterio de muerte de A1 con 48 partidas por celda mata la línea por error el 72 % de las veces** si hay un efecto real de 0,5 stocks en una sola celda (Monte Carlo, [anexo](anexos/R5_power_a0a1.json)). Por eso se preregistra que A1 con 48 por celda solo puede **dar paso**. La muerte exige 200 por celda, con las que la muerte errónea cae al 12 %.

Rol R5, segunda pasada, 2026-11-22. No se ha jugado ni entrenado nada.
- **Etiquetas**: SOPORTADO, INFERIDO, PENDIENTE, PROPUESTA, EST (con fórmula) y DOC-AUTOR.
- **Se enmienda** [EXPERIMENT_PLAN](../deliverables/EXPERIMENT_PLAN.md) §3–§8 y el [preregistro sellado de E1](../evidence/E1/PREREGISTRATION.md) (D-7).
- **La ruta**, que no es un hecho, está en [RUTA_SOTA_TRABAJO](../RUTA_SOTA_TRABAJO.md) y [RUTA_SOTA_HALLAZGOS](../RUTA_SOTA_HALLAZGOS.md).
- **Resoluciones y revisión aplicadas**: [_RESOLUCIONES_COORDINADOR](_RESOLUCIONES_COORDINADOR.md) y [10_REVISION_CRITICA](10_REVISION_CRITICA.md). Brazos canónicos en [03_PREDICTOR_DEL_PRESENTE](03_PREDICTOR_DEL_PRESENTE.md) §3 y §5. Brazo c en [08_AJUSTE_DE_POLITICA_Y_RL](08_AJUSTE_DE_POLITICA_Y_RL.md).
- **Afirmaciones** en [claims/R5.jsonl](claims/R5.jsonl).
- **Fuente externa**: `mateo19182/melee-llm` en `sources/mateo19182__melee-llm`, HEAD `f274f930508af32498912d4583ed6040c7d196b9` (https://github.com/mateo19182/melee-llm).

---

## 1. Correcciones a la ruta que condicionan el diseño

| # | Afirmación de la ruta | Fuente primaria | Consecuencia |
|---|---|---|---|
| C1 (=RC-1) | «Faynt gana 48/48 sin demora, 0/48 con un frame, 42/48 con `own=1`…» | La tabla de demora de E32 es «Step 1000 against the anti-Yoshi Fox» (`docs/experiments/E32-yoshi-rl.md` L115-120). El rival es `phillip:fox_d18_vs_yoshi_v3/FOX` (`train/farm/rl_eval.py` L15). Arena público como Yoshi: 11/48, y 0/48 a 1 y 10 frames (E32 L122). **SOPORTADO** | No hay ninguna línea base de Faynt Fox contra Fox. **A0 la mide** (§3.1) |
| C2 (=RES-6) | «Reproducir E32: 48/48, 0/48 y 42/48» | El checkpoint `faynt:yoshi-rl-1-s1000` es local (`train/meleebot/stomped.py` L5). **INFERIDO**: no publicado | La puerta del arnés usa Arena Yoshi (11/48 → 0/48 → 0/48) y E29 sin demora |
| C3 (=RC-2) | `cpu:9` en «modo simulador» | «no in-game CPU» (`melee_llm/sim/runner.py` L7, L27-28); la granja solo admite `KINDS = ("faynt", "phillip", "hal")` (`train/farm/run.py` L32). **SOPORTADO** | `cpu:9` solo en Dolphin |
| C4 (=RC-3, RES-8) | «Revisiones ya fijadas» | `delay=N` y `own` entran en `339b6a0baf82…` (`train/farm/faynt.py` L228-253), después del pin `7e179081`. **SOPORTADO**. El coordinador fija `ef8ff4ac` o posterior en un *lockfile* (RES-8); esa revisión no la he inspeccionado | Pin ≥ `ef8ff4ac` en el sello A0-0 |
| C5 (=RC-7, RES-3) | «b-oráculo − d mide el coste irreducible de la demora» | Con la convención F + 1 + D, un presente exacto con los mandos reales del rival reproduce d. **INFERIDO** de `train/farm/faynt.py` L213-216 | b-oráculo exacto (**E-real**) es una **prueba del arnés** |
| C6 | «Si la puerta de q falla, la fase 3 se juega con b-exacto y b-oráculo» | Plan sellado: «G1-q … si no, E3 no se ejecuta» (EXPERIMENT_PLAN §8). b-exacto también usa q. **SOPORTADO** | El plan de reserva es A1 (b-exacto-persist y b-exacto-imitación), no b-exacto con q (RES-3) |
| C7 | π0 = Faynt en la afirmación de efecto | «Referencias externas … nunca entran en una afirmación de efecto» (EXPERIMENT_PLAN §4.1). **SOPORTADO** | Enmienda E-1 |
| C8 | «Confirmación: 400 por brazo» | La D-7 sellada fija 5 × 200 = 1.000 por brazo. **SOPORTADO** | 5 × 240 = 1.200 (RES-7) |
| C9 (C-12) | «Frente a 0/48 basta un 8/48 (p < 0,01)» | Aritméticamente cierto: p = 0,0057. Con Bonferroni sobre 40 contrastes hacen falta 10/48. Con unos 60 contrastes y una tasa real del 15 %, la potencia es de 0,10 (bilateral) a 0,17 (unilateral) ([anexo](anexos/R5_power_a0a1.json), bloque C12). R10 da 0,43; no reproduzco esa cifra, y la mía es peor | En E3 el cribado solo hace **3** contrastes de selección (§7) |
| C10 (C-13) | «Dolphin con plazo estricto» | Faynt-10M en CPU tarda 8,1/10,3/11,5 ms por paso (CRITICAL_REVIEW §2, fila 28; DOC-AUTOR) | Solo `RT-slow` hasta medir |
| C11 (=RC-4) | «Fase 2 solo CPU» | La demora impuesta solo existe en la granja, que exige CUDA y Linux (RC-4, verificado por R4 y R10; yo no lo he inspeccionado) | A0, A1 y E3 exigen una máquina Linux con GPU y la ISO |
| C12 (=RC-5, RES-9) | Rivales Phillip «a igual demora» | Según R1, R4 y R10, `gm` y `plat` tienen 21 frames, no configurables, y el único Fox a 18 publicado es `fox_d18_ditto_v4`. No lo he verificado yo | La afirmación a igual demora solo existe en D = 18 contra `fox_d18_ditto_v4`. A D < 18, frente a `plat` o `gm`, se declara **asimétrica** |

## 2. Convenciones (RES-2)

- **Demora.** El mando elegido tras leer F se aplica en F + 1 + D (`train/farm/faynt.py` L213-216; `docs/delay.md` L7). El presente que se entrega a Faynt es s_{F+D}.
- **Horizontes.**
  - El predictor usa h = D.
  - La cabeza de acción del rival para la puerta offline usa h = D + 1 ∈ {7, 13, 19}.
  - La cadena de mandos del rival cubre F + 1 … F + D.
- **Plataforma: la granja** (`train/farm/run.py`).
  - Semilla de juego por partida (L99).
  - Puertos alternos y seis escenarios por pares (L53-56, L79).
  - Una fila por partida con `stocks_a`, `stocks_b`, `score`, `timeout` y `seed` (L146-153).
  - El bench `--mode sim` no reenvía la semilla (`melee_llm/runner.py` L200-202).
- **Reloj.** `untimed` en la granja; `RT-slow` en Dolphin.
- **Regímenes.**
  - `I_full` para los brazos causales.
  - `PRIV` para los brazos con simulador exacto.
  - `ORACLE` para los que usan los mandos reales del rival.
  - `I_human` no se aplica a Faynt, que lee el mando del rival (R10 §1.3, `bot_faynt.py` L90-92): enmienda E-6.
- **Reglas.** 4 stocks, 8 minutos, seis escenarios legales y UCF (`run.py` L11-12, L29-30). BF/FD se informa aparte.

## 3. Etapas previas preregistradas: A0 y A1 (RES-1, PROPUESTA de R10 §4)

### 3.1 A0: línea base de Faynt Fox medida

| Elemento | Valor |
|---|---|
| Política | `faynt:10M-Arena/FOX`, tal cual (a) y con `own=1` (a′) |
| D | {0, 1, 2, 4, 6, 12, 18}. A D = 0 los dos brazos coinciden: la celda de a′ a D = 0 es una prueba de identidad |
| Rivales | `phillip:fox_d18_ditto_v4` (18 frames), `phillip:plat` (21) y Faynt-10M-Expert Fox (0) |
| Partidas | 48 por celda. 7 × 2 × 3 = 42 celdas, **2.016 partidas** ([recuento](anexos/R5_power_a0a1.json)) |
| Coste | Según R10 §4, unas 5,6 h de pared (**EST** = 2.016 × ~10.000 frames ÷ ~1.000 frames/s). Se recalcula con la medición |
| Puertas del arnés en A0 | (i) Arena Yoshi contra `fox_d18_vs_yoshi_v3`, 48 partidas a D = 0, 1 y 10: los recuentos deben caer en los rangos compatibles por Fisher bilateral (p ≥ 0,05) con 11/48 → [4, 21] y con 0/48 → [0, 5] ([anexo](anexos/R5_power_e3.stdout.txt)). (ii) Traza de demora en 1.000 frames: `applied_frame` = decision + 1 + D en el 100 % |
| **Criterio preregistrado** (R10, PROPUESTA) | Si a′ a D = 4 gana **≥ 24/48 contra `plat`**, el cribado de E3 y A1 pasan de 48 a **200 partidas por celda** |
| Por qué 24/48 | Con una tasa base intermedia, 48 partidas no detectan 20 pp (potencia de 0,69 con α₁ = 0,10 si p₀ = 0,5) y 200 sí (0,997). Con p₀ = 0, 48 bastan (0,99) ([anexo](anexos/R5_power_a0a1.json), bloque A0) |
| Otras salidas | La tabla de victorias y márgenes por (brazo, D, rival). Estima σ̂ del margen y ρ̂_b para dimensionar A1 y E3. **S-1 de E3**: si d − a′ no es positivo (p ≥ 0,10) en ninguna D ≥ 4, la demora no le cuesta nada a Faynt frente a estos rivales y A1 y E3 no se juegan |

### 3.2 A1: presente exacto sin piezas aprendidas

| Elemento | Valor |
|---|---|
| D | {4, 6, 12} |
| Rivales | Los tres de A0. La familia de muerte usa el macro de los dos rivales Phillip (`plat` y `fox_d18_ditto_v4`). Faynt-Expert es descriptivo |
| Brazos | **a′** (control nuevo, mismas semillas); **b-exacto-persist** (copia del simulador y D pasos con la cola propia real y el rival repitiendo su último mando); **b-exacto-imitación** (el rival se muestrea con K = 4 cadenas de `fox_d18_imitation_v3`; regla R1 de 03 §5.2); **b-exacto-Phillip-cola** (solo contra Phillip: el rival usa sus mandos ya encolados; es **prueba del arnés** y debe igualar a d) |
| Partidas | 48 por celda: 3 brazos × 3 D × 3 rivales × 48 + 288 de prueba = **1.584**. Con 200 por celda: **5.688** |
| Puerta del arnés | b-exacto-Phillip-cola frente a d: el IC95 de la diferencia de margen contiene 0, y la concordancia de mandos es ≥ 99 % fuera de los primeros D frames. Si falla, A1 no se interpreta |
| **Criterio de paso** | Holm al 0,05 sobre m = 6 contrastes unilaterales (2 brazos × 3 D) de margen de stocks, macro sobre los dos Phillip, con bootstrap por bloques `pair_id`. Fisher unilateral de victoria como coprimaria con la misma Holm. **Pasa** si al menos un contraste se rechaza en margen o en victoria: entonces se entrena q y el predictor (A2) y E3 queda habilitado |
| **Criterio de muerte** (R10 §4, matizado) | Ningún rechazo **con 200 partidas por celda** → la dinámica aprendida no puede ayudar a Faynt congelado frente a estos rivales. La línea pasa a H3 (alumno de R8) o se cierra sin entrenar q. Si A1 se jugó con 48 por celda y no hay rechazo, el veredicto es **«inconcluso»** y la muerte exige ampliar a 200 (+4.104 partidas). Desacuerdo con R10 en §18 |
| Potencia de la muerte (σ = 2) | MDE con Holm en el peor caso: 0,93 stocks con 48 por celda y 0,46 con 200. Muerte errónea con 0,5 stocks reales en **una** celda: 0,72 con 48 y 0,12 con 200. En **tres** celdas: 0,40 con 48 y 0,002 con 200. FWER bajo el nulo: 0,049 ([anexo](anexos/R5_power_a0a1.json), bloque A1) |
| Coste del brazo de imitación | ≈ K·D pasos de política por frame (R10 §4). Perfilarlo antes del sello A1-0 |

## 4. Brazos de E3 (canónicos de 03 §3 + A1; RES-3)

| Brazo | Qué recibe Faynt | Dinámica × rival | Régimen | Papel en E3 |
|---|---|---|---|---|
| a | s_F con el mando aplicado | — | I_full | Suelo |
| **a′** | s_F con el último mando elegido (`own=1`) | — | I_full | **Control primario** |
| **b-directo-U** | Presente de una pasada; el rival marginalizado por el predictor | Aprendida × ninguno | I_full | Tratamiento si R2 no da secuencias (03 U4) |
| **b-directo-q** | Presente de una pasada con cadenas de q-seq | Aprendida × q | I_full | Tratamiento si R2 entrega q-seq (RES-4) |
| b-oráculo-L | Presente de una pasada con los mandos reales del rival (cola de Phillip) | Aprendida × real | ORACLE | Secundario: d − b-oráculo-L = coste de la dinámica aprendida |
| b-exacto | Simulador exacto con cadenas de q | Exacta × q | PRIV | Secundario: b-exacto − b-directo-q = coste de la dinámica aprendida con el mismo q |
| b-exacto-persist / -imitación | Los de A1 | Exacta × persistencia / imitación | PRIV | Se reutilizan como referencia en la confirmación si A1 pasó |
| E-real (= b-exacto-Phillip-cola) | Presente exacto con los mandos reales | Exacta × real | PRIV + ORACLE | **Prueba del arnés** (≡ d) |
| **c** | **Alumno S-cola de R8** (08 §2.3): arquitectura nueva con los mandos pendientes como entrada, DIDA con Faynt como maestro a D = 0 y opcionalmente RL; 5 semillas | — | I_full | HP-2. No es «ajustar Faynt» (RES-9) |
| d | s_F sin demora | — | I_full | Techo descriptivo |

- **Brazo aprendido principal (b\*).** Se fija en el sello E3-0, antes de jugar: b-directo-q si R2 entrega un muestreador secuencial (03 §4.4, opciones i–ii); si no, b-directo-U. El otro queda como secundario.
- **Consumo de hipótesis.**
  - Regla **R1** de 03 §5.2: se sortea k\* con pesos w_k y Faynt se evalúa una vez sobre x̂_{k\*}. Reproduce exactamente la mezcla. Corrige mi primera versión, que usaba K carriles con caché propia.
  - Bajo R1, K no cambia la distribución de la acción (03 §5.1). Por eso desaparece mi secundaria «K = 1 frente a K = 4» y la sustituye la regla **R2** (voto, K = 4) como secundaria.
  - Caché: **C1**, flujo predicho (03 §5.3).
- **Ítems (RES-5).** Los láseres llegan con D frames de retraso en los brazos aprendidos (03 §4.3). Se informa como limitación y se separa con la variante diagnóstica de 03 «b-oráculo-L con ítems exactos».
- **c a igual cómputo.** Se cuentan los FLOPs de entrenamiento del alumno más las partidas de reetiquetado y de RL (08, supuesto sobre la fase 3), frente a los FLOPs de (predictor + q). Si c no existe cuando se sella E3-2, HP-2 sale de la familia y el criterio «c gana a b por ≥ 10 pp» queda sin probar.

## 5. Rivales, alcance de la afirmación y celdas de E3

| Rival | Demora propia | Dónde | Papel |
|---|---|---|---|
| `phillip:plat` (Fox) | 21 (RC-5) | Granja + Dolphin | Principal; asimétrico para D < 21 |
| `phillip:gm` (Fox) | 21 (RC-5) | Granja + Dolphin | Objetivo; asimétrico para D < 21 |
| `phillip:fox_d18_ditto_v4` | 18 | Granja | Solo en A0 y A1, y en la hipótesis de igual demora HP-18 de la confirmación si se confirma D = 18 |
| Faynt-10M-Expert Fox | 0 | Granja | Solo en A0 y A1, descriptivo |
| `cpu:9` | — | Dolphin | Cordura, 24 partidas de a′ y b\* a D = 12, fuera de toda familia |

- **SUPUESTO sobre R4**: estos modelos de Phillip juegan Fox en la granja.
- **Parentesco**: Faynt eligió checkpoints con versiones de slippi-ai (EXPERIMENT_PLAN §5.7). Se etiqueta.
- **Alcance (RES-9).** Una «mejora» a D ∈ {4, 6, 12} frente a `plat` o `gm` se titula «frente a un rival con más demora (21)». Solo un resultado frente a `fox_d18_ditto_v4` a D = 18 puede llamarse «a igual demora».

**Celdas del cribado de E3** (RES-7):
- 6 brazos (a, a′, b-directo-U, b-directo-q, b-oráculo-L y b-exacto) × D ∈ {2, 4, 6, 12, 18} × {`plat`, `gm`}, con 48 partidas por celda.
- Más d a D = 0 (96), la repetición de la puerta del arnés de A0 (192) y E-real a D = 6 y 18 (96).
- Total **3.264**; con 200 por celda, **12.688** ([recuento](anexos/R5_power_a0a1.json)).

## 6. Condiciones de entrada a E3

E3 solo se juega si se cumplen las cuatro:
1. A0 completo sin disparar S-1.
2. A1 pasa (§3.2).
3. La fase 1 (A2) entregó 5 semillas congeladas del predictor y de q (o de U), con la puerta offline de R6 resuelta. Si la puerta de q falla, se juega solo b-directo-U (enmienda E-3).
4. Las puertas del arnés se repiten sin fallo: la de Arena Yoshi, la de trazas y E-real ≡ d.

## 7. Cribado de E3 (exploratorio)

- **Regla.** b\* − a′, diferencia de margen macro sobre (rival × escenario), con 96 partidas por brazo y D (o 400 con 200 por celda). p unilateral por bootstrap de bloques `pair_id`.
  - **D = 12 se confirma siempre.**
  - De {4, 6, 18} pasa como mucho **una** D: la de menor p, si p < 0,10 y Δ̂ > 0.
- **Multiplicidad (C-12).** Solo hay 3 contrastes de selección. Las demás celdas son descriptivas y no generan afirmaciones. La confirmación usa partidas nuevas con semillas disjuntas, y el cribado no entra en la inferencia.
- **Potencia** ([R5_power_e3](anexos/R5_power_e3.json), bloque B; [R5_power_a0a1](anexos/R5_power_a0a1.json), bloque A0):

| Supuesto | Con 48 por celda | Con 200 por celda |
|---|---|---|
| MDE del margen, σ = 2 | 0,61 stocks | 0,30 stocks |
| MDE del margen, σ = 3 | 0,92 stocks | 0,45 stocks |
| P(seleccionar una D con 0,5 stocks reales), σ = 2 | 0,674 | — |
| P(alguna D seleccionada bajo el nulo) | 0,271 | 0,271 |

- **S-2.** Si b-oráculo-L − a′ no es positivo (p ≥ 0,10) en ninguna D ≥ 4, la dinámica aprendida no recupera el presente ni conociendo al rival. No se confirma b\*, y si A1 pasó se recomienda E5 (sombra) o H3.

## 8. Confirmación de E3 (confirmatoria)

- **Diseño.** D confirmadas (12 y como mucho otra) × {`plat`, `gm`}. 5 bloques de 240 partidas (120 por rival, 10 pares por escenario), es decir, 1.200 por brazo.
  - b\* usa el par i en el bloque i; c_i en el bloque i.
  - a, a′ y d juegan el mismo calendario.
  - Semillas de partida desde 1.000.000.

| Brazo | Partidas por D |
|---|---:|
| a′ | 1.200 |
| a | 1.200 |
| b\* | 1.200 |
| c | 1.200 |
| b-exacto | 1.200 (secundario) |
| d | 240 |
| **Total por D** | **6.240** |
| **Dos D** | **12.480** |

- **HP-18.** Si D = 18 se confirma, se añade la hipótesis b\* − a′ frente a `fox_d18_ditto_v4`, con 5 × 120 = 600 por brazo. La familia sube a 7 como máximo.
- **Reestimación del tamaño** (solo con parámetros de ruido de A0 y del cribado):
  - n = max(1.200, 120·⌈n\*/120⌉), con tope en 2.400.
  - n\* = 2 (z_{1−0,05/12} + z_{0,8})² σ̂² (1 + ρ̂_b) / 0,5².
- **Familia.** Por cada D confirmada:
  - **HP-1a**: b\* − a′, EST-P condicionado a los 5 checkpoints; unidad, el bloque `pair_id`.
  - **HP-1**: b\* − a; es el HP-1 sellado.
  - **HP-2**: c − b\*; EST-R, unidad la semilla, t con df = 8 más el bootstrap jerárquico.
  - Más HP-18 si procede. Holm con α = 0,05 sobre el margen. Victoria coprimaria por intersección-unión.
  - En el Monte Carlo con la regla de selección, la FWER es de 0,041 bajo el nulo y de 0,043 a 0,048 bajo alternativas parciales ([anexo](anexos/R5_power_e3.json), bloque D).
- **Potencia** (bloque C de R5_power_e3):
  - HP-1a: MDE de 0,28–0,32 stocks con σ = 2 (0,49 con σ = 3 y ρ_b = 0,3); de victoria, 7,1 pp.
  - «Sin efecto» del margen ±0,5 con Δ = 0: P de 0,999 (σ = 2) a 0,895 (σ = 3, ρ_b = 0,3).
  - «Sin efecto» de la victoria ±10 pp: P = 0,997. Con 400 por brazo sería 0,615; con 526, 0,80 (lo que reproduce D-5).
  - **HP-2 es débil**: MDE de 17,3 pp con Holm si σ_s = 5 pp y 5 semillas; con 10 semillas, 10,6.
- **Dolphin.** Solo las celdas en las que se confirma HP-1a: a′ y b\* (par 0) contra `plat`, en `RT-slow`, 200 por brazo, sin emparejamiento. MDE ≈ (1,645 + 0,842) · 2 · √(2/200) = 0,50 stocks (EST). b-exacto y b-oráculo-L no son posibles en Dolphin sin la sombra E5 (R10 §3.2). `RT-strict` queda PENDIENTE de medir Faynt más el predictor.

## 9. Métricas

| Clase | Métrica |
|---|---|
| **Primaria** | Margen de stocks `stocks_a − stocks_b` (`run.py` L146-153), macropromediado por (rival × escenario) |
| **Coprimaria** | `score` de la granja: 1, 0,5 o 0; al tiempo, stocks y después porcentaje (`run.py` L149-151) |
| Secundarias | Tasa de partidas al tiempo; diferencia de porcentaje; duración; autodestrucciones si R4 las instrumenta (PENDIENTE) |
| Fidelidad del presente | Acierto de acción a F + D, MAE de posición y NLL de q, por frame |
| Fidelidad de decisión (03 M2) | Concordancia de `(buttons, main_stick)` y TV/KL entre Faynt sobre x̂ y sobre el presente verdadero, con la misma semilla |
| Coste | ms por decisión (p50/p99) |
| Operativas | void, error y desincronía (≤ 2 % por brazo o el brazo es inválido) |

## 10. Análisis

- Script sellado con el bootstrap jerárquico de EXPERIMENT_PLAN §7, con 10.000 réplicas. Para EST-P remuestrea bloques `pair_id`; para EST-R, primero semillas y después bloques.
- **Sensibilidad**: sin partidas dudosas, sin la semilla extrema y por celda. Se informa también IQM y P(X > Y).
- No hay análisis intermedio en la confirmación.

## 11. Criterios de paso, de «sin efecto» y de parada (E3)

| Veredicto | Regla |
|---|---|
| **Mejora** | (i) Holm rechaza en el margen con Δ̂_m ≥ 0,5 stocks **[PROP]** y (ii) Δ̂_w ≥ 10 pp con IC95 > 0 **[DEC]** |
| Mejora solo en margen | (i) sin (ii). Se nombra así y no como «mejora» |
| **Sin efecto** | IC95 de Δ_m ⊂ (−0,5, 0,5) y IC95 de Δ_w ⊂ (−10, 10) pp (TOST con α = 0,025 por cola; DECISION §3) |
| Inconcluso | Cualquier otro caso |
| **HP-2 mata la línea** | c − b\* ≥ 10 pp de victoria con Holm |
| **b no peor que c** | IC95 de c − b\* < 10 pp |

**Paradas**:
- **A0**: S-1.
- **A1**: el criterio de muerte, solo con 200 por celda.
- **Cribado**: S-2.
- **Arnés**: falla una de sus puertas.
- **Operativa**: más del 2 % de fallos en un brazo.
- **Cómputo**: tope del usuario (SUPUESTO sobre R7).
- **Integridad**: abrir la reserva independiente o cambiar un checkpoint tras su sello.

## 12. Cálculo de potencia

| Script | Comando (Git Bash, desde la raíz) | Duración y estado | Salida y SHA-256 |
|---|---|---|---|
| `power.py` original, sin tocar | `"../ebook-to-audio/.venv/Scripts/python.exe" -I evidence/A8/checks/power.py ruta_sota/anexos/R5_power_original.json` | Unos 39 s | Idéntica byte a byte a `power_result.json` (`5bd2b9b1…1824`). [JSON](anexos/R5_power_original.json) |
| E3 | `… -I ruta_sota/anexos/R5_power_e3.py ruta_sota/anexos/R5_power_e3.json` | Unos 37 s, código de salida 0 | [py](anexos/R5_power_e3.py) `79566ff1…5b1e` · [json](anexos/R5_power_e3.json) `423b3736…3d56` · [stdout](anexos/R5_power_e3.stdout.txt) `92cf71cc…46b5` |
| **A0/A1 y C-12** (nuevo) | `… -I ruta_sota/anexos/R5_power_a0a1.py ruta_sota/anexos/R5_power_a0a1.json` | Unos 44 s, código de salida 0, stderr vacío | [py](anexos/R5_power_a0a1.py) `09bfb5f0…db24` · [json](anexos/R5_power_a0a1.json) `3204835a…0128` · [stdout](anexos/R5_power_a0a1.stdout.txt) `e180b088…ed7ca` |

- **Entorno**: Python 3.12.13, numpy 2.3.5 y scipy 1.17.1, en el entorno torch reutilizado que declara `evidence/E1/hardware.json`.
- **Supuestos** (todos sintéticos):
  - tasa base p₀ ∈ {0; 0,25; 0,5} (desconocida hasta A0);
  - efecto mínimo de victoria de 10 pp (DEC) y de margen de 0,5 stocks (PROP);
  - σ del margen ∈ {1,5–3};
  - ρ_b ∈ {0; 0,1; 0,3} dentro del par con cambio de puerto, con efecto de diseño 1 + ρ_b;
  - ρ_x = 0 entre brazos en la misma partida programada (sin ganancia por emparejamiento);
  - σ_s ∈ {3, 5, 8} pp o {0,1–0,3} stocks;
  - potencia de 0,80; Holm en el peor caso a 0,05/m;
  - Monte Carlo con 200.000 réplicas y semilla 20261122, con aproximación normal.

## 13. Qué se sella y cuándo

| Sello | Momento | Contenido |
|---|---|---|
| **A0-0** | Antes de jugar ninguna partida | Este preregistro aprobado; *lockfile* de melee-llm (≥ `ef8ff4ac`), del simulador y de slippi-ai; SHA-256 de Faynt Arena y Expert y de los ONNX de Phillip, con su demora; calendario de A0; los dos scripts de potencia; el criterio de 24/48 |
| **A1-0** | Tras A0 | Resultados de A0; tamaño de A1 por el criterio; perfil del brazo de imitación; calendario de A1 con semillas disjuntas |
| **E3-0** | Tras A1 (pasa) y la fase 1 | SHA-256 de los 5 pares del predictor y de q; b\* elegido; reglas R1/R2 y C1; calendario del cribado; script de análisis |
| **E3-2** | Tras el cribado | D seleccionada; σ̂, ρ̂_b y n; calendario de confirmación; SHA-256 y FLOPs de las c_i, entrenadas **antes** del sello |
| **E3-3** | Antes de Dolphin | Resultados de la confirmación; plan de Dolphin |

Destino PROPUESTO: `evidence/E3/` más `preregistration.sha256`, con *commit* antes de cada etapa. Nada se cambia después de su sello.

## 14. Enmiendas al plan sellado

| Id | Cambio | Fuente sellada | Estado |
|---|---|---|---|
| E-1 | π0 = Faynt-10M-Arena congelado (EST-P sobre ese checkpoint) | EXPERIMENT_PLAN §4.1, DECISION §4 | Decide el usuario |
| E-2 | b0 (W0-S paso a paso) → b-directo-U/q en una pasada; b1 (W1-L) fuera salvo que pase la sonda | EXPERIMENT_PLAN §4.1 | Decide el usuario |
| E-3 | Si falla la puerta de q, E3 se juega solo con b-directo-U; el plan de reserva es A1, no b-exacto con q | DECISION §3 | Decide el usuario (RES-3) |
| E-4 | A0 y A1 como etapas previas; D ∈ {2, 4, 6, 12, 18} en el cribado; D = 12 se confirma siempre | «Piloto con D = 12» | RES-1 |
| E-5 | ORACLE y PRIV permitidos en juego como brazos diagnósticos y pruebas del arnés, nunca en afirmaciones de fuerza | EXPERIMENT_PLAN §2 | Decide el usuario |
| E-6 | Solo `I_full`; `I_human` no se aplica a Faynt | EXPERIMENT_PLAN §2 | Decide el usuario |
| E-7 | Familia {HP-1a, HP-1, HP-2 (+HP-18)} con Holm; umbral de margen de 0,5 stocks; bloques de 240; c = alumno de R8 | EXPERIMENT_PLAN §3, §6; D-7 | Decide el usuario |

Coherencia con CRITICAL_REVIEW §7 y §4:

| Punto | Cómo se cumple |
|---|---|
| D-5 | 1.200 por brazo dan P(«sin efecto») ≥ 0,89 |
| D-7 | b\* y c tienen 5 semillas cada uno; HP-2 se infiere por semilla |
| D-2 | La latencia se mide, no se supone |
| §4.5 (pseudorreplicación) | La unidad de HP-2 es la semilla |
| §4.7 (RNG) | Semilla en la granja; sin emparejamiento en Dolphin |
| §4.11 | `cpu:9` solo como cordura |
| §4.14 | Fidelidad de decisión |
| §4.15 | A1 y b-exacto separan la dinámica del rival |

## 15. Origen de cada umbral

| Umbral | Origen | ¿Fijado a la vista de datos propios? |
|---|---|---|
| 10 pp y ±10 pp | DEC, sellado | No |
| 0,5 stocks | PROP R5 | No hay partidas. **Declarado**: había leído los márgenes de E32 (DOC-AUTOR, otro personaje) |
| α₁ = 0,10; Holm al 0,05; 2 % operativo; rangos de Fisher del arnés | PROP R5 / EXPERIMENT_PLAN §3 / cifras públicas del autor | No |
| 24/48 en A0 → 200 por celda | PROP R10, adoptado por RES-7 | No (A0 no existe) |
| Muerte de A1 solo con 200 por celda | PROP R5, de la potencia sintética | No |
| Puerta de la fase 1 de la ruta (cobertura > 15,86 % con un riesgo del 1,48 %) | Fijada por la ruta **a la vista** del diagnóstico de validación ([RELIABILITY](../evidence/E1/predictability_reliability/RELIABILITY.md)) | Sí. Corresponde a R6 (C-16) |

## 16. Supuestos sobre otros roles

- **R2**: q-seq y q-act sobre el encoder base (RES-4). b\* depende de que exista un muestreador secuencial.
- **R3**: brazos, reglas R1/R2 y C1 de 03; 5 semillas del predictor; ítems con retraso.
- **R4**:
  - granja en Linux con GPU;
  - acceso al estado por carril (b-exacto*) y a la cola de Phillip (`peek_n`);
  - los modelos `plat`, `gm`, `fox_d18_ditto_v4`, `fox_d18_imitation_v3` y Faynt-Expert juegan Fox en la granja.
- **R7**: coste por partida y tope. Las cifras de partidas son las de §3, §5 y §8.
- **R8**: el alumno S-cola con 5 semillas es el brazo c.

## 17. Decisiones del usuario y backlog

| # | Decisión o tarea | Depende de | Coste (EST) |
|---|---|---|---|
| U1 | Aprobar E-1…E-7 | — | 0 |
| U2 | Muerte de A1 solo con 200 por celda (recomendado) o con 48, como R10 | — | +4.104 partidas si hay que ampliar |
| U3 | 5 o 10 semillas para HP-2 | R8 | Duplica c |
| U4 | Umbral de margen de 0,5 stocks | — | 0 |
| B1 | *Lockfile* ≥ `ef8ff4ac`; máquina Linux con GPU e ISO | Usuario | Horas |
| B2 | A0 (2.016 partidas) | B1 | Unas 5,6 h de pared según R10 (EST) |
| B3 | A1 (1.584 o 5.688 partidas) | B2, perfil de imitación | ∝ número de partidas × coste por frame de b-exacto |
| B4 | Fase 1 (A2) | A1 pasa | R7 (RES-10) |
| B5 | Cribado de E3 (3.264 o 12.688) | B4 | Medir |
| B6 | Confirmación de E3 (12.480 más c) | B5, R8 | Medir |
| B7 | Script de análisis (unas 50 líneas) con pruebas sintéticas | — | Sin GPU |

## 18. Reconciliación con R10 y con otros roles

| Ítem | Estado |
|---|---|
| RC-1 / C-1 | Incorporada en §1 (C1) y §3.1 (A0 mide la línea base) |
| RC-2 / C-9 (parte de `cpu:9`) | Incorporada en §1 (C3) y §5 |
| RC-3 / C-17 / RES-8 | Incorporada en §1 (C4) y §13. No he inspeccionado `ef8ff4ac` |
| RC-4 / C-9 | Incorporada en §1 (C11) y §16; la verificación es de R4 y R10 |
| RC-5 / C-8 / RES-9 | Incorporada en §1 (C12), §5 (alcance asimétrico y HP-18) y §4 (c = alumno de R8). No lo he verificado de forma independiente |
| RC-7 / C-3 / C-4 / RES-3 | Incorporada en §4: 2×2 de 03, E-real como prueba del arnés y plan de reserva = A1 |
| C-2 / RES-6 | Incorporada en §3.1 (puertas del arnés en A0) |
| C-5 / RES-5 | Incorporada en §4: b-directo-U/q según R2; ítems con retraso declarados |
| C-12 | Incorporada en §1 (C9) y §7: 3 contrastes de selección. **Desacuerdo numérico**: no reproduzco la potencia de 0,43 de R10; con mis supuestos sale 0,10–0,17 ([anexo](anexos/R5_power_a0a1.json)). La conclusión de R10 se mantiene y se refuerza |
| C-13 | Incorporada en §4 (regla R1: una evaluación de Faynt) y §8 (`RT-strict` PENDIENTE) |
| RES-1 | Incorporada en §3 y §6. **Desacuerdo parcial** con R10 §4: con 48 por celda, la muerte de A1 es errónea el 72 % de las veces si el efecto está en una sola celda. Propongo que A1 a 48 solo dé paso y que la muerte exija 200 (U2). Además, la familia de muerte usa el macro de los rivales Phillip y el margen como primaria, con Fisher como coprimaria; R10 dice «Fisher con Holm sobre las celdas» |
| RES-2 | Incorporada en §2 |
| RES-4 | Asumida en §16 (b\* depende de q-seq) |
| RES-7 | Incorporada en §5, §7 y §8 (3.264 → 12.688; 1.200 por brazo) |
| RES-11 | Cumplida: todo en español |
| C-6, C-7, C-10, C-11, C-14, C-15, C-16 | No aplican a este documento, salvo C-16, que se señala en §15 |
| R3 (03 §5.1) frente a mi primera versión | Incorporada: abandono K carriles y la secundaria K = 1/K = 4 |
| R7 (07 L264, supuesto de 400 por brazo) | Lo corrige RES-7. R7 debe usar 1.200 por brazo y 3.264/12.688 |

## Qué no se pudo verificar

- La demora de `plat` y `gm` (21), la existencia de `fox_d18_ditto_v4` y de `fox_d18_imitation_v3` en la granja, y la revisión `ef8ff4ac`. Las tomo de RC-5 y RES-8 sin inspeccionarlas.
- Si `yoshi-rl-1-s1000` es público. No consulté Hugging Face.
- El clon `sources/Na00s__Faynt-Tournament`, que no existe aunque el inventario lo marca como OK.
- La sd real del margen, ρ_b, ρ_x y σ_s. Son una rejilla sintética.
- El coste de b-exacto-imitación (K·D pasos de política por frame) y el de cualquier celda en esta máquina.
- La cifra de 0,43 de R10 para C-12, que no reproduzco con mis supuestos.

## Qué cambiaría esta conclusión

- **Si A0 da a′ ≤ 2/48 a D ≥ 4 contra los tres rivales**, 48 por celda bastan en A1 y en el cribado, y se mantienen 1.584 y 3.264 partidas. Aun así, la muerte de A1 seguiría necesitando 200 si el efecto esperado es de 0,5 stocks.
- **Si A0 dispara S-1**, porque la demora no le cuesta a Faynt frente a rivales de 18–21 frames, A1 y E3 no se juegan y el objetivo B tiene que redefinirse con otro rival.
- **Si A1 no pasa con 200 por celda**, la línea del predictor para Faynt congelado se cierra sin gastar GPU en q.
- **Si R2 no entrega q-seq**, b\* = b-directo-U y b-exacto pierde su q. Su papel lo cubren b-exacto-imitación y b-exacto-persist de A1.
- **Si R8 no puede entrenar c**, HP-2 sale de la familia.
- **Si Mateo publica E33 con victorias a 10 frames**, ese agente pasa a ser una referencia de c obligatoria.
