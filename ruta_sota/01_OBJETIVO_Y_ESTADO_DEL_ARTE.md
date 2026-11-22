# R1 · Objetivo «estado del arte con demora impuesta» y panorama a 2026-11-22

**Conclusión.** El hueco que propone la ruta sigue abierto a 22 de noviembre. Nadie ha publicado partidas de Melee entre
**familias distintas** de agentes a igual demora en 6–18 frames, ni una política fuerte alimentada con un presente
predicho por un modelo del rival. Entre agentes de la misma familia sí hay datos: `phillip:gm` contra `phillip:plat`,
los dos a 21 frames, da 45/45 en el bench y 64/64 en la granja (E29 L42).

Rivales públicos a igual demora: en Fox solo existen a D = 18, 21 y 24, que son las demoras de los pesos de Phillip.
El titular del tablero, `phillip:gm`, juega a **21** (`index-v1.json` @ HF `a5045c53…`). Por eso la afirmación con
titular real se mide a D = 21. A D = 18 el rival a igual demora es `fox_d18_ditto_v4`, que no figura en el tablero.
Pero la ruta lo justifica con dos premisas que hay que corregir antes de sellar nada. (1) Las cifras «Faynt 48/48 → 0/48
→ 42/48 con `own=1`» **no son de Faynt-10M-Arena en Fox contra Fox**: son de `yoshi-rl-1` paso 1000, un Yoshi
reentrenado por Mateo, contra el Fox anti-Yoshi de Phillip en el simulador. Sus pesos no están publicados en HF. (2) Las
cifras del tablero (Faynt 370-0, `phillip:gm` 2549) se jugaron **antes** de la corrección de los gatillos analógicos de
E30. El propio autor dice que los ratings hay que volver a medirlos. Lo nuevo desde los informes del 21-11 es que Mateo
ya ha empezado E33. Los PR #112 y #114 añaden la escalera de demora y el PR #114 trae un primer resultado del autor: con
el calendario fijo no ganó nada a partir de 6 frames. Nada de esto cierra el hueco. La afirmación de estado del arte
queda definida abajo (§1) de forma que una sola tabla de partidas la confirma o la refuta.

Etiquetas: SOPORTADO, INFERIDO, PENDIENTE, PROPUESTA, EST y DOCUMENTADO POR EL AUTOR (en adelante DOC-AUTOR). Todas las
consultas externas son de solo lectura (`gh api`, la API de HF y la del tablero). Los SHA y las salidas están en
[anexos/R1_panorama_shas_2026-11-22.txt](anexos/R1_panorama_shas_2026-11-22.txt). Afirmaciones una por línea en
[claims/R1.jsonl](claims/R1.jsonl).

---

## 1. Definición exacta y falsable de la afirmación

### 1.1 Qué significa «demora» (convención única)

**PROPUESTA.** Se adopta la semántica que ya usa la granja de Mateo, para que las cifras sean comparables con E32 y
E33. «Demora D»: el mando elegido tras leer el frame F se aplica en el frame F + 1 + D. Es el docstring de
`FayntBrain` en `train/farm/faynt.py` y está en
[E32 L113](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E32-yoshi-rl.md)
(«the pad chosen after reading frame F lands on frame F + 1 + N»). Es la misma semántica que el envoltorio de la
fase 2 de [RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md).

- **Presente** (RES-2): el estado que se entrega a la política es s_{F+D}. El predictor trabaja a h = D. La cadena de
  mandos del rival que hay que hipotetizar va de f+1 a f+D.
- **Demora efectiva de un agente**, `D_eff`: la impuesta más la propia de diseño. La propia incluye la de los trozos de
  acción en HAL (`prediction 4, delay 2, replan 2`) y la de Phillip.
  - En Phillip no es configurable: es la demora con la que se entrenó el modelo, y `console_delay` solo traslada una
    parte de la cola al entorno ([10 §1.4](10_REVISION_CRITICA.md)).
  - Según `index-v1.json` @ HF `vladfi/phillip-models` `a5045c5347ec6788a0d6f0801cb8483b3e8d47ce` (leído el 22-11):
    `gm`, `plat`, `master`, `super-gm` y `fox_d21_ditto_v4`/`v6.1`/`v6.2` están a 21; `fox_d18_ditto_v4` y
    `fox_d18_imitation_v3` a 18; `fox_d24_ditto_v4` a 24.
  - El texto «18–24» de `docs/bots.md` L51 y del campo `about` de la API es el rango de la familia, no la demora de
    `gm`.
- **Igual demora**: los dos agentes de la partida tienen la misma `D_eff`. Si un agente trae una demora propia mayor
  que la D de la celda, no se le añade nada y la celda se marca **asimétrica a favor del agente evaluado**.

### 1.2 Afirmación principal S-B(D)

**PROPUESTA (afirmación a contrastar).**

> A una demora D ∈ {6, 12, 18, 21}, el agente **X_D** gana, con significación, a todos los agentes públicos que
> juegan a la misma `D_eff`. A D = 21 eso incluye al titular del tablero, `phillip:gm`.
>
> Contexto fijo: Fox contra Fox, Battlefield y Final Destination, 4 stocks, 8 minutos.
>
> X_D = Faynt-10M-Arena congelado (HF `frisson-labs/Faynt-10M-Arena` @ `96929127f522c3fe3fc4721bb6fd6f0236e06888`)
> más el predictor del presente (brazo b-directo de [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md)), o la variante
> que la fase 3 seleccione antes de la confirmación.

| Elemento | Valor fijado |
|---|---|
| Agente | X_D tal como quede congelado antes de la confirmación: pesos, q, predictor, regla de consumo de las K hipótesis y semilla. Hash en el preregistro |
| Rivales obligatorios | (i) Phillip a igual demora: a D = 18, `fox_d18_ditto_v4` y `fox_d18_imitation_v3`; a D = 21, `phillip:gm`, `phillip:plat` y `fox_d21_ditto_v6.2`. Para D = 6 y 12 no hay Phillip a igual demora: la celda contra `gm` (21) es asimétrica a favor de X_D y se declara así (RES-9). (ii) Faynt-10M-Arena con `own=1` a D, la línea base barata. (iii) MIMIC Fox (HF `erickfm/MIMIC`; revisión a fijar en el preregistro, hoy `992200ab…`) a D. (iv) Cualquier agente entrenado con demora publicado antes del sellado: E33 de Mateo si saca un Fox, `fox-ditto-delay16` de HAL, o el alumno propio de la fase 4 (R8). Para Fox con D < 18 el brazo c no existe hoy (RES-9) |
| Demoras | D ∈ {6, 12, 18, 21}. Cada D es una afirmación separada; no se agregan. D = 21 se añade porque es la única demora con el titular del tablero a igual demora (PROPUESTA; ver §9, RES-9) |
| Métrica primaria | Margen neto de stocks por partida, sobre pares con cambio de puerto y escenario. Cota inferior unilateral al 95 % (`net_stock_lcb`, como `hal/eval/O65.md` @ `2121c13d`) |
| Secundaria | Tasa de victorias con IC95 bilateral por pares |
| Tamaño | ≥ 200 partidas por emparejamiento en duelo directo. Detecta ~70 Elo, unos 10 pp ([leaderboard.md §3](../research/landscape_2611/leaderboard.md)) |
| Motor | Cribado en la granja de melee-brute (`train/farm/faynt.py`, que exige CUDA y Linux, RC-4). Confirmación en Dolphin con el runner corregido de E30 (`ExiAIController`, `melee_llm/runner.py` L92 y L218 @ `f274f930`) y con plazo `RT-strict`. **Revisión de melee-llm (RES-8): `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` o posterior, registrada en un lockfile.** `7e179081` no sirve aunque contenga `ExiAIController`: en esa revisión no existen `own` en `bot_faynt.py` ni `delay` en `train/farm/faynt.py` (0 coincidencias con `git show 7e179081:<ruta>`). Llegan con el PR #111 (`f274f930`); el RL con demora llega con los PR #112 y #114 (`ef8ff4ac`) |
| Tablero | Ninguno público impone demora (§2). El protocolo, las semillas y las partidas `.slp` se publican con el resultado |

**Se confirma a una D** si se cumplen las tres condiciones:

1. Contra cada rival obligatorio, `net_stock_lcb` > 0 y el límite inferior del IC95 de la tasa de victorias > 0,5.
2. Se cumple en Dolphin `RT-strict`, no solo en el simulador.
3. Ningún rival entra en la tabla después de ver los resultados.

**Queda refutada a esa D** si se da cualquiera de estas cuatro:

- `net_stock_lcb` ≤ 0 contra cualquier rival obligatorio;
- el resultado del simulador no se reproduce en Dolphin, con IC disjuntos;
- se publica antes del sellado un agente a la misma `D_eff` que gana a X_D;
- X_D solo gana en celdas asimétricas a su favor.

Un «sin efecto» no confirma ni refuta. Con 200 partidas el resultado es inconcluso si el IC cruza 0.

### 1.3 Afirmaciones que NO son estado del arte y no deben venderse como tal

| Afirmación | Qué demuestra | Por qué no es estado del arte |
|---|---|---|
| H1: b-directo > `own=1` a D ≥ 4 ([RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md)) | El presente predicho ayuda a una política congelada | Compara contra una línea base propia, no contra el titular |
| X_D > `phillip:gm` a D = 6, 12 o 18 | X_D gana a un agente que juega con más demora (21) | Es asimétrica a favor de X_D. Equivale al sesgo de Faynt a 0 frente a 21–24 que el propio paper declara sin aislar ([arXiv 2610.02144v1](https://arxiv.org/abs/2610.02144), resumen) |
| Elo en el tablero de melee.m19182.dev | Fuerza sin demora | El tablero no impone demora (§2.2) |

**INFERIDO.** Para D < 18 no existe hoy ningún rival público a igual demora: los Phillip están a 18, 21 o 24, y el
resto de agentes juega a 0. Así que S-B(6) y S-B(12) solo pueden ganarse de dos maneras: contra rivales que montemos
nosotros con `own=1` o demora impuesta, o contra E33 si llega a Fox. Es «estado del arte» por vacío, y hay que decirlo
así.

Las celdas con rival publicado a igual demora son dos:

- **D = 18**, contra `fox_d18_ditto_v4`. Es un Fox específico de slippi-ai que no está en el tablero, y su fuerza
  frente a `gm` no se ha medido.
- **D = 21**, contra `phillip:gm`, el titular del tablero.

---

## 2. Titulares actuales con cifras atribuidas

### 2.1 Cifras de fuerza (todas DOC-AUTOR, ninguna reproducida)

| Agente | Cifra | Condición exacta | Fuente (URL @ SHA) | Matiz |
|---|---|---|---|---|
| Faynt-10M-Arena | 370-0-0, Elo > 3326 (cota inferior; puntual 3403 ±230), diferencia de 3,8 stocks | Tablero, Fox ditto en BF/FD, **0 frames**, modo `fast` | API `https://melee.m19182.dev/api/bench`, `standings.generated` 2026-11-17T11:20:45Z, descarga SHA-256 `7ef47a46…af44242` | Jugado **antes** de corregir los gatillos (E30, L57 @ `f274f930`: «Every earlier `fast` and `realtime` Dolphin result was played without analog triggers: the bench…»; «ratings and margins need re-running») |
| `phillip:gm` | 2549 [2470–2654], 154-370 | Igual; demora propia de **21 f** (`index-v1.json`; la API dice «18-24» para la familia) | Misma API | Igual matiz E30. 349 de sus partidas son contra Faynt. Distancia a Faynt: **≥ 777 Elo**, que es una cota inferior (3326 − 2549), no «unos 780» |
| `phillip:gm` contra `phillip:plat` (los dos a 21 f) | 45/45 en el bench, 64/64 en la granja | **Igual demora**, misma familia | [E29 L42](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E29-farm-phillip-hal.md) | Única comparación publicada a igual demora. Es dentro de una familia, a 21 f |
| `phillip:plat` / `mimic` / `hal:MASTER` | 2039 / 2004 / 2300 | Igual | Misma API | Igual matiz E30. Según E30, HAL usa el gatillo analógico «constantly», así que es el más penalizado |
| HAL Master frente a `phillip:gm` tras la corrección | 3/24 (antes 21/71); en la granja 8/64 | Dolphin corregido; demoras propias asimétricas | [E30 L50](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E30-exi-triggers.md) | Única medición posterior a la corrección entre dos titulares |
| Faynt-10M-Arena (paper) | 240/244 contra 14 releases y 68/68 contra un slippi-ai privado | Faynt a 0 f; rivales a 21–24 f («not isolated») | [arXiv 2610.02144v1](https://arxiv.org/abs/2610.02144) (solo v1, 2026-10-01) | Asimetría de demora y selección contaminada ([CRITICAL_REVIEW §4](../deliverables/CRITICAL_REVIEW.md)) |
| `yoshi-rl-1` paso 1000 (Faynt-Arena + 1.000 pasos de PPO **como Yoshi**) | 48/48 a 0 f; 0/48 a 1, 2, 4, 6 y 10 f; con `own=1`: 42/48 a 1, 20/48 a 2 y 0/48 a 4 y 10 | Granja (simulador), **Yoshi** contra el **Fox anti-Yoshi de Phillip** a 18 f propios, 48 partidas por fila | [E32 L115-125](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E32-yoshi-rl.md) | **No es Fox ditto ni el Faynt publicado.** Arena como Yoshi: 11/48 a 0 f y 0 a 1 y 10 (L122). Pesos no publicados (HF sin modelos de `mateo19182`) |
| `yoshi-rl-2-delay` (E33 en curso) | 2 f: 0,66 → 0,78 de victorias; 4 f: 0,07 → 0,15; 0 desde 6 f | Granja, calendario fijo de 60 pasos por nivel, contra el pool de la granja | [PR #114](https://github.com/mateo19182/melee-llm/pull/114), cuerpo, head `1fbcd124ba60cd7fc4ac9fb54c3a87fcb29254d8` | Sin documento de experimento. Yoshi, no Fox |
| HAL as aMSa con demora | Elo 135 / 87 / 176 a 3 / 6 / 10 f, frente a 403 sin demora | Liga de Mateo, 13–18 partidas por demora, rivales a 0 f o nativa | [E16 L29-31](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E16-hal-delay.md) | Antes de E30; pocas partidas; asimétrica |
| HAL as aMSa a 10 f | 20/192 en la granja y 7/60 en Dolphin | Rivales HAL a 0 f | [E24 L52-58](https://github.com/mateo19182/melee-llm/blob/f274f930508af32498912d4583ed6040c7d196b9/docs/experiments/E24-sim-farm.md) | Asimétrica |
| HAL contra humanos | «2200 Elo on the human ladder», «top ~1%» | 3 frames de demora de observación, replanificación cada 2 frames | [Blog «Scaling pre-training on Melee», 2026-10-12](https://ericyuegu.com/hillclimbing-melee/) (web, sin SHA) | Sin número de partidas. Contradice el «no publica resultados contra humanos» de [competitors.md L24](../research/landscape_2611/competitors.md) |
| Phillip II contra humanos | Sets grabados contra Zain, aMSa, Cody, Moky y Aklo, sin recuento | 18–24 f | slippi-ai README §Recordings @ `5ada33e9` (según competitors.md) | Sin cifra |

### 2.2 El tablero: estado a 2026-11-22

**SOPORTADO.** Descarga del 2026-11-22 a las 12:04 UTC, HTTP 200, 226.673 bytes, SHA-256 en el anexo. Los datos no
han cambiado desde el informe del 21-11:

- `standings` es idéntico carácter a carácter al de `research/landscape_2611/leaderboard_snapshot.json`
  (`payload.standings`).
- `generated` = 2026-11-17T11:20:45Z.
- 4.082 partidas valoradas.
- `status.phase` = `done`, con `stop_reason` «max games played».
- Ningún campo de demora impuesta. La única mención de demora está en el texto `about` de `phillip:*` («18-24 frame
  built-in reaction delay»).

**INFERIDO.** Como el tablero está congelado y es anterior a E30, su Elo no sirve como cifra de referencia para la
fase 5. Los titulares hay que volver a medirlos localmente con el runner corregido antes de declarar nada.

---

## 3. Panorama a 2026-11-22: qué existe y qué ha cambiado

Fuentes primarias, con los SHA completos en el anexo. «Cambio» = respecto de
[research/landscape_2611/](../research/landscape_2611/SYNTHESIS.md) (21-11, 13:51 UTC).

| Pieza | Estado a 22-11 (SHA) | Cambio | Relevancia para S-B |
|---|---|---|---|
| melee-llm `main` | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` (22-11 10:25Z), 6 commits por delante de `f274f930` | **Sí.** PR #112 (`234ee6e8…`): `farm.rl --delay N` con currículo, lectura del mando propio por defecto y evaluaciones a la demora de la ejecución. PR #113: figura de E32. PR #114 (`1fbcd124…`): escalera adaptativa `--advance` y `--window`. Solo tocan `train/farm/rl.py`, `rl_eval.py`, `writeup/*` | E33 ha empezado. Interfaz del agente, bench y simulador sin cambios (lista de ficheros del compare) |
| E33 | Sin `docs/experiments/E33*.md` en `ef8ff4ac`; `docs/status.md` L60: «Next: the same RL at delay 10 (E33)» | Primer resultado del autor en el cuerpo del PR #114 (§2.1) | **Yoshi** a 10 f para stomped.dev, no Fox ditto. Si funciona, demuestra que la vía de la política sirve bajo demora en otro personaje |
| Rama `student` / PR #99 (E25) | Abierto, head `963f3dda98f3b10967d871659133110d53654476`, sin commits desde el 18-11 | Ninguno | Alumno de HAL, Yoshi, mandos pendientes como entrada y reetiquetado tipo DIDA. Primer alumno: 0/64 contra HAL Master Fox a 10 f; «best checkpoints: running» (E25 @ `963f3dd`). Sin veredicto |
| slippi-ai `rl` / `mamba` / `netplay-dev` | `de37acf9f550f90b34fe2c09d55ce068fb17049a` / `59121895d86b3ee7a9e9dbc5c3edd2be4aaccdec` / `a2758eaa618589a4e0fbbb864ba6694af614c5ea` | Ninguno. El último push (21-11 19:49Z) es la rama `pr-eppie-56` (`d1994810…`, kernels Pallas). PR #56 sigue **abierto** | `nash_policy_delay.md` está **implementado** (fases 1-4, del 15 al 18-09, según su cabecera), no es solo un plan. Sin informe de resultados con demora |
| HAL O63/O64/O65 | `o63-delay-posttrain` `2121c13da407a17986ca5cf97ea0771b2cbde4d0` (15-11); `o65-exploit-probe` `3140049ad6943bdffc086cca03a3dbfb777c6f53`; `codex/o64-production-20261017` `6e38a89a…` | Ninguno (`pushed_at` 15-11) | Brazos `fox-ditto-delay16` (`--timing 16 4`) y `fox-delay16-exploiters` (alumno a 16/4 contra explotador a 8/4: asimétrico), en `tests/test_o65_fox_ditto.py` @ `2121c13d`. **Ningún resultado publicado.** `experiments/o65/plan.md` L37-39: los brazos a 8 y a 10 «do not establish production gameplay performance» |
| MIMIC `coach` | `6f4e80d6981fe09908e08fd9c2981caf528332c1` (17-11), 84 commits por delante | Ninguno en GitHub. **HF cambia**: `992200ab91bd402894b0e9d5183304c956aaa15d` (22-11 04:45Z, «coach models» para 23 personajes); antes `f49879b6…` | Sin demora conocida. Contenido de los pesos nuevos no inspeccionado |
| melee-sim-light PR #102 | Abierto, head `8e9879ed95a6fd6fce42f2da143b6f120a7fbb21`, sin actividad desde el 16-11; `main` `eea7b5fb…` | Ninguno | Haría falta para el brazo b-exacto con checkpoint y rollback sin el fork de Mateo. No bloquea b-directo |
| mrcal17/melee-sim | `a6fa8d6bcc3b6b246b6a86413963a31a4710f729` (21-11), creado el 18-11, sin licencia según la API | Dos commits nuevos (velocidad del motor; «rl licence») | Marth, autojuego y liga con explotadores; sin demora ni cifras de fuerza en el README |
| Faynt | HF Arena `96929127…`, Expert `2314a8c6…` (30-09); arXiv solo v1; repos `d2096176…` / `39bc0075…` | Ninguno | — |
| Tablero | §2.2 | Ninguno | — |
| Búsqueda abierta de trabajo nuevo | `gh search repos` (melee/slippi/ssbm creados o empujados desde el 10-15/11), modelos de HF con «melee» ordenados por fecha, web | Nada nuevo que mida agentes de Melee a igual demora o use un modelo del rival o del mundo para jugar. Aparece `itsarahtonin/melee-hd` (21-11, reescritura en Rust, no es un agente) | — |

### 3.1 Qué ha cambiado respecto de los informes del 21-11

1. **E33 ya existe como código y como primer resultado del autor.** El informe decía «próximo paso declarado». Ahora
   hay escalera de demora y un primer dato: el calendario fijo no aprende a partir de 6 f. Es Yoshi.
   - La plataforma **no está congelada en la granja** (C-14): `train/farm/rl.py` y `rl_eval.py` cambiaron el 21 y el
     22-11.
   - El bench, el runner y el simulador siguen sin cambios.
   - Por eso la revisión de melee-llm se fija en un lockfile (RES-8) y no se da por estable.
2. **Hallazgo omitido en los informes: E30 invalida la comparabilidad del tablero.** El documento es del 19-11 y ya
   estaba en `f274f930`. Todas las partidas `fast` y `realtime` anteriores a la corrección, incluido el bench, se
   jugaron sin escudo ni esquive analógicos. Ni `leaderboard.md` ni `competitors.md` lo mencionan.
3. **Mala atribución que se propagó de los informes a la ruta.** E32 se resumió como «Faynt gana 48/48 y 0/48 con un
   frame» ([landscape SYNTHESIS L21-23](../research/landscape_2611/SYNTHESIS.md),
   [leaderboard.md §4](../research/landscape_2611/leaderboard.md)). Es `yoshi-rl-1` como Yoshi. La frase del autor
   «This is how Faynt models behave» (E32 L122) solo se apoya en Arena como Yoshi.
4. **HAL sí publica una cifra contra humanos**: 2200 Elo en ladder, a 3 f, en un blog del 12-10. El informe la omitió.
5. **slippi-ai**: el juego de cadenas bajo demora está implementado (fases 1-4), no es solo un plan. PR #56 no está
   fusionado, contra lo que podía leerse en competitors.md.
6. **MIMIC en HF** ha subido una revisión nueva el 22-11.
7. [research/sota_2611/](../research/sota_2611/SYNTHESIS.md) (cuatro papers) no cambia. No ha aparecido ningún paper
   nuevo de Melee: Faynt sigue en v1 y la búsqueda web no devuelve trabajos de 2026 con demora y modelo del rival en
   Melee.

---

## 4. Comprobación de novedad

Pregunta: ¿alguien ha publicado ya una política fuerte con presente predicho, o un modelo del rival, bajo demora?

| Trabajo previo | Presente predicho | Modelo explícito del rival | Política fuerte congelada | Partidas a igual demora | ¿Cubre la propuesta? |
|---|---|---|---|---|---|
| Firoiu et al. 2018, *At Human Speed* ([arXiv 1810.07286](https://arxiv.org/abs/1810.07286)), Melee | **Sí**: predictor neuronal que «deshace» la demora | No: ignora al rival ([BASELINES §5](../deliverables/BASELINES.md)) | No: la política se entrena con él | No: 6-8 partidas por agente, un agente por celda | **En parte.** El concepto de presente predicho en Melee **no es nuevo**: hay que citarlo como antecedente directo |
| Phillip histórico (`vladfi1/phillip` @ `114aea4c`, `phillip/model.py` L84-98) | Sí, de su propio estado | No | — | — | Antecedente; pesos no publicados ([CRITICAL_REVIEW D-1](../deliverables/CRITICAL_REVIEW.md)) |
| slippi-ai, `nash_policy_delay.md` @ `5ada33e9` | No: la información se trata en el entrenamiento | **Sí, pero solo en entrenamiento** (C-15): muestrea N cadenas de acciones del rival con la política de muestreo y resuelve un Nash. En inferencia la política no usa un modelo del rival | No | Sin resultados publicados | Conceptualmente lo más cercano (cola propia conocida y rival oculto). No es inferencia con presente predicho |
| HAL (blog del 12-10; O65 @ `2121c13d`) | No. Una variante que predecía rasgos del estado siguiente fue «strictly worse» (blog) | No | — | El brazo `fox-ditto-delay16` existe, sin resultados | No |
| Mateo E25 / E33 | No: mandos pendientes como entrada, más reetiquetado y RL | No | Parte de Faynt o HAL, pero los reentrena | Asimétrico contra el pool | No. Es el brazo c, la vía de la política |
| FightingICE / DareFightingICE ([reglas](https://ice.ci.ritsumei.ac.jp/~ftgaic/index-3.html)): «the information sent to AIs will have a delay of 15 frames» | Bots con simulador (MCTS, RHEA) y predicción del rival (kNN; RHEA con modelo del rival, [arXiv 2003.13949](https://arxiv.org/abs/2003.13949)) | **Sí** | No: bots de búsqueda, no políticas aprendidas fuertes | Sí, la demora es simétrica por regla | **El patrón «modelo del rival + simulador bajo demora simétrica» ya existe en juegos de lucha**, fuera de Melee y sin políticas profundas fuertes |
| COMBAT ([arXiv 2603.00825](https://arxiv.org/abs/2603.00825)), Tekken 3 | Modelo del mundo con rival reactivo | Sí, implícito | No | Solo leído el resumen (INFERIDO) | Fuera de dominio |

**Veredicto (INFERIDO, búsqueda no exhaustiva).** Ninguna pieza suelta es nueva: presente predicho (Firoiu 2018),
modelo del rival bajo demora (FightingICE), información de cadenas bajo demora (slippi-ai). Lo que no aparece
publicado es la **combinación** medida en partidas:

- una política fuerte moderna y congelada (Faynt);
- un presente predicho con hipótesis del rival muestreadas de un q calibrado;
- un desglose en oráculo, simulador exacto y dinámica aprendida;
- Fox contra Fox a igual demora impuesta, entre familias distintas. Phillip contra Phillip a 21 f sí está medido
  (E29 L42).

La redacción de novedad de [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md) («Ese desglose en partidas es el
resultado que hoy no existe») se sostiene con esa precisión. En cambio, «ningún competidor usa un modelo del rival»
(L3) solo es cierto para Melee, y hay que citar Firoiu 2018 y FightingICE como antecedentes.

---

## 5. Qué resultado ajeno cerraría el hueco

| Resultado externo | Qué cerraría | Cómo vigilarlo |
|---|---|---|
| HAL publica `fox-ditto-delay16` con `net_stock_lcb` > 0 contra `phillip:gm` (21) o contra `fox_d18_ditto_v4` (18) | S-B(18) por la vía de la política: pasa a ser el titular a batir y rival obligatorio (iv) | `gh api repos/ericyuegu/hal/commits/o63-delay-posttrain` y grep de `delay16` en `experiments/o65/*.md` |
| E33 de Mateo o un sucesor **en Fox** gana con margen a un rival a igual demora ≥ 6 | Igual que la fila anterior, a D = 10 | `gh api repos/mateo19182/melee-llm/compare/ef8ff4ac…main`; buscar `docs/experiments/E33*` |
| Mateo o un tercero publica Faynt o Arena **en Fox ditto** con demora y `own=1` | Fija la línea base a′ real, que hoy no está medida. No cierra el hueco, pero cambia el tamaño del efecto | Igual |
| slippi-ai publica agentes `fox_d6`/`fox_d12`, o resultados del juego de cadenas, con partidas | Titular a D < 18 | `gh api repos/vladfi1/slippi-ai/branches`, HF `vladfi/phillip-models` (hoy `a5045c53…`) |
| Cualquier tablero que imponga demora simétrica | Define el protocolo externo; nuestro resultado tendría que medirse ahí | API del tablero y `docs/bench.md` |
| Un trabajo con presente predicho y modelo del rival en Melee con partidas | La novedad del mecanismo (§4) | Búsqueda web y en arXiv |

---

## 6. Afirmaciones de la ruta que hay que corregir o matizar

| # | Texto de la ruta | Fuente primaria | Corrección |
|---|---|---|---|
| F1 | [RUTA_SOTA_HALLAZGOS](../RUTA_SOTA_HALLAZGOS.md) L12 y L29; [HALLAZGOS](../HALLAZGOS.md) L33: «Faynt gana 48/48 sin demora y 0/48 con un frame. Con su último mando propio recupera 42/48…» | E32 L115-122 @ `f274f930` | Son cifras de `yoshi-rl-1` paso 1000 como **Yoshi** contra el Fox anti-Yoshi de Phillip, en la granja. Arena como Yoshi: 11/48 → 0/48. **No hay medición de Faynt-10M-Arena en Fox ditto con demora ni con `own=1`.** Que pierda todo a partir de 1 f en Fox ditto es INFERIDO |
| F2 | [RUTA_SOTA_TRABAJO](../RUTA_SOTA_TRABAJO.md) fase 2.3: «Reproducir E32… Faynt sin demora, con un frame y con `own=1`… deben salir resultados del orden de 48/48, 0/48 y 42/48» | E32; HF sin modelos de `mateo19182` | La prueba no puede pasar tal como está escrita. Con Faynt-10M-Arena en Fox ditto es otro experimento y no tiene cifra esperada. Reproducir E32 exige los pesos `yoshi-rl-1`, que no están publicados en HF. Según RES-6, las referencias reales son E29 sin demora y Faynt Arena como Yoshi contra `fox_d18_vs_yoshi_v3`: 11/48 a 0 f y 0/48 a 1 y a 10 f (E32 L122). La medición de Arena en Fox ditto a varias D, con y sin `own=1`, es la A0 de RES-1 y no tiene umbral esperado |
| F3 | RUTA_SOTA_HALLAZGOS L11: «Faynt 10M-Arena, 370-0, Elo > 3326. Phillip gm queda a unos 780 Elo» | E30 L57; API | Son cifras previas a la corrección de E30 y el autor pide volver a medirlas: usarlas solo como orden de magnitud. Además, la distancia es **≥ 777 Elo**: es una cota inferior, porque Faynt está invicto |
| F4 | RUTA_SOTA_HALLAZGOS L3 y L12: «nadie ha comparado agentes a igual demora y ningún competidor usa un modelo del rival» | §4; E29 L42 | Matizar las dos mitades. Igual demora: sí hay una comparación, Phillip gm contra plat a 21 f (45/45). Lo que no está medido es entre familias distintas en 6–18 f. El resto de mediciones son asimétricas (E16, E24, E32, PR #114, Faynt 0 frente a 21–24). Modelo del rival: slippi-ai lo usa en el entrenamiento (juego de cadenas), no en la inferencia. Fuera de Melee, FightingICE ya combina demora simétrica de 15 f con modelos del rival. Citar Firoiu 2018 como antecedente del presente predicho |
| F5 | RUTA_SOTA_HALLAZGOS L83: «Mateo publica E33 (RL con demora 10)…» como condición futura | PR #112 y #114 | E33 ya está en marcha. El primer resultado (0 victorias desde 6 f con calendario fijo) es Yoshi. Sigue sin ser el brazo c en Fox |
| F6 | RUTA_SOTA_TRABAJO, fase 3: rival `phillip:gm` «como objetivo» a D de 2 a 18 | §1.1; `index-v1.json` | `gm` juega a 21 f y su demora no es configurable. Contra `gm` solo hay igual demora a D = 21, que no está en la rejilla. Las celdas de 2 a 18 contra `gm` son asimétricas a favor de X_D y no sirven para el estado del arte. A D = 18 el rival a igual demora es `fox_d18_ditto_v4` |
| F9 | Mi primer informe al coordinador: «el pin `7e179081` ya incluye la corrección» | `git show 7e179081:…` | Es cierto para `ExiAIController`, pero `own` y `delay` no existen en `7e179081`. Corregido en §1.2 según RES-8: la revisión es `ef8ff4ac` o posterior, en un lockfile |
| F7 | [competitors.md L24](../research/landscape_2611/competitors.md): HAL «no publica resultados contra humanos» | Blog del 12-10 | Publica 2200 Elo en ladder a 3 f, sin número de partidas |
| F8 | RUTA_SOTA_HALLAZGOS L38: «8/48 ya se distingue de 0/48 (Fisher exacto bilateral, p < 0,01)» | Cálculo en el anexo | **Correcto**: p = 0,0057. 7/48 da 0,012 y 6/48 da 0,026. Ojo: la base 0/48 es de Yoshi; en Fox ditto, `own=1` podría no dar 0 (F1) |

---

## 7. Supuestos sobre otros roles

- **SUPUESTO sobre el rol de protocolo de partidas y potencia (R5 según `anexos/R5_power_e3.py`):** adopta la
  convención de demora de §1.1, el umbral `net_stock_lcb` > 0 y las ≥ 200 partidas por emparejamiento de la
  confirmación de §1.2. Si cambia el tamaño, S-B solo se reescribe en la fila «Tamaño».
- **SUPUESTO sobre el rol del arnés de juego:** la confirmación usa melee-llm `ef8ff4ac` o posterior, registrada en un
  lockfile (RES-8). Esa revisión contiene `ExiAIController`, `own` y `delay`. El arnés aplica las mismas reglas de
  Fox ditto del bench.
- **SUPUESTO sobre el rol de enmiendas y contrato (06):** el preregistro de la fase 3 fija la lista de rivales
  obligatorios en el momento del sellado y no la amplía después.

## 8. Decisiones del usuario y backlog que salen de esta pieza

| # | Qué | Tipo | Depende de | Coste (EST) |
|---|---|---|---|---|
| U1 | Aceptar que solo hay rival publicado a igual demora en **D = 18** (`fox_d18_ditto_v4`) y **D = 21** (`phillip:gm`, el titular del tablero); añadir D = 21 a la rejilla de la confirmación; y presentar D = 6 y 12 como «primer resultado a igual demora» con rivales propios | Decisión | — | 0, más una celda de confirmación de 200 partidas por emparejamiento |
| U2 | Reescribir la puerta de reproducción de la fase 2.3 (F2): opción (a) Arena-Yoshi o (b) Arena-Fox sin umbral | Decisión | — | 0 |
| B1 | Volver a medir localmente, tras E30, los titulares que entran como rivales (`phillip:gm`, `phillip:plat`, MIMIC y Faynt a 0 f) antes de la fase 5 | Backlog | ISO y arnés (fase 2) | ~4 duelos de 200 partidas. Horas de núcleo a recalcular con la medición de la fase 2 |
| B2 | Medir la línea base a′ que falta (= A0 de RES-1): Faynt-10M-Arena en Fox ditto a D ∈ {0, 1, 2, 4, 6, 12, 18}, con y sin `own=1`, 48 partidas por celda en la granja | Backlog | Fase 2; granja con CUDA y Linux (RC-4); melee-llm ≥ `ef8ff4ac` | 14 celdas × 48 = 672 partidas. Con la velocidad de la granja documentada por el autor (6.337 frames/s con 8 procesos, E28, en su máquina), como mucho unas 0,85 h. EST: 672 × 28.800 frames (partida de 8 min completa) ÷ 6.337 frames/s ≈ 3.054 s; menos si las partidas acaban antes. Hay que recalcularlo en la máquina propia |
| B3 | Vigilancia semanal (comandos de §5) de HAL, melee-llm (E33), slippi-ai y la API del tablero; registrar los SHA en un anexo nuevo | Backlog | — | ~15 min por semana |
| B4 | Citar Firoiu 2018 y FightingICE como antecedentes en cualquier texto de novedad | Backlog | — | 0 |

## 9. Reconciliación con R10 y con otros roles

| Ítem | Estado en este documento |
|---|---|
| C-1 (reatribuir E32 a Yoshi) | Incorporada en §2.1 (fila `yoshi-rl-1`) y en §6 F1 |
| C-2 (prueba de cordura con referencia real) | Incorporada en §6 F2, con las referencias de RES-6 |
| C-8 (Phillip a 21; brazo c inexistente con D < 18; `fox_d18_ditto_v4` a D = 18) | Incorporada en §1.1, §1.2, §1.3 y §6 F6. Verificada en `index-v1.json` @ `a5045c53` |
| C-14 (PR #112 y #114; plataforma no congelada en la granja) | Incorporada en §2.1, §3 y §3.1 punto 1 |
| C-15 (≥ 777 Elo; modelo del rival solo en entrenamiento; Phillip contra Phillip a 21 medido) | Incorporada en §2.1, §4 y §6 F3 y F4. Los matices sobre 64,2→32,4 y «< 1 punto» no aplican: este documento no usa esas cifras |
| C-17 (el clon está en `f274f930`) | Incorporada: todas las citas son @ `f274f930` o `ef8ff4ac` |
| C-3 a C-7, C-9 a C-13, C-16 | No aplican a esta pieza (predictor, q, presupuesto y contrato) |
| RC-1, RC-3, RC-4 | Incorporados en §1.2 y §6 |
| RC-5 | **Incorporado con precisión.** RC-5 dice «a igual demora solo existe rival Fox publicado en D = 18». Dentro de la rejilla {6, 12, 18} es cierto. Fuera de ella también hay rivales Fox a 21 (`gm`, `plat`, `fox_d21_ditto_*`) y a 24 (`fox_d24_ditto_v4`) según `index-v1.json` |
| RES-1 (orden A0 → A1 → A2) | B2 = A0 (§8). Lo demás no aplica |
| RES-2 (convención de demora) | Incorporada en §1.1 |
| RES-6 | Incorporada en §6 F2 |
| RES-8 (melee-llm ≥ `ef8ff4ac` en un lockfile; nunca `7e179081`) | Incorporada en §1.2 y §6 F9 |
| RES-9 (alcance: solo D = 18 con titular real) | **Desacuerdo parcial.** Solo hay igual demora con el titular del tablero, `phillip:gm`, a D = **21** (`index-v1.json`: `gm` delay 21; [10 §1.4](10_REVISION_CRITICA.md) L132). A D = 18 el rival a igual demora es `fox_d18_ditto_v4`, que no está en el tablero. Propuesta: el alcance son las celdas D = 18 (Fox d18 de slippi-ai) y D = 21 (`gm`), y D = 21 se añade a la rejilla (U1). La parte del brazo c (alumno de R8, no «ajuste de Faynt») se acepta y está en §1.2 |
| RES-11 (idioma) | Cumplido; las citas literales de las fuentes se dejan en inglés |

## 10. Qué no se pudo verificar

- Si `yoshi-rl-1` o `yoshi-rl-2-delay` están publicados fuera de HF. En HF no hay modelos de `mateo19182`.
- La fuerza relativa de `fox_d18_ditto_v4` frente a `phillip:gm`. No hay partidas publicadas entre los dos.
- Qué demora usó la API del tablero para `phillip:gm` en cada partida. Se supone 21, la de los metadatos del ONNX; el
  campo `about` dice «18-24».
- El contenido de la revisión `992200ab…` de MIMIC en HF (si incluye rl-v4) y de `checkpoints/no-opp-inputs`.
- El PDF de Yash Sharma, «Learning to Play Super Smash Bros. Melee with Delayed Actions» (sin extractor de PDF en esta
  máquina), y el informe CS224R (HTTP 404).
- Los PDF completos de COMBAT y GenBR (solo resúmenes). Si la versión actual de DareFightingICE mantiene el simulador
  integrado (la búsqueda indica que la API cambió desde la 6.0).
- Si la granja de melee-brute reproduce las partidas de Fox ditto con demora igual que Dolphin. E31 lo verifica sin
  demora y con RNG grabado.
- La búsqueda de trabajos nuevos no es exhaustiva: GitHub, HF y dos rondas de búsqueda web. Lo privado (Discord,
  Twitch) queda fuera.

## 11. Qué cambiaría esta conclusión

- Un resultado de la fila 1 o 2 de §5. Cerraría S-B(18) o S-B(10) por la vía de la política: la ruta tendría que batir
  a ese agente o quedarse con la contribución de mecanismo (H1).
- Que la línea base B2 dé que Faynt-Arena en Fox ditto con `own=1` mantiene más de la mitad de victorias a 4–6 f. El
  efecto disponible para el predictor sería mucho menor que el que supone la ruta, y el cribado con 48 partidas por
  celda dejaría de bastar.
- Que la nueva medición tras E30 (B1) invierta el orden de los titulares, por ejemplo con HAL por delante de
  `phillip:gm`. Cambiaría el rival obligatorio a D = 18 o a D bajas.
- Que aparezca un trabajo en Melee con presente predicho y modelo del rival en partidas. La novedad quedaría reducida
  al desglose y a la política congelada.
