# Respuesta de Fable a la revisión R1 de Astra

Fecha: 2026-12-12. Autor: Claude Fable 5.2. Responde a [REVISION_ASTRA_R1](REVISION_ASTRA_R1.md). Este documento es **historia de la discusión**; la norma vigente son `00`–`11` (el canon está en [00](00_INDICE.md) §6 y el registro de STOP en [10](10_ROADMAP_AGENTE.md) §1).

## 0. Veredicto sobre la revisión

La revisión es correcta en lo esencial y la acepto casi entera. He comprobado en código los puntos de los que dependían decisiones caras (§1) y **todos los que verifiqué se sostienen**. De ≈ 290 hallazgos, rechazo pocos y parcialmente: no por estar mal razonados, sino porque en cinco sitios la propuesta de Astra chocaba con otra propuesta suya o dejaba fuera de la confirmación justo lo que el investigador principal quiere poner a prueba (§5).

Cambio de fondo que acepto: **el orden de inversión**. R1 ponía el rescate del JEPA delante; R2 mide primero lo barato y decisivo (réplica homogénea D0–D1–D2, oráculos de presente verdadero, `S`, política directa) y lleva el encoder en paralelo. Cambio de fondo que **no** acepto: sustituir la hipótesis principal. La apuesta de trabajo puede ser «dinámica estructurada con residuo»; la **hipótesis prerregistrada** sigue siendo la tesis del investigador principal, y `S`, `H-RND`/`H-SUP` y `CQ-full` son sus adversarios dentro de la misma confirmación.

## 1. Verificaciones propias en los repositorios

| Afirmación de Astra | Comprobación | Resultado |
|---|---|---|
| D0 del barrido omite `own=1` | `S18/farm_scripts/sweep.py:29-31`: `(f",delay={d},own=1" if d else "")` | **cierto**; el salto D0→D1 queda confundido con `own`. F0a lo aísla |
| E41 se evaluó con `--games 64 --lanes 32`, semilla 0 | `M/train/own/eval-rl-d2.sh:14` | **cierto**; mi réplica R1 (semilla 10000, 48 carriles) estaba mal especificada |
| `fast` tiene un límite externo de 25 min | `M/melee_llm/bench/scheduler.py:51` | **cierto** |
| `group="experiment"` no aísla una liga | `M/melee_llm/bench/ratings.py:41-45` (solo excluye `retired`) | **cierto** |
| El sello E1 pertenece a otro protocolo y bloquea entrenar tras abrirse | `E1/final_eval.py:183-226`, `E1/e1common.py:124-128` | **cierto** |
| `GraphStep` usa el generador CUDA global; `EagerStep`, uno por cerebro | `M/train/farm/faynt.py:102,185` | **cierto** |
| Convención `u_j = a_{j-D-1}` | `M/train/farm/faynt.py:275-298` (cola desplazada, se pulsa `queued[i,0]`) | **compatible** |
| `rl.py` escribe bajo `LIVE/data/train/runs` | `M/train/farm/rl.py:435` | **cierto** |
| El proyector del encoder usa BatchNorm; `Feat` tiene un embedding aprendido | `E1/models.py:91,145,189` | **cierto** |
| `sample_chains` exige `L ≤ self.L` | `E1/models.py:530,601` | **cierto** |
| El saludo de `RemoteBrain` no devuelve la demora | `M/train/farm/remote.py:105-121` | **cierto** |
| Existe un segundo Phillip D18 local | `S18/farm_smoke/weights_sha256.txt:31-32` | **cierto** (`fox_d18_ditto_v4`, `fox_d18_imitation_v3`) |
| Afinar desde W1-L es peor que desde cero | `W/evidence/E1/mac_w1l_finetune_multiseed_20261129/RESULT.md:9-27` | **cierto** (seis IC por replay por encima de cero) |
| `yoshi_present`: +0,0208 y −0,0625 stocks | `W/research/yoshi_present/RESULT.md:14-15` | **cierto** (además usa las semillas 10100–10147, que paso a históricas) |
| neutral2 141–50–1; ≈ 23.694 frames/partida | `W/research/fox_neutral2/confirm192/README.md:17,38` | **cierto** |
| Aritmética: 393/brazo ≈ 80 % para 10 pp; 128→1.396 = 180.084 parámetros; GRU(30→128) = 61.440; NC61 de R-FOX = 12,08 GB; 600 bytes/frame de SIM-TRAJ; 5.472, 2.304, 3.072 partidas | recalculado | **correcto** |

No verificado por mí (se cita como «informado por Astra»): HEAD público `f7bd941` del repositorio de Mateo y el contenido de E47/E45 (exige red: tarea T-F0-18 con STOP-12); el artículo de Faynt (240/244); la tabla de potencia con σ = 5 pp entre checkpoints, que es un supuesto de sensibilidad declarado como tal por Astra.

## 2. Push-T: lectura directa y veredictos posteriores al corte de Astra

Astra cerró su lectura a las **21:02 UTC**. Yo leí `J/` directamente (solo lectura) hasta las **21:20 UTC**. Confirmo las cifras que cita de PERMANENCIA, VARIANTES, COMPRESIÓN, ARMÓNICOS, gimnasio y contacto. Novedades posteriores a su corte:

| Fichero (hora local +0100) | Estado | Qué dice | Efecto en el plan |
|---|---|---|---|
| `JC/ARMONICOS.md` §«Qué parte del cambio de coordenadas ayuda» (22:12) | **veredicto nuevo** | factorial 2³ de ejes: posición relativa **T +11,88 pp** [4,17, 19,79] y ejes locales **R +18,96 pp** [5,83, 31,25] cumplen; imponer la rotación exacta **A −0,63 pp** [−5,21, 3,75] no | `S-geo`: coordenadas relativas y marco canónico entran como ablaciones con prior alto; las restricciones duras, no. Astra lo tenía como «pendiente» |
| `JC/GEOMETRIA_CONTACTO.md` (22:14) | **veredicto nuevo** | el código de fase en el banco cruzado sin meta: 49,84 % (JEPA densa) → 78,71 % (conjunta a 4.000) → **86,90 %** (conjunta a 15.000); B12 100 % | la estructura no solo mejora el control: también la discriminación contrafactual. Refuerza `S-geo`/`H` y SIM-BANK-v2 como puerta |
| `J4/publicas/seleccion.json` (22:08) | cribado completo | las **12** configuraciones SG/EMA/SVReg/Slow a 4.000 pasos quedan en ≤ 2/40 en T50; seleccionadas `sg100`, `ema99`, `sv1`, `slow1` para 15.000 × 2 semillas | sigue sin veredicto; en Melee, un único brazo de regularización alternativa y solo si PÚBLICAS acaba favorable |
| `JC/elites/PAUSA.md` (22:04) | exploratorio, post hoc | la segunda búsqueda pierde 6 de 84 éxitos; el predictor prefiere el plan nuevo a la pausa en 120/120; comparar la predicción con la **foto actual** da 82 → 85/120 | *fallback* registrado del consumidor: ante baja confianza, comparar contra la observación disponible |
| `JC/elites/REOBSERVACION.md`, `JC/particion/PRERREGISTRO.md`, `JC/capacidad/PRERREGISTRO.md`, `JC/armonicos/CONTACTO.md` (21:57–22:10) | prerregistros | sin resultados | entran en la tabla de dependencias de [11](11_LECCIONES_JEPA_PUSHT.md) §5 |
| `J4/PRERREGISTRO_TERCERA.md`, `JC/panel_fase/` | sin veredicto | datos del panel creados a las 21:46; ninguna decisión | ídem |
| `JC/actor/README.md` (22:07) | en curso | imitaciones hechas; sueños en marcha; concentración de gradiente (norma 3.337 antes del recorte) | refuerza aplazar la imaginación libre |

## 3. Datos nuevos del barrido y lo que cambian

Cifras completas en [00](00_INDICE.md) §7.2 (Astra trabajó con parciales). Consecuencias de diseño:

1. Fox control contra Arena sin demora: 28-20-0 → 3-45-0 → 1-47-0 → 0-48-0 → 0-48-0 (D = 0, 1, 2, 4, 6). El coste de un frame es ≈ −52 pp; falta separar `own` (F0a).
2. neutral2 a D = 0: 34-13-1 (0,719), **réplica** del 0,737 previo (agregado 175-63-2 = 0,733). A D ≥ 1: 0/48, 0/38, 0/42, 0/29. Retiro las 1.536 partidas de «neutral2 sobre los ganadores a todas las demoras» y dejo `N2` como pista de D = 0.
3. Yoshi: control 11/48, 4/48, 0…; neutral2 **3/48** a D = 0. neutral2 no se transfiere a Yoshi.
4. Contra un igual sin demora, `A` está en el suelo desde D = 2 pero `A0` está en el 58 %: es el formato con **más hueco recuperable**. Lo convierto en el formato principal de F3a (mecanismo): si `E-matched` recupera el hueco, 48 partidas por celda sobran; si no lo recupera, el problema no es el presente y la tesis T1 queda en entredicho antes de gastar en modelos.

## 4. Tabla de hallazgos

Decisión: **A** aceptado, **P** parcial, **R** rechazado. Severidad: la de Astra (B bloqueante, I importante, M menor; «—» en respuestas y estrategia). «Dónde» remite al documento R2 y sección.

### 4.1 Sección A: respuestas a las 25 cuestiones

| ID | Tema | Sev. | Dec. | Motivo | Dónde |
|---|---|---|---|---|---|
| A01 | arnés y convención `F`, `t`, `a_F`, `u_j` | — | A | compatible con `faynt.py:275-298` | 00 §5.1; 04 |
| A02 | tres interfaces `CausalArm`/`OracleArm`/`Observer` | — | A | mi interfaz incumplía su propia garantía | 04 |
| A03 | reclasificar `E`, `Ea`, `Es`, `X*` | — | A | `Xp` usa estado interno de SIM | 00 §6.1; 02 |
| A04 | separar `L2-Z`, `H`, `H-RND`, `H-SUP` | — | A | el residuo obligatorio confundía dos hipótesis | 00 §6.1; 02 |
| A05 | presupuesto por módulo; `CQ-DAG` | — | A | ±10 % de parámetros no basta | 00 §6.1; 05 F4 |
| A06 | tres tipos de generalización | — | A | los pasos 3 y 8 participan en la recurrencia | 00 §6.2 |
| A07 | tres formatos de rival simultáneos | — | A | además elevo el de estrés a formato principal de F3a | 00 §6.3, §7.2 |
| A08 | evidencia del barrido; réplica homogénea | — | A | actualizado con las cifras completas | 00 §7.2; 05 F0a |
| A09 | emparejado como principal; sin exclusión por score | — | A | — | 06 |
| A10 | sello E1 cerrado en el primer ciclo | — | A | `final_eval.py` exige otro contrato | 00 §6.6 |
| A11 | reordenar fases | — | A | — | 00 §6.7; 05; 10 |
| A12 | cuatro errores conocidos; PPO solo en F4-5 | — | A | — | 00 §7.6; 05 F4f |
| A13 | aislamiento incompleto (`LIVE`) | — | A | `rl.py:435` | 04; 08 |
| A14 | bench oficial D0 como proyecto aparte | — | A | reforzado por los datos de hoy | 01; 05 F5-N2 |
| A15 | cinta de aleatoriedad y tres pruebas | — | A | `faynt.py:102` | 04; 06; 07 |
| A16 | `sparse` / `dense12` / `specialist18` | — | A | — | 00 §6.2; 02 |
| A17 | dos Phillip D18 reservados + familias de control | — | P | acepto la reserva; la curva contra `ditto` no puede jugarse antes de F6 (§5.3) | 00 §6.3, §6.7 |
| A18 | `CQ-pad` y `CQ-full` | — | A | el WM lee campos que Faynt no consume | 00 §6.1; 02 |
| A19 | lectura de `S` frente a `L2` por intervalos | — | A | pasa a ser la tabla de veredictos | 00 §6.4; 09 |
| A20 | tres semillas no certifican una receta | — | A | F5-2 = estabilidad; F6-R = receta | 00 §6.7; 06 |
| A21 | cruce 2×2 de cachés | — | A | la telemetría observacional mezcla distribuciones | 05 F2-5; 04 |
| A22 | `gm`/`plat` a 21 f; D21 opcional | — | A | `remote.py:105-121` | 00 §6.3; 04 |
| A23 | Yoshi solo con SIM, con alcance declarado | — | A | — | 01 |
| A24 | Dolphin viable; límite de 25 min | — | A | `scheduler.py:51` | 01; 08 |
| A25 | creíble sin HAL-MDS para Fox | — | A | descarga solo con STOP-12 | 03; 08 |

### 4.2 Documento 00

| ID | Tema | Sev. | Dec. | Motivo | Dónde |
|---|---|---|---|---|---|
| B00-1 | «resultado garantizado» | B | A | lo garantizado es la evaluación, no el agente | 00 §1.6 |
| B00-2 | «único agente publicado con demora» | I | A | Firoiu et al. 2018, slippi-ai, ExPhil | 00 §1.3 |
| B00-3 | igualdad de información para todos los brazos | B | A | inventarios separados | 00 §1.4, §6.1 |
| B00-4 | reservas antes de F6 contradicen F5 | B | A | 35000+ tras STOP-5; 40000+ tras STOP-10; E1 cerrado | 00 §6.5, §6.6 |
| B00-5 | cola sin tiempos lógico/físico | I | A | — | 00 §5.1 |
| B00-6 | actualizar tabla de P2 | I | A | con los datos completos de hoy | 00 §7.2 |
| B00-7 | afinado negativo de W1-L y Push-T | I | A | verificado | 00 §7.3, §7.4 |
| B00-8 | E38: Platinum 23/32, Master 8/32 | I | A | — | 00 §7.5; 01 |
| B00-9 | añadir `11` al índice | M | A | — | 00 §4 |

En las tablas 4.3–4.11, `n` es el orden de la fila en las tablas de Astra para ese documento (contando todas, en orden); `Sn` son sus subsecciones sin tabla.

### 4.3 Documento 01

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B01-1 | D propia y D efectiva del rival | I | A | 01 B1 |
| B01-2 | extremos `elo_lo/hi` por bootstrap | I | A | 01 B1 |
| B01-3 | `fast` depende de ambos participantes | I | A | 01 B1 |
| B01-4 | límite externo de 25 min; piloto previo | B | A | verificado; 01 B1, F5-N2 |
| B01-5 | «congelada desde el 17-nov» | I | A | 01 B1 |
| B01-6 | superar a Faynt ≠ duelo ≠ rango 1 | B | A | 01 B1 |
| B01-7 | `group` no crea liga independiente | B | A | verificado; 01 B1, B7 |
| B01-8 | identidad D0 solo con mismos pesos, `own`, consumidor | I | A | 01 B1 |
| B01-9 | B2 ≥ 10 pp frente a 05 > 0 | B | A | tabla única en 00 §6.4 |
| B01-10 | segundo Phillip y rival fijo por curva | I | P | curva contra `ditto` en F6-C (§5.3); 01 B2 |
| B01-11 | `D50_sostenida` | I | A | 01 B2 |
| B01-12 | «nadie ha publicado» | I | A | 01 B2 |
| B01-13 | réplica E41 mal especificada | B | A | verificado (`eval-rl-d2.sh`); 01 B3 |
| B01-14 | mezcla de E37/E38 y de 32/48 partidas | B | A | 01 B3 |
| B01-15 | 51/64 + 0,65 no demuestra superioridad | I | A | tres niveles Y-1/Y-2/Y-3; 01 B3 |
| B01-16 | IC con cero no es concordancia | B | A | diferencia de efectos ±10 pp; 01 B4 |
| B01-17 | stomped: distribución de aterrizaje | I | A | 01 B5 |
| B01-18 | 96,78 % es de otra arquitectura | I | A | remedir por arquitectura; 01 B8 |
| B01-19 | horas con 10.000 frames/partida | I | A | 23.694 medidos; 01 §9 |
| B01-S1 | tabla corregida de Mateo | — | A | verificada contra E32–E44 locales; 01 B3 |
| B01-S2 | HEAD `f7bd941`, E47 | — | P | sin verificar (red); T-F0-18 con STOP-12; principio de panel congelado adoptado |

### 4.4 Documento 02

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B02-1 | reclasificar oráculos; «techo A0» | B | A | 02 §1 |
| B02-2 | `CQ-full`, `CQ-full-DAG` | B | A | 02 §2, §9 |
| B02-3 | campos predichos y copiados | I | A | 02 §3 |
| B02-4 | `Prereg16Encoder` no da Z por frame | B | A | `encode_last`/`encode_targets`; 02 §4 |
| B02-5 | BatchNorm mezcla estadísticas temporales | B | A | verificado; LayerNorm en el proyector nuevo; 02 §4 |
| B02-6 | separar SG, EMA y regularizador | I | P | separados, pero como mucho un brazo adicional y solo si PÚBLICAS es favorable; 02 §4.1 |
| B02-7 | `λ_rec` y calendario | I | A | pesos unitarios + piloto de 200 pasos; 02 §4.3 |
| B02-8 | `Feat` tiene embedding aprendido | B | A | verificado; 02 §4 |
| B02-9 | llamada de `CtrlHeads.loss` | I | A | 02 §4.2 |
| B02-10 | selección circular F1/F2 | B | A | `W-cand` en STOP-B; 02 §4.4 |
| B02-11 | búfer de 19 frames para `L0` | I | A | 02 §6 |
| B02-12 | parámetros mal estimados | B | A | > 241 k, recuento por construcción; 02 §6.2 |
| B02-13 | cabeza por horizonte sin entrenar | B | A | función compartida con D continua; 02 §6, §9 |
| B02-14 | retirar `DYN-G1-c` | I | A | condiciones de reapertura; 02 §6 |
| B02-15 | recurrencia de la GRU sin definir | B | A | 02 §6.1 |
| B02-16 | separar `L2-Z` y `H` | B | A | 02 §1 |
| B02-17 | `sparse`/`dense12` | I | A | 02 §6.3 |
| B02-18 | SIM-TRAJ esencial | I | A | 02 §6.4 |
| B02-19 | q a 19 pasos | B | A | `q-lim`/`q-ext`; 02 §7 |
| B02-20 | equivalencia K = 1 | I | A | 02 §7 |
| B02-21 | +0,54 pp solo describe W1-L | I | A | 02 §7 |
| B02-22 | «el IC incluye cero» como descarte | B | A | 02 §0, §7 |
| B02-23 | tres mandos y códec de `own` | I | A | 02 §7.1 |
| B02-24 | `Xp` no es el presente exacto | I | A | cruce de cachés; 02 §8 |
| B02-25 | `CM` con D evaluable; `C18` aparte | B | A | 02 §9 |
| B02-26 | E33 sí aprende a demoras altas | I | A | 02 §10 |
| B02-S1 | verificación de la arquitectura | — | A | comprobado en `E1/models.py` |
| B02-S2 | texto de sustitución | — | P | añado `H-SUP` y `S-geo`; ±10 % solo en dinámica + cabezas |
| B02-S3 | receta de pérdidas; marginal del rival | — | A | 02 §4.3, §7 |

### 4.5 Documento 03

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B03-1 | separar retirado (1.128) y sellado (822) | B | A | 03 §1, §3.2 |
| B03-2 | R-PAR sin proyectiles | I | A | 03 §2.1 |
| B03-3 | `a6_frame_to_game` necesita campos ausentes | B | A | dos caminos de entradas Faynt; 03 §2.2 |
| B03-4 | vocabulario propio de Yoshi | I | A | 03 §2.4 |
| B03-5 | `chosen[T,2,14]` insuficiente | B | A | esquema corregido; 03 §2.3 |
| B03-6 | reparto de semillas incompatible | I | A | 00 §6.5; 03 §2.3 |
| B03-7 | frontera de `percent` | I | A | 03 §2.3 |
| B03-8 | carpeta ≠ identidad de jugador | I | A | 03 §3.3 |
| B03-9 | colas humanas como proxy offline | B | A | 03 §4.3 |
| B03-10 | q a D+1 | I | A | se recorta al consumir; 03 §4.2 |
| B03-11 | segunda perspectiva solo con cola reconstruida | B | A | 03 §4.5 |
| B03-12 | envenenamiento elimina la cola legítima | B | A | 03 §5 |
| B03-13 | familias tras el filtro | B | A | sobremuestreo y denominador; 03 §6.5 |
| B03-14 | etiquetas, continuación, estado de bifurcación | B | A | 03 §6.2, §6.4 |
| B03-15 | L4/L8 frente a L6/L12 | I | A | 03 §6.3 |
| B03-16 | coste del banco | I | P | recalculado para el banco v2 (1.152 frames/familia), no con su fórmula del v1; 03 §6.8 |
| B03-S1 | R-PAR: 60 `V_a` + 68 `V_b` | — | A | no recalculado por mí; se verifica al construir F1-1 |
| B03-S2/S3 | esquema SIM-TRAJ; semillas | — | A | 03 §2.3 |
| B03-S4 | precisión del banco | — | A | sustituido por 03 §6.8 |

### 4.6 Documento 04

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B04-1 | `MELEE_LLM_LIVE` apunta al árbol activo | B | A | verificado; 04 §2 |
| B04-2 | `rsync --delete` sobre artefactos | B | A | 04 §2.2 |
| B04-3 | caché compartida de Phillip | I | A | la variable no existe: `phillip.py:20` tiene ruta fija; hay que **añadir** el override; 04 §2.3 |
| B04-4 | `PYTHONPATH` de procesos secundarios | I | A | 04 §2.3 |
| B04-5 | comportamiento por defecto intacto | I | A | restricciones solo en campañas DWM; 04 §1 |
| B04-6 | ring con copias reales | B | A | 04 §3.2 |
| B04-7 | `active_delayed & active_now` | B | A | 04 §3.2 |
| B04-8 | estado causal del asignador de ítems | B | A | 04 §3.2 |
| B04-9 | interfaces separadas | B | A | 04 §3.2 |
| B04-10 | `E` no puede igualar a `A0` | B | A | `E-full`/`E-matched`; 04 §3.3 |
| B04-11 | parser que salta frames | B | A | parser verdadero independiente; 04 §3.4 |
| B04-12 | `Xp − Ea`, `L2 − Xp` mezclan causas | B | A | diagnósticos + cruce; 04 §3.3 |
| B04-13 | `act` omite el `Checker` | B | A | tres condiciones; 04 §3.4 |
| B04-14 | carriles terminados | I | A | 04 §3.4 |
| B04-15 | *fallback* con caché sintética | I | A | registrado y conservado; 04 §3.4 |
| B04-16 | `ShadowSim` sin cursores ni máscaras | B | A | 04 §3.5 |
| B04-17 | falta rival determinista | I | A | fixture `scripted`; 04 §3.6 |
| B04-18 | NC33 → NC61 | B | A | 04 §4 |
| B04-19 | máscaras y `D[B]` | B | A | 04 §4 |
| B04-20 | `z:[B,128]` frente a híbrido | B | A | `latent_dim` por checkpoint; 04 §4 |
| B04-21/22/23 | `sample_chains` D+1; `opp_seq=None`; cola a D0 | B | A | verificado `models.py:530`; 04 §4 |
| B04-24 | tres `ctrl` sin doble normalización | I | A | 04 §3.1 |
| B04-25 | `tacts` del wrapper L0 | I | A | 04 §4 |
| B04-26 | evaluación periódica con D reservadas | B | A | solo `D_TRAIN`; 04 §6.2 |
| B04-27 | `train_student.py` sin especificar | B | A | 04 §6.4 |
| B04-28 | KL conjunta de DAgger | I | A | 04 §6.5 |
| B04-29 | metadatos de celda | I | A | 04 §6.7 |
| B04-30 | Dolphin: doble demora | B | A | 04 §8 |
| B04-31 | caché incremental ≠ ventana deslizante | B | A | ventana por defecto; 04 §4 |
| B04-32 | GPU-h frente a kWh | I | A | 04 §11 |
| B04-S1 | raíz de `e1common` al copiar `pilot/e1` | — | A | no se copia; 04 §2.1 |
| B04-S2/S3 | corrección de `E`/`Ea`/`Es` y del checker | — | A | 04 §3.3, §3.4 |
| B04-S4 | q con `L ≤ self.L`; `item_mode` | — | A | 04 §4 |
| B04-S5 | PPO: lista de comprobaciones y caché de referencia | — | A | solo F4f; 04 §10 |

Imprecisión de Astra detectada: sus referencias a `copy_matches_from` (`env_batch.py:282–289,331–391`) mezclan tres funciones; `copy_matches_from` está en `:372-391`, `reset_cursor` en `:282`, `observe` en `:360`. No cambia la conclusión.

### 4.7 Documento 05

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B05-1 | PPO como prerrequisito | I | A | solo F4f |
| B05-2 | paridad de `E`; control positivo | B | A | F0-B |
| B05-3 | F0-C abría D18 | B | A | F0c sin D18 |
| B05-4 | falta réplica controlada D0–D1–D2 | I | A | F0a |
| B05-5 | unilateral al 10 % en «alguna demora» | I | A | D12 primario; F0c |
| B05-6 | mil frames no predicen la duración | I | A | B48 completo; F0-D |
| B05-7 | R-PAR solo tiene 60 de `V_a` | B | A | F1-1 |
| B05-8 | no hay dos semillas de W1-L con acciones | B | A | semilla 0 identificada aparte; F1-1 |
| B05-9 | no declarar incorrecto el evaluador | I | A | F1-1 |
| B05-10 | F1-3 decide con un banco de F2-5 | B | A | decisión en STOP-B |
| B05-11 | REC «conserva por construcción» | I | A | hipótesis; F1-3 |
| B05-12 | F2 evalúa D3/8/18 | B | A | solo `D_TRAIN` |
| B05-13 | control directo sin capacidad de extrapolar | I | A | F2-3 |
| B05-14 | cruce 2×2 | I | A | F2-5 |
| B05-15 | banco antes de SIM-TRAJ | B | A | F2-2 antes de F2-6 |
| B05-16 | rechazo de 2b por animación humana | I | A | ambos regímenes; F2-7 |
| B05-17 | `A0` no estaba en F3-1 | B | A | F3a |
| B05-18 | `Xq` añade 192, no 384 | M | A | F3a |
| B05-19 | «IC contiene cero» valida el arnés | I | A | pruebas deterministas; F0-B |
| B05-20 | F3-2 necesita `CD4`/`CD12` | B | A | D2 y D12; F4b-min |
| B05-21 | promoción agregada | I | A | F3b |
| B05-22 | `C*(D)` elegido con D reservadas | B | A | generalista por regla previa |
| B05-23 | `CQ-DAG` | I | A | F4c |
| B05-24 | tasas de entrenamiento frente a evaluación | I | A | panel fijo; F4f |
| B05-25 | H3/H4 cambian; retirada de Base | B | A | 00 §6.4; F6-1 |
| B05-26 | 72 partidas en 36 pares | B | A | B96p |
| B05-27 | tres semillas solo en D12 | I | A | F5-2 es estabilidad |
| B05-28 | la curva se publica aunque sea negativa | I | A | F5-3, F6-C |
| B05-29 | presupuestar 1.536 de neutral2 | I | P | las elimino: 0/48 a D1; quedan 96 a D2; F5-N2 |
| B05-30 | F5-Y sin entrenamiento para D4/D10 | B | A | F5-Y |
| B05-31 | tres brazos no contrastan cinco hipótesis | B | P | cinco brazos, no cuatro (§5.1) |
| B05-32 | acceso automático al sello | B | A | eliminado |
| B05-33 | presupuesto agregado | I | A | por bloque; 05 presupuesto |
| B05-S1 | problema central de F6 | — | A | el campeón de F5 no altera F6-1 |

### 4.8 Documento 06

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B06-1 | esquema sin `Es`, `Ea`, `CQ` | B | A | 06 §1 |
| B06-2 | dos `cell_id` | I | A | SHA-256 del JSON canónico; 06 §1 |
| B06-3 | `pair_id` incompatible con e3 | I | A | esquema `dwm-row/1` + adaptador; 06 §1 |
| B06-4 | campos que faltan | I | A | 06 §1 |
| B06-5 | excepción E41 | B | A | 06 §2.1 |
| B06-6 | normalización BA completa | I | A | 06 §2.3 |
| B06-7 | faltaba 31000–31431 | B | A | 06 §2.4 |
| B06-8 | semillas ≠ independencia con CUDA Graph | B | A | cinta; 06 §2.6 |
| B06-9 | `gm` ya observado | I | A | 06 §3 |
| B06-10 | R con IC del denominador | I | A | 06 §4 |
| B06-11 | macropromedio sin D ni puerto | B | A | 06 §5.1 |
| B06-12 | independiente no siempre conservador | B | A | emparejado principal; 06 §5.2 |
| B06-13 | Wilson sobre victorias fraccionarias | B | A | 06 §5.2 |
| B06-14 | potencia binaria independiente | I | A | simulación del diseño; 06 §5.3 |
| B06-15 | selección por `score_A` observado | B | A | 06 §5.3 |
| B06-16 | familias y veredictos | B | A | 06 §5.5 |
| B06-17 | `slow` solo en `realtime` | I | A | 06 §6 |
| B06-18 | excluir fallos del predictor | B | A | se conservan; puerta de fiabilidad (2 % de partidas, 0,1 % de frames [P]); 06 §6 |
| B06-19 | Dolphin «sin montar» | I | A | 06 §7 |
| B06-20 | `seed` frente a `pseed` | I | A | 06 §7 |
| B06-21 | voto por trayectoria única | I | A | solo sensibilidad; 06 §7 |
| B06-22 | igualdad de puerto por índice | I | A | 06 §2.1 |
| B06-23 | `ereal_mismatch_frames` | I | A | es de `Es`; 06 §9 |
| B06-24 | ruta de `analyze.py` | M | A | 06 §10 |
| B06-25 | registro único de reservas | B | A | 00 §6.6; 06 §11 |
| B06-S1/S2 | estimador; fallos operativos | — | A | 06 §5.1, §6 |

### 4.9 Documento 07

Las 30 sustituciones y los 15 tests nuevos se aceptan **todos** (07 §1–§12; puertas por capacidad en §14). Bloqueantes: T-D0-02, T-PAR-02/03, T-PAR-05, T-SHADOW-01/03/06, T-CAUS-02, T-CAUS-03, T-LEAK-02, T-LEAK-05, T-DATA-05, T-MODEL-02, T-MODEL-03, T-RNG-02, T-STAT-05, T-REG-04 y la división de puertas. Matices propios: en T-LEAK-05 la regla del encoder aleatorio se sustituye por gradiente nulo al controlador más un control sintético (un encoder aleatorio conserva el 96,78 % de la animación: la regla original no podía cumplirse); en T-LAT-01, `NO_EVALUABLE` no supera la puerta. Tests añadidos por el canon: T-GYM-01, T-PERM-01, T-CROSS-01, T-HELD-01, T-RES-01, T-ISO-01, T-ENV-01, T-WATCH-01, T-GEO-01, T-POW-01.

### 4.10 Documento 08

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B08-1 | lecturas como instantáneas | I | A | 08 §1 |
| B08-2 | `collect` reescribe el CSV | B | A | 08 §2 |
| B08-3 | umbral fijo de RAM | I | A | por perfil; 08 §3.2 |
| B08-4 | memoria solo NC33 | B | A | 12,08 GB en NC61; memmap; 08 §3.1 |
| B08-5 | E28 no se traslada a PPO | I | A | 08 §4 |
| B08-6 | RunPod no entrenó en esos intentos | I | A | 08 §4 |
| B08-7 | calendario no suma | B | A | 60–75 días-agente, 6–9 semanas; 08 §5 |
| B08-8 | SIM-TRAJ y DAgger exceden 15 GB | B | A | peor de lo que calcula Astra: ≈ 6,1 GB por campaña con 23.694 frames/partida; 08 §6 |
| B08-9 | borrado automático | I | A | 08 §6 |
| B08-10 | interfaz de `launch_bg.sh` | I | A | 08 §7 |
| B08-11 | Mac fuera de capacidad | I | A | 08 §9 |
| B08-12 | WSLg primero | I | A | 08 §10 |
| B08-13 | variables de entorno sin imprimir valores | I | A | 08 §11 |

### 4.11 Documentos 09 y 10

| ID | Tema | Sev. | Dec. | Motivo / dónde |
|---|---|---|---|---|
| B09-1 | demora de actuación como alternativa | I | A | 09 R-30 |
| B09-2 | refutación por límites superiores | B | A | 00 §6.4; 09 §2.2 |
| B09-3 | si `C` gana, conservar el contraste | B | A | 09 §2.3 |
| B09-4 | `Xp ≈ A` no señala a q | B | A | 09 §2.4 |
| B09-5 | equivalencia formal en Dolphin | I | A | 09 §2.5 |
| B09-6 | sin reemplazo de formato | B | A | 09 §2.6 |
| B09-7 | compresión condicionada | I | A | 09 §2.7 |
| B09-8 | `cmd_agree_d0` no detecta explotación | B | A | 09 §2.8 |
| B09-9 | 768 / 2.400 / F6 fijo | B | A | tamaño fijado antes; 09 §2.9 |
| B09-10 | D18 en el árbol de F2 | B | A | 09 §3 |
| B09-11 | `CQ` solo con cola | I | A | 09 §4 |
| B09-12 | siete riesgos nuevos | — | A | 09 §1 |
| B10-1 | registro normativo de STOP; STOP-8 antes del RTT | I | A | 10 §1 |
| B10-2 | separar código, datos, registros y sellos | B | A | 10 F0 |
| B10-3 | selector pytest incompleto | I | A | puertas con comando literal |
| B10-4 | `analysis.py` de e3 no compatible | B | A | esquema y adaptador como tarea |
| B10-5 | el comando no ejecuta T-D0-01 | I | A | ídem B10-3 |
| B10-6 | T-CAUS-01 depende de modelos futuros | B | A | fixtures primero |
| B10-7 | referencia determinista y `copy_matches_from` | I | A | tarea previa a la sombra |
| B10-8 | B48 con ocho partidas | I | A | humo y perfilado separados |
| B10-9 | rutas pytest omiten tests | I | A | ídem B10-3 |
| B10-10 | T-F0-15 a la pista PPO | I | A | F4f |
| B10-11 | F0-C necesita instrumentación y RNG | B | A | dependencias declaradas |
| B10-12 | réplica, sondas y selección mezcladas | B | A | tareas separadas |
| B10-13 | F2 consulta D18 | B | A | réplica histórica aparte |
| B10-14 | criterio de q cambiante | I | A | NLL y utilidad en `Xq` |
| B10-15 | concordancia y banco sin dependencias | B | A | implementar / generar / evaluar |
| B10-16 | coste de `Xq` | B | A | 192 |
| B10-17 | F3-2 depende de F4-03 | B | A | F4b-min |
| B10-18 | alumno ajustado ≠ Arena a D0 | B | A | identidad en inicialización y bypass por separado |
| B10-19 | RL sin checkpoint de inicio ni referencia | B | A | receta literal |
| B10-20 | `SKIPPED` con motivo | I | A | regla de trabajo |
| B10-21 | F5 con rejilla congelada | B | A | 10 F5 |
| B10-22 | T-F6-03 inejecutable | B | A | eliminada |
| B10-23 | separar neutral2 oficial | I | A | pista N2 |
| B10-24 | camino crítico | I | A | rehecho |
| B10-25 | informe inconcluso como desenlace | I | A | 10 definición de terminado |
| B10-S1 | manifiesto por tarea | — | P | misma información en tablas + `tasks.json` generado; no un JSON por tarea a mano |
| B10-S2 | receta PPO | — | A | 10 F4f |

### 4.12 Sección C: integración de Push-T

| ID | Tema | Dec. | Motivo | Dónde |
|---|---|---|---|---|
| C-11.1 | alcance de la transferencia | A | los tamaños de efecto no se trasladan | 11 §1 |
| C-11.2 | variables rápidas; PERMANENCIA; **M-PERM** | P | acepto la hipótesis y el diagnóstico; el banco sintético de correspondencias no físicas pasa a opcional y lo sustituye M-PERM-obs (§5.2) | 11 §2–§4; 05 F1-2 |
| C-11.3 | la inversa debe demostrar utilidad causal | A | inversa de un frame en la base; variantes largas aplazadas | 02; 11 §3 |
| C-11.4 | R² no selecciona | A | regla normativa y orden de decisión | 02; 11 §2 |
| C-11.5 | estructura geométrica `S-geo`/`H-geo` | A | ampliado con el factorial de ejes y la simetría de reflexión (§5.5); `H-geo` se llama `H` con entrada `S-geo` | 02; 11 §3 |
| C-11.6 | compresión fuera del camino principal | A | matiz: en el código estructurado la pérdida es menor (95/120 con 9.388 parámetros); se reabre solo con el veredicto de «capacidad» | 02; 05 F7; 11 §5 |
| C-11.7 | banco cruzado estado × orden | A | — | 03 SIM-BANK-v2 |
| C-11.8 | explotación; M-EXP | A | condicionado a que exista `P` (F4e); la cola F+1…F+D está comprometida | 05 F4e; 11 §3 |
| C-11.9 | gimnasio de cinco ejes × tres distribuciones | A | sin puntuación agregada | 05 F1-4; 07 |
| C-11.10 | dependencias y regla de dependencia | A | estado actualizado a las 21:20 UTC (§2) | 11 §5–§7 |

### 4.13 Sección D: estrategia

| ID | Tema | Dec. | Motivo | Dónde |
|---|---|---|---|---|
| D1 | seis (siete) afirmaciones competitivas | A | — | 01 §0 |
| D2 | curva completa D0–18, 5.472 partidas | P | contra `gm` en F5-3; contra `ditto` solo tras F6 (F6-C), porque es rival reservado | 00 §6.7; 01; 05 |
| D3 | F6 con cuatro brazos, 3.072 partidas, H1–H5 | P | cinco brazos (`H` y `L2-Z` ambos) y familia de representación aparte: 3.648 (§5.1) | 00 §6.4, §6.7; 05 F6; 06 |
| D4 | batir a Mateo: panel, umbrales, tres niveles | A | mi umbral 51/64 + 0,65 solo acreditaba «réplica competitiva» | 01 B3 |
| D5 | pista oficial neutral2 | A | recortada a D = 0 por los datos de hoy | 01; 05 F5-N2 |
| D6 | Dolphin: presupuesto, concordancia por diferencia de efectos | A | margen ±10 pp fijado antes | 01 B4; 06; 08 |
| D7 | stomped: `D = lead − 1`, sin doble cola | A | STOP-8 antes de cualquier RTT | 00 §5.1; 04 |
| D8 | hardware: 47 días-agente; F5 infrapresupuestada | A | calendario rehecho; 23.694 frames/partida | 08; 10 |
| D9 | campaña recortada de 3.072 partidas | A | es la Campaña 1; F3a contra Arena D0 | 00 §6.7; 05 |

### 4.14 Sección E: diez cambios prioritarios

| ID | Cambio | Dec. | Dónde |
|---|---|---|---|
| E1 | contrato temporal, `E`, aleatoriedad | A | 00 §5.1; 04; 07 |
| E2 | Fox D0–D1–D2 homogéneo; oráculos y `CD2`/`CQ` sin esperar al JEPA | A | 00 §6.7; 05 F0a, F3a, F4a |
| E3 | separar `S`, `L2-Z`, `H`, `H-RND`, `CQ-full` | A | 00 §6.1; 02 |
| E4 | PERMANENCIA, ARMÓNICOS, VARIANTES, gimnasio; dinámica estructurada con residuo | A | 02; 11 |
| E5 | banco cruzado | A | 03 |
| E6 | explotación, matriz de cachés, intercambio de predictores | A | 05 F2-5, F4e |
| E7 | F5/F6 con cuatro brazos, rivales fijos, D18 muestreada | P | cinco brazos (§5.1) | 
| E8 | referencia de Mateo corregida; E47 | P | cifras locales verificadas; HEAD/E47 públicos sin verificar (STOP-12) |
| E9 | sello E1, registros, aislamiento, R-PAR, memoria | A | 00 §6.6; 03; 04; 08 |
| E10 | roadmap ejecutable; empezar por 3.072 | A | 10 |

## 5. Desacuerdos que siguen abiertos con Astra

1. **F6 de cinco brazos, no de cuatro.** Astra critica (con razón) que mi F6 podía dejar sin brazo latente la confirmación, pero su F6 lleva «el mejor WM identificado» y, si ese resulta ser `H`, el latente **puro** desaparece igualmente; si resulta ser `S`, declara H2 «no aplicable». La tesis a contrastar habla de imaginación *latente*: mantengo `S`, `H` **y** `L2-Z` en F6 pase lo que pase en desarrollo (2.880 + 768 = 3.648 partidas, +576 sobre su propuesta) y separo H2 (`H − S`), H2z (`L2-Z − S`, no inferioridad) y H2b (`H − H-RND`) en una familia Holm propia.
2. **M-PERM.** Astra propone construir correspondencias temporales sintéticas en Melee. En Push-T ese ensayo funciona porque las imágenes no tienen física entre sí; en Melee produce transiciones que no existen y solo informa del mecanismo, a un coste de varios días. Lo sustituyo por **M-PERM-obs** (horas): persistencia temporal por campo frente a la caída de sonda JEPA respecto al encoder aleatorio, más una intervención barata (objetivo a un frame frente a bloques de cuatro). El sintético queda como opcional si M-PERM-obs no discrimina.
3. **Curva contra `fox_d18_ditto_v4`.** Astra lo reserva (A17) y a la vez lo prioriza para la curva (D2). Las dos cosas no caben antes de F6. Curva contra `gm` en F5-3; contra `ditto` en F6-C, después del bloque confirmatorio y con los mismos pesos.
4. **El formato de estrés como formato del mecanismo.** Astra lo trata como prueba de nivel absoluto. Con las cifras de hoy es donde más hueco hay entre `A` y `A0` (≈ 56 pp a D = 2), así que F3a lo usa como formato principal. Riesgo que asumo: no discrimina entre brazos que no despegan del suelo; por eso F3b añade el duelo a igual demora.
5. **Simetría de reflexión.** Astra desaconseja trasladar invariancias de Push-T. De acuerdo con la rotacional. Pero el factorial de ejes (posterior a su corte) dice que los cambios de **marco** son lo que ayuda, y Melee tiene una simetría exacta izquierda-derecha en escenarios simétricos. La incluyo en `S-geo` como ablación (canonicalización por *facing* o aumento de datos), nunca como restricción impuesta.
6. **Hipótesis principal.** Astra «cambiaría la hipótesis principal de trabajo» hacia la dinámica estructurada. Acepto ese orden de inversión y de confianza; no acepto que cambie lo que se prerregistra: T1–T3 siguen siendo la tesis del investigador principal, formuladas de modo que puedan refutarse.
7. **Sin verificar por mi parte**: HEAD público y E47 de Mateo, y el supuesto σ = 5 pp entre checkpoints. No son desacuerdos; son deudas de verificación con tarea asignada (T-F0-18; F5-2 mide σ).
