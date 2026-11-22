# R9 · Riesgos, licencias y publicación de la ruta hacia el estado del arte con demora

**Conclusión:** la ruta puede ejecutarse en local sin conflicto de licencia evidente. Pero un resultado con demora solo se puede *publicar* de forma verificable si se resuelven tres cosas. (1) melee-llm, melee-brute y melee-sim-light no tienen licencia, así que el arnés no se puede redistribuir: se publican SHA, comandos y registros, no código ajeno ni parches que lo contengan. (2) La restricción de Faynt no está en su LICENSE, que es MIT puro: está en la ficha de Hugging Face («Offline use only. Do not use or adapt Faynt for Slippi Online»). Hay que respetarla y propagarla: ninguna partida de Faynt ni de un derivado suyo por Slippi Online, tampoco por Direct Connect. (3) Toda q derivada de Faynt, Phillip o HAL está contaminada respecto a nuestra validación y a la reserva, porque esas políticas se entrenaron sobre los mismos volcados de ranked. El corpus propio no contiene códigos de conexión, UID ni nombres reales en las 204 partidas comprobadas. Lo que hay que limpiar antes de publicar es el historial de git del propio repositorio.

Segunda pasada:
- **Alcance de la afirmación.** Una afirmación de estado del arte solo es publicable con simetría a D = 18 contra `phillip:fox_d18_ditto_v4`. Las celdas de D = 6 y 12 se publican como asimétricas (§5.2).
- **Revisión del arnés.** Se fija en un lockfile (§5.1).
- **Requisitos para jugar.** Además de la ISO hacen falta Linux, CUDA y el toolchain (§3).
- **Línea base de Faynt Fox.** Con demora no está medida, y es un riesgo de validez de primer orden (§6 C4).

> **Aviso.** R9 no es abogado y este documento no es asesoría jurídica. Las filas marcadas **⚖ confirmar** requieren confirmación del autor o de un asesor antes de publicar pesos, replays o código, o antes de afirmar un resultado en público. Todo es lectura de ficheros y de API a 2026-11-22. No se descargó ningún peso, dataset ni ISO.

Etiquetas: SOPORTADO (fichero leído o comprobación con artefacto), INFERIDO, PENDIENTE, PROPUESTA, DESCONOCIDO. Claims en [claims/R9.jsonl](claims/R9.jsonl).

## 1. Tabla de licencias de lo que la ruta usa o podría usar

Método: `gh api repos/<repo>` (campo `license.spdx_id`), listado de la raíz en el SHA indicado (`gh api repos/<repo>/contents/?ref=<sha>`), lectura del LICENSE o del README crudo, y API de Hugging Face (`/api/models/<id>`, `/raw/<sha>/README.md`, `/raw/<sha>/LICENSE`). En los clones locales se usó `ls sources/<repo>`. Ausencia de LICENSE = todos los derechos reservados por defecto. **No es permiso** para redistribuir ni, en sentido estricto, para usar (⚖ confirmar).

### 1.1 Código

| Pieza | URL · SHA leído | Licencia (literal / fichero) | Uso en la ruta | Etiqueta |
|---|---|---|---|---|
| melee-llm | github.com/mateo19182/melee-llm · inventario `7e179081c6cbab139d860c998b1452ad3dee047c`; clon local en `f274f930508af32498912d4583ed6040c7d196b9`; HEAD remoto hoy `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` | **Sin LICENSE** en la raíz de los tres SHA (solo `README.md`); `license: null` en la API. El autor lo dice en `docs/bots.md` L46 (sobre HAL) y `docs/simulator.md` L7 («no license file, so we don't redistribute it», sobre melee-sim-light) | Arnés de juego, runner, `bot_faynt.py`, bench y granja `train/farm/` (la única con demora impuesta, RC-4). Revisión fijada: `ef8ff4ac` o posterior registrada en el lockfile (RES-8, §5.1); nunca `7e179081`, donde `delay=N` y `own` no existen (RC-3) | SOPORTADO |
| melee-brute | github.com/mateo19182/melee-brute · `9662ec973b9e077ff7b0ff89d6db950f53c11653` (HEAD = clon) | **Sin LICENSE**. `CONTRIBUTING.md` L114-116: «Licensing for the original project code and the imported source needs to be settled before a public release; there is currently no repository-wide license grant.» `BRUTE.md` L153: «The simulator has no license file. Its author agreed to this fork being published on GitHub.» | Simulador exacto, brazo b-exacto, E4/E5 | SOPORTADO |
| melee-sim-light | github.com/kyhavlov/melee-sim-light · `eea7b5fbcd0243baf4c1956d52f3e1d0f536edc4` | **Sin LICENSE** (solo `README.md`) | Base de melee-brute; `sim_env` de slippi-ai | SOPORTADO |
| slippi-ai / Phillip | github.com/vladfi1/slippi-ai · `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` | `LICENSE`: «MIT License / Copyright (c) 2020 Vlad Firoiu» | Rival `phillip:*`, receta con demora (brazo c) | SOPORTADO |
| Phillip histórico | github.com/vladfi1/phillip · `114aea4c446b31359c5637b271db52b200440caa` | **Ambigua**: `LICENSE` = «GNU GENERAL PUBLIC LICENSE Version 3» frente a `setup.py` L39 `license='MIT'` | No se usa; solo como referencia | SOPORTADO |
| libmelee | github.com/vladfi1/libmelee · `bce21f09984b286e6d36bfd2939e4cd4691f94c2` (instalado 0.47.6 = `2d63e7ee…`, según `deliverables/SOURCE_AUDIT.md`) | LGPL-3.0 (`LICENSE.txt`; API `LGPL-3.0`) | Interfaz Dolphin | SOPORTADO |
| Slippi Dolphin | github.com/project-slippi/dolphin · `accd20faa0017338654783e5e3421969e8ddf056` | `COPYING` + `LICENSES/`; API `NOASSERTION`. GPL-2.0+ según los avisos de Faynt-Tournament | Emulador (fases 2–5) | SOPORTADO (fichero presente); texto no leído |
| Faynt-Tournament | github.com/Na00s/Faynt-Tournament · `d20961761814caf01f5db19c945d00ab757730ea` | `LICENSE` MIT «Copyright (c) 2026 Frisson Labs». `THIRD_PARTY_NOTICES.md`: el parche de Dolphin es GPL-2.0-or-later y «Separately supplied dependency source, model weights, datasets, game images and emulator binaries: The respective providers' terms apply». **No contiene la restricción offline** | Runtime nativo de Faynt (`bot_faynt.py` L1-4) | SOPORTADO |
| Faynt-Benchmarks | github.com/Na00s/Faynt-Benchmarks · `39bc007537501c16d6e2dac6f2bcaafe3b84a8c9` | MIT; README L115-117 igual que el anterior; sin restricción offline | Referencia | SOPORTADO |
| MIMIC | github.com/erickfm/MIMIC · `3691f534194f9c2ec52f131c8ab96e3d8674c3fa` | MIT (`LICENSE`). **`setup.sh` L117-140 descarga una ISO de Melee de una URL de terceros si no existe** (`curl -L -o melee.zip` en L129) | Rival MIMIC fox (fase 2) | SOPORTADO |
| HAL | github.com/ericyuegu/hal · `37045d974116405dd690efea6109a1d83a2da868` | **Sin LICENSE** (solo `README.md`) | Rival y protocolo O65 (H4) | SOPORTADO |
| le-wm | github.com/lucas-maes/le-wm · `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` | `LICENSE` MIT «Copyright (c) 2026 Lucas Maes». La copia parcial en `pilot/e1/lewm_module.py` L1-15 conserva el aviso | SIGReg/ARPredictor (W1-L) | SOPORTADO |
| Reyn | github.com/frisson-labs/Reyn · `93fa52742e43a3115a990211b3aebb31671d8fdc` | MIT + `THIRD_PARTY_NOTICES.md` | No previsto | SOPORTADO |
| peppi-py / peppi | github.com/hohav/peppi-py `6d639dc13752fc6712e188738e3ea090d658bc3b` · hohav/peppi `b3099d5f14f10b0c9cadf5edb20632e843adfe50` | MIT (API) | Parser de la tubería E0/E1 | SOPORTADO (solo API) |
| slippi-wiki SPEC | github.com/project-slippi/slippi-wiki · `3a85ce8b1f2dae1b487b2529a43c80f5de5885a3` | CC0-1.0 (API) | Offsets del parser propio | SOPORTADO (solo API) |
| mrcal17/melee-sim | github.com/mrcal17/melee-sim · `a6fa8d6bcc3b6b246b6a86413963a31a4710f729` | API `NONE`; hay una carpeta `licenses/` sin LICENSE en la raíz (no se leyó su contenido) | Posible alternativa de simulador | DESCONOCIDO |
| **Este repositorio** | Kripta-Studios/melee-world-model-research, rama `main` | **Sin LICENSE** (`ls LICENSE*` vacío) | Lo que publicaríamos | SOPORTADO |

### 1.2 Pesos (Hugging Face, solo ficha y lista de ficheros)

| Modelo | SHA de la ficha hoy | Licencia declarada | Restricciones o avisos literales | Formato y riesgo de carga |
|---|---|---|---|---|
| `frisson-labs/Faynt-10M-Arena` | `96929127f522c3fe3fc4721bb6fd6f0236e06888` (igual que en `SOURCE_AUDIT`) | `license: mit` (README L2); `LICENSE` = MIT puro, sha256 `6a6444a7…f891f39`. `THIRD_PARTY_NOTICES.md` L3 y L31: los pesos son MIT, y juego, emulador, agentes externos y datasets se rigen por sus propios términos | README L33 (ver §2) | `checkpoint.pt` (pickle) y `model.safetensors`; `modeling_faynt.py` se ejecuta con `trust_remote_code=True` (README L160) |
| `frisson-labs/Faynt-10M-Expert` | `2314a8c675503f8325653b6dc407b8d4ef6d62c4` (**no estaba fijada**: `SOURCE_AUDIT` §2 X02) | MIT | README L33, idéntica | Igual |
| `frisson-labs/Faynt-75M-Arena` y los Base | 75M-Arena `5622f2d95753f5f6c58facd7cd9f40e4f5d3c982`; 10M-Base `c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee`; 75M-Base `0d438036c233129d2df652481cdf2843c48683df` | MIT | 75M-Arena L33, idéntica; las Base no se leyeron | Igual |
| `vladfi/phillip-models` | `a5045c5347ec6788a0d6f0801cb8483b3e8d47ce` (sin cambios) | `license: mit` | Ninguna en la ficha. El README del código (slippi-ai L5) dice: «Do not run Phillip or any other bots on the Slippi Ranked or Unranked ladders.» | ONNX fp16; `index-v1.json` con sha256 por modelo |
| `erickfm/MIMIC` | `992200ab91bd402894b0e9d5183304c956aaa15d` (**cambió**: `SOURCE_AUDIT` fijó `f49879b67abb64cd7fa76ea033f846fee45571e5`) | MIT («see the MIMIC repo's `LICENSE`», README L258-260) | README L241-245: «Do NOT adapt it for Slippi Online Unranked or Ranked» | `model.pt` (pickle) |
| `ericyuegu/hal-base-250m-rc` | `e7fb8378ae15011cb0a414c16a8e5ac8b951fa63` | `LICENSE` MIT «Copyright (c) 2026 Eric Gu» | Pesos MIT, pero el código de inferencia (repo HAL) no tiene licencia | `.hal` y `model.safetensors` |
| `frisson-labs/Reyn-26C` | `6a46ac79f33f80e00c262e8e91abd6cb9c38f4cf` | MIT | L24 y L115: aviso de juego online que la ficha declara «guidance; the MIT license terms are unchanged» | — |
| Checkpoint de Slippi-AI sin demora | — | **No público**: la ficha de Faynt (L251) agradece que se lo «privately supplying» | No disponible para el brazo c | — |

### 1.3 Datos

| Fuente | SHA | Licencia literal | Datos personales | Etiqueta |
|---|---|---|---|---|
| `erickfm/melee-ranked-replays` (nuestro corpus de 3.660 y la reserva de 822) | `ef54ddc230e01373ff2a179b49a7e559af788081` (sin cambios; `gated: false`) | README L129-132: «MIT. Replays were originally published by the Slippi/ranked community in anonymized form; this is a re-sharded redistribution for ML convenience.» | Anonimizados en origen (ver §4) | SOPORTADO; los derechos de origen (volcados de Fizzi) son DESCONOCIDOS ⚖ |
| `ericyuegu/hal-mds-dataset` | `46ca723efd1de791c06300ed62c9278ecdb2f34a` | `license: other`, sin texto | README L100-102: `player_codes.jsonl.gz` con «Slippi connect codes for the players in the `pro/` games» | SOPORTADO. **No usar** (ya excluido: `decision/DECISION.md` §6 #7) |
| Datos de slippi-ai | — | No publicados; README L52: «anonymized ranked collections (link in the Slippi discord)» | — | DOCUMENTADO POR EL AUTOR |
| Tablero `melee.m19182.dev/api/bench` | respuesta de hoy sha256 `7ef47a46f83b35bd4a639265b31556fb064a06b4e34adae413e1f4332af44242` | Sin licencia ni términos | Nombres de entrantes (bots y LLM). `human:mateo` está reservado e inactivo | SOPORTADO. Se pueden citar las cifras con atribución. Volcarlo entero no está cubierto por ninguna licencia ⚖ |
| Melee (juego, ISO y datos extraídos) | md5 de la ISO esperada `0e63d4223b01d9aba596259dc155a174` (melee-llm README L7 @7e179081) | © Nintendo / HAL Laboratory (ficha HAL MDS L122) | — | SOPORTADO |

El tablero sigue congelado. `standings.generated` vale 1794914445.3, igual que en `research/landscape_2611/leaderboard_snapshot.json`. Las secciones `standings`, `status`, `categories`, `clocks` y `groups` de hoy coinciden campo a campo con esa copia, y `status.rebuilt` = «from writeup/snapshot.json». SOPORTADO.

## 2. La restricción de Faynt

**Texto literal**, en la ficha de Hugging Face de Faynt-10M-Arena, `README.md` L33 en el SHA `96929127f522c3fe3fc4721bb6fd6f0236e06888` (idéntico en 10M-Expert `2314a8c6…` L33 y en 75M-Arena `5622f2d9…` L33):

> **Offline use only.** Do not use or adapt Faynt for Slippi Online. The [Slippi Online rules](https://github.com/project-slippi/slippi-launcher/blob/main/src/renderer/components/slippi_online_rules/slippi_online_rules.messages.ts) prohibit macros and bots. Use local matches and offline research environments.

Las reglas enlazadas, en `project-slippi/slippi-launcher` @ `38a027d5d891e0a38e3b92f6260f85e43837ccc4`, `slippi_online_rules.messages.ts` L14, dicen: `rule4: () => "Macros and bots are not allowed."`.

**Dónde NO está:** en el `LICENSE` del repositorio de Hugging Face (MIT sin cláusulas añadidas), en `THIRD_PARTY_NOTICES.md` ni en los repos de GitHub Faynt-Tournament y Faynt-Benchmarks. La misma ficha anima a adaptar el modelo en L221: «Use this checkpoint for structured-state game-agent research, replay prediction, training-stage comparisons, and further adaptation.»

**Lectura (INFERIDO, ⚖ confirmar).** La licencia es MIT y la frase es una condición de uso declarada por el autor fuera del texto de licencia. A diferencia de Reyn, cuya ficha (L115) dice expresamente que su aviso es «guidance», la de Faynt no aclara si su frase obliga. La postura prudente es tratarla como vinculante, porque reproduce una regla de la plataforma que sí nos obliga como usuarios de Slippi Online.

| Uso | ¿Permitido? | Condiciones |
|---|---|---|
| **Política envuelta** (A0, brazos A1 de R10 y brazos de `03_PREDICTOR_DEL_PRESENTE.md`) | Sí, en local: Dolphin local, `--mode sim` o la granja | Nunca por Slippi Online, **tampoco Direct Connect**. melee-llm sí permite jugar a Faynt por Direct Connect (`docs/netplay.md` L3, L7 y L66-68 @7e179081: «every player spec … except `cpu:N`»; «Faynt 10M on the CPU (8 ms) is borderline»). Ese camino queda prohibido para Faynt y sus derivados. La H4 «en Dolphin con plazo estricto» debe ser Dolphin local con dos agentes en la misma máquina |
| **Derivar q de Faynt** (copia o destilación de su distribución de mandos) | Sí por licencia | Riesgo científico grave (§6, C1): Faynt se entrenó con 839.942 replays de `erickfm/melee-ranked-replays` (ficha L104), la misma fuente que nuestro corpus y nuestra reserva. Una q derivada de Faynt no se puede evaluar en nuestra validación ni en la reserva como si fuera independiente |
| **Ajustarlo o destilarlo** (alumno nuevo de R8, fase 4; RES-9 dice que el brazo c para Fox con D < 18 es ese alumno, no «un ajuste de Faynt») | Sí: es «adapt», y la prohibición solo cubre adaptarlo *para Slippi Online* | Si el alumno parte de los pesos de Faynt o aprende de sus etiquetas (maestro DIDA), lo trato como derivado: hereda la frase y el aviso MIT y `THIRD_PARTY_NOTICES`. Si se entrena desde cero sin etiquetas de Faynt, no es derivado de los pesos (INFERIDO ⚖). Las partidas generadas en la granja de melee-llm (sin licencia) plantean el mismo problema que en L1 |
| **Publicar resultados** (tasas, márgenes, registros por partida) | Sí | Atribuir a Frisson Labs con el SHA exacto. Las cifras de Mateo se citan como DOCUMENTADO POR EL AUTOR y con su sujeto correcto. E32 (48/0/42/20/0) es el paso 1000 **Yoshi** `yoshi-rl-1`, no publicado, en la granja; Faynt Arena publicado, en Yoshi, da 11/48 → 0/48 (RC-1). No se puede publicar como cifra de Faynt Fox |
| **Publicar pesos derivados** | MIT lo permite con el aviso de copyright | Incluir `LICENSE` MIT de Frisson Labs, `THIRD_PARTY_NOTICES.md` (avisos de slippi-ai y MIMIC), la frase «Offline use only…» literal, el linaje (SHA de base), los datos de ajuste y su origen. Si el ajuste usó partidas generadas con melee-brute o melee-sim-light (sin licencia), no está claro si eso grava el resultado ⚖ confirmar. Opción prudente: publicar solo el código y el método, o pedir permiso |

Hay además dos riesgos de seguridad al cargarlo. `bot_faynt.py` L52 (en `f274f930`; L35 en `7e179081`) hace `AutoModel.from_pretrained(str(path), trust_remote_code=True)`, que ejecuta `modeling_faynt.py` descargado. Y `checkpoint.pt` es pickle. Mitigación: descargar solo con `--revision <SHA>`, guardar el sha256 de cada fichero y revisar `modeling_faynt.py`, `faynt_native.py` y `tensor_batch.py` antes de la primera carga. Preferir `model.safetensors`.

## 3. ISO NTSC 1.02: dónde hace falta

La ISO no es el único requisito: la demora impuesta solo existe en la granja (RC-4). Columnas añadidas en la segunda pasada (C-9).

| Paso (orden RES-1: A0 → A1 → A2/fase 1; luego fases 3–5) | ¿ISO? | ¿Linux? | ¿CUDA? | Por qué |
|---|---|---|---|---|
| Fase 0 (snapshot, sonda de colapso, envoltorio, evaluador, búsqueda) | No | No | No (opcional) | Solo replays y checkpoints propios |
| A2 / fase 1 (q-seq, q-act, predictor directo, W1-L), puerta offline | No | No | Sí en la práctica (4090 o GPU local) | Offline sobre `.slp`. Es la única pieza que se puede hacer en esta máquina Windows sin ISO |
| A0 (Faynt Fox medido con y sin `own=1` y con demora) | **Sí** | **Sí** | **Sí** | La demora solo existe en `train/farm/faynt.py`, que carga el modelo con `.cuda()` (L224 @`f274f930` y @`ef8ff4ac`). La granja de Phillip importa `fcntl` (`train/farm/phillip.py` L26), que no existe en Windows. Datos del simulador extraídos de la ISO (melee-brute README L52-57; melee-llm `docs/simulator.md` L7 y L116, 118 MB) |
| A1 (presente exacto del simulador: b-exacto-persist, b-exacto-Phillip-cola, b-exacto-imitación) | **Sí** | **Sí** | Sí si usa la granja | Take-back y búsqueda de melee-brute: «need Linux: they use page protection and `fork`» (`BRUTE.md` L152; también L19). Toolchain: «Python 3.11+, GCC, GNU Make and binutils, and your own NTSC 1.02 ISO» (`BRUTE.md` L13) |
| Prueba de cordura del arnés (RES-6: E29 sin demora; Arena Yoshi contra `fox_d18_vs_yoshi_v3`, 11/48 → 0/48) | **Sí** | **Sí** | **Sí** | Granja |
| Fase 3 (cribado y confirmación) | **Sí** | **Sí** | **Sí** | Granja y simulador; la confirmación en Dolphin solo necesita la ISO. `cpu:9` solo existe en Dolphin: el simulador lanza `ValueError("... the simulator has no in-game CPU")` (`melee_llm/sim/runner.py` L25-28, RC-2) |
| Fase 4 (alumno con demora, RL en el simulador) | **Sí** | **Sí** | **Sí** | Datos del simulador y granja |
| Fase 5 (duelos con `phillip:fox_d18_ditto_v4` y `phillip:gm` en Dolphin) | **Sí** | Según el build de Dolphin | Opcional | Dolphin local, nunca netplay |

**Riesgo legal (⚖ confirmar).** Solo vale una ISO volcada de un disco propio. Descargarla de terceros, que es lo que hace `MIMIC/setup.sh` L129, es con toda probabilidad una infracción y **no se debe ejecutar ese script**. melee-llm ya lo advierte en `docs/bots.md` L81: «Its `setup.sh` **downloads a Melee ISO**: never run it». La licitud del volcado para uso propio depende de la jurisdicción: en la UE hay una excepción de copia de seguridad para programas, pero R9 no la ha contrastado para este caso. La ISO, los datos que se extraen de ella (`data/` de melee-sim-light) y cualquier volcado de memoria del juego **no se publican nunca**.

**Riesgo de reproducibilidad.** Un verificador externo necesita su propia ISO con el mismo md5 (`0e63d422…`). Hay que registrar el md5 de la ISO usada y el sha256 de `data/` extraído, sin publicar ninguno de los dos ficheros. Lo que no dependa de la ISO, como los registros por partida y los `.slp` propios, debe bastar para auditar la estadística sin rejugar. Para rejugar, el verificador necesita además Linux, CUDA y el toolchain: hay que publicar la versión de cada uno (§5).

## 4. Privacidad de los replays

**Qué puede contener un `.slp`** (slippi-wiki SPEC @3a85ce8b L108-115 y L601-613): Nametag (0x161), Display Name (0x1A5, «if using Slippi Online»), Connect Code (0x221), Slippi UID de Firebase (0x249, ≥ 3.11.0) y, en los metadatos UBJSON, `startAt`, `playedOn` y `players.N.names.{netplay, code}`.

**Comprobación propia (SOPORTADO).** Se leyeron las 204 partidas de E0 que están en train o val en `split_v1` y en `split_v1_E1`, sin tocar test ni la reserva. El script no imprime ningún valor: [script](anexos/R9_pii_check.py) · [salida](anexos/R9_pii_check_output.txt).

| Campo | Resultado (408 jugadores) |
|---|---|
| Display Name | 408/408 = etiqueta de nivel anonimizada (`Platinum`/`Diamond`/`Master Player`) |
| Connect Code / UID / Nametag | 0 no vacíos |
| Metadatos `startAt`, `playedOn`, `names`, `netplay`, `code` | 0 presentes |

**Cómo los trata la tubería propia (SOPORTADO).**
- `pilot/e0/parse_a6.py` L138-150: el `meta_json` de cada `.npz` guarda sha1, puertos, `start_seed`, colocaciones, temporizador y UCF. No copia nombres ni códigos.
- `pilot/e0/stream_filter.py` L89-130: `classify` solo lee la cabecera técnica.
- `evidence/E0/stream_manifest.jsonl` y `evidence/E1/stream_manifest.jsonl` guardan el nombre original del miembro (`{rango}-{rango}-{24 hex}.slp`). El significado de ese sufijo es DESCONOCIDO: puede ser un seudónimo estable del volcado. Según `evidence/A6/DATA_AND_TIME.md` L18 también aparece en HAL MDS, que permite cruzar ficheros pero no da códigos de las partidas `ranked`.
- Los `.slp` originales se conservan fuera del repositorio (`D:/melee-data/slp`, 288; `D:/melee-data/e1/slp`, 3.660) y no están en `git ls-files`.

**Antes de publicar, anonimizar o retirar:**
1. **Replays propios de partidas en Dolphin o netplay.** Slippi escribe el Display Name, el Connect Code y el UID de la cuenta con sesión iniciada. Hay que pasar `R9_pii_check.py` a cada `.slp` antes de publicarlo y poner a cero los offsets 0x1A5/0x221/0x249 y `metadata.players.*.names`, o publicar solo `.npz` con el esquema A6. Si juega una persona, hace falta su consentimiento por escrito.
2. **Historial de git del propio repositorio.** 33 commits tienen como autor un correo personal (no se reproduce aquí). Los demás usan la dirección noreply. Si el repositorio es o se hará público, el correo ya está expuesto. Decide el usuario: reescribir el historial antes de abrirlo, o aceptarlo.
3. **Registros con rutas y usuario local.** `evidence/A7/measurements/commands.log` (116 apariciones), `evidence/E0/timing/commands.log` y otros llevan el usuario del servidor y rutas `/srv/mail` o `/home/kripta` (31 ficheros). Es poco sensible, pero conviene normalizarlo en la versión publicada. No se encontraron tokens ni claves con el patrón buscado, que no es exhaustivo. `D:/melee-data/runpod_auth/` está fuera del repositorio y no debe empaquetarse nunca.
4. **No usar** `player_codes.jsonl.gz` de HAL MDS ni las carpetas `pro/` (datos personales identificables).

## 5. Qué publicar para que una afirmación con demora sea verificable

El tablero público está congelado y no impone demora (§1.3), así que la verificación depende entera de lo que publiquemos (PROPUESTA):

| Artefacto | Contenido mínimo | ¿Se puede publicar? |
|---|---|---|
| Código propio | `pilot/` y el envoltorio de demora (`Agent` del predictor), con un LICENSE propio | Sí, **después de que el usuario elija licencia** (hoy no hay) ⚖. Conservar el aviso MIT de le-wm |
| Revisiones de terceros | SHA de melee-llm, melee-brute (**uno solo**), melee-sim-light, slippi-ai, libmelee (versión y tag), Dolphin (build y sha256), Faynt-Tournament | Solo los identificadores. **No** vendorizar melee-llm, melee-brute, melee-sim-light ni HAL, **ni parches en forma de diff** que reproduzcan su código. Para cambios como «pasar el `World`», describir la interfaz o pedir licencia o permiso a Mateo |
| Pesos de rivales y política | ID de HF + SHA + sha256 por fichero (Faynt-10M-Arena `96929127…`, Expert `2314a8c6…`; `phillip-models` `a5045c53…` + nombre y sha256 de `gm.onnx` y `plat.onnx` según `index-v1.json`; MIMIC `992200ab…`) | Basta con enlazarlos; redistribuirlos lo permite MIT, pero no hace falta |
| Pesos propios (q, predictor directo) | Checkpoint + config + sha256 | Sí, si el usuario acepta que el entrenamiento salió de un corpus con derechos de origen desconocidos ⚖ |
| Configuraciones y plan sellado | Plan de celdas, regla K, criterios de paso, `preregistration.sha256` | Sí |
| Semillas | Semilla por partida (agente, emulador o sim, asignación de puertos y escenario) | Sí |
| Registros por partida | Una fila por partida: agentes, demora D, semilla, puerto, escenario, modo (sim/Dolphin, plazo), resultado, stocks, fps, estado (`ok`/`slow`/`void`), sha256 del `.slp` | Sí |
| Replays propios `.slp` | Partidas bot contra bot del cribado y la confirmación | Sí tras la anonimización del §4. Son entradas y estado del juego, no recursos de Nintendo (INFERIDO, ⚖) |
| Versión del tablero | sha256 de la respuesta de `/api/bench` (hoy `7ef47a46…`), `standings.generated` y fecha | Sí: hash y cifras citadas, no la copia íntegra |
| Entorno | md5 de la ISO, sha256 de `data/`, SO, CPU, versiones | Hashes sí; ficheros no |
| Corpus | Revisión `ef54ddc2`, lista de sha1 por split y los sellos ya existentes (`evidence/E1/independent_test_seal.json`) | Listas sí; los `.slp` del corpus no (se remite a HF) |

### 5.1 Lockfile del arnés (RES-8)

Fichero propuesto `ops/route_lock.json`, escrito antes de la primera partida de A0 y sellado con su sha256 en el preregistro de E3 (PROPUESTA). Campos mínimos:

| Pieza | Valor fijado hoy o qué registrar |
|---|---|
| melee-llm | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` (PR #114) o posterior; nunca `7e179081` (RC-3). Volver a clonar en ese SHA: el clon local está en `f274f930` |
| melee-brute | Un solo SHA para todo (hoy HEAD `9662ec973b9e077ff7b0ff89d6db950f53c11653`; el pin de melee-llm era `090e54b0…`). Registrar el que use `pyproject.toml` en el SHA elegido de melee-llm |
| melee-sim-light | `eea7b5fbcd0243baf4c1956d52f3e1d0f536edc4` + sha256 del árbol `data/` extraído |
| slippi-ai / libmelee | `5ada33e9…` / versión instalada y su tag (0.47.6 = `2d63e7ee…`) |
| Faynt | `frisson-labs/Faynt-10M-Arena@96929127…`, `Faynt-10M-Expert@2314a8c6…` + sha256 de `model.safetensors`, `checkpoint.pt` y cada `.py` remoto |
| Phillip | `vladfi/phillip-models@a5045c53…` + nombre, demora y sha256 de `fox_d18_ditto_v4`, `gm` y `plat` según `index-v1.json` |
| MIMIC | `erickfm/MIMIC@992200ab…` + sha256 de `fox/model.pt` |
| Dolphin | Build, sha256 del binario y SHA del código |
| Entorno | md5 de la ISO (`0e63d422…` esperado), SO y núcleo, versión de CUDA y del driver, torch, GCC y Make, Python |
| Tablero | sha256 de `/api/bench` (hoy `7ef47a46…`) y `standings.generated` |

### 5.2 Qué publicar según el alcance de la afirmación (RES-9)

| Alcance | Qué se puede afirmar | Publicación mínima adicional |
|---|---|---|
| **D = 18, rival a igual demora** (`phillip:fox_d18_ditto_v4`, 18 frames; RC-5) | Es la única celda con titular real y simetría de demora. Afirmación: «a D = 18, el agente X supera a Phillip Fox d18 en las mismas condiciones» | Todo lo de §5 y §5.1. Además: el sha256 exacto del ONNX `fox_d18_ditto_v4` y su campo `delay` leído de los metadatos; prueba en el registro de que la demora efectiva del agente propio es 18 en la convención de RES-2 (el mando elegido tras leer F llega en F+1+18), con una traza por partida de F de lectura y F de aplicación; partidas con cambio de puerto y escenario; plan sellado antes de jugar |
| **D = 6 y 12 contra Phillip (21 frames) u otro rival**: celdas asimétricas | No hay rival Fox publicado a esa demora. Afirmación como mucho: «con D impuesta, X frente a un rival con demora R ≠ D». Nunca «estado del arte a igual demora» | Una columna `delay_self` y otra `delay_opp` por partida (no una sola `D`); la etiqueta «asimétrica» en el título de cada tabla y en el resumen; la demora del rival sacada de los metadatos ONNX, no supuesta. Si el brazo c es el alumno nuevo de R8, publicar su receta, semillas y checkpoints o declararlo no publicable si deriva de Faynt y de la granja sin licencia (§2) |
| **A0, línea base Faynt Fox** (hoy sin medir, RC-1) | Una medición nueva: Faynt Arena Fox, con y sin `own=1`, a cada D | Una fila por partida con la variante y el SHA; no se compara con E32 (otro personaje y otro modelo) |

**No se publica:** ISO, `data/` extraído, código o diffs de melee-llm, melee-brute, melee-sim-light y HAL, `player_codes` de HAL, `.slp` del corpus redistribuidos sin decisión ⚖, ni nada de `runpod_auth`.

## 6. Registro de riesgos

P = probabilidad, I = impacto (A alta, M media, B baja). Todas las mitigaciones son PROPUESTA.

| # | Tipo | Riesgo | P | I | Mitigación |
|---|---|---|---|---|---|
| L1 | Legal | Usar y modificar melee-llm, melee-brute y melee-sim-light sin licencia; no se puede publicar el arnés | A (cierto) | A para publicar, B en local | Pedir a los autores una licencia o permiso escrito antes de la fase 5. Publicar solo SHA e interfaz |
| L2 | Legal | La frase de Faynt se trata como vinculante y un derivado acaba en Slippi Online | B | A | Bloquear Direct Connect para Faynt y derivados en el arnés. Propagar la frase al publicar |
| L3 | Legal | ISO de origen dudoso, o ejecución accidental de `MIMIC/setup.sh` | M | A | Volcado propio con md5 verificado. Instalar MIMIC a mano, como hizo Mateo |
| L4 | Legal | Derechos de origen de los replays desconocidos (Fizzi → erickfm, «MIT» del redistribuidor) | M | M | No redistribuir `.slp`; publicar sha1 y revisión ⚖ |
| L5 | Legal | Obligaciones GPL-2.0+ (Dolphin) y LGPL-3.0 (libmelee) si se distribuyen binarios modificados | B | M | No distribuir binarios; usar builds publicadas con su SHA |
| L6 | Legal | El repositorio propio no tiene LICENSE: nadie puede reutilizarlo | A | M | El usuario elige licencia (por ejemplo MIT para código y CC BY para documentos) |
| P1 | Privacidad | Correo personal en 33 commits | A (cierto) | M | Decidir si se reescribe el historial antes de hacerlo público |
| P2 | Privacidad | Replays propios de netplay o Dolphin con códigos y UID | M | M | Pasar `R9_pii_check.py` a cada `.slp` antes de publicarlo y poner a cero los campos |
| C1 | Validez | **Contaminación (RC-9)**: Faynt (ficha L104), HAL (ficha L69) y slippi-ai (README L52) se entrenaron con los mismos volcados de ranked que nuestro corpus y nuestra reserva (seis archivos `a2`–`a6` de los mismos dumps, según `independent_test_seal.json`) | A | A para H2 con q derivada | q derivada de políticas publicadas: solo como brazo exploratorio y nunca evaluada en la reserva como si fuera independiente. Medir q en partidas generadas en sim |
| C2 | Validez | Atribuir a la dinámica aprendida un efecto que viene del rival elegido, si los rivales también se entrenaron con los mismos datos | M | M | Rivales fijos por SHA e iguales en todos los brazos. Informar del techo b-oráculo |
| C3 | Validez | El tablero no impone demora, así que una afirmación de estado del arte no tiene árbitro externo | A | A | Publicar todo lo del §5 y pedir a Mateo una pista con demora ⚖ |
| T1 | Técnico | Deriva de revisiones: HEAD de melee-llm `ef8ff4ac`, clon local `f274f930`, inventario `7e179081`; MIMIC cambió de `f49879b6` a `992200ab`; Faynt-Expert no estaba fijada | A (cierto) | M | Fijar por SHA en un lockfile de la fase 2. Volver a clonar melee-llm en el SHA elegido |
| T2 | Técnico | Ejecución de código remoto (`trust_remote_code`, pickle) | M | A | Revisión manual del código remoto, safetensors, descarga con `--revision` |
| T3 | Técnico | melee-llm fija melee-brute `090e54b0` y el HEAD es `9662ec97`, con layouts distintos (`PENDIENTE.md`) | A | M | Una sola revisión para todo |
| T4 | Técnico | El checkpoint sin demora de Slippi-AI no es público (ficha de Faynt L251). No hay brazo c publicado para Fox con D < 18 (RES-9) | Cierto | M | El brazo c es el alumno de R8 (fase 4), con presupuesto propio |
| T5 | Técnico | **Requisitos de plataforma (C-9)**: la granja exige CUDA (`train/farm/faynt.py` L224 `.cuda()`) y Linux (`fcntl` en `train/farm/phillip.py` L26); take-back y búsqueda exigen Linux (`BRUTE.md` L152); hace falta GCC, Make y binutils (`BRUTE.md` L13); `cpu:9` solo en Dolphin (`sim/runner.py` L25-28). Esta máquina es Windows 11 | Cierto | A | Máquina o pod Linux con GPU para A0, A1 y fases 3–4. Publicar las versiones en el lockfile. La alternativa de RES-1 (fase 1 offline primero) evita este bloqueo a corto plazo |
| T6 | Técnico | La plataforma no está congelada en la granja: PR #112 (`farm.rl --delay`) y #114 (`ef8ff4ac`) del 2026-11-22 (C-14) | A | M | Lockfile RES-8; no actualizar sin enmienda |
| C4 | Validez | **La línea base Faynt Fox con demora no está medida (RC-1).** Las cifras de E32 son de un Yoshi no publicado; el Arena publicado en Yoshi ya parte de 11/48. Si Faynt Fox con `own=1` gana mucho a D = 4, el cribado de 48 por celda no detecta nada (RES-7); si pierde todo sin demora contra el rival elegido, no hay margen que recuperar | A | A | Hacer A0 antes de sellar el cribado; condicionar el tamaño (48 o 200 por celda) al resultado de A0, como fija RES-7. No publicar ninguna afirmación que use E32 como línea base de Faynt Fox |
| C5 | Validez | Una afirmación de «estado del arte con demora» hecha con celdas asimétricas (D = 6 o 12 contra Phillip a 21) | M | A | Limitar el titular a D = 18 (§5.2) |

## 7. Afirmaciones de la ruta que hay que matizar

1. [RUTA_SOTA_HALLAZGOS.md](../RUTA_SOTA_HALLAZGOS.md), §«La apuesta central»: «Los pesos de Faynt tienen licencia MIT con la restricción «offline use only»». Hay que corregirlo. La licencia (`LICENSE` @96929127) es MIT sin restricciones. La frase está en la ficha (README L33) y dice «Do not use or adapt Faynt for Slippi Online». Es un aviso fuera de la licencia, con fuerza jurídica dudosa ⚖ y ética clara.
2. [RUTA_SOTA_TRABAJO.md](../RUTA_SOTA_TRABAJO.md), §«Riesgos operativos»: «Todo el trabajo es local». Hay que completarlo. melee-llm permite jugar a Faynt por Direct Connect (`docs/netplay.md` L66-68). Hay que excluirlo de forma expresa. La H4 no puede usar netplay con Faynt.
7. RUTA_SOTA_TRABAJO, fase 2: «con ISO y solo CPU» y «lo bloquea una sola cosa: la ISO». Es falso: hacen falta también Linux, CUDA y el toolchain (C-9, RC-4; §3 y T5).
8. RUTA_SOTA_HALLAZGOS, «Los pesos de Faynt… que este uso local respeta» como justificación de H1. La justificación de H1 se apoyaba en E32, que es de Yoshi (RC-1); la parte de licencia es correcta para el uso local, pero la línea base que se publicaría hay que medirla (C4).
3. RUTA_SOTA_TRABAJO, fase 2.2: «Descargar … MIMIC fox». Hay que fijar la revisión, porque la ficha cambió (`992200ab`), y **no** ejecutar `setup.sh`.
4. RUTA_SOTA_HALLAZGOS, H2/H5 y la tabla «Qué observación cambiaría esta ruta», fila «q derivado de políticas publicadas». Esa q está contaminada respecto a la validación y la reserva (C1).
5. RUTA_SOTA_TRABAJO, fase 5: «Publicar protocolo, semillas y partidas». No basta, y una parte no se puede publicar: ver §5. Falta también decidir la licencia del propio repositorio.
6. El inventario `ops/clone_inventory.txt` dice que melee-llm está en `7e179081`, pero el clon local está en `f274f930` (`git -C sources/mateo19182__melee-llm rev-parse HEAD`). Las citas de otros roles que lean el árbol de trabajo pueden corresponder a otra revisión.

## 8. Decisiones del usuario y backlog

| # | Decisión o tarea | Depende de | Coste |
|---|---|---|---|
| U1 | Licencia del repositorio propio | — | 0; decisión |
| U2 | ¿Reescribir el historial de git (correo) antes de hacerlo público? | — | ~1 h, destructivo y con aprobación |
| U3 | Pedir a Mateo y a Kyle Havlov licencia o permiso para publicar parches o registros del arnés, y una pista con demora en el tablero | Antes de la fase 5 | Mensajes; sin coste |
| U4 | Origen de la ISO (volcado propio) y registro del md5 | Fase 2 | 0 |
| B1 | Lockfile `ops/route_lock.json` con los campos de §5.1 (RES-8) | Antes de A0 | ~2 h |
| B7 | Máquina o pod Linux con CUDA y toolchain para A0, A1 y fases 3–4; registrar versiones (C-9) | Decisión del usuario sobre RES-1 | Sin estimar aquí: SUPUESTO sobre R7, que presupuesta |
| B8 | Esquema de fila con `delay_self` y `delay_opp` separados y etiqueta de simetría (RES-9) | B5 | Incluido en B5 |
| B2 | Revisar el código remoto de Faynt (`modeling_faynt.py` y compañía) antes de la primera carga | B1 | ~2 h |
| B3 | Guarda en el envoltorio: rechazar `netplay` si un lado es Faynt o un derivado | Fase 2 | ~1 h |
| B4 | Pasar `R9_pii_check.py` a todo `.slp` propio antes de publicarlo, con un anonimizador de offsets | Fase 3 | ~3 h |
| B5 | Esquema de la fila por partida (§5) en el arnés de la fase 2 | Fase 2 | Incluido en la fase 2 |
| B6 | Preregistrar que ninguna q derivada de una política publicada se evalúa en la reserva | Contrato de la fase 1. SUPUESTO sobre R6: su borrador `06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md` puede incorporarlo | 0 |

## Reconciliación con R10 y con otros roles

| Ítem | Estado en este documento |
|---|---|
| RC-1 (E32 es Yoshi; Faynt Fox sin medir) | Incorporada en §2 (fila «Publicar resultados»), §5.2 (A0), §6 C4 y §7.8 |
| RC-2 (`cpu:9` solo en Dolphin) | Incorporada en §3 y §6 T5 |
| RC-3 (revisiones de melee-llm) | Ya estaba (§1.1, §6 T1, §7.6); reforzada en §5.1 |
| RC-4 (granja: CUDA y Linux; el simulador necesita la ISO) | Incorporada en §3 y §6 T5. Matiz: R10 cita `fcntl` en la granja; yo lo encuentro en `train/farm/phillip.py` L26, no en `faynt.py`. Para Faynt solo, el bloqueo comprobado es CUDA; el de Linux viene de la granja de Phillip y de melee-brute |
| RC-5 (demora de Phillip fija; D = 18 es la única simétrica) | Incorporada en §5.2 y §6 C5 |
| RC-6 (la licencia de Faynt es MIT y la frase está en la ficha; se trata como vinculante) | De acuerdo; es el hallazgo de §2 y §7.1 |
| RC-7 (brazos) | No aplica a licencias; §2 usa ya los nombres de RES-3 |
| RC-8 (curva de datos) | No aplica |
| RC-9 (contaminación) | Incorporada en §6 C1 y en la claim R9-008 |
| RES-1 (orden A0 → A1 → A2) | Incorporada en la tabla de requisitos de §3 |
| RES-2 (convención de demora) | Incorporada en §5.2 (traza F → F+1+D) |
| RES-3 (brazos canónicos) | Incorporada en §2 |
| RES-4, RES-5, RES-10 | No aplican |
| RES-6 (prueba de cordura) | Incorporada en §3 |
| RES-7 (tamaños condicionados a A0) | Incorporada en §6 C4 |
| RES-8 (lockfile) | Incorporada en §5.1 y B1 |
| RES-9 (alcance D = 18 y celdas asimétricas; brazo c = alumno de R8) | Incorporada en §2, §5.2, §6 T4 y C5, y B8 |
| RES-11 (idioma) | Cumplida |
| C-1, C-2 | Incorporadas en lo que toca a publicación (§2, §3, §5.2) |
| C-8 | Incorporada (§5.2, T4) |
| C-9 | Incorporada (§3, T5, §7.7, B7) |
| C-14 | Incorporada (T6) |
| C-17 | Ya estaba (§7.6) |
| C-3 a C-7, C-10 a C-13, C-15, C-16 | No aplican a licencias, privacidad ni publicación |

Sin desacuerdos con las resoluciones. Un matiz de cita: el de RC-4 sobre `fcntl`.

## Qué no se pudo verificar

- El texto de `COPYING` y `LICENSES/` de Slippi Dolphin, la carpeta `licenses/` de mrcal17/melee-sim y las fichas de Faynt Base.
- Los términos de servicio de GitHub y Hugging Face aplicables a repos sin licencia. No se consultaron hoy.
- El significado del sufijo de 24 hex en los nombres de ranked.
- La comprobación de privacidad cubre 204 partidas de E0. No cubre el resto del corpus E1 de entrenamiento y validación, y por regla tampoco el test retirado ni la reserva.
- Si el repositorio propio es público (no se consultó para no enviar datos del proyecto).
- La licitud del volcado de la ISO en la jurisdicción del usuario.
- Si `python -m melee_brute bench` funciona en Windows (R10 tampoco lo verificó) y la licencia de los PR #112 y #114 (siguen sin LICENSE en `ef8ff4ac`).
- Si las cifras de solapamiento entre el corpus de Faynt y el nuestro llegan al nivel de partida: es INFERIDO por la fuente común, no por los sha1.

## Qué cambiaría esta conclusión

- Que melee-llm, melee-brute o melee-sim-light publiquen una licencia: el arnés y sus parches pasarían a ser publicables.
- Que Frisson Labs aclare que su frase es orientativa, como en Reyn, o que la meta en el LICENSE: lo segundo haría vinculante la restricción.
- Que Slippi abra cuentas de bot con opt-in (libmelee README L57): cambiaría lo que se permite en netplay, pero no la frase de Faynt.
- Que se publiquen las listas de sha1 de entrenamiento de Faynt o HAL: permitiría medir la contaminación exacta y, quizá, construir una validación limpia.
- Que aparezca algún campo personal no vacío al ampliar la comprobación al corpus E1 completo: habría que anonimizar antes de cualquier publicación de `.npz`.
