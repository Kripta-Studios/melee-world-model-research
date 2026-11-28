# Dolphin local para el benchmark Fox

Fecha: 2026-11-28. Estado: **motor habilitado, adaptador local reproducible y bloque local de cuatro partidas
completas verificado**. Es evidencia exploratoria de transferencia, no autorización de campaña.

No se descargó, copió ni publicó ninguna ISO. Se usó el volcado local NTSC 1.02 ya presente, cuyo MD5 es
`0e63d4223b01d9aba596259dc155a174`. No se arrancaron servicios, netplay, Direct Connect ni componentes web.

## Inventario y ruta upstream

La instalación útil está en WSL2 Ubuntu 24.04:

- `melee-llm`: `/home/alvaro/projects/ai/melee-llm`, commit
  `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`;
- entorno Python ya resuelto: `.venv`, Python 3.12.3 y `melee`/libmelee instalados;
- WSLg disponible en `DISPLAY=:0`;
- antes de esta tarea no existían `melee-llm/bin`, Dolphin, Xvfb ni FUSE en WSL;
- no se encontró una instalación Dolphin utilizable en Windows.

El `scripts/setup.sh` del checkout y el de `main` remoto
`b905644c2770c343d8b46801e06836c497eca3cd` son idénticos, SHA-256
`61803fb9b2cd9fb457607a80a8352e3bee123ecbe3fa2da93af6a955039888f5`. Ambos fijan el motor headless en la
[release ExiAI 4.0.0-mainline-beta.14.1](https://github.com/vladfi1/dolphin/releases/tag/4.0.0-mainline-beta.14.1-ExiAI)
y el runner lo toma de `bin/Slippi_Mainline_ExiAI.AppImage`.

Se descargó **solo** ese asset público upstream, no el resto de `setup.sh`:

| artefacto | bytes | SHA-256 publicado por GitHub y verificado localmente |
|---|---:|---|
| `Slippi_Netplay_Mainline_ExiAI_NoLeak-x86_64.AppImage` | 60.946.936 | `3e8c26a76286d4d101b6ac252812c5c8cf9b681fdd5ce578bc4b65ccbbdd9bf0` |

La AppImage responde `4.0.0-mainline-beta.14-ExiAI`. Como WSL no tiene FUSE, se ejecuta con
`APPIMAGE_EXTRACT_AND_RUN=1`. Como tampoco tiene Xvfb, `MELEE_HEADLESS_DISPLAY=:0` usa WSLg. Esta combinación
arranca el backend headless/Null sin instalar paquetes ni servicios del sistema.

## Smoke ejecutado

El primer intento se hizo fuera del checkout y terminó antes de abrir Dolphin con
`ModuleNotFoundError: melee_llm`; no produjo replay ni ocupó el motor. El intento válido fue:

```bash
cd /home/alvaro/projects/ai/melee-llm
DISPLAY=:0 MELEE_HEADLESS_DISPLAY=:0 APPIMAGE_EXTRACT_AND_RUN=1 \
timeout --signal=TERM --kill-after=15s 300s \
.venv/bin/python -m melee_llm.match \
  --iso '/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/melee-world-model-research/Super Smash Bros Melee v1.02.iso' \
  --p1 cpu:1 --p2 cpu:2 --char1 FOX --char2 FOX \
  --stage BATTLEFIELD --mode fast --games 1 --port 51990
```

ExiAI abrió el stream Slippi y escribió un replay local válido:

| comprobación con `peppi_py.read_slippi` | resultado |
|---|---|
| Ruta | `~/projects/ai/melee-llm/replays/2026-11-Mainline/Game_20261128T144140.slp` |
| Tamaño / SHA-256 | 1.501.362 bytes / `73c0d8e703692ce4f58426777fbb3b20f40ca235521e3135c8041edc015a386f` |
| Slippi / origen | 3.19.0 / `mainline dolphin` |
| Reglas | Battlefield (`stage=31`), 480 s, 4 stocks, UCF |
| Jugadores | Fox CPU1 P1 frente a Fox CPU2 P2 |
| Frames | −123 a 4.296, 4.420 filas completas |
| Estado al corte | P1 3 stocks, 44,15 %; P2 4 stocks, 78,40 % |
| Game End | ausente: el timeout cortó una partida todavía activa |

El corte fue limpio: no quedó `AppRun.wrapped`, proceso `melee_llm.match` ni listener en el puerto 51990.

## Throughput observado en el smoke inicial

El smoke demuestra que ISO, AppImage, WSLg, libmelee, menús, dos Fox, mandos CPU, flujo Slippi y limpieza del
proceso funcionan juntos. No demuestra una partida puntuable: el motor solo alcanzó el frame 4.296 dentro del
límite de cinco minutos. Desde `metadata.startAt` hasta la última escritura del replay avanzó aproximadamente a
16,4 frames de juego por segundo. A ese ritmo, agotar el temporizador de 28.800 frames costaría cerca de 29 min,
sin contar el arranque; una muerte anterior puede abreviarlo.

En ese momento no se lanzó el scheduler oficial ni una campaña. El siguiente diagnóstico útil era ejecutar una
única partida con un timeout de 35–45 min cuando la máquina estuviera descargada; ese diagnóstico se completó
más abajo.

## Contexto previo del candidato y GPU

Al preparar el smoke, el candidato de `research` solo tenía entrada de granja/simulador:

- spec: `faynt:10M-Arena,tactical=risk1/FOX`;
- wrapper: `ops/wsl/run_faynt_tactical.py` y `ops/wsl/faynt_tactical_override.py`;
- contrato: `FayntBrain.decide` parsea el presente, el modelo produce el mando 13D y `risk1` veta únicamente el
  stick exterior en posición de riesgo antes de la cola y de `press`;
- dos instancias del checkpoint upstream ocupan aproximadamente 2,0 GiB de GPU total y 2,2 GiB de RSS.

En upstream sin adaptar, ese spec no existía en `melee_llm.players.make`: el override vivía en `train/farm/` y
no podía registrarse como
`Entrant` sin un adaptador. La vía Dolphin ya existente es `melee_llm.bots.Faynt` → `BotAgent` → proceso
`melee_llm/bots/bot_faynt.py`. La integración debía añadir una opción local en esa vía que reprodujera
exactamente el veto causal antes de aplicar el controller. No hacía falta cambiar `runner.py` ni el motor Dolphin.

Antes del primer duelo se exigió:

1. fijar hash de los dos ficheros del override, checkpoint/revisión y spec del `Entrant`;
2. probar paridad del mando de `risk1` entre farm y el adaptador Dolphin sobre los mismos estados grabados;
3. arrancar primero una sola instancia y registrar VRAM/RSS; no solapar con entrenamientos o sensibilidades GPU;
4. usar un puerto del bloque del bench y un directorio de replay propio;
5. exigir replay completo, `Game End`, resultado Fox–Fox y limpieza de proceso/puerto antes de ampliar.

Los artefactos descargados y el replay permanecen fuera de este repositorio y no se publican.

## Adaptador local `risk1`

La integración usa la vía existente `melee_llm.bots.Faynt` → `BotAgent` → `bot_faynt.py`. El instalador
[`ops/wsl/install_faynt_dolphin_risk1.py`](../../ops/wsl/install_faynt_dolphin_risk1.py) añade opciones
`tactical`, `device`, `threads`, `seed`, `metrics` y `selector` al spec Faynt. Falla cerrado si los dos ficheros
upstream no tienen los hashes auditados y es idempotente. No copia la política: el subproceso carga
`select_risk1` directamente desde
[`ops/wsl/faynt_tactical_override.py`](../../ops/wsl/faynt_tactical_override.py), de modo que granja y Dolphin
conservan una única fuente.

| componente | SHA-256 |
|---|---|
| selector `faynt_tactical_override.py` | `84569baf67af66e8928296d8f9c6ed09f8472e5ade5db6f3aa6992d87e8d0b75` |
| instalador | `bf6999f8b08abac0ac1fbc91db8bf15a5ee9b30b7dd737efd7cc5bc3ead4df6d` |
| test del instalador | `42afb291fd3a70232aa754f98a6d473a29889f8704c9f4ede44c0c9c86eb8d15` |
| `melee-llm` / submódulo Faynt | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` / `d20961761814caf01f5db19c945d00ab757730ea` |
| `bots/__init__.py` upstream → instalado | `5c5e4b…` → `2c1252e58ce6621c2eab41d8f0fc2d2bc92d4f65d38c14218b2bb7f0b21b017d` |
| `bots/bot_faynt.py` upstream → instalado | `c1fb08…` → `53721d1194448fbee502536b1eed0fe1204a91633620bcf0370a291eca30cea0` |

Instalación reproducible desde WSL:

```bash
cd '/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/melee-world-model-research'
python3 ops/wsl/install_faynt_dolphin_risk1.py \
  --checkout /home/alvaro/projects/ai/melee-llm \
  --selector "$PWD/ops/wsl/faynt_tactical_override.py"
python3 -m unittest ops.wsl.test_install_faynt_dolphin_risk1 -v
```

Antes de la partida se comprobó paridad exacta del array de mando y del motivo sobre 20.000 propuestas/estados
aleatorios, además de los tests unitarios del selector. El checkout WSL queda deliberadamente modificado solo en
esos dos ficheros; `git diff --check` pasa. El primer duelo se lanzó con una versión temporal semánticamente igual
que copiaba el selector (hashes `e231c111…` y `755daff1…`); al terminar se sustituyó por el instalador conservado
en este repositorio. No se modificó el motor ni el runner.

## Primera partida previa: `risk1` frente a Faynt Arena

Tres preflights de 250 frames (CUDA, CPU/4 hilos y CPU/8 hilos) mostraron que CUDA daba una latencia de modelo
p50 de unos 335 ms. CPU con ocho
hilos dio p50 66,7 ms, p95 164,6 ms y cero errores, así que la partida real se fijó a CPU y a los cores 2–31 para
no competir con el proceso ajeno de sensibilidad en cores 0–1. No se retuvo VRAM de este duelo. El proceso de
granja de `research` que ya ocupaba GPU no fue detenido ni reiniciado.

La ocupación GPU propia se limitó al preflight CUDA: una instancia Faynt durante 250 decisiones, con 31,7 s de
arranque y salida limpia. El driver WSL devolvió `[N/A]` para `used_memory`, por lo que no se inventa una cifra de
VRAM. Los otros dos preflights y las cuatro partidas fueron CPU; después no quedó ningún proceso GPU propio.

```bash
cd /home/alvaro/projects/ai/melee-llm
DISPLAY=:0 MELEE_HEADLESS_DISPLAY=:0 APPIMAGE_EXTRACT_AND_RUN=1 \
timeout --signal=TERM --kill-after=15s 2700s taskset -c 2-31 \
.venv/bin/python -m melee_llm.match \
  --iso '/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/melee-world-model-research/Super Smash Bros Melee v1.02.iso' \
  --p1 'faynt:10M-Arena,tactical=risk1,device=cpu,threads=8,seed=20261128,metrics=/home/alvaro/melee-data/dolphin_risk1/game1_candidate_metrics.json' \
  --p2 'faynt:10M-Arena,device=cpu,threads=8,seed=20261128' \
  --char1 FOX --char2 FOX --stage BATTLEFIELD --mode fast --games 1 --port 51991
```

| comprobación | resultado |
|---|---|
| Replay | `Game_20261128T150450.slp`, 6.822.465 bytes, SHA-256 `4da42aebc144b200cc20fc3fb721e7a689c12208a9974a4a4c5f266724c2859e` |
| Ventana / duración | 14:04:50Z–14:29:01Z, aproximadamente 24 min 12 s de pared |
| Frames | −123 a 20.572; 20.696 filas completas |
| Cierre | `EndMethod.GAME`, no timeout ni LRAS |
| P1 candidato `risk1` | 0 stocks; 79,90 % en el último frame |
| P2 Faynt Arena sin selector | **ganador**, 1 stock; 40,75 % |
| Activación del selector | 13 `offstage_inward`, 20.683 `unchanged`, 0 `high_percent_edge` |
| Métricas | 160 bytes, SHA-256 `1dc908aaaab40f231cae14d27312a1852c79a0f7d8c9e77efe13ba6fafb4ff63` |

Al cerrar no quedaron `melee_llm.match`, Dolphin, bots ni listener en 51991. El replay y las métricas originales
permanecen fuera del repositorio; el resumen verificable está en `dolphin_risk1_game1.json`.

## Bloque complementario BF/FD × P1/P2

La primera partida BF/P1 anterior se conservó como evidencia previa y no se repitió. El complemento ejecutó
exactamente BF/P2, FD/P1 y FD/P2 con semillas de política nuevas (`20261129`–`20261131`) y el selector congelado
SHA-256 `84569b…`. Se usó el adaptador instalado reproducible, no la copia temporal de la primera partida.

Los tres juegos se ejecutaron en paralelo porque `runner.play` permite `replay_dir` y puerto explícitos. Se
aislaron en puertos 51992–51994, tres árboles de replay y tres `temp_dir` Dolphin; CPU 2–11, 12–21 y 22–31,
respectivamente, con dos modelos × 4 hilos por juego. La sensibilidad ajena quedó en CPU 0–1. Pico observado:
seis bots de ~737 MiB RSS y tres Dolphin de ~290 MiB, con ~11 GiB todavía disponibles. No usaron GPU.

| juego | stage / asiento `risk1` | seed | resultado candidato | frames | pared | vetos `offstage_inward` |
|---|---|---:|---|---:|---:|---:|
| previo 1 | BF / P1 | 20261128 | derrota 0–1 | 20.696 | ~24m12s | 13 |
| nuevo 2 | BF / P2 | 20261129 | **victoria 2–0** | 17.357 | 871,8 s | 8 |
| nuevo 3 | FD / P1 | 20261130 | derrota 0–1 | 13.897 | 696,7 s | 13 |
| nuevo 4 | FD / P2 | 20261131 | derrota 0–4 | 24.416 | 1.228,7 s | 15 |

Los cuatro replays exponen por juego `EndMethod.GAME` y `lras_initiator=null`; ninguno es `TIME`, por lo que
`timeout=false`. El complemento nuevo por sí solo queda
1–2 en partidas y 2–5 en stocks. Incluyendo la previa: 1–3 en partidas, 2–6 en stocks (−1,0 stock/partida). BF
queda 1–1 y 2–1 stocks; FD queda 0–2 y 0–5 stocks. Por asiento, P1 queda 0–2 y P2 1–1. El selector actuó 49
veces entre 76.366 decisiones (0,064 %); no apareció `high_percent_edge`.

| juego | replay bytes / SHA-256 | métricas SHA-256 |
|---|---|---|
| previo 1 | 6.822.465 / `4da42aebc144b200cc20fc3fb721e7a689c12208a9974a4a4c5f266724c2859e` | `1dc908aaaab40f231cae14d27312a1852c79a0f7d8c9e77efe13ba6fafb4ff63` |
| nuevo 2 | 5.753.571 / `86923cc179f1af88027dd3c174d56b91770a62a2254ffc05dc16e345feaea198` | `15050906c54aa3c34f5d7078ef1bc76db671b2d3b34c3255e2ea81c00a28ab08` |
| nuevo 3 | 4.650.451 / `d98d668c07792c815db400a89faad2f6bba18ddc650d520f178d87363e4ab602` | `851ec00e508e273553c16de5f32637904fd31f56e32b898b8c29c155b68638e8` |
| nuevo 4 | 8.067.675 / `fdd6059c1b393fdf9fc07b90a2c277e1795a6d97e269e7613e89fdf5846206c9` | `02fcb9ff7c25536c160c6bfdac0476c29579894a604c5a635a2d54aa946873d6` |

Tras el bloque no quedaron bots, Dolphin ni listeners en 51992–51994. El manifiesto reproducible es
`dolphin_risk1_block.json`. No se ejecutaron más partidas ni se publicó nada.

## Qué admite esta evidencia

Sí admite que el canal local completo funciona: carga del mismo checkpoint Faynt en dos procesos, observación
Slippi, selección causal `risk1`, paridad de mando, ejecución ExiAI, cuatro replays con `Game End` y limpieza.
También demuestra transferencia funcional del selector a BF y FD y a ambos asientos.

No admite que `risk1` mejore el nivel. El bloque pequeño es adverso en conjunto (1–3, −4 stocks) y especialmente
en FD (0–2, −5 stocks), aunque ganó BF/P2. Cambian las semillas entre celdas, no hay réplicas ni comparación
pareada contra un selector nulo con la misma trayectoria; por tanto no separa selector, azar, stage y asiento.
Los 49 vetos prueban intervención, no beneficio. No se lanzó scheduler, campaña, publicación ni servicio externo;
no se harán más pruebas como parte de este bloque.

