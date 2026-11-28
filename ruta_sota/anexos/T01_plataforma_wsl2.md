# T-01, T-02 y T-04 · Plataforma WSL2, pesos, lockfile y cordura del arnés (2026-11-22)

**Veredicto T-01: sí.** La granja de melee-llm `ef8ff4ac` arranca en WSL2 con CUDA en el portátil: `farm.run --help` funciona, `farm.faynt` importa con `torch.cuda.is_available() == True` en la RTX 5070 Ti (sm_120), `farm.phillip` importa con `fcntl`, melee-brute compila con `make python-release` y `uv` resuelve los tres entornos. Además, con la ISO del usuario ya extraída, la granja juega partidas completas (§7).

**Desviaciones respecto al código del autor.** Hay dos, documentadas en §2.4:

- `farm.phillip.BATCHED` apunta a `/mnt/data`, que no se puede crear sin sudo; se desvía a `~/melee-data/phillip-batched` con un `.pth` en el venv de Phillip;
- en el venv de Phillip se instala `onnxruntime` de CPU en lugar de `onnxruntime-gpu`.

**Cordura de Yoshi verificada el 24 de noviembre.** Faynt Arena reprodujo 11/48, 0/48 y 0/48 victorias con demoras adicionales de 0, 1 y 10 frames. [Partidas y análisis por semilla](../../research/yoshi_delay/README.md)

## 1. Plataforma

| Pieza | Versión |
|---|---|
| Windows | 11 Pro 10.0.26200 |
| WSL2 | Ubuntu 24.04.4 LTS, núcleo `6.6.87.2-microsoft-standard-WSL2`, 32 hilos, 15 GiB de RAM |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12.227 MiB, driver 591.86 (`nvidia-smi`: CUDA 13.1), capacidad (12, 0) |
| torch (venv de Faynt) | 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19.0), `arch_list` con `sm_120` |
| transformers | 4.57.6 (la ficha de Faynt indica 4.57.6) |
| onnxruntime (venv de Phillip) | 1.32.0, solo con `CPUExecutionProvider` y `AzureExecutionProvider` |
| libmelee (`melee`) | 0.47.6 en los tres venv |
| Python | 3.12.3 (sistema; los tres venv usan este intérprete) |
| Cadena C | gcc 13.3.0, GNU Make 4.3, GNU ld 2.42, cmake 3.28.3, git 2.43.0 |
| uv | 0.12.21, ya presente en `~/.local/bin` (no estaba en el `PATH` de un shell no interactivo) |

No hizo falta `apt` ni `sudo` para nada salvo `/mnt/data` (§9).

## 2. Qué se instaló y dónde (todo en el espacio de usuario de WSL)

### 2.1 Código

| Repo | Ruta | SHA | Por qué |
|---|---|---|---|
| mateo19182/melee-llm | `~/projects/ai/melee-llm` | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` | Es el HEAD de `main` el 2026-11-22 (`git ls-remote`) y coincide con el fijado por RES-8. No ha avanzado |
| mateo19182/melee-brute | `~/projects/ai/melee-brute` (checkout `MELEE_SIM`) | `090e54b048b7d51e82f9f6b551046c2ca8b130c7` | El que fija `tool.uv.sources` de melee-llm. El venv principal lo instala desde git en el mismo SHA (`uv.lock`), así que hay un único SHA de melee-brute |
| vladfi1/slippi-ai | `melee-llm/vendor/slippi-ai` | `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` | `docs/bots.md:45` |
| Na00s/Faynt-Tournament | `melee-llm/vendor/Faynt-Tournament` | `d20961761814caf01f5db19c945d00ab757730ea` | `docs/bots.md:45`. Solo aloja el venv y `weights/`; su código no se ejecuta |

Los cuatro árboles están limpios (0 cambios en ficheros seguidos). Lo único sin seguimiento son estos enlaces simbólicos:

- `melee-brute/data`, que apunta a `~/melee-data/msl-data` (los tests de melee-brute buscan `./data`);
- `vendor/Faynt-Tournament/weights`, que apunta a `~/projects/ai/weights/faynt`;
- `vendor/slippi-ai/models`, que apunta a `~/projects/ai/weights/phillip`.

### 2.2 Entornos

| venv | Para qué | Contenido clave |
|---|---|---|
| `melee-llm/.venv` (`uv sync --python 3.12`) | Proyecto principal y sus tests | 46 paquetes, melee-brute `090e54b` desde git |
| `vendor/Faynt-Tournament/.venv` | Coordinador de la granja (`farm.run`, `FayntBrain`) | torch 2.11.0+cu128, transformers 4.57.6, safetensors 0.8.0, melee 0.47.6, slippi-ai editable, pytest |
| `vendor/slippi-ai/.venv` | Proceso auxiliar de Phillip (`farm.remote`) | slippi-ai editable con `[onnx]`, onnxruntime 1.32.0, melee 0.47.6 |

Las listas completas (`uv pip freeze`) están en `~/projects/ai/route_meta/freeze_*.txt`, y su sha256 está en el lockfile.

### 2.3 Simulador

- `make python-release` en melee-brute tarda unos 23 s con 32 hilos.
- La biblioteca queda en `build/melee_core/python-release/libmelee_core.so`, con sha256 `60eb6f48…094f`. `common.py:30-32` la toma automáticamente como `MSL_CORE_LIBRARY`.
- El Makefile necesita `melee-brute/.venv`: `uv sync --dev`, que es lo que hace `make bootstrap`. Sin él, el primer intento falló con `/bin/sh: 1: .../melee-brute/.venv/bin/python: not found` (Error 127).

### 2.4 Desviaciones (ninguna toca el código de melee-llm)

1. **`/mnt/data/melee/phillip-batched`** está fijado en el código (`train/farm/phillip.py:20`) y `/mnt` es de root.
   - Sin sudo, se instala `ops/wsl/farm_batched_override.py` en el venv de slippi-ai mediante un `.pth` (`ops/wsl/11_install_override.sh`).
   - Solo actúa si existe `FARM_PHILLIP_BATCHED` y lo único que hace es reasignar `farm.phillip.BATCHED` tras importar el módulo.
   - La conversión y la comprobación fila a fila del autor no cambian.
   - Se retira borrando `zz_farm_batched_override.pth`. Con el comando sudo del §9 deja de hacer falta.
2. **`onnxruntime` de CPU en lugar de `onnxruntime-gpu[cuda,cudnn]`** (`docs/bots.md:99`).
   - La granja solo usa `CPUExecutionProvider` (`farm/phillip.py:53-54, 90`), y así se evitaba bajar otra copia de las bibliotecas CUDA: la red de esta máquina dio unos 0,35 MB/s.
   - **Puede ser relevante para el fallo de `gm` del §7.1** (no verificado).
3. **El `MELEE_SIM` por defecto (`/mnt/data/melee/native/melee-brute`) se sustituye por la variable de entorno**, que el código ya prevé.

### 2.5 Pesos (descarga anónima con revisión fijada; D-03)

| Repo HF | Revisión | Ficheros | Destino |
|---|---|---|---|
| `frisson-labs/Faynt-10M-Arena` | `96929127f522c3fe3fc4721bb6fd6f0236e06888` | `model.safetensors`, `config.json`, cinco `.py` remotos, LICENSE, README, avisos y procedencia | `~/projects/ai/weights/faynt/Faynt-10M-Arena` |
| `frisson-labs/Faynt-10M-Expert` | `2314a8c675503f8325653b6dc407b8d4ef6d62c4` | Ídem | `.../Faynt-10M-Expert` |
| `vladfi/phillip-models` | `a5045c5347ec6788a0d6f0801cb8483b3e8d47ce` | `fox_d18_ditto_v4`, `fox_d18_imitation_v3`, `fox_d18_vs_yoshi_v3` (demora 18), `gm` y `plat` (demora 21), `index-v1.json` y README | `~/projects/ai/weights/phillip` |

- **`checkpoint.pt` no se descargó.** Es un pickle y no hace falta, porque se carga `model.safetensors`. Su sha256 LFS publicado queda en el lockfile.
- Los identificadores de HF son `frisson-labs/…`, como en `bot_faynt.py`, `docs/bots.md:109` y la ficha. `Na00s` es el usuario de GitHub de Faynt-Tournament.
- `gm` y `plat` no son alias: son ficheros `gm.onnx` y `plat.onnx` de 195.786.742 bytes, con entrada propia en `index-v1.json`.
- **Verificación** (`ops/wsl/10_verify_weights.py`): **35/35 OK**.
  - El sha256 local de cada fichero LFS coincide con el `oid` de la API de HF en la revisión fijada.
  - Cada fichero sin LFS coincide con el sha1 de su blob git.
  - Los cinco ONNX coinciden además con el `sha256` de `index-v1.json`.
- Los cinco `.py` remotos son idénticos byte a byte entre Arena y Expert. Los sha256 de cada fichero están en `ops/route_lock.json`.
- **Uso:** solo local (granja y simulador). Nada de Slippi Online ni Direct Connect (ficha de Faynt, L33; [09](../09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §2).

## 3. Revisión del código remoto de Faynt (antes de cargarlo con `trust_remote_code`)

**Seguridad.** Los ficheros revisados son `modeling_faynt.py`, `configuration_faynt.py`, `faynt_native.py`, `controller_codec.py` y `tensor_batch.py`.

- Solo importan `torch`, `transformers` y la biblioteca estándar (`dataclasses`, `math`, `contextlib`, `typing`, `pathlib`, `types`, `collections.abc`).
- No hay red, `subprocess`, `os.system`, `eval`/`exec`, `pickle` ni `torch.load`.
- `Path` solo se usa en `MeleePolicy.from_yaml`, que la carga desde HF no llama.

**Lo que cierra la discrepancia R3/R10 sobre «K cachés de Faynt»** ([00](../00_INDICE.md), fila «K cachés»):

| Pregunta | Respuesta (código, revisión `96929127`) |
|---|---|
| Estructura de la cabeza (728 + 85) | `AutoregressiveControllerHead` con dos componentes en orden fijo `("buttons", "main_stick")` (`controller_codec.py:43`). `buttons` tiene 728 clases = B(2) × X\|Y(2) × L\|R(2) × Z/A/gatillo(7) × stick C(13) (`controller_codec.py:577-596`); `main_stick` tiene 85 clases, en coordenadas polares. Cada componente es un MLP de profundidad 2 sobre `[residual(128) ‖ one-hot(valor previo de ese componente en controller_t)]` (`faynt_native.py:1655-1686`). Tras elegir los botones (muestreo con temperatura, `torch.multinomial`, o argmax), el residual se actualiza con `decoder(one_hot(botones))`, y sobre ese residual se calculan los 85 logits del stick. Es decir, **el stick está condicionado a los botones elegidos en ese mismo paso** (`faynt_native.py:1767-1789`) y ambos están condicionados al mando actual |
| ¿`model.step` muta la caché que recibe? | **Sí, en sitio.** La docstring lo dice: «The returned cache is the same object updated in place» (`modeling_faynt.py:198`). `_cached_frame` llama a `cache.reset_slots(reset_mask)`, que pone a cero K/V y los contadores de las filas reiniciadas (`faynt_native.py:287-297, 1504`). Cada capa escribe K y V en `write_position` (L1138-1147). Al final se hace `valid_length.copy_`, `write_position.copy_` y `next_position.add_` (L1539-1552). Comprobado en ejecución (§6): `out.cache is cache` y las claves cambian |
| Tamaño de la caché | Anillo de `[n_layers=5, B, 256, n_kv_heads=2, head_dim=64]` para K y otro igual para V, en float32: **1.310.720 bytes (1,25 MiB) por fila**, más 24 bytes de contadores (`valid_length`, `write_position`, `next_position`, int64) (`faynt_native.py:1310-1335`). Para 64 filas, 80 MiB |
| ¿Se pueden evaluar K filas en lote? | **Sí.** `step` acepta `[B]` filas, cada una con su propio anillo e historia, y las filas son independientes: una fila de un lote de 2 da los mismos logits que esa fila sola (§6). Upstream recorre las filas en un bucle Python con dos `.item()` por fila y capa (`faynt_native.py:1138-1147, 343-351`); la granja lo sustituye por una escritura indexada (`farm/faynt.py:19-45`) y lo graba como grafo CUDA (`GraphStep`) |

**Consecuencia para la discrepancia.**

- **R3 tiene razón para la regla primaria.** Con un solo presente por frame, que es la regla R1 de [03](../03_PREDICTOR_DEL_PRESENTE.md), basta una fila y una caché.
- **R10 tiene razón si se evalúan K hipótesis por frame.** Como `step` muta la caché en sitio y escribe el frame nuevo en el anillo, evaluar K presentes alternativos en el mismo frame exige K filas con su propia copia de la caché, o guardar y restaurar la ranura escrita y los contadores. Si no, la historia de la fila real queda contaminada.
- **Coste de bifurcar.** Copiar la caché de 1 fila a K filas son K × 1,25 MiB, que en la GPU cuesta lo medido en §6 (`cache_fork_1_to_K`).
- **Si las K hipótesis deben persistir varios frames** (K historias distintas), hacen falta K anillos permanentes: para K = 64, 80 MiB por asiento.

## 4. Tests

| Suite | Entorno | Resultado | Causa de lo que no pasa |
|---|---|---|---|
| melee-brute `pytest` (con `data/` extraído) | `melee-brute/.venv`, biblioteca release | **102 passed, 32 failed, 36 skipped** (249 s) | Los 32 fallos (`test_replay_admission` 19, `test_mewtwo_interaction_recordings` 7, `test_gamewatch_interaction_recordings` 4, `test_slpz_replay_storage` 1, `test_stage_replay_suite_metadata` 1) vienen de que las repeticiones de validación son punteros Git LFS («is a Git LFS pointer; download validation replays with `git lfs pull`…», 62 líneas). `git-lfs` no está instalado. Los 36 saltos son artefactos de validación nativa o PPC y de *benchmark* que no se generan sin `make test` |
| melee-brute, sin datos (primer intento) | Ídem | 71 passed, 63 failed, 36 skipped | 30 eran `melee_sim data directory is incomplete: .../melee-brute/data`: los tests miran `./data` y no `MSL_DATA_DIR`. Se resolvió con el enlace `data` |
| melee-brute `tests/test_data.py` con `./SSBM.iso` enlazada (no copiada) | Ídem | **2 passed** | — |
| melee-llm `tests/` | `melee-llm/.venv` | **85 passed, 2 failed, 13 skipped** (894 s) | Los dos fallos no dependen de la ISO: `test_shared.py::test_every_kind_builds_with_its_character` (`RuntimeError: TYPESAFE_API_KEY not set…`, clave de API del autor, no se usa) y `test_runner_scoring.py::test_timeout_with_tied_stocks…` (`AttributeError: '_Console' object has no attribute 'is_dolphin'`, un doble de prueba frente a libmelee 0.47.6, no investigado). Saltos: 8 por falta de `replays/sample-slippi-js-*.slp`, 2 por falta de repetición de Dolphin, 1 `JEV_BENCH` (API real) y 1 por falta de Reyn |
| melee-llm `train/tests/test_farm.py` | venv de Faynt, GPU | **2 passed** (264 s): la caché por lotes de la granja coincide con la de upstream y el grafo CUDA coincide con el paso *eager* | — |

## 5. Comprobaciones de arranque (`ops/wsl/17_import_checks.sh`)

- `PYTHONPATH=. ../vendor/Faynt-Tournament/.venv/bin/python -m farm.run --help`: rc 0.
- `import farm.faynt`: `cuda True`. `SIM` apunta a `~/projects/ai/melee-brute`, `MSL_CORE_LIBRARY` a la biblioteca release y `melee_sim` sale de `MELEE_SIM`. `WEIGHTS/Faynt-10M-Arena` existe.
- `import fcntl, farm.phillip` en el venv de slippi-ai con `PYTHONPATH=train:LIVE:SIM`, como hace `farm.remote`: OK. `BATCHED` queda desviado (§2.4) y `MODELS` contiene los cinco ONNX.

## 6. Latencia de un paso de Faynt (`ops/wsl/bench_faynt.py`)

PENDIENTE_BENCH

## 7. Cordura del arnés (RES-6, [04](../04_ARNES_DE_JUEGO_Y_DEMORA.md) §5)

Las 144 partidas de cordura de Yoshi usan las semillas 10000–10047. A D=1 el margen de stocks empeoró en 44 semillas e igualó el resultado sin demora en cuatro. A D=10 empeoró en las 48. [Comandos y salidas](../../research/yoshi_delay/README.md)

La primera ejecución E29 (`faynt:10M-Arena/FOX` frente a `phillip:gm/FOX`) no llegó a jugar. La conversión
por lotes de `gm.onnx` produjo una diferencia numérica máxima de 7,153e-6 en la salida float al validar con los
4 hilos que fija `PhillipBrain`; la salida entera fue idéntica, pero el validador exige igualdad bit a bit. El
diagnóstico CPU repitió la comparación con 16 hilos y obtuvo paridad exacta en las cuatro pruebas. Por ello
`ops/wsl/12_sanity.sh` fija `FARM_PHILLIP_THREADS=16` **solo para gm** mediante el override local; las réplicas
Yoshi conservan los 4 hilos originales. Un microbenchmark aislado a B=64 obtuvo 0,0946 s/paso con busy-wait y
0,0768 s/paso con `session.intra_op.allow_spinning=0`; las salidas fueron idénticas entre ambas sesiones y se
conservó la paridad exacta upstream a B=8. Por ello E29 desactiva también el spinning, solo para `gm`.
La repetición de E29 terminó 64/64, sin timeouts y con las semillas 10000–10063: Faynt ganó las 64 partidas,
con margen medio de +3,796875 stocks. Procesó 264.897 frames en 6,0 min de pared. El JSONL, los hashes y la
verificación están en [`research/fox_gm/`](../../research/fox_gm/README.md). Este ajuste es del rival de
referencia y no es evidencia sobre el predictor del presente ni sobre sus brazos experimentales.

## 8. Lockfile (T-02)

`ops/route_lock.json` se genera con `ops/wsl/16_build_lock.py` y sigue el esquema de [09](../09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §5.1. Contiene:

- los SHA de código;
- el sha256 de `libmelee_core.so`;
- la revisión de HF y el sha256 de cada fichero (también de los no descargados, a partir de la API);
- la demora de cada modelo de Phillip según `index-v1.json`;
- el md5 y el sha1 de la ISO;
- el sha256 del manifiesto de `data/raw`;
- las versiones de SO, driver, CUDA, torch, Python, gcc, make, ld y uv;
- el sha256 de cada `freeze`.

El lockfile generado el 24 de noviembre registra el commit base del árbol de trabajo con cambios locales. MIMIC, Dolphin y el tablero quedaron fuera de la ejecución.

La nota de la discrepancia del inventario está en `ops/clone_inventory_NOTA_2026-11-22.md`; el inventario no se ha modificado.

## 9. Qué falta y qué debe hacer el usuario

- **ISO**: aportada y extraída.
  - md5 `0e63d4223b01d9aba596259dc155a174` (el esperado) y sha1 `d4e70c064cc714ba8400a849cf299dbd1aa326fc`.
  - Cabecera GALE01, revisión 2, 1.459.978.240 bytes. La lee desde `/mnt/c/...` sin copiarla.
  - `data/raw` se generó con `make extract ISO=… MSL_DATA_DIR=~/melee-data/msl-data` (melee-brute `090e54b`): 299 ficheros y 122.561.019 bytes, manifiesto `MSLRAW1` v1, perfil `rl_1_0`, sha256 del manifiesto `9e92062a…4f7b`.
  - Hay que exportar `MSL_DATA_DIR=~/melee-data/msl-data` y `MELEE_SIM=~/projects/ai/melee-brute`; `ops/wsl/12_sanity.sh` ya lo hace.
- **Comando con sudo (opcional)**, para quitar la desviación 1 del §2.4: `sudo mkdir -p /mnt/data/melee && sudo chown -R "$USER":"$USER" /mnt/data`. Después se borra `vendor/slippi-ai/.venv/lib/python3.12/site-packages/zz_farm_batched_override.pth`. Ningún otro paso necesita sudo ni apt.
- **Opcional** para completar los tests de melee-brute: `git-lfs` en el espacio de usuario y `git lfs pull --include="replays/validation/**" --exclude=""`.
- PENDIENTE_FALTA

## 10. Comandos reproducibles

Todos los scripts están en `ops/wsl/` y se lanzan desde PowerShell con `wsl -- bash "/mnt/c/.../ops/wsl/NN_x.sh"`:

| Paso | Script |
|---|---|
| Clonar melee-llm en el SHA fijado | `01_clone.sh` |
| Clonar melee-brute, slippi-ai y Faynt-Tournament | `02_clone_deps.sh` |
| SHA de main y árbol de HF (API anónima) | `03_hf_meta.sh`, `04_hf_tree.sh` |
| Descargar pesos con revisión fijada | `05_download_weights.sh` |
| Compilar melee-brute (`uv sync --dev` y `make python-release`) | `06_build_brute.sh` |
| Crear los tres venv y enlazar pesos | `07_envs.sh` |
| Versiones | `08_versions.sh` |
| Extraer `data/raw` de la ISO | `09_extract_iso.sh "<ruta ISO>"` |
| Verificar pesos frente a HF | `10_verify_weights.py` |
| Desvío de `BATCHED` | `11_install_override.sh` |
| Cordura | `12_sanity.sh [e29\|yoshi\|all]` |
| Tests | `13_tests.sh [brute\|llm\|train]`, `15_brute_iso_test.sh "<ruta ISO>"`, `14_summarize_tests.sh` |
| Lockfile | `16_build_lock.py` |
| Comprobaciones de arranque | `17_import_checks.sh` |
| Latencias | `bench_faynt.py` |
| Diagnóstico ONNX por lotes | `diag_batched.py` |

Los resultados que no van al repositorio están en WSL: `~/melee-data/r4/` (cordura), `~/melee-data/tests/` (salidas de pytest) y `~/projects/ai/route_meta/` (metadatos de HF, `freeze` y logs).

## Qué no se pudo verificar

PENDIENTE_NOVERIF
