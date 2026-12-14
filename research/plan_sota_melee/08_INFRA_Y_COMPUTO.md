# 08 · Infraestructura y cómputo

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y canon como en [00_INDICE](00_INDICE.md) §2 y §6 (valores únicos en §6.8). Árboles, entorno y comandos literales en [04](04_IMPLEMENTACION.md) §2 y §7. Registro de STOP en [10](10_ROADMAP_AGENTE.md) §1.

Restricciones duras que condicionan todo este documento: **hardware real** (lo de §1, nada más); **sin** API de pago por uso ni SDK de Anthropic; **sello E1 cerrado** todo el ciclo; el barrido en curso y Push-T no se tocan.

## 1. Máquinas

Las cifras de «estado» son **instantáneas fechadas** (2026-12-12, tarde). Antes de cada campaña se vuelven a medir (`free -g`, `nvidia-smi`, `df -h`) y se anotan en el manifiesto.

| Máquina | Recursos | Instantánea [H] | Uso en el plan |
|---|---|---|---|
| **Portátil, Windows 11** | RTX 5070 Ti Laptop 12 GB | VRAM 6,9 / 12,2 GB usados; `C:` 51 GB libres, `D:` 19 GB libres (ambos al 98 %) | host; análisis; **autoridad de registros** (`W/…/registry`, `W/evidence/E1`) |
| **WSL2 Ubuntu-24.04** (usuario `alvaro`, **sin sudo**) | 32 hilos, 15 GB de RAM | 9 GB usados con el barrido a `JOBS=5`; disco virtual que crece sobre `C:` | granja SIM, entrenamiento offline, tests, Dolphin por WSLg |
| **Mac mini M6** 24 GB | ocupado por Push-T | — | **fuera de la capacidad garantizada**. Solo tras STOP-6, con paridad independiente del backend (§9) |
| **RunPod** (opcional) | RTX 4090 ≈ 0,55–0,89 USD/h | sin pods | solo tras STOP-3 (§4) |

## 2. Convivencia con el barrido en curso (regla dura)

El barrido `G/sweep_1812/` sigue vivo (`supervisor.pid`, `JOBS=5`).

**Prohibido** hasta que termine o el humano lo pare: `pkill`/`killall`/`kill` a procesos ajenos; `S18/farm_scripts/10_collect.sh` (contiene `pkill -f "farm.run"`); **`sweep.py collect`** (reescribe `results.csv`) y `sweep.py status` si escribe; `wsl --shutdown`, cambiar `.wslconfig`, reiniciar Windows (STOP-2); escribir en `G/sweep_1812/`, en `G/melee-llm/` o en su caché de Phillip; cambiar `JOBS`; sincronizar hacia `G/melee-llm/`.

**Permitido** (operaciones realmente de lectura): `cat ~/melee-farm/sweep_1812/results.csv`, `ls`, `pgrep -af farm.run`, `free -g`, `nvidia-smi`. Trabajar en `G/dwm-code/`, `G/melee-llm-dwm/` y los árboles `G/dwm-*`: lectura, desarrollo y fixtures **sin lanzar `farm.run`**.

**Política única mientras el barrido siga activo** ([10](10_ROADMAP_AGENTE.md) §0): **cualquier lanzamiento propio de la granja** —un solo proceso incluido, y también los tests de integración marcados `sim`, `weights` o `slow` y `tools/inspect_rival.py`— requiere **STOP-0**. Las tareas separan implementación (estado `IMPLEMENTED`) y verificación de granja (`DONE`). Un proceso ajeno nunca se detiene ni se modifica. `pgrep` con código 1 significa «ningún proceso» (barrido terminado); un código ≥ 2 es un error del comando y se trata como «desconocido»: no se lanza.

Las tareas que no usan granja (supervisor, tests unitarios, `ObsRing`, cinta, modelos, datos) no esperan al barrido.

## 3. Memoria

### 3.1 Tamaños de datos [H] (recalculados)

Fila por jugador: NC33 (33 float32) o **NC61** (33 + 4 ranuras × 7 de proyectiles, lo que exige `Prereg16Encoder`; `E1/e1common.py:202-208`, `E1/data.py:91-104`).

| Corpus | Filas | NC33 float32 | **NC61 float32** |
|---|---:|---:|---:|
| R-PAR (512 + 128 partidas) | 6.183.458 | 1,63 GB | 3,02 GB |
| R-FOX train + val | 24.753.258 | 6,53 GB | **12,08 GB** |

Excluyen temporales, procesos Python, pesos y buffers. Con 15 GB en WSL **la caché completa nunca se convierte en un tensor NC61 residente**: memmap de NC33 y del sidecar (`D:\melee-data\cache\e1_v1_trval_items\projectiles.npy`, ≈ 2,77 GB), lectura por bloques, caché acotada y ventanas del lote construidas bajo demanda (`dwm/data/windows.py::to_nc61`). `--data-device cpu` siempre.

### 3.2 Presupuesto por perfil medido [P]

No hay umbral fijo de RAM: cada perfil se mide en T-F0-12 (`scripts/profile_arms.sh`, un B48 común jugado por las siete configuraciones de `F0-profile`) y la memoria exigida antes de un lanzamiento es el **RSS máximo medido del perfil × procesos concurrentes + 2 GB** de reserva (`bash scripts/mem_guard.sh`). El umbral provisional (`mem_guard.sh --provisional 3`: 3 GB por proceso) solo se usa hasta disponer de `profile.json`.

| Perfil | RSS orientativo (a sustituir por la medida) |
|---|---|
| Faynt vs Faynt, 48 carriles | ≈ 2,2 GB [H] (`S18/FARM_SETUP.md` §4) |
| + rival Phillip (subproceso ONNX CPU) | +0,5–1 GB [I] |
| + sombra (2 `EnvBatch`) | ≤ +1,0 GB (límite de T-SHADOW-05) |
| + `PresentModel` y `simlog` | por medir |
| Entrenamiento offline R-PAR NC61 por memmap | por medir (objetivo < 4 GB) |
| PPO (aprendiz + referencia + cachés) | por medir; **no** se extrapola de E28 (procesos de evaluación) |

Reglas: `bash scripts/mem_guard.sh` antes de cada lanzamiento (lo ejecuta `camp.sh`); `workers=1` (`--workers 4 --lanes 8` dio 149 f/s frente a 393 [H]); nada de `drop_caches`; el límite de WSL no se toca sin STOP-2.

## 4. RunPod

**No se exige RunPod antes del primer resultado científico útil** (Campaña 1). La decisión llega después de medir posiciones/s, VRAM, RAM y duración real, y siempre con **STOP-3** (gasto y subida de datos del simulador y pesos fuera de la máquina). Candidatos: F4f (RL), F6-R (receta con 5–7 semillas), F5/F6 si la granja local queda por debajo de 400 f/s agregados sostenidos.

Condiciones: reutilizar `W/pilot/e1/runpod/` corrigiendo los fallos de arranque conocidos (faltaban `zstandard` y NumPy [H]; el README del par W1-L confirma que aquellos dos intentos **no entrenaron**: no se les atribuyen rendimientos medidos en otros ensayos); el token no se abre ni se escribe; el pod se apaga y se comprueba `EXITED`. La cifra de E28 (6.337 f/s con 8 procesos en una 3090) es de evaluación y no se traslada a PPO.

## 5. Presupuesto

### 5.1 Horas de granja [P]

`horas = partidas × frames_medios / (3600 × f/s agregados)`. **23.694 frames por partida** es lo medido en Fox espejo (`W/research/fox_neutral2/confirm192/README.md:22-40`: 4.549.215 frames en 192 partidas); los 10.000 del R1 eran optimistas. 393 f/s es un proceso medido; 700–1.000 f/s agregados son una **previsión no validada** con predictor, sombra ni Phillip (118–290 f/s por proceso contra Phillip; P3 del barrido, Yoshi contra Arena Yoshi, 288 f/s): se validan en T-F0-12. Las partidas de cada fila son las de [05](05_EXPERIMENTOS.md) «Presupuesto», que manda.

| Campaña ([00](00_INDICE.md) §6.7) | Partidas | 393 f/s | 700 f/s | 1.000 f/s |
|---|---:|---:|---:|---:|
| **Campaña 1, tamaño base** (F0a–c, SIM-TRAJ, F3a, F4a, F3b) | 3.072 | 51,45 h | 28,88 h | 20,2 h |
| Ampliaciones reservadas de la Campaña 1 (F3a-q 192; F3a-amp 192; F3b-amp 384; F3b-alt 192) | hasta 960 | 16,08 h | 9,03 h | 6,3 h |
| F4b–f (alumnos 672, DAgger 384, `P` y `W*` en el panel 384, M-EXP 144, evaluación de RL 192) | 1.776 (1.584 sin la evaluación de RL) | 29,7 h | 16,7 h | 11,7 h |
| F5-1 + F5-2 + F5-3 | 5.904 | 98,9 h | 55,5 h | 38,9 h |
| **F6-1** (cinco brazos / seis) | 3.648 / 4.224 | 61,1 / 70,7 h | 34,3 / 39,7 h | 24,0 / 27,8 h |
| F6-C (curva contra `fox_d18_ditto_v4`; obligatoria) | 2.736 | 45,8 h | 25,7 h | 18,0 h |
| **Núcleo Fox** (Campaña 1 + F4b/c + F5-1/2/3 + F6-1 con cinco brazos + F6-C; sin `P`, M-EXP, RL ni F5-N2) | **16.416** | **274,92 h** | **154,35 h** | **108,0 h** |
| **Tabla Fox completa** (núcleo + F4d + F4e + F4f-eval), sin F5-N2 | **17.136** | **286,98 h** | **161,12 h** | **112,8 h** |
| F5-N2 (SIM; una comprobación exploratoria, [05](05_EXPERIMENTOS.md)) | 96 | 1,6 h | 0,9 h | 0,6 h |
| Tabla Fox completa con F5-N2 | 17.232 | 288,59 h | 162,02 h | 113,4 h |
| Condicional: `C_info` como sexto brazo de F6-1 (obligatorio si `C_info ≠ C*`) | 576 | 9,6 h | 5,4 h | 3,8 h |
| Condicional: F6-2 `H-RND` (solo si H2b se firmó) | 384 | 6,4 h | 3,6 h | 2,5 h |
| Opcional: `S` en la curva (un rival) | 912 | 15,3 h | 8,6 h | 6,0 h |
| Condicional: F6-R (7 semillas, STOP-11) | 2.688 | 45,0 h | 25,3 h | 17,7 h |
| Pista Yoshi (SIM) | ≈ 2.000 (2.500 ⇒ +500) | 33,5 h | 18,8 h | 13,2 h |
| **Escenario ampliado** (tabla con F5-N2 + sexto brazo + F6-2 + F6-R + Yoshi 2.000 + curva de `S`) | **23.792** | **398,45 h** | **223,70 h** | **156,6 h** |
| Escenario ampliado + ampliaciones de la Campaña 1 | 24.752 | 414,53 h | 232,73 h | 162,9 h |

Lectura honrada: la tabla Fox completa son **entre 5 y 12 días de granja continua**; el escenario ampliado, entre 7 y 17. Ningún subtotal se llama «obligatorio» sin más: el núcleo incluye F6-C (obligatoria) y excluye lo condicional. Los brazos con sombra y los rivales Phillip irán por el extremo lento. El RL de F4f (≈ 18 h locales estimadas en R1, sin medir) va aparte, igual que humo (8), perfilado (336), tests de regresión, recogida de DAgger, banco y Dolphin.

### 5.2 GPU-h de entrenamiento [P]

GPU-h es **tiempo de ocupación de la GPU** (no energía; esta sería kWh). No se compromete una cifra cerrada: cada receta mide posiciones/s, VRAM y RSS en sus **primeros 200 pasos** (`run.json`) y de ahí sale su presupuesto, que se anota antes de continuar. Rango esperado para todo el ciclo sin RL ni F6-R: **60–120 GPU-h locales** (el R1 decía ≈ 33 para todas las pistas a la vez: poco creíble). Partidas separadas en `compute_log.jsonl`: encoders, dinámicas, alumnos, DAgger, `P`, M-EXP (tres predictores), Yoshi, reentrenamientos, PPO.

La granja usa la GPU al 35–38 % y está ligada a un hilo de CPU; un entrenamiento pequeño en paralelo es viable solo si `nvidia-smi` muestra VRAM libre suficiente para el perfil medido.

### 5.3 Esfuerzo de implementación y calendario [P]

Las estimaciones individuales del roadmap R1 sumaban **47 días-agente** (no los 23–33 que declaraba), antes de campañas; las de R2, 83,75. La suma de las tareas actualmente enumeradas en [10](10_ROADMAP_AGENTE.md) §8 es **90,75 días-agente más 0,25 por cada ejecución de T-F0-15b** (F0 27,75; F1 10,5; F2 17; F3 4; F4 14,75; F5 11,5; F6 5,25), incluidas las pistas y las tareas opcionales y condicionales; los 7 días añadidos sobre R2 son las tareas y controles de la enmienda de cierre, presupuestados explícitamente. Sin las tareas completas de Dolphin y Yoshi son 83,75 días más relecturas; sin F5-N2 además, 82,25. El calendario de **8–11 semanas** es una **hipótesis de planificación** con tres pistas en paralelo (arnés/mecanismo, políticas directas, WM) y la granja como cuello, pendiente de verificar con el perfilado y las dependencias reales. F0 completo no cabe en la primera semana; el primer resultado científico (F0a y F3a) es alcanzable en ≈ 2–3 semanas.

### 5.4 Viabilidad por objetivo

| Objetivo | Viabilidad local |
|---|---|
| Aislar el efecto de D = 1 (F0a) | alta |
| Arnés causal validado (paridad, oráculos, cinta) | alta, con las correcciones de [04](04_IMPLEMENTACION.md) |
| `S`, `S-geo` y políticas directas pequeñas | alta |
| Encoders INV/REC y `H` | alta con carga por bloques |
| Campaña 1 | alta |
| Curva Fox D0–18 | viable como campaña prolongada |
| Confirmación de checkpoints (F6-1) | viable |
| Confirmación de receta con 5–7 semillas (F6-R) | costosa; STOP-11, probablemente RunPod |
| Superar al mejor Yoshi de Mateo con RL | incierta; fuera del presupuesto inicial |
| Bench oficial D0 en Dolphin | viable si se resuelve la tasa de cortes (§10) |
| Dolphin completo a varias demoras | costoso |
| Todas las pistas a la vez en el presupuesto del R1 | no creíble |

## 6. Disco y artefactos

`C:` tiene 51 GB libres y el disco de WSL crece sobre él. `df -h /mnt/c` antes de cada campaña: se exigen **≥ 20 GB libres** para lanzar y salta la alarma a **< 15 GB** durante la ejecución.

| Artefacto | Tamaño | Regla |
|---|---|---|
| Filas, manifiestos, `attempts.jsonl` | < 100 MB | `G/dwm-runs/<exp_id>/` + copia en `DWM/experiments/<exp_id>/`; **nunca se borran** |
| **SIM-TRAJ** | mínimo `(2·33 + 4·7 + 2·14 + 2·14)·4 = 600` bytes/frame ⇒ `432 × 23.694 × 600 = 6.141.484.800` bytes: **≥ 6,14 GB sin comprimir por campaña antes de incluir los inputs crudos (`sent_raw`/`applied_raw`), `chosen13`, máscaras y metadatos** | **fragmentos** comprimidos con manifiesto y sha; no hay un máximo fijado de antemano: el tamaño real por frame y la razón de compresión se miden en las primeras 24 partidas y con ellos se proyecta y fija el presupuesto antes de lanzar el resto; Yoshi duplica |
| Logits de DAgger | 728 + 85 categorías × 1 M posiciones = 3,25 GB float32 (1,63 GB float16) | **no se almacenan**: se conserva la traza causal y el maestro se recomputa por bloques |
| Telemetría por frame | por medir | muestreo 1 de cada 8 partidas; regenerable |
| SIM-BANK-v2 | < 1 GB [P] | `G/dwm-data/bank/v2` |
| Checkpoints (encoders, dinámicas, alumnos ≈ 40–80 MB; instantáneas individuales de los pasos 0, 500, 1.000, 2.000, 4.000 y final para el gimnasio) | ≈ 3–5 GB | `G/dwm-ckpt/`; los congelados llevan sha en los manifiestos inmutables de `DWM/registry/frozen/` (`candidates_stopB`, `f3b_students`, `core_stop5`, `replicas_<exp>`) |
| Replays `.slp` de Dolphin | 3–5 MB por partida | `G/dwm-runs/dolphin/` |
| HAL-MDS | ≈ 173 GB | **no cabe ni se descarga**; ninguna fase Fox depende de él. Selección por manifiesto, si algún día, con presupuesto de disco cerrado y STOP-12 |

Retención: **no hay borrado automático**. Cada artefacto lleva en su manifiesto `regenerable: true|false` y sus huellas; solo se borra lo regenerable, a mano, tras confirmación humana y dejando el manifiesto. Presupuesto total orientativo: 20–25 GB (el R1 decía ≤ 15; SIM-TRAJ lo desborda). Pesos, datos e ISO nunca en git.

## 7. Colas reanudables y lanzamiento

Interfaz nueva de `DWM/scripts/launch_bg.sh` (la de `S18/farm_scripts/launch_bg.sh` recibe nombres de script y les añade `.sh` [H]; no acepta un comando). En campañas no se llama a mano: lo invoca `scripts/camp.sh` ([10](10_ROADMAP_AGENTE.md) §0.1), que antes comprueba entorno, accesos, sellos, puertas, memoria y disco.

```bash
# uso: launch_bg.sh ID JOBS
#  - exige el contrato sellado $DWM_EXP/ID/contract.json (lo crea «camp.sh --prepare ID»; nunca se regenera)
#  - rechaza si $DWM_RUNS/ID/supervisor.pid está vivo
#  - setsid nohup $PY -m dwm.farm.supervisor run --exp ID --jobs JOBS
#      > $DWM_RUNS/ID/supervisor.log 2>&1 < /dev/null &   ; escribe supervisor.pid
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -lc 'source ~/melee-farm/dwm-code/scripts/env.sh && cd "$DWM" && bash scripts/camp.sh --prepare F0a && bash scripts/camp.sh F0a 2'
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -lc 'source ~/melee-farm/dwm-code/scripts/env.sh && cd "$DWM" && $PY -m dwm.farm.supervisor status --exp F0a'
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -lc 'touch ~/melee-farm/dwm-runs/F0a/STOP'      # parada limpia
```

Probada por T-LAUNCH-01 (sobrevive al cierre de `wsl.exe`; rechaza duplicados). Los comandos largos con variables van en ficheros `.sh` [H] (`FARM_SETUP.md` §5). Reanudación: una celda íntegra no se repite; una incompleta sin proceso vivo se **archiva** en `attempts.jsonl` y se repite entera. Entrenamientos: `last.pt` cada 500 pasos y `--resume`, **más** instantáneas individuales (`step_000000.pt`, `step_000500.pt`, …) que no se sobrescriben.

## 8. Monitorización

| Qué | Comando |
|---|---|
| RAM / GPU / disco | `free -g` · `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader` · `df -h / /mnt/c /mnt/d` |
| Procesos | `pgrep -af "farm.run"` (solo lectura) |
| Progreso | `supervisor status` (partidas por celda, **sin marcador**) |
| Predictor | `fallback_frames`, `wm_ms_p99`, `other_fallback` en la telemetría |
| Barrido en curso | `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- cat ~/melee-farm/sweep_1812/results.csv` |
| Push-T | `dwm.registry.pusht_watch` con `--maxdepth 5` ([11](11_LECCIONES_JEPA_PUSHT.md) §6); solo lectura; al cerrar T-F0-15, antes de cada STOP que lo exija y cada 48 h |

Alarmas del supervisor (escribe `ALERT` y deja de lanzar): `MemAvailable` < 2 GB; `C:` < 15 GB; celda sin filas nuevas en 45 min; tasa de `error` > 2 % en un brazo.

## 9. Mac mini

Fuera de la capacidad garantizada mientras Push-T lo use. Si STOP-6 lo autoriza: `nice -n 19`, `FARM_FAYNT_THREADS ≤ 6`, y antes **paridad independiente** del backend (`W/ops/mac/faynt_backend_override.py` reimplementa `__init__`/`decide` de una versión anterior [H]): reproducir T-REG-01 (11/48) y las tres pruebas de la cinta. Ningún resultado confirmatorio se juega en el Mac.

## 10. Dolphin

- **Primero WSLg** [H] (`W/research/fox_bench/DOLPHIN.md:162-195`): ya se ejecutaron **tres partidas simultáneas** con CPU, puertos y directorios aislados, a ≈ 19,9 frames/s cada una. Hay que volver a perfilar con los modelos actuales y el predictor, mirando el **percentil inferior** del rendimiento por partida.
- **Límite de tiempo** [H]: `M/melee_llm/bench/scheduler.py:51` fija 25 min externos en `fast` y `realtime`. Una partida de reloj completo (≈ 28.923 frames) cabe en 25 min solo a ≥ **19,28 f/s** de media, sin margen para carga y cierre; a 16,4 f/s tarda ≈ 29,4 min y el bench **censuraría** las partidas largas. Antes de cualquier envío: piloto de compatibilidad. En campañas locales se usa un **timeout local de 40–45 min**, siempre informado aparte del oficial; los cortes externos se conservan en `attempts.jsonl`.
- Coste secuencial a 16,4 f/s: 16 partidas 7,8 h; 64, 31,4 h; 100, 49 h; 216, 105,8 h. Orden de inversión: validación técnica de mandos → neutral2 contra Faynt D0 → mejor candidato con demora frente a controles a D = 2 y 12 → D = 18 contra el Phillip ditto **tras STOP-6 y el cierre de F6-1** (rival reservado: exige además STOP-10). Estimador primario por partida; trayectorias únicas como sensibilidad.
- **Xvfb** y sus paquetes solo si el piloto con WSLg no basta: los instala el humano (**STOP-1**; el usuario de WSL no tiene sudo).
- ISO NTSC 1.02 local; no se copia ni se publica. El bot de Dolphin no aplica doble demora ([04](04_IMPLEMENTACION.md) §8).

## 11. Seguridad y cumplimiento

- `scripts/check_env.sh` informa **solo presencia o ausencia**, nunca valores: `[ -n "${ANTHROPIC_API_KEY+x}" ] && echo "ANTHROPIC_API_KEY: presente" && exit 1`; `pip list` del venv sin `anthropic` (test `tests/test_env.py::test_no_anthropic_key_or_sdk`, T-ENV-01, que también busca `anthropic`, `@anthropic-ai/sdk` y `@ai-sdk/anthropic` en el código y en los manifiestos de dependencias). Prohibido `env | grep` o cualquier volcado del entorno a logs.
- Red: ninguna conexión externa sin su STOP (3 RunPod/subidas, 7 PR/publicar, 8 stomped incluida la medición de RTT, 9 netplay, 12 descargas y actualización de revisiones fijadas). No se envían nombres, rutas ni datos del proyecto a servicios externos.
- Secretos (`user.json` de Slippi, tokens de HF/RunPod): nunca se leen ni se copian.
- Sello E1: ningún comando del plan usa `--allow-test`; T-SEAL-01 protege la autoridad única del registro.
