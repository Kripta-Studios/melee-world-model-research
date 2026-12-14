# 04 · Implementación: arquitectura de código de extremo a extremo

Versión R3 (2026-12-13; parches P01–P17 de [REVISION_ASTRA_R2](REVISION_ASTRA_R2.md)). Rutas, etiquetas y **canon** (convención temporal, brazos, demoras, rivales, semillas, reservas, fases) como en [00_INDICE](00_INDICE.md) §2, §5 y §6, y valores únicos en [00](00_INDICE.md) §6.8; aquí no se redefinen. Los números de línea se refieren a `M/` en `b35e35e` + cambios locales y a `W/` a fecha 2026-12-12 y están **verificados por lectura** donde llevan [H]; el agente debe **releer cada punto de inserción** antes de editar.

## 1. Principios

1. **Dos repositorios, una frontera clara.** En `M/` (fork de Mateo) solo entra lo que tiene que ejecutarse dentro de la granja o de Dolphin: el cerebro `present`, el simulador sombra, los ganchos de `run.py`/`faynt.py`/`remote.py`, el rival `scripted` de pruebas, el bot de Dolphin y, en su pista, el arreglo de PPO. Todo lo demás vive en `DWM/` dentro de `W/`.
2. **Los cambios en `M/` son aditivos y el comportamiento por defecto no cambia.** Las restricciones nuevas (rechazo de cerebros compartidos, cinta de aleatoriedad, `lanes == games`, crítico con mando aplicado, opciones desconocidas que fallan) se activan **solo** con la opción explícita `--dwm` de `farm.run` (la ponen siempre las campañas del supervisor) o con su opción propia. Sin ellas, `farm.run` y `farm.rl` hacen exactamente lo de hoy (T-REG-01, T-REG-04).
3. **Tres interfaces separadas por tipo**: brazos causales, oráculos y observadores (§3.3). Ninguna función del camino causal acepta verdad privilegiada; la telemetría se ejecuta **después** de congelar la decisión.
4. **Un brazo = una clase** con la firma de su interfaz. Añadir un brazo no toca el arnés.
5. **Código y artefactos persistentes nunca comparten destino de sincronización**; los registros de acceso y sellos tienen **una única autoridad en `W/`** (§2).
6. **Sin dependencias nuevas** fuera de `torch`, `numpy`, `scipy`, `pytest`. Ningún SDK de LLM en ningún sitio; ninguna llamada a la API de pago por uso de Anthropic ([00](00_INDICE.md) §3).

## 2. Entornos, aislamiento y sincronización

| Entorno | Para qué |
|---|---|
| WSL, venv de Faynt `G/melee-llm/vendor/Faynt-Tournament/.venv/bin/python` (3.12, torch cu128, slippi-ai editable, melee 0.47.6 [H] `S18/FARM_SETUP.md`) — **solo se lee** | granja, cerebro `present`, SIM-TRAJ/SIM-BANK, entrenamiento offline |
| WSL, venv de slippi-ai (onnxruntime CPU) | rival Phillip (proceso aparte, `farm/remote.py`) |
| Windows | análisis (`numpy`, `scipy`), redacción; **autoridad de registros** |

### 2.1 Árboles (cuatro clases; no se mezclan)

| Clase | Ruta | Quién escribe | Sincronización |
|---|---|---|---|
| **Código DWM** | `G/dwm-code/` (copia de `W/research/delay_world_model/` sin los directorios `registry/` y `experiments/` **de la raíz**; el paquete de código `dwm/registry/` sí se copia) | solo `sync_wsl.sh` | `rsync -a --delete` permitido: el destino **solo** contiene código |
| **Código de granja DWM** | `G/melee-llm-dwm/` (copia de `M/` sin `.git`, `vendor`, `.venv`, `data`; `vendor` → enlace simbólico de **lectura** a `G/melee-llm/vendor`). `G/melee-llm-base/` = copia de `M/` **anterior a los parches DWM** (`sync_wsl.sh --snapshot-base`, una sola vez en T-F0-01; solo lectura; referencia de T-REG-02 y T-REG-04) | solo `sync_wsl.sh` | ídem (la copia base no se vuelve a sincronizar) |
| **Artefactos persistentes** | `G/dwm-data/` (SIM-TRAJ, SIM-BANK, cachés), `G/dwm-ckpt/`, `G/dwm-runs/<exp_id>/` (filas, logs, manifiestos, intentos), `G/dwm-live/` (`data/train/runs` de RL), `G/dwm-phillip-batched/` | campañas y entrenamientos | **nunca** destino de `rsync --delete`; se copian a `W/` con `pull_results.sh` (`rsync -a`, sin `--delete`) |
| **Registros y sellos (autoridad única)** | `W/research/delay_world_model/registry/` y `W/evidence/E1/` en `/mnt/c`, accedidos por el enlace `G/w → /mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/melee-world-model-research` | supervisor y scripts, en el sitio | no se copian |

Motivos [H]: `E1/e1common.py:25-27` deduce `REPO` de la ubicación del propio fichero y de ahí cuelgan `TEST_ACCESS_LOG`, `FROZEN_MODELS` (`:44-45`) y el marcador `independent_test_opening.json` (`:124-128`). Copiar `pilot/e1` a otra raíz crearía un segundo registro vacío que permitiría saltarse el sello. Por eso **`pilot/` no se copia**: se importa a través de `G/w/pilot/e1` (el enlace resuelve a los mismos ficheros; `e1common` no tiene por sí mismo ninguna protección contra una segunda copia, así que la comprobación la hace DWM **antes de importar y usar E1**: `dwm.registry.access.assert_e1_authority()` exige que la ruta real de `e1common` sea `W/pilot/e1`, y una segunda copia del árbol provoca un **error de arranque**; T-SEAL-01 lo prueba solo con metadatos y una autoridad de juguete). El sello E1 no se abre en este ciclo ([00](00_INDICE.md) §6.6): ningún comando del plan pasa `--allow-test`.

### 2.2 `DWM/scripts/sync_wsl.sh` (solo código)

```bash
#!/usr/bin/env bash
set -euo pipefail
K="/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios"; G="$HOME/melee-farm"
for d in dwm-code melee-llm-dwm; do            # ambos destinos validados ANTES de cualquier rsync --delete
  case "$(realpath -m "$G/$d")" in "$G/$d") ;; *) echo "destino inesperado: $G/$d" >&2; exit 2;; esac
done
for d in "$G/dwm-code" "$G/melee-llm-dwm"; do   # guarda: un destino de código no puede contener artefactos
  if [ -d "$d" ] && find "$d" \( -name rows.jsonl -o -name results.jsonl -o -name '*.pt' -o -name access_log.jsonl -o -name contract.json \) -print -quit | grep -q .; then
    echo "ABORTO: $d contiene artefactos; no se sincroniza con --delete" >&2; exit 3; fi; done
if [ "${1:-}" = "--snapshot-base" ] && [ ! -e "$G/melee-llm-base" ]; then   # copia de M/ previa a los parches (una sola vez)
  rsync -a --exclude=.git --exclude=/vendor --exclude=.venv --exclude=/data/ --exclude=__pycache__/ \
    "$K/melee-llm-neutral2-pr/" "$G/melee-llm-base/"
  ln -sfn "$G/melee-llm/vendor" "$G/melee-llm-base/vendor"; chmod -R a-w "$G/melee-llm-base"
fi
rsync -a --delete --exclude=.git --exclude=/vendor --exclude=.venv --exclude=/data/ --exclude=__pycache__/ \
  "$K/melee-llm-neutral2-pr/" "$G/melee-llm-dwm/"
ln -sfn "$G/melee-llm/vendor" "$G/melee-llm-dwm/vendor"
rsync -a --delete --exclude=/registry/ --exclude=/experiments/ --exclude=__pycache__/ \
  "$K/melee-world-model-research/research/delay_world_model/" "$G/dwm-code/"
test -f "$G/dwm-code/dwm/registry/access.py" || { echo "ABORTO: falta dwm/registry en el destino" >&2; exit 4; }
ln -sfn "$K/melee-world-model-research" "$G/w"
mkdir -p "$G"/{dwm-data,dwm-ckpt,dwm-runs,dwm-live/data/train/runs,dwm-phillip-batched,dwm-simlog}
```

Las exclusiones van **ancladas** (`/registry/`, `/experiments/`): un patrón sin ancla (`--exclude registry`) eliminaría también el paquete `dwm/registry/` (`access.py`, `frozen.py`, `gates.py`, `report.py`, `pusht_watch.py`); T-SYNC-01 lo comprueba. Los contratos y prerregistros de campaña viven en `$DWM_EXP/<id>/` (en `W/`), nunca en un destino de `rsync --delete`.

Nunca se sincroniza hacia `G/melee-llm/` ni `G/sweep_1812/` (árboles del barrido en curso).

### 2.3 `DWM/scripts/env.sh`

```bash
export G=$HOME/melee-farm
export DWM=$G/dwm-code DWM_REG=$G/w/research/delay_world_model/registry DWM_EXP=$G/w/research/delay_world_model/experiments
export DWM_DATA=$G/dwm-data DWM_CKPT=$G/dwm-ckpt DWM_RUNS=$G/dwm-runs DWM_SIMLOG_DIR=$G/dwm-simlog
export MELEE_SIM=$G/melee-brute MSL_DATA_DIR=$G/msl-data
export MD=$G/melee-llm-dwm MELEE_LLM_LIVE=$G/melee-llm-dwm   # MD: raíz de los tests del arnés; vendor/ por enlace; data/train/runs de RL -> DWM_RL_RUNS
export DWM_RL_RUNS=$G/dwm-live/data/train/runs
export FARM_PHILLIP_BATCHED=$G/dwm-phillip-batched
export E0_DATA=/mnt/d/melee-data
export PYTHONPATH="$DWM:$MD/train:$MD:$MELEE_SIM:$G/w/pilot/e1"
export DWM_EXTRA_PYTHONPATH="$DWM:$G/w/pilot/e1"            # lo añade farm/remote.py al PYTHONPATH de sus subprocesos
export PYTHONDONTWRITEBYTECODE=1                            # ningún __pycache__ en los árboles de código ni en W/
export UV_OFFLINE=1                                         # la conversión ONNX de Phillip no descarga nada (si falta algo: STOP-12)
export PY=$G/melee-llm/vendor/Faynt-Tournament/.venv/bin/python
farm() { (cd "$G/melee-llm-dwm/train" && "$PY" -m farm.run --dwm "$@"); }
bash "$DWM/scripts/check_env.sh" || return 1

Cambios que esto exige en `M/` (todos con valor por defecto idéntico al actual):

| Punto [H] | Hoy | Cambio |
|---|---|---|
| `farm/common.py:23` | `LIVE = Path.home() / "projects/ai/melee-llm"` | `LIVE = Path(os.environ.get("MELEE_LLM_LIVE", Path.home() / "projects/ai/melee-llm"))` |
| `farm/rl.py:435` | `run = LIVE / "data/train/runs" / a.run` (**escribe** bajo `LIVE`) | `Path(os.environ.get("DWM_RL_RUNS", LIVE / "data/train/runs")) / a.run`; T-ISO-01 comprueba que con el entorno DWM no se crea nada bajo `G/melee-llm/` |
| `farm/phillip.py:10-20` | no importa `os`; `BATCHED = Path("/mnt/data/melee/phillip-batched")` **fijo en el código** (no existe la variable `FARM_PHILLIP_BATCHED` en `M/train/farm/` [H], `grep`) | añadir `import os` y `Path(os.environ.get("FARM_PHILLIP_BATCHED", "/mnt/data/melee/phillip-batched"))`. Verificar antes qué hace la copia de `G/melee-llm` (puede llevar un parche local, `S18/FARM_SETUP.md`); DWM usa su propia caché para no compartir `.lock` ni ficheros con el barrido |
| `farm/phillip.py:28-38` | si tiene que convertir el modelo invoca `uv run --no-project --with onnx --with numpy` [H], que puede descargar dependencias | sin cambio de código: `env.sh` exporta `UV_OFFLINE=1`; si la conversión falla por dependencias ausentes, el error remite a **STOP-12** (T-ISO-03) |
| `farm/remote.py:55` | reconstruye `PYTHONPATH = [REPO/train, REPO, SIM]` y **descarta** el heredado | añadir al final `os.environ.get("DWM_EXTRA_PYTHONPATH", "")` si no está vacío (`env.sh` la exporta). T-ISO-02: el subproceso importa `farm.common` desde `G/melee-llm-dwm` y `LIVE` vale `G/melee-llm-dwm` |

`check_env.sh` informa **solo presencia o ausencia** (nunca valores): aborta si existe `ANTHROPIC_API_KEY` o si `pip list` del venv contiene `anthropic`; avisa si `MELEE_LLM_LIVE` resuelve a `G/melee-llm`.

## 3. El arnés: demora de observación, oráculos y simulador sombra

### 3.1 Contrato temporal

Convención de [00](00_INDICE.md) §5.1: `u_j = a_{j−D−1}`, `Q_F = (a_{F−D..F−1}) = (u_{F+1..F+D})`, `a_F → u_{F+D+1}`. La granja de Mateo implementa demora de **actuación** (`faynt.py:275-298` [H]: `queued` de longitud `D+1`, se desplaza, se pulsa `queued[i, 0]`). El cerebro nuevo implementa demora de **observación**: en el frame físico `t` entrega la observación lógica `F = t − D` y pulsa `a_F` de inmediato (actúa en `t+1 = F+D+1`). La equivalencia es válida con demora fija, cola inicial conocida (neutra), observaciones causales, misma secuencia lógica de evaluaciones de la política y aleatoriedad acoplada; **se demuestra con tests** (T-PAR-02 y las tres pruebas de §3.9), no se supone.

Todo registro lleva **dos índices**: `logical_frame` (F) y `physical_frame` (t). Con demora de observación los mandos de la cola ya han actuado físicamente cuando se consulta al predictor: `decision_id = F`, `application_frame = F+D+1` (previsto) y el observado.

Tres representaciones del mando, nunca mezcladas:

| Nombre | Qué es | Códec [H] |
|---|---|---|
| `chosen13` | paquete elegido por Faynt (`NEUTRAL` de 13 valores, `faynt.py:219`). Es el **mando lógico**: se conserva tal cual, con independencia de las conversiones físicas | `E1/adapter_faynt.py:251` `ctrl14_from_faynt_packed` → `chosen14` es una conversión **aproximada** (`:235-261` [H]): solo alimenta la cola del predictor, nunca reconstruye `own` |
| `sent_raw` | fila cruda `input_dtype` enviada al motor (`controller.raw_input`) | — |
| `applied_raw` / `applied14` | entrada que produjo el estado actual (leída de `frame.inputs` en el frame siguiente) | `adapter_faynt.py:230` `controller_from_ctrl14` para volver a `Controller` |

El último mando `own` se reconstruye con **el mismo códec que Faynt**: `CausalBatch` lleva `last_chosen13[B, 13]` (inicializado a `NEUTRAL` en `reset`) y, después de `present_game` (que por sí solo reconstruiría el `controller` de ambos jugadores con el códec de las filas, `adapter_faynt.py:327-351` [H]), se **reemplaza** `p0.controller` por `controller_of(last_chosen13)`, exactamente como hace `FayntBrain` (`faynt.py:283-284` [H]). La cola del predictor usa el códec de entrada del motor (`sent_raw` → `ctrl14`). En los modelos: `ctrl14` (crudo), `ctrl15_raw_visible` (`ctrl14` + bit de visibilidad) y `ctrl15_normalized` (lo que entra a la red); la normalización se aplica **una sola vez**, dentro de `PresentModel` (T-MODEL-14).

### 3.2 Estructuras (`M/train/farm/present.py`, nuevo)

```python
class ObsRing:
    """Últimos D+1 frames físicos de los carriles de este cerebro.
    push() hace COPIAS REALES (np.array(x, copy=True)) de obs, inputs, has_input, fresh, active y de los eventos:
    run.py:116-136 [H] entrega vistas (`env.current_frame`, `inputs`, `fresh`) que se reutilizan y modifican en el paso siguiente."""
    def push(self, frame: Frame) -> None
    def delayed(self, D: int) -> DelayedFrame
    # DelayedFrame.valid[lane] = active_delayed & active_now & (generation_delayed == generation_now) & (age >= D)
    # generation[lane] se incrementa en cada `fresh`; así la observación de una partida terminada
    # no reaparece D pasos después en la partida siguiente del mismo carril (T-PAR-08).

@dataclass(frozen=True)
class CausalSeat:                    # enrutado; NUNCA entra en tensores del modelo
    lane: int; port: int; generation: int; logical_frame: int; physical_frame: int

@dataclass(frozen=True)
class CausalBatch:                   # lo único que ve un brazo causal (arrays de solo lectura: setflags(write=False))
    game_F: list["Game"]             # s_F parseado (p0 = propio); p0.controller = controller_of(last_chosen13)
    last_chosen13: np.ndarray        # [B, 13] último paquete elegido por Faynt (NEUTRAL en reset); mando lógico exacto
    hist_rows: np.ndarray            # [B, H, 2, 33] filas NC33 hasta F, perspectiva propia, ANTES de sustituir `own`
    hist_items: np.ndarray           # [B, H, 4, 7] sidecar de proyectiles hasta F
    history_mask: np.ndarray         # [B, H] bool: False en el relleno de historias incompletas (inicio de partida)
                                     # H = hist_len = 16; solo L0 recibe H = 16 + r, r = (-D) mod 4 (hasta 19)
    own_queue14: np.ndarray          # [B, Dmax, 14] Q_F en ctrl14 (códec de entrada del motor), alineada a la izquierda
    own_queue_raw: np.ndarray        # [B, Dmax] filas crudas (solo la consumen los brazos X, vía la sombra)
    queue_mask: np.ndarray           # [B, Dmax] bool; suma = D[b]. En la granja Dmax = D del brazo (hasta 18)
    D: np.ndarray                    # [B] int (lotes multidemora en entrenamiento; constante en la granja)
    opp_last14: np.ndarray           # [B, 14] mando del rival aplicado en F
    stage: np.ndarray                # [B] índice en E.STAGES
    frame_id_F: np.ndarray           # [B]
    items_state: list["ItemCausalState"]   # estado causal del asignador hasta F (ids, ranuras, dos últimas posiciones)
    reset: np.ndarray                # [B] bool
    seats: tuple[CausalSeat, ...]    # enrutado y registro; prohibido como característica

@dataclass(frozen=True)
class OracleBatch:                   # solo OracleArm y Observer
    gs_t: list["GameState"]          # estado verdadero en t = F+D
    game_t: list["Game"]             # del parser verdadero independiente (§3.4)
    inputs_window: np.ndarray        # [B, D, 2] mandos reales de ambos en F+1..t
    items_t: list

@dataclass(frozen=True)
class PresentBatch:                  # salida de cualquier brazo
    games: list["Game"]; fallback: np.ndarray; info: dict     # fallback[b]=True si se entregó game_F por fallo

@dataclass(frozen=True)
class FrozenDecision:                # copia inmutable hecha tras decidir
    seats: tuple[CausalSeat, ...]; presented: tuple; chosen13: np.ndarray; fallback: np.ndarray; wm_ms: float

class CausalArm(Protocol):
    needs_shadow: bool
    def present(self, ctx: CausalBatch) -> PresentBatch: ...

class OracleArm(Protocol):
    def present(self, ctx: CausalBatch, truth: OracleBatch) -> PresentBatch: ...

class Observer(Protocol):
    def observe(self, decision: FrozenDecision, truth: OracleBatch) -> None: ...
```

Reglas: (a) `lane`, semilla del simulador, `generation` e identificadores de partida **no** entran en ninguna entrada numérica del modelo (T-LEAK-01 comprueba que `PresentModel.predict` no recibe `seats`); (b) los observadores se llaman después de `FrozenDecision`, con copias, su propio flujo de la cinta (`telemetry`) y sin referencias a tensores mutables, cachés ni al entorno de la política (T-LEAK-08, T-RNG-03); (c) `inspect.signature` de todo `CausalArm.present` tiene exactamente un parámetro (T-CAUS-03).

### 3.3 Brazos implementados

| Clase | Nombre científico (el que se guarda en las filas) | Spec `arm=` | Interfaz | Sombra | Presente que entrega |
|---|---|---|---|---|---|
| `ArmA` | `A` (`A0` a D = 0) | `A` | Causal | no | `game_F` (equivale a `faynt,delay=D,own=1`) |
| `ArmEFull` | `E-full` | `Efull` | Oráculo | no | `game_t` del **parser verdadero** desde el primer frame físico; mismo flujo lógico de decisiones que `A0`. Debe ser idéntico a `A0` **desde el primer frame válido** |
| `ArmEMatched` | `E-matched` | `Ematched` | Oráculo | no | arranque idéntico al de la condición con demora (D frames neutros, caché vacía, primer paso del modelo en `t = D`); después `game_t` del parser verdadero. Su referencia determinista es `A0w`: `A0` con el mismo calentamiento impuesto (`faynt:…,delay=0,own=1,warmup=D`) |
| `ArmEAdapt` | `Ea` | `Ea` | Oráculo | no | `E-matched` pasado por el adaptador común: `gamestate_to_row(gs_t)` → `present_game` con ítems **I1** (mide lo que pierde el adaptador: porcentaje, ítems, OTHER) |
| `ArmEShadow` | `Es` | `Es` | Oráculo (prueba técnica) | sí | sombra desplegada con los mandos **reales** de ambos; `es_mismatch_frames == 0` frente a `obs_t` (estado nativo **y** observación canónica) |
| `ArmX` | `Xp`, `Xq`, `Xz` | `Xp`, `Xq`, `Xz` | **Diagnóstico SIM** (información ampliada: estado interno de SIM e inputs crudos) | sí | sombra con `own_queue_raw` + rival persistente / cadena de q / neutro → `gamestate_to_row` → `present_game`. No compite; no existe en Dolphin |
| `ArmModel` | `S`, `S-geo`, `L0`, `L2-Z`, `H`, `H-RND`, `H-SUP` (leído del checkpoint) | `M` + `wm=RUTA` | Causal | no | `PresentModel.predict` → `present_game` |

Esta tabla es la **única** conversión entre nombre científico y spec. En `rows.jsonl`, `DWM_ARMS`, informes y prerregistros se usa siempre el nombre científico del canon ([00](00_INDICE.md) §6.1); la spec solo aparece en `bot_spec`.

Las políticas directas (`C0`, `CD<d>`, `CM`, `CQ-pad`, `CQ-full`, `CDAG`, `CQ-full-DAG`, `C18`, `R`) **no** usan `present`: son pesos de Faynt jugados con `faynt:/ruta,delay=D,own=1[,queue=pad|full][,dcode=1]` (§6.4). `P` es `present:/ruta_alumno,arm=M,wm=RUTA,unc=1,…` (alumno que consume el presente predicho; `unc=1` carga `dwm_extra.pt` con su adaptador de incertidumbre).

Todos los brazos con presente reconstruido pasan por **la misma** función `present_game` (`E1/adapter_faynt.py:327` [H]). `Xp − Ea` y `W − Xp` mezclan información, hipótesis rival, adaptador y distribución de trayectorias: son **contrastes diagnósticos**, y la atribución predictor/consumidor se hace con el cruce de cachés de §6.8, no con ellos. `Xp` solo coincide con el presente exacto si su hipótesis rival acierta.

### 3.4 El cerebro

```python
class FayntPresentBrain(FayntBrain):
    """spec: present:VARIANTE,arm=ARM,delay=D[,own=0|1][,tape=0|1][,wm=RUTA][,q=RUTA][,opp=persist|q|unk|zero]
             [,item_mode=I1|I0|true][,unc=1][,neutral2=1][,pseed=N][,tele=1][,simlog=1]   /PERSONAJE
    VARIANTE = pesos de Faynt (10M-Arena o ruta absoluta de un alumno). Opción desconocida => ValueError.
    El parser valida las combinaciones admitidas por brazo: `wm` solo con arm=M; `q` solo con opp=q; `unc=1` solo con arm=M
    y pesos de alumno; `own=0` solo en las celdas de F0a declaradas; con --dwm, `tape=1` es obligatorio en toda campaña."""
```

`item_mode` y no `items`: en `FayntBrain` `items` se convierte a entero (`faynt.py:239` [H]).

Flujo por frame físico `t` (una llamada a `act`):

1. `ring.push(frame)` (copias). `truth_parser[i]` (**parser verdadero independiente**, uno por asiento) procesa **todos** los frames físicos en orden; nunca se copia ni «salta» un parser: el `Parser` de slippi-ai y `ItemAssigner` (`adapter_faynt.py:516`) llevan estado de ranuras que se corrompe si se omiten frames (referencia: `W/sources/vladfi1__slippi-ai/slippi_db/parse_libmelee.py:106-151`).
2. Si hay sombra: `shadow.record(frame)`.
3. `delayed = ring.delayed(D)`; `states = self.states(delayed)` solo para carriles `valid`. `causal_parser[i]` (el de `FayntBrain`) recibe exclusivamente frames ≤ F.
4. **`Checker` antes de cualquier transformación.** Hoy `Brain.act` (`common.py:149`) llama al `Checker` (`:73-102`) comparando `last_read` con la lectura reconstruida de eventos; con `own=1` o presente reconstruido `last_read` ya está alterado a propósito, y un `act` nuevo que no lo llame aprobaría con cero comparaciones. El cerebro guarda `raw_read[i] = causal_parser(states[lane])` y el `Checker` DWM compara `raw_read` con los eventos **del frame F** (los eventos del ring, no los de `t`). Aceptación (T-PAR-05): `compared == expected_active_seat_frames`, `compared > 0`, `unexpected_differences == 0`. Las transformaciones (`own`, presente) se validan aparte (T-D0-01, T-PAR-06).
5. Se construye `CausalBatch` (historia cruda antes de `own`; `history_mask`; `Q_F` con sus tres representaciones; `items_state`).
6. `PresentBatch = arm.present(ctx)` o `arm.present(ctx, truth)` según la interfaz. **A D = 0 no se construye predictor ni se indexa la cola**: se devuelve `game_F` (identidad exacta; `own_queue14[-1]` no existe a D = 0).
7. Un único paso de Faynt por frame lógico sobre los presentes entregados; `neutral2` (si procede) se evalúa sobre el presente entregado (`faynt.py:257-273`).
8. `chosen` se desplaza (misma semántica que `queued`) y `last_chosen13` se actualiza; se pulsa `a_F` para los asientos `valid`.
9. `FrozenDecision` → observadores de **decisión** (`Telemetry`, y la primera etapa de `SimLog`).
10. **Registro físico, fuera de `act`.** `farm.run` ensambla los inputs de ambos jugadores y ejecuta `env.step` **después** de `br.act` (`run.py:123-139` [H]); un observador llamado solo dentro de `act` no ve el input ensamblado ni el resultado del último frame. Por eso el registro tiene dos etapas: `run.py` entrega al registrador (`br.simlog`) copias del **input ensamblado antes de `env.step`** (`sent_raw` de ambos) y, **después del paso y antes de cualquier reinicio**, del estado, del input aplicado (`applied_raw`) y del indicador terminal. `SimLog` empareja ambas etapas por partida, generación, jugador y frame. El registrador nunca devuelve información al cerebro (T-LEAK-08, T-DATA-05).

Detalles obligatorios:

1. **Arranque.** Durante los primeros D frames físicos de una partida no hay observación lógica: se pulsa neutro y no hay paso del modelo (el paso k del modelo corresponde a `F = k`, igual que en el camino de actuación). `E-full` es la excepción deliberada (decide desde `t = 0`).
2. **Carriles terminados.** Un carril activo en `F` puede haber terminado en `t`: `valid` lo excluye. Los carriles terminados conservan su último estado en el lote sin modificar sus colas semánticas; el relleno necesario para mantener el tamaño del lote se cuenta aparte (`pad_fill_steps`). Requiere `--lanes == --games` (sin reasignación), que `--dwm` exige; la réplica histórica E41 (`--games 64 --lanes 32`) se ejecuta **sin** `--dwm` y sin `present`.
3. **Una sola caché KV de Faynt**, alimentada en orden con los presentes entregados; el reinicio llega con el `fresh` retrasado.
4. **Fallos del predictor** (NaN, excepción, entropía fuera de rango): se entrega `game_F` en ese frame, se marca `fallback[b]`, y se registra `{logical_frame, causa, racha, frames_desde_último_fallback}`: la caché del consumidor **sigue siendo sintética** aunque un frame sea verdadero-retrasado. La partida **se conserva en el análisis** del sistema desplegado; la fiabilidad se juzga con una puerta aparte ([06](06_EVALUACION_Y_ESTADISTICA.md)).
5. **Conversión SIM→fila**: `GameState` de SIM conserva `percent` como float32 (`M/melee_llm/sim/state.py:118`); el truncado ocurre en el adaptador. Revisar `facing`, `action_frame` y puertos al escribir `gamestate_to_row` para la granja; T-PAR-06 fija tolerancias por campo, máscaras de OTHER, FoD, ítems y mandos.
6. **Historia.** `hist_len = 16` para todos los brazos salvo `L0`, cuya historia es de 16 frames por bloques de 4 con ancla retrasada `r = (−D) mod 4`: recibe `16 + r` frames observados (hasta 19) ⇒ `RowHistory(19)` para ese brazo.

### 3.5 Simulador sombra (`M/train/farm/shadow.py`, nuevo)

```python
class ShadowSim:
    def __init__(self, lanes, D, data_dir, ucf): ...
    def configure(self, lane, match_config): ...      # mismo MatchConfig (escenario, semilla, personajes, UCF)
    def reset(self, lanes): ...                       # inicio de partida: retrasado y sombra en frame 0, máscaras a cero
    def record(self, frame) -> None                   # el lote RETRASADO avanza un frame con los inputs de hace D frames
    def rollout(self, lanes, own_raw, opp_raw) -> ShadowObs    # estado en F+D; no altera el lote retrasado
    def state_hash(self, lane) -> bytes               # hash del estado NATIVO
    def obs_hash(self, lane) -> bytes                 # hash de la OBSERVACIÓN canónica
```

Mecanismo [P]: dos `EnvBatch` por proceso — **retrasado** (D frames por detrás del principal, mismos inputs crudos) y **sombra** (`sombra.copy_matches_from(retrasado, idx, idx)` + D pasos + `observe()`). `copy_matches_from` existe en la revisión fijada [H] (`MB/melee_sim/env_batch.py:372-391`, `MB/src/runtime/batch.c:484-525`); `observe` en `:360`, `reset_cursor` en `:282`, `save/restore` en `:393,416`, `checkpoint/rollback` en `:428,461`.

La copia nativa **no** garantiza por sí sola copiar los buffers Python, el cursor temporal `env.t` ni las vistas de observación. Especificación obligatoria:

| Aspecto | Regla | Test |
|---|---|---|
| Cursor | tras `copy_matches_from`, `sombra.reset_cursor()` y `observe()`; el cursor del retrasado sigue al principal con desfase D; ambos cruzan la frontera `env.length = 1024` (`run.py:114-115` [H]) sin alterar historia | T-SHADOW-01, T-SHADOW-03, T-PAR-09 |
| Buffers | `raw_action_view` de la sombra se escribe solo en `[t_sombra]`; nunca se leen vistas de pasos anteriores sin copiar | T-SHADOW-03 |
| `observe` | se compara estado nativo (`state_hash`) **y** observación canónica (`obs_hash`) con el principal | T-SHADOW-01 |
| Máscaras | `active`/`terminal`: un carril terminado en el retrasado no se despliega; un `done` dentro del despliegue congela ese carril | T-SHADOW-03 |
| Inicio | con edad < D no hay despliegue; `reset(lanes)` al reiniciar carril | T-SHADOW-04 |
| Restauración | `rollout` deja el retrasado byte a byte igual (hash antes/después) | T-SHADOW-03 |
| API | prueba unitaria aislada de `copy_matches_from` entre dos lotes con fixture determinista, **antes** de implementar la sombra | T-SHADOW-06 |
| Memoria | RSS ≤ +1,0 GB por proceso | T-SHADOW-05 |

Optimización posterior [P]: un solo lote con `checkpoint`/D pasos/`rollback` si se verifica que `rollback` restaura también cursor y buffers. Coste: se **mide** (T-F0-12); la estimación R1 (0,55–0,7× de velocidad) es solo orientativa.

### 3.6 Rival determinista de pruebas

`run.py:32` solo admite `faynt, neutral2, phillip, hal` [H]. Se añade el tipo `scripted` (`M/train/farm/scripted.py`): `scripted:PATRÓN/PERSONAJE`, con `PATRÓN ∈ {neutral, walk, jump16, tape}`; `tape` reproduce una secuencia de filas crudas desde un `.npy`. Es la fixture de T-PAR-*, T-SHADOW-*, T-CAUS-02 (política centinela sensible a un campo conocido) y del banco.

### 3.7 Cambios en `M/train/farm/run.py`

| Línea [H] | Cambio |
|---|---|
| `:32` `KINDS` | añadir `"present"`, `"scripted"` |
| `:59-64` `brain()` | ramas para `present` y `scripted` |
| `:123-139` bucle de paso | ganchos del registro en dos etapas (§3.4, paso 10): `br.simlog.pre_step(inputs)` con el input ensamblado y `br.simlog.post_step(state, applied, done)` tras `env.step` y antes del reinicio; sin `simlog=1` no se llama a nada |
| `:78-87` agrupación | con `--dwm`: `if a.spec == b.spec: raise ValueError` (cerebro compartido prohibido). Sin `--dwm`: sin cambios (T-SPEC-02) |
| `:95` `configure(lane)` | llama también a `br.shadow.configure(lane, cfg)` |
| `:150-158` fila de resultado | con `--dwm` añade `traj_hash`, `fallback_frames`, `es_mismatch_frames`, `rng_sig`, `attempt_id`, `rival_delay`, porcentajes finales, `exec_mode` (`sim-tape` en toda campaña emparejada); sin `--dwm` la fila es la de hoy |
| `:167-169` reinicio | `br.shadow.reset(restart)` |
| CLI `:252-263` | `--dwm` (activa: specs distintas, `lanes == games`, cinta, opciones estrictas, campos extra), `--campaign-seed N`, `--telemetry`, `--meta FICHERO.json` |

### 3.8 Cambios en `M/train/farm/faynt.py`, `remote.py`, `phillip.py`

| Punto [H] | Cambio |
|---|---|
| `faynt.py:233-248` | opciones nuevas `pseed`, `queue=pad|full`, `dcode=1`, `warmup=N`, `tape=0|1`; `own=0|1` admite valor explícito; con `--dwm`, opción desconocida o combinación no admitida ⇒ `ValueError`; `neutral2` con `temperature != 1` ⇒ `ValueError` (T-N2-02) |
| `faynt.py:72-115` `GraphStep` | sin cambios (`torch.cuda.manual_seed` global, `:102`); documentado |
| `faynt.py:174-199` `EagerStep` | sin cambios; nueva clase hermana `TapeStep` (§3.9) |
| `faynt.py:275-298` `decide` | sin cambio de comportamiento; `own`/cola extraídos a métodos reutilizables |
| `remote.py:105-110` (servidor) | el mensaje inicial devuelve además `"delay": getattr(brain, "delay", None)`; hoy solo `ok` y `from_events` |
| `remote.py:61-64` (cliente) | donde hoy se lee `reply["from_events"]` se guarda también `self.delay = reply.get("delay")`; es ahí, y no en `run.py`, donde `RemoteBrain` recibe el saludo |
| `phillip.py:85-100` | sin cambios (`self.delay = self.agent.delay`, `:100`); `tools/inspect_rival.py` lo lee para `registry/rivals.json` (T-RIV-01). El agente ONNX recibe una **semilla de lote** (`:93-100,115-126` [H]) y no hay cinta por asiento: se registran por separado su semilla, tamaño y orden de lote |

### 3.9 Cinta de aleatoriedad (`DWM/dwm/farm/rngtape.py`)

Problema [H]: `GraphStep` siembra y consume el generador CUDA **global** (`faynt.py:102`); dos cerebros con grafo en un proceso comparten flujo, y cambiar el número de llamadas cambia las acciones aunque los logits coincidan. `EagerStep` tiene generador propio (`:185`) pero una sola secuencia para todos los carriles del lote.

```python
def tape_uniform(campaign_seed, game_seed, logical_frame, policy_role, sampling_head, sampling_index) -> float
    # contador Philox (np.random.Philox(key=hash128(campaign_seed, policy_role, sampling_head),
    #                                   counter=(game_seed, logical_frame, sampling_index, 0))); puro y sin estado
ROLES = ("policy", "rival", "q", "telemetry")        # flujos separados; ninguno consume de otro
HEADS = ("buttons", "main_stick", "c_stick", "shoulder", "q_chain", "tele")
```

La **identidad del brazo no forma parte de la clave**: dos brazos comparados reciben los mismos números comunes. `game_seed` es la semilla de partida ([00](00_INDICE.md) §6.5), no el carril.

`TapeStep` [P]: paso *eager* que obtiene los logits por cabeza (mismo camino que `learner.score`, `M/train/farm/learner.py:57` [H]) y muestrea por CDF inversa con el uniforme de la cinta. El agente debe verificar en el código del modelo de Faynt que el muestreo autoregresivo botones→stick puede hacerse fuera del modelo; si no, alternativa documentada: `EagerStep` con un `torch.Generator` por asiento resembrado desde la clave en cada frame (más lento).

Pruebas (una `pseed` no demuestra ninguna):

| Prueba | Aserción | Test |
|---|---|---|
| 1. Determinista | con política argmax, entradas y logits iguales entre camino de actuación y de observación | T-PAR-02 (i) |
| 2. Cinta idéntica | mandos **exactamente** iguales; invariancia a reordenar carriles y deshacer la permutación; activar telemetría, q u otro observador no cambia la aleatoriedad del rival | T-PAR-02 (ii), T-RNG-03, T-RNG-04 |
| 3. Grafo (opcional, aparte) | el backend con grafo se compara con `TapeStep` sobre entradas fijas, logits condicionados y márgenes de equivalencia registrados **antes** de medir. Un χ² no significativo no demuestra equivalencia | T-RNG-05 (G-GRAFO) |

Modo de las campañas: **toda comparación emparejada de DWM emplea `TapeStep` eager** para los cerebros Faynt controlados, con `campaign_seed` común a los brazos comparados (`exec_mode = sim-tape`). El grafo queda como backend de rendimiento separado: su eventual falta de equivalencia no bloquea la cinta, y solo podría usarse en recogidas no emparejadas tras una enmienda. T-RNG-04 solo afirma invariancia por permutación sobre componentes con cinta indexada; el RNG del rival remoto (Phillip) se registra aparte y cualquier afirmación equivalente sobre él exige instrumentación y prueba propias.

## 4. `PresentModel`: interfaz única de los modelos

```python
# DWM/dwm/models/present.py
@dataclass
class ModelBatch:
    win61: torch.Tensor          # [B, H, 2, 61]  NC33 + sidecar (4 ranuras × 7) anexado a ambos jugadores; H = 16 (16 + r en L0)
    history_mask: torch.Tensor   # [B, H] bool
    stage: torch.Tensor          # [B]
    own_queue: torch.Tensor      # [B, Dmax, 15] ctrl15_raw_visible (el modelo normaliza)
    queue_mask: torch.Tensor     # [B, Dmax] bool
    D: torch.Tensor              # [B] int
    opp_seq: torch.Tensor | None # [B, Dmax, 15] hipótesis del rival; None = desconocido

@dataclass
class PresentPrediction:
    row: np.ndarray              # [B, 2, 33] estado en F+D en unidades de fila
    action_is_other: np.ndarray  # [B, 2] bool
    anim_entropy: np.ndarray     # [B, 2]
    p_event: np.ndarray          # [B, 2, n_events]
    opp_ctrl14: np.ndarray       # [B, 14] controlador del rival que se entrega (persistido si opp_seq es None)
    z: np.ndarray | None         # [B, rep_dim] representación completa; None en S

class PresentModel(nn.Module):
    latent_dim: int              # SOLO el residuo aprendido: S = 0, H / H-RND / H-SUP = 64, L2-Z = 128
    rep_dim: int                 # representación completa que recibe la dinámica (estructurado + residuo); se lee del checkpoint
    @classmethod
    def load(cls, path) -> "PresentModel"     # comprueba sha, vocabulario, normalización, train_index_sha, D_TRAIN
    @torch.inference_mode()
    def predict(self, b: ModelBatch) -> PresentPrediction
```

Precisiones (todas eran errores o huecos del R1):

- **NC33 → NC61.** `Prereg16Encoder` exige las cuatro ranuras de proyectil anexadas (`E1/models.py:194` `assert win.shape[-1] >= E.NC_WITH_ITEMS` [H]; disposición en `E1/data.py:91-104`: el sidecar aplanado se copia en `[:, 0, ITEM0:]` y `[:, 1, ITEM0:]`). `dwm/data/windows.py::to_nc61(rows33, items)` es la única función que lo hace, en entrenamiento y en la granja (T-DATA-09).
- **Encoder por frame.** `Prereg16Encoder.forward` selecciona finales de bloque de 4 y su proyector usa `BatchNorm1d` sobre posiciones agrupadas (`models.py:189` [H]); `tpos` es posición absoluta dentro de la ventana (`:185,205`). El encoder DWM de un frame es una clase nueva con `encode_last(win61, history_mask, stage) -> [B, d]`, proyector con **LayerNorm** y objetivos causales separados ([02](02_ARQUITECTURAS.md)); T-LEAK-07 comprueba que la normalización del origen no depende de objetivos futuros del lote.
- **Rival.** `QModel.sample_chains(win, stage, regime, D, K, gen)` llama a `self.seq.sample(…, L=D + 1)` y devuelve `[B·K, D+1, 14]` (`models.py:601-607` [H]); `QSeqDecoder.sample` exige `1 <= L <= self.L` (`:530`). Pasarle la demora tal cual **falla en D = 12** con `q-lim` (pediría L = 13). `dwm/models/rival.py` implementa:
  ```python
  def chain(q, win, stage, regime, D, K, gen):
      if D == 0:
          return empty_chain()                      # [B·K, 0, 14]; no se llama a q
      L = min(D, 12)
      u = q.sample_chains(win, stage, regime, D=L - 1, K=K, gen=gen)   # [B·K, L, 14] = u^opp_{F+1..F+L}
      return repeat_last_to_length(u, D)            # persistencia del último mando muestreado para los pasos > 12
  ```
  `empty_chain` y `repeat_last_to_length` viven en ese módulo (T-QLIM-01); los lotes multidemora se agrupan por longitud o usan máscaras. `q-ext` (19 pasos) solo en la pista especializada. Con `opp=unk`, `opp_seq = None` y el controlador del rival entregado es `opp_last14` persistido (nunca `opp_seq[b, -1]`).
- **D = 0**: `predict` no se llama; identidad antes de indexar la cola (T-D0-01).
- **`L0`** envuelve `W1L` (`models.py:658-722`): `rollout(z_hist, tacts, n_future)` necesita `tacts[:, :nb + n_future − 1]` con `tacts[:, t]` = mandos de la transición desde el bloque t (`:709-722` [H]). El wrapper documenta y prueba qué bloques son históricos (mandos de ambos hasta F) y cuáles futuros (cola propia + hipótesis rival) (T-MODEL-06).
- **`CtrlHeads.loss(outs, hi, bits, st, cs)`** es estática con esa firma (`models.py:415` [H]); la cabeza inversa la llama por jugador. q y la cabeza inversa predicen **ocho bits y dos sticks**; los gatillos analógicos se copian del mando anterior y no tienen término de pérdida (`models.py:444-477` [H]).
- **Caché incremental ≠ ventana deslizante.** Con `tpos` absoluto, al desplazar la ventana cambia la posición de cada frame y las claves antiguas conservan contexto ya expulsado. Por defecto se recalcula la **ventana completa** de 16; la caché incremental solo se habilita si el encoder nuevo usa posición relativa y pasa T-MODEL-04 (secuencias > 16 y > 256 frames, expulsión, reset, relleno).
- **Paridad streaming-lote**: mismos argmax de todos los discretos y `|Δ continuo| ≤ 1e-4` normalizado.

## 5. Árbol exacto de `DWM/` (`W/research/delay_world_model/`)

```text
README.md
scripts/   env.sh  check_env.sh  sync_wsl.sh  pull_results.sh  launch_bg.sh  mem_guard.sh  profile_arms.sh  camp.sh
registry/  seeds.json  rivals.json  access_log.jsonl  task_log.jsonl  tasks.json  test_gates.jsonl
           compute_log.jsonl  pusht_watch.jsonl  arms.json  baselines/<test>.json
           frozen/  candidates_stopB.sha256  f3b_students.sha256  core_stop5.sha256  replicas_<exp>.sha256
configs/   enc_inv.json  enc_noinv.json  enc_invperm.json  enc_sig.json  enc_rec.json  enc_rnd128.json
           enc_inv64.json  enc_rnd64.json  enc_sup64.json  enc_inv_k4.json  matrix_F1.json
           dyn_S.json  dyn_SgeoT.json  dyn_SgeoR.json  dyn_Sgeo.json  dyn_L2Z.json  dyn_H.json  dyn_HRND.json  dyn_HSUP.json
           dyn_DIR.json  dyn_*_2b.json  matrix_F2-1.json  matrix_F2-3.json  matrix_F2-7.json  q_lim.json
           student_C0.json  student_CD2.json  student_CD6.json  student_CD12.json  student_CM.json
           student_CQpad.json  student_CQfull.json  student_P.json  student_C18.json
dwm/
  __init__.py  contract.py
  data/      windows.py  simlog.py  bank.py  leak.py  faynt_inputs.py
  models/    count.py  encoders.py  inverse.py  regularizers.py  dynamics.py  heads.py  geo.py  rival.py  present.py  l0.py  students.py
  train/     common.py  pilot.py  run_matrix.py  train_encoder.py  train_dynamics.py  train_q.py  train_student.py  dagger.py
  eval/      probes.py  perm_obs.py  gym.py  offline_present.py  agree_faynt.py  cache_cross.py  bank_eval.py
             exploit.py  latency.py  analyze.py  power_sim.py  prereg.py  closure.py  select.py
  farm/      supervisor.py  campaign.py  integrity.py  normalize.py  rngtape.py
  registry/  pusht_watch.py  access.py  frozen.py  gates.py  report.py
tools/       inspect_rival.py
tests/       test_supervisor.py test_registry.py test_analysis.py test_power.py test_env.py test_determinism.py
             test_causality.py test_leaks.py test_data.py test_bank.py test_models.py test_fixtures.py
             test_students.py test_gym.py test_cross.py test_latency.py  fixtures/prereg_f6_ref.json
experiments/<exp_id>/  contract.json contract.sha256 PREREG.md prereg.json PREREG.sha256 AMENDMENTS.md
                       rows.jsonl manifest.json attempts.jsonl analysis.json REPORT.md
```

No existe `configs/campaigns/`: el contrato de cada campaña lo genera `campaign build` en `experiments/<exp_id>/contract.json` (fuera de todo destino de `rsync --delete`) y el supervisor consume ese fichero sellado.

En `M/` (nuevos): `train/farm/{present,shadow,scripted}.py`; `train/tests/{test_delay_queue,test_present_d0,test_present_parity,test_shadow,test_rng_tape,test_regression,test_fixtures,test_learner_critic}.py`; `melee_llm/bots/bot_present.py`; `tests/test_present_bot.py`.

`dwm/contract.py`: `D_TRAIN=(0,1,2,4,6,12)`, `D_HELD=(3,8,18)`, `LOSS_STEPS_SPARSE=(1,2,4,6,12)`, `LOSS_STEPS_DENSE12=tuple(range(1,13))`, `HIST=16`, `NC=33`, `NC61=61`, `QLIM_MAX=12`, `SEED_RANGES` (copia de [00](00_INDICE.md) §6.5, incluidos los rangos históricos), `RESERVED_RIVALS` (por sha de modelo), `BLOCK_MODES=("B48","B96p","simtraj24","simtraj12","hist_e41")`, `assert_d_allowed(D, phase)` (lanza si `D ∈ D_HELD` antes de que `access_log.jsonl` tenga la línea de STOP-5).

**Guarda de acceso previa a la lectura** (`dwm/registry/access.py`): `require(resource)` se llama dentro de todo cargador **antes de abrir ningún fichero de datos** (`load_split`, `eval_anchors`, `offline_present`, `bank_eval`, `probes`, lectura de E0) y lanza `AccessDenied` si falta la línea de STOP que exige el recurso: `val_b` y `rpar_val` (STOP-B), `D_HELD` sobre datos reales (STOP-5), rivales y bloques reservados (STOP-10/11), E0 fuera de su subconjunto permitido (nunca). Cada lectura autorizada añade su entrada a `access_log.jsonl`. `assert_e1_authority()` comprueba, antes de importar `e1common`, que su ruta real es `W/pilot/e1`. CLI: `access check --phase X [--expect-denied STOP-n]` y `access open --stop STOP-n --note "…"` (T-RES-02).

**Manifiestos de congelación** (`dwm/registry/frozen.py`): uno por fase, **inmutable** (`frozen write --manifest NOMBRE` se niega a sobrescribir): `frozen/candidates_stopB.sha256` (T-F2-09a), `frozen/f3b_students.sha256` (T-F4-03), `frozen/core_stop5.sha256` (T-F5-01) y `frozen/replicas_<exp>.sha256` (réplicas posteriores, escritas antes de su primera partida, sin modificar el núcleo). Orden obligatorio antes de una apertura: `frozen write` → `frozen verify` → G-CONGELACION → validación humana → `access open`.

Registros y constantes que usan los tests ([07](07_TESTS.md) §0): `registry/arms.json` — lista `{arm, checkpoint, sha, ready}` (nombres científicos) que mantiene `dwm.registry.frozen`; es el valor por defecto de la variable de entorno **`DWM_ARMS`** (lista de brazos separada por comas que parametriza los tests por brazo; `env.sh` no la fija). `registry/baselines/<test>.json` — líneas base medidas (`value`, `tol`, sha de la traza de entrada, fecha); crearlas o cambiarlas es una enmienda. `registry/baselines/rpar_hist_by_sha.json` — agregados históricos de R-PAR producidos por la pasada única de `V_b` (T-F2-09b), que usan T-MODEL-08/09 sin volver a leer filas. **`ADAPTER_TOL`** — constante de `M/train/farm/present.py`: diccionario `campo → tolerancia absoluta` del adaptador `gamestate_to_row`/`present_game` (0 en todo campo discreto; el resto, el paso de cuantización de la fila E1), leído por T-PAR-06. Las **enmiendas** de un experimento viven solo en `experiments/<exp_id>/AMENDMENTS.md` (fechadas, anteriores a la lectura de resultados); no hay fichero global de enmiendas. `dwm/models/count.py` (`python -m dwm.models.count --config C --out J`) imprime los parámetros por módulo (entrenables y congelados) y los escribe en `J`; esa salida es la que entra en `budget.json` ([02](02_ARQUITECTURAS.md) §6).

Correspondencia módulo → fichero de test:

| Módulo | Test |
|---|---|
| `M/train/farm/faynt.py` (cola, `own`, specs) | `M/train/tests/test_delay_queue.py` |
| `M/train/farm/present.py` | `test_present_d0.py`, `test_present_parity.py` |
| `M/train/farm/shadow.py` | `test_shadow.py` |
| `M/train/farm/scripted.py` (fixture `FX-SCRIPTED`), `remote.py` (saludo con demora) | ejercitados por `test_present_parity.py` y por T-RIV-01 en `DWM/tests/test_registry.py` |
| `M/train/farm/rl.py`, `learner.py` | `test_learner_critic.py` (+ `test_learner.py` existente) |
| `M/melee_llm/bots/bot_present.py` | `M/tests/test_present_bot.py` |
| `dwm/contract.py`, `dwm/registry/{access,frozen,gates,report}.py`, sello E1 | `tests/test_registry.py` |
| `dwm/farm/{supervisor,campaign,integrity}.py`, `dwm/eval/prereg.py`, `scripts/camp.sh` | `tests/test_supervisor.py` |
| `dwm/farm/normalize.py`, `dwm/eval/analyze.py` | `tests/test_analysis.py` |
| `dwm/eval/power_sim.py` | `tests/test_power.py` |
| `dwm/farm/rngtape.py`, `TapeStep` | `M/train/tests/test_rng_tape.py`; regresión y determinismo de la granja en `M/train/tests/test_regression.py` |
| entorno, `LIVE`, cachés, SDK prohibidos, `sync_wsl.sh`, `launch_bg.sh`, vigilante de Push-T | `tests/test_env.py` |
| fixtures y líneas base | `tests/test_fixtures.py`, `M/train/tests/test_fixtures.py` |
| interfaces de brazos | `tests/test_causality.py`, `tests/test_leaks.py` |
| `dwm/data/{windows,simlog,leak,faynt_inputs}.py` | `tests/test_data.py` |
| `dwm/data/bank.py`, `dwm/eval/bank_eval.py` | `tests/test_bank.py` |
| `dwm/models/*` (incl. `geo.py`, `rival.py`), `dwm/eval/{closure,select}.py` | `tests/test_models.py` (T-GEO-01b en `M/train/tests/test_shadow.py`) |
| `dwm/models/students.py`, `dwm/train/{train_student,dagger}.py` | `tests/test_students.py` |
| `dwm/eval/{gym,perm_obs,probes}.py` | `tests/test_gym.py` |
| `dwm/eval/{cache_cross,exploit}.py` | `tests/test_cross.py` |
| `dwm/eval/latency.py` | `tests/test_latency.py` |
| `dwm/train/*` (determinismo) | `tests/test_determinism.py` |

Reutilización obligatoria (no reescribir) [H]: fila, vocabulario, normalización, anclas (`E1/{e1common,data}.py`); `Feat`, `StateHeads`, `TwoHot`, `CtrlHeads`, `QSeqDecoder`, `QModel`, `W1L` (`E1/models.py`); SIGReg, `ARPredictor` (`E1/lewm_module.py`); adaptador fila ↔ `Game`, ítems I0/I1, `ItemAssigner`, `CacheItemTracker` (`E1/adapter_faynt.py`); bootstrap y Holm (`W/pilot/e3/{analysis,schema}.py`, **a través de un adaptador versionado**: su `pair_id` y esquema no coinciden con los de DWM, [06](06_EVALUACION_Y_ESTADISTICA.md)); pérdida de política y `shift` (`M/train/farm/learner.py`). `Feat` contiene un embedding **aprendido** de animación (`models.py:91` [H]): cada config declara si se congela o se entrena. `StateHeads` dispone de **tres** eventos (`models.py:37,317` [H]); el cuarto evento del plan (primer contacto) es una **cabeza propia añadida y contada** en `dwm/models/heads.py`, no una reutilización. Excepción a la reutilización: las ventanas (§6.1) son una implementación nueva.

## 6. Módulos nuevos: contratos

### 6.1 `dwm/data/windows.py`

```python
def to_nc61(rows33, items) -> np.ndarray
def sample_windows(blk, rng, batch, D_choices=D_TRAIN, hist=16, Dmax=12, loss_steps=LOSS_STEPS_DENSE12, oracle=False) -> dict
    # win61[B,hist,2,61], history_mask[B,hist], stage[B], own_queue[B,Dmax,15], queue_mask[B,Dmax], D[B],
    # targets{i: rows[F+i]} y target_mask{i: [B]} para i en loss_steps, con target_mask[i][b] = (i <= D[b]),
    # u_star[B,14]; opp_seq_true[B,Dmax,15] SOLO si oracle=True (cota diagnóstica; nunca en un brazo causal)
def eval_anchors(blk, D, stride=4, margin=120, seed=20261212) -> np.ndarray
```

La caché completa en NC61 ocupa 12,08 GB: **no** se materializa. `dwm/data/windows.py` es una **implementación nueva de ventanas acotadas** sobre memmap, que forma las ventanas del lote bajo demanda ([08](08_INFRA_Y_COMPUTO.md) §3); `E1/data.py:85-106` construye un `Block` materializando los datos y reutilizarlo sobre el corpus completo incumpliría la restricción de memoria (solo se reutilizan su disposición NC61 y sus constantes, T-DATA-09). Todo cargador llama a `access.require` antes de abrir ficheros. En replays humanos las colas son **proxy offline** (los mandos posteriores pueden reaccionar a estados que el agente con demora no conoce); las colas reales vienen de SIM-TRAJ ([03](03_DATOS.md)).

### 6.2 `dwm/train/train_encoder.py` y 6.3 `train_dynamics.py`

Todo hiperparámetro vive en la config; la CLI solo elige config, semilla y salida. Cada config declara optimizador, LR, tamaño de lote, número de actualizaciones, horizonte, máscara, distribución de D, tratamiento de gradientes y pesos de pérdida. Valores **iniciales** [P] (los de `E1/configs/q.json` [H]: AdamW, lote 1.024, LR 1e-3, `weight_decay` 0,01, calentamiento 2 %, recorte de gradiente 1,0, historia 16); el número de actualizaciones común lo congela **una sola vez** `dwm/train/pilot.py` (200 pasos por receta: posiciones/s, VRAM, RSS → `budget.json`) antes de los entrenamientos comparados. Los entrenadores guardan `final.pt`, instantáneas **individuales** `step_{0,500,1000,2000,4000}.pt` (el gimnasio las necesita; un `last.pt` sobrescrito no sirve), `log.jsonl` y `run.json`. **La evaluación periódica (cada 10 %) usa solo `D_TRAIN`** y `V_a`; `contract.assert_d_allowed` impide D ∈ {3, 8, 18}.

`dwm/train/run_matrix.py` ejecuta una **matriz** (`configs/matrix_*.json`: lista de `{config, seeds, alias}`), entrena solo lo que falta y **genera el manifiesto** (`runs.json`, `models.json`, `models_2b.json`: ruta, sha, config, semilla, presupuesto por módulo) a partir de las configs y los `run.json`; ningún manifiesto se escribe a mano. Matrices: `matrix_F1.json` (`inv`, `noinv`, `invperm` × semillas 0–2; `sig`, `rec`, `inv64`, `sup64`, `inv_k4` con semilla 0; `rnd128` y `rnd64` sin entrenamiento), `matrix_F2-1.json` (10 entrenamientos: etapa `geo` = `S`, geo-T, geo-R, `S-geo` en `dense12`, semilla 0; etapa `main` = `sparse` semilla 0 y `dense12` semillas 1 y 2 para `S` y la geometría principal), `matrix_F2-3.json` (`L2-Z`, `H`, `H-RND`, `H-SUP`, `DYN-DIR` y controles marginal y condicional; `L0` se incluye sin reentrenar) y `matrix_F2-7.json` (etapa 2b y su control solo con replays). Nunca se elige una semilla por su puntuación.

Campos de `dyn_*.json`: `state ∈ {S, S-geo, Z, H}`, `geo ∈ {none, T, R, TR}`, `encoder` (ruta o `RND`/`SUP`), `freeze_encoder`, `width`, `loss_protocol ∈ {dense12, sparse}`, `rollout = predicted` (despliegue autorregresivo predicho en ambos protocolos; `ss_max > 0` solo en la ablación de muestreo programado, que es un entrenamiento aparte), `opp ∈ {persist, unk, mix}`, `simtraj_dir` (etapa 2b), pesos `λ` por pérdida, `max_steps`. Una única función de transición compartida entre horizontes (sin cabeza ni embedding por horizonte). `dwm/train/train_q.py` entrena `q-lim` con `configs/q_lim.json` (horizonte 12).

### 6.4 `dwm/train/train_student.py` y `dwm/models/students.py`

| Alumno | Entrada adicional | Entrenable | Datos | Jugado como |
|---|---|---|---|---|
| `C0` | ninguna (control de ajuste: mismo presupuesto, **alineación de D = 0**) | último bloque + cabeza | BC humano, D = 0 | `faynt:RUTA,delay=D,own=1` a la D de la celda donde hace de control (D = 2 en F4a) |
| `CD<d>` | ninguna | ídem | BC a demora d | `faynt:RUTA,delay=d,own=1` |
| `CM` | **D como entrada continua**: `φ(D) = MLP([D/18, sin(πD/18), cos(πD/18)])` sumado al token de estado; sin embedding discreto (una demora no entrenada no tendría parámetros) | ídem + `φ` | BC, D muestreada de `D_TRAIN` | `faynt:RUTA,delay=D,own=1,dcode=1` |
| `CQ-pad` | cola `Q_F` → GRU(64) → proyección sumada al **último oculto** de Faynt, + `φ(D)` | ídem + adaptador | ídem | `…,queue=pad,dcode=1` |
| `CQ-full` | **los mismos campos causales que el WM**: `win61` (historia estructurada de 16), `history_mask`, escenario, `Q_F`, `queue_mask`, `D`, a través de un encoder lateral (mismo `Feat`/arquitectura que `S`) fusionado por adición en el último bloque; versión recurrente (`rec=1`) y con destilación (`CQ-full-DAG`) | ídem + encoder lateral | ídem | `…,queue=full,dcode=1` |
| `P` | presente predicho por un WM congelado (`present_from`), + adaptador de incertidumbre: `[anim_entropy, p_event]` → MLP → **compuerta FiLM** (`γ, β`) sobre el token del rival, inicializada a la identidad (`γ = 1, β = 0`; única arquitectura de compuerta) | último bloque + cabeza + adaptador | DAgger sobre SIM real (§6.5) | `present:RUTA,arm=M,wm=WM,unc=1,delay=D` (la spec carga `dwm_extra.pt` y su adaptador de forma explícita) |
| `C18` | como `CD` con d = 18 | — | pista especializada, tras STOP-5 | — |

Comunes: `init = 10M-Arena`; `kl_to_init`, `lr`, `positions` en la config; **carga de pesos extra**: la carpeta de salida es un `save_pretrained` de Faynt más `dwm_extra.pt` (adaptadores, `φ`, encoder lateral) y `dwm_extra.json` (esquema, sha); `FayntBrain` los carga solo si la spec lleva `queue=`/`dcode=` (T-MODEL-11 y T-D0-04: sin esas opciones, el alumno recién creado es bit a bit Arena; con ellas y adaptador a cero, también: **identidad en la inicialización**, que no implica identidad tras entrenar). T-CQ-01 comprueba que `CQ-full` y el WM reciben exactamente los mismos campos y máscaras. Las entradas de Faynt desde replays no salen de las filas NC33 (les faltan campos procesados): `dwm/data/faynt_inputs.py` las genera desde los NPZ originales ([03](03_DATOS.md)).

### 6.5 `dwm/train/dagger.py`

1. Juega el alumno a demora D en la granja con `simlog=1` (traza causal reproducible; **no** se guardan logits). La recogida usa un **contrato sellado antes** de invocar `dagger.py` (`camp.sh --prepare F4c-collect` o `F4d-collect`; semillas 31432–31999, nunca de evaluación); recogida, entrenamiento y evaluación (`CAMP(F4c)`, `CAMP(F4d)`) son pasos separados.
2. Reetiqueta **recomputando por bloques** durante el aprendizaje: el maestro (Faynt-Arena D0) recorre los estados verdaderos de cada partida en orden (una caché por partida) y produce sus distribuciones; guardarlas costaría 3,25 GB en float32 por millón de posiciones ([08](08_INFRA_Y_COMPUTO.md) §6).
3. Pérdida **conjunta**: `KL(p_T(b) ‖ p_S(b)) + E_{b∼p_T}[ KL(p_T(s|b) ‖ p_S(s|b)) ]`, con la categoría de botones **compartida** (la del maestro) para condicionar el stick en ambos; + 50 % BC humano.
4. Control de igual coste: mismas actualizaciones con trayectorias del maestro en vez de las del alumno.

### 6.6 `dwm/data/simlog.py`, `dwm/data/bank.py`, `dwm/eval/bank_eval.py`

`simlog` es un registrador de **dos etapas** (§3.4, paso 10; spec `simlog=1`, destino `$DWM_SIMLOG_DIR`): la etapa de decisión recibe la `FrozenDecision` y la etapa física recibe de `farm.run` el input ensamblado antes de `env.step` y el estado, el input aplicado y el terminal después. Esquema de [03](03_DATOS.md) (`frame_age`, `frame_id`, `rows`, `items`, `chosen13`, `chosen14`, `sent_raw`, `applied_raw`, `applied14`, `decision_id`, `application_frame`, `available_mask`, `reset/active/done`, `match_config`, `metadata`); escribe por **fragmentos** comprimidos (zstd si está disponible; si no, `npz` comprimido) con manifiesto y sha; `simlog verify --dir D` comprueba manifiesto, campos crudos y compresión, y `simlog budget` proyecta el tamaño final tras las primeras 24 partidas. `bank` construye SIM-BANK-v2 con el protocolo cerrado de [03](03_DATOS.md) §6 (hasta 4.096 raíces y 16.384 candidatas; 2.048 familias = 512 de ajuste + 1.536 de evaluación; partición **por partida de origen**; orden de presentación aleatorizado; semillas 33000+; sin L = 18 antes de STOP-5); `bank_eval` mide acierto individual balanceado, pares, signo de la interacción, cuatro elecciones, *regret* físico y controles (marginales y conjuntos), con IC agrupados por partida de origen.

### 6.7 `dwm/farm/supervisor.py` y `campaign.py`

```text
campaign build  --exp ID                        # escribe $DWM_EXP/ID/contract.json + contract.sha256 (celdas, semillas, specs, shas, modo de bloque, pair_group)
supervisor run     --exp ID --jobs N            # consume EXACTAMENTE el contrato sellado; cola reanudable; fichero STOP para parar limpio
supervisor wait    --exp ID                     # bloquea hasta «complete» o «failed»; código != 0 ante «failed»
supervisor status  --exp ID                     # partidas terminadas por celda, SIN marcador
supervisor verify  --exp ID                     # integridad completa; código != 0 si falta algo
supervisor collect --exp ID --out rows.jsonl    # solo celdas íntegras; normaliza orientación conservando la original; NO borra nada
```

El supervisor comprueba antes de lanzar: sha del contrato; `root` bajo `$DWM_RUNS` (nunca `sweep_1812`); semillas dentro del rango de la fase y, si el rango exige STOP, que `access_log.jsonl` tenga su línea; rivales reservados (por sha) solo tras STOP-10; `contract.assert_d_allowed`; `mem_guard`; `check_env`. Cada celda escribe `manifest.json` con: entorno (`env_info`), `code_rev` de `DWM` y de `M`, revisión del adaptador, hashes de datos y de **ambos** contrincantes, `exec_mode` (`sim-tape` | `sim-graph` | `sim-eager`), modo de bloque, escenarios, UCF, configuración de RNG (`campaign_seed`, `rng_sig`, y la semilla, tamaño y orden de lote del rival remoto), `pair_group`, `design_D`, `rival_id`, `rival_delay`, `attempt_id`. Los intentos fallidos o parciales se conservan en `attempts.jsonl` (no se borran).

`scripts/camp.sh` (`set -euo pipefail`) encadena todo lo anterior con el contrato de [10](10_ROADMAP_AGENTE.md) §0.1; `dwm/eval/prereg.py` genera `prereg.json`, `PREREG.md` y `PREREG.sha256` desde las plantillas del canon y nunca regenera un prerregistro sellado (T-CAMP-01).

### 6.8 Diagnósticos

| Módulo | Qué hace |
|---|---|
| `dwm/eval/probes.py` | sondas lineal y MLP por campo sobre `V_a`-128 (`--split val_a --games 128`) y sobre las 60 partidas val de R-PAR que pertenecen a `V_a` (`--split rpar_val_a`); `--split rpar_val` (128 partidas, 68 de `V_b`) solo dentro de `closure vb`, tras STOP-B |
| `dwm/eval/perm_obs.py` | **M-PERM-obs**: persistencia de cada campo **en train** para Δ ∈ {1, 2, 4, 8, 16} (autocorrelación en continuos, entropía condicional normalizada en discretos) frente a la pérdida de legibilidad (sonda aleatoria − sonda JEPA) sobre las anclas de `V_a`-128; Spearman con IC por partida; comparación k = 1 frente a k = 4 (`--compare`) |
| `dwm/eval/gym.py` | gimnasio de 5 ejes × 3 distribuciones (replays, SIM-TRAJ, SIM-BANK); sin puntuación agregada |
| `dwm/eval/agree_faynt.py` | concordancia de mandos de Faynt con presente verdadero frente a predicho, muestreo acoplado por cinta |
| `dwm/eval/cache_cross.py` | **cruce 2×2**: presente actual {verdadero, predicho} × historia de la caché de Faynt {verdadera, predicha}, sobre las mismas trazas y sobre trazas generadas por cada política |
| `dwm/eval/exploit.py` | **M-EXP**: K = 3 predictores independientes × consumidores; `D_i = O_ii − mean_{j≠i} O_ij`, intercambio de predictores sin ajustar pesos, trayectorias exógenas de `A` y `CQ` |
| `dwm/eval/power_sim.py` | potencia por simulación del diseño definitivo (empates, correlación de puertos y brazos, semillas de entrenamiento, coprimarias, secuencia H1–H5) |
| `dwm/registry/pusht_watch.py` | relee `J/` **en solo lectura** (lista `*.md` y `decision*.json` por mtime y sha, sin ejecutar nada), compara con la última entrada y añade a `pusht_watch.jsonl` los veredictos nuevos y las reglas de [11](11_LECCIONES_JEPA_PUSHT.md) §5 que disparan |
| `dwm/eval/select.py` | reglas deterministas de [00](00_INDICE.md) §6.1: `select geo` (geometría principal), `select wcand` (validez → banco → acierto balanceado → divergencia; empates a `H`), `select cstar` (`C*` y `C_info`) |
| `dwm/eval/closure.py` | `closure vb`: **pasada única conjunta** de `V_b` tras STOP-B sobre los candidatos de `frozen/candidates_stopB.sha256`; escribe las tablas de cierre y `baselines/rpar_hist_by_sha.json` |
| `dwm/registry/gates.py` | `gates run G-X` (ejecuta el comando literal de [07](07_TESTS.md) §14 y lo registra) y `gates check --exp ID` (puertas exigidas en verde para el `code_rev` actual) |
| `dwm/registry/report.py` | `report build/check/close --exp ID`: secciones obligatorias del informe, requisitos por experimento (`--require`), ausencia de reservas (`--no-held`) y cierre registrado (`CLOSED.json`) |

## 7. CLI: comandos literales

Todos tras `source ~/melee-farm/dwm-code/scripts/env.sh` y `cd $DWM` salvo indicación. Las rutas de salida son las canónicas del roadmap.

```bash
# --- entorno y registros
bash scripts/sync_wsl.sh                 # primera vez: desde el árbol fuente montado y con --snapshot-base (T-F0-01)
bash scripts/check_env.sh
bash scripts/mem_guard.sh                # RSS máximo del perfil × procesos + 2 GB; `--provisional 3` solo hasta que exista profile.json
$PY -m dwm.registry.access check --phase F0
$PY -m dwm.registry.access check --phase F3a --expect-denied STOP-A          # código 0 SOLO ante la denegación esperada
$PY -m dwm.registry.gates run G-SUPERVISOR-BASE
$PY -m dwm.registry.frozen write  --manifest core_stop5 --from $DWM_EXP/F2/WCAND.json,$DWM_EXP/F4/CSTAR.json   # 1) escribir
$PY -m dwm.registry.frozen verify --manifest core_stop5                                                        # 2) verificar
$PY -m dwm.registry.gates run G-CONGELACION                                                                    # 3) puerta
$PY -m dwm.registry.access open --stop STOP-5 --note "frozen/core_stop5.sha256 verificado"                     # 4) abrir, tras la validación humana
$PY -m dwm.registry.frozen check-file --path $DWM_CKPT/l0/w1l_actions_s1.pt --sha256 20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491
$PY tools/inspect_rival.py --rivals gm,plat,fox_d18_ditto_v4,fox_d18_imitation_v3,fox_d18_vs_yoshi_v3 --out $DWM_REG/rivals.json
$PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl

# --- campañas: CAMP(ID, JOBS) de [10](10_ROADMAP_AGENTE.md) §0.1. ID ∈ F0-smoke F0-profile F0a F0b F0c SIMTRAJ F3a F3a-amp F3a-q F4a F3b F3b-amp F3b-alt
#     F4b F4c-collect F4c F4d-collect F4d F4e F4f-eval F5-1 F5-2 F5-3 F5-N2 F5-Y F6-1 F6-2 F6-C F6-R
bash scripts/camp.sh --prepare F0a       # genera y sella $DWM_EXP/F0a/{contract.json,contract.sha256,prereg.json,PREREG.md,PREREG.sha256}; no lanza
bash scripts/camp.sh F0a 2               # valida, lanza (launch_bg.sh), espera, verifica, recoge, copia, analiza e informa; se detiene en el primer fallo
# pasos internos de camp.sh (no se ejecutan sueltos en una campaña):
$PY -m dwm.farm.campaign build --exp F0a
$PY -m dwm.eval.prereg build --exp F0a
bash scripts/launch_bg.sh F0a 2          # = supervisor run --exp F0a --jobs 2, log en $DWM_RUNS/F0a/supervisor.log
$PY -m dwm.farm.supervisor wait    --exp F0a
$PY -m dwm.farm.supervisor verify  --exp F0a
$PY -m dwm.farm.supervisor collect --exp F0a --out $DWM_RUNS/F0a/rows.jsonl
bash scripts/pull_results.sh F0a         # copia rows/manifiestos/attempts a $DWM_EXP/F0a (sin --delete)
$PY -m dwm.eval.analyze --rows $DWM_EXP/F0a/rows.jsonl --prereg $DWM_EXP/F0a/prereg.json --out $DWM_EXP/F0a/analysis.json
$PY -m dwm.registry.report build --exp F0a && $PY -m dwm.registry.report check --exp F0a
# análisis conjunto por pair_group y potencia
$PY -m dwm.eval.analyze --rows $DWM_EXP/F0a/rows.jsonl $DWM_EXP/F0b/rows.jsonl --prereg $DWM_EXP/F0b/prereg.json --pair-group F0ab --out $DWM_EXP/F0b/analysis_joint.json
$PY -m dwm.eval.power_sim --design $DWM_EXP/F6-1/prereg.json --sims 2000 --seed 1 --out $DWM_EXP/F6-1/power.json

# --- partida suelta de depuración (granja; fuera de campaña; bloque de humo 20008–20015)
farm "present:10M-Arena,arm=A,delay=6,own=1,pseed=1,tape=1/FOX" "faynt:10M-Arena,delay=6,own=1,pseed=2,tape=1/FOX" --games 8 --lanes 8 --seed 20008 --campaign-seed 1 --no-graph --out $DWM_RUNS/debug/a6
bash scripts/profile_arms.sh --exp F0-profile --out $DWM_EXP/F0-profile/profile.json   # resume el B48 común 20144–20191 jugado por CAMP(F0-profile, 1)

# --- representación (F1; solo train y V_a)
$PY -m dwm.eval.probes --ckpt $DWM_CKPT/l0/w1l_actions_s1.pt --split val_a --games 128 --fields action --out $DWM_EXP/F1/probes_l0.json
$PY -m dwm.eval.probes --ckpt $DWM_CKPT/l0/w1l_actions_s1.pt --split rpar_val_a --fields action --out $DWM_EXP/F1/probes_l0_rpar_va.json
$PY -m dwm.train.train_encoder --config configs/enc_inv.json --seed 0 --max-steps 50 --games-train 16 --games-val 8 --out /tmp/dwm_smoke_enc_inv
$PY -m dwm.train.pilot --matrix configs/matrix_F1.json --steps 200 --out $DWM_EXP/F1/budget.json
$PY -m dwm.train.run_matrix --matrix configs/matrix_F1.json --out $DWM_CKPT/enc --manifest $DWM_EXP/F1/runs.json
$PY -m dwm.eval.probes --runs $DWM_EXP/F1/runs.json --split val_a --games 128 --out $DWM_EXP/F1/probes.json
$PY -m dwm.eval.perm_obs --persistence-split train --probe-split val_a --games 128 --lags 1,2,4,8,16 --encoders $DWM_EXP/F1/runs.json --compare inv_s0,inv_k4_s0 --out $DWM_EXP/F1/perm_obs.json
$PY -m dwm.eval.gym --runs $DWM_EXP/F1/runs.json --dists replays --steps 0,500,1000,2000,4000,final --out $DWM_EXP/F1/gym.json                 # T-F1-06
$PY -m dwm.eval.gym --runs $DWM_EXP/F1/runs.json --dists replays,simtraj,bank --steps 0,500,1000,2000,4000,final --out $DWM_EXP/F1/gym.json    # T-F2-06

# --- dinámica y predictor (F2; solo train y V_a hasta STOP-B)
$PY -m dwm.models.count --config configs/dyn_S.json --out $DWM_EXP/F2/budget_S.json
$PY -m dwm.train.run_matrix --matrix configs/matrix_F2-1.json --stage geo  --out $DWM_CKPT/dyn --manifest $DWM_EXP/F2/models_S.json
$PY -m dwm.eval.select geo --present $DWM_EXP/F2/present_S.json --geo-test $DWM_REG/baselines/geo01b.json --out $DWM_EXP/F2/GEO_MAIN.md
$PY -m dwm.train.run_matrix --matrix configs/matrix_F2-1.json --stage main --out $DWM_CKPT/dyn --manifest $DWM_EXP/F2/models_S.json
$PY -m dwm.train.run_matrix --matrix configs/matrix_F2-3.json --include $DWM_EXP/F2/models_S.json --l0 $DWM_CKPT/l0/w1l_actions_s1.pt --out $DWM_CKPT/dyn --manifest $DWM_EXP/F2/models.json
$PY -m dwm.train.run_matrix --matrix configs/matrix_F2-7.json --include $DWM_EXP/F2/models.json --out $DWM_CKPT/dyn --manifest $DWM_EXP/F2/models_2b.json
$PY -m dwm.train.train_q --config configs/q_lim.json --seed 0 --out $DWM_CKPT/q/qlim_s0
$PY -m dwm.eval.offline_present --models $DWM_EXP/F2/models.json --split val_a --D 1,2,4,6,12 --opp persist,unk,oracle --out $DWM_EXP/F2/present.json
$PY -m dwm.eval.offline_present --models $DWM_EXP/F2/models.json --q $DWM_CKPT/q/qlim_s0 --split val_a --D 1,2,4,6,12 --opp persist,unk,oracle,q --out $DWM_EXP/F2/present_q.json
$PY -m dwm.eval.agree_faynt --models $DWM_EXP/F2/models.json --D 6,12 --games 24 --split val_a --out $DWM_EXP/F2/agree.json
$PY -m dwm.eval.cache_cross --models $DWM_EXP/F2/models.json --traces $DWM_DATA/simtraj/v1 --split val --D 2,12 --games 24 --out $DWM_EXP/F2/cache_cross.json
$PY -m dwm.data.simlog verify --dir $DWM_DATA/simtraj/v1
$PY -m dwm.data.bank build --sources $DWM_DATA/simtraj/v1 --split-by origin_game --max-roots 4096 --max-candidates 16384 --families 2048 --fit 512 --lengths 2,4,6,12 --primary first_contact --primary-lengths 6,12 --seed0 33000 --out $DWM_DATA/bank/v2
$PY -m dwm.data.bank verify --dir $DWM_DATA/bank/v2
$PY -m dwm.eval.bank_eval --models $DWM_EXP/F2/models.json --bank $DWM_DATA/bank/v2 --fit-split fit --eval-split eval --out $DWM_EXP/F2/bank.json
$PY -m dwm.eval.latency --models $DWM_EXP/F2/models.json --D 6,12 --reps 10000 --threads 2,8 --devices cpu,cuda --out $DWM_EXP/F2/latency.json
# cierre: elegir y congelar ANTES de V_b; después de STOP-B, una sola pasada
$PY -m dwm.eval.select wcand --models $DWM_EXP/F2/models_2b.json --bank $DWM_EXP/F2/bank_2b.json --cross $DWM_EXP/F2/cache_cross_2b.json --present $DWM_EXP/F2/present_2b.json --out $DWM_EXP/F2/WCAND.json
$PY -m dwm.registry.frozen write --manifest candidates_stopB --from $DWM_EXP/F2/WCAND.json && $PY -m dwm.registry.frozen verify --manifest candidates_stopB
$PY -m dwm.eval.closure vb --candidates $DWM_REG/frozen/candidates_stopB.sha256 --out $DWM_EXP/F2/closure_vb.json --hist-out $DWM_REG/baselines/rpar_hist_by_sha.json

# --- políticas directas, consumidor, explotación (F4)
$PY -m dwm.train.train_student --config configs/student_CD2.json --seed 0 --out $DWM_CKPT/students/CD2_s0
bash scripts/camp.sh --prepare F4c-collect
$PY -m dwm.train.dagger --student $DWM_CKPT/students/CQfull_s0 --config configs/student_CQfull.json --contract $DWM_EXP/F4c-collect/contract.json --iters 3 --out $DWM_CKPT/students/CQfullDAG_s0
$PY -m dwm.eval.select cstar --panels $DWM_EXP/F4b/analysis.json,$DWM_EXP/F4c/analysis.json --out $DWM_EXP/F4/CSTAR.json
$PY -m dwm.eval.exploit --predictors $DWM_CKPT/dyn/Wstar_s0,$DWM_CKPT/dyn/Wstar_s1,$DWM_CKPT/dyn/Wstar_s2 --consumers $DWM_CKPT/students/P_s0,$DWM_CKPT/students/P_s1,$DWM_CKPT/students/P_s2 --traces $DWM_DATA/simtraj/v1 --D 2,12 --out $DWM_EXP/F4e/exploit.json

# --- tests (las puertas, con `gates run`; estos dos comandos son el barrido rápido sin marcadores)
(cd $MD && $PY -m pytest tests/test_neutral2.py train/tests -q -m "not sim and not weights and not slow and not dolphin")
$PY -m pytest tests -q -m "not sim and not weights and not data and not slow and not dolphin and not hist"
```

`$DWM_CKPT/l0/w1l_actions_s1.pt` es el checkpoint W1-L con acciones (semilla 1) del release `e1-owned-checkpoints-20261129`. No está en `W/deliverables/runpod_w1_pair/` (solo su README y trazabilidad [H]), pero **existe una copia local verificada** [H]: `D:\melee-data\e1_runs\w1_pair_seed1_local\w1l_seed1_actions_auto_20261129-023407\ckpt.pt` (`/mnt/d/melee-data/e1_runs/…` en WSL), sha256 `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491`, igual al de `W/deliverables/runpod_w1_pair/TRACEABILITY.md:19`; su `config.json` declara `enc_kind=prereg` (`BlockEncoder`, NC33, **sin** sidecar de proyectiles; `E1/train.py:274-277,533-535`). T-F0-19 lo copia y verifica el sha completo: **no requiere descarga** ni STOP. El release contiene el par acciones/sin acciones de la semilla 1, **no** dos semillas con acciones.

`$DWM_CKPT/l0/w1l_actions_s1.pt` es el checkpoint W1-L con acciones (semilla 1) del release `e1-owned-checkpoints-20261129`; no está en `W/deliverables/runpod_w1_pair/` (solo su README y trazabilidad [H]): una tarea del roadmap lo coloca ahí desde la copia local y verifica su sha (`20a93354…`); si hubiera que descargarlo, STOP-12. El release contiene el par acciones/sin acciones de la semilla 1, **no** dos semillas con acciones.

Las evaluaciones con `--D 3,8,18` solo existen en las campañas `F5-*`/`F6-*` y en `offline_present`/`bank_eval` invocados **después** de STOP-5 (el contrato lo impide antes).

## 8. Bot de Dolphin y stomped

- `M/melee_llm/bots/bot_present.py`, subclase de `bot_faynt.Bot`. `bot_faynt.Bot` ya implementa demora de **actuación** con `cfg["delay"]` (`bot_faynt.py:83,154-158` [H]). El bot nuevo usa demora de **observación** (una `deque` de D+1 `GameState`) y **obliga `cfg["delay"] = 0` en la clase base**: aplicar ambas duplicaría la demora (T-DOL-01: el mando elegido tras leer F aterriza en F+D+1, ni antes ni después). Solo brazos causales sin sombra (`A`, brazos con modelo aprendido, alumnos).
- Semilla: el bot de Dolphin usa `cfg["seed"]` (`bot_faynt.py:76` [H]), no `pseed`; la campaña traduce `pseed → seed` y lo verifica en el manifiesto.
- Registro: `melee_llm/bots/__init__.py` (`class Present(Faynt): bot = "present"`), `melee_llm/players.py`; import tolerante como `bot_neutral2.py`.
- **stomped.dev** (tras STOP-8, incluida cualquier medición de RTT): `M/train/meleebot/stomped.py` programa la orden de F para `F + lead` y fija `delay = lead − 1` (`:13-15,117-119` [H]). La rama stomped recibe la observación disponible, usa los mandos **ya enviados** como cola y calcula el presente para el `lead` efectivo; **sin** cola artificial adicional. Se registran región, RTT (mediana y percentiles), `lead` pedido, demora efectiva de aterrizaje, mandos tardíos y descartados.
- Tres implementaciones separadas y probadas una contra otra: SIM (`FayntPresentBrain`), Dolphin (`bot_present`), stomped; comparten solo `PresentModel`, el adaptador y el constructor de `CausalBatch`.

## 9. Latencia

| Componente | Medida [H] | Fuente |
|---|---|---|
| Faynt-10M, CPU 8 hilos | 8,1 / 10,3 / 11,5 ms (p50/p95/p99) | `W/ruta_sota/03_PREDICTOR_DEL_PRESENTE.md` |
| Predictor directo, CPU 2 hilos | 3,95–4,36 ms p99 | `W/evidence/E0/timing/pc/PC_TIMING_REPORT.md` |
| Despliegue AR de un transformer | > 10 ms p99 | ídem |

En SIM y en el bench `fast` no hay plazo por decisión (sí el límite externo de 25 min por partida, [08](08_INFRA_Y_COMPUTO.md) §10). En tiempo real: p99 ≤ 10 ms para **predictor + adaptador** (la política se mide aparte). `latency.py` desglosa encoder, dinámica, adaptador y política, y cuenta conversiones y transferencias a CPU; se optimiza eso antes de plantear reducir el predictor (la compresión de la dinámica queda fuera del camino principal y solo se ensaya con un predictor útil en juego y un problema **medido** de latencia, [11](11_LECCIONES_JEPA_PUSHT.md)). Una máquina cargada da resultado `NO_EVALUABLE` con indicador de carga, no `xfail`: bloquea una afirmación de tiempo real, no las partidas de SIM.

## 10. Pista PPO (solo F4f, tras STOP-4)

No bloquea nada del resto. Problema [H]: con `own=1`, `Seats.read` (`rl.py:152-171`) sustituye el mando observado por el último elegido y esas columnas llegan al crítico (`values`, `:240`); la ventaja se desplaza D (`:284-285`, `learner.shift`, `learner.py:143`). El contraejemplo teórico es válido; su impacto práctico **no está cuantificado**.

Cambio [P]: `Seats.read` devuelve además `applied_ctrl`; `Buffers` (`:189`) guarda `cols` y `ctrl_applied`; `Learner.values` usa el aplicado; opción nueva `--critic-ctrl {chosen,applied}` con **valor por defecto `chosen`** (comportamiento actual); `--character` (hoy `YOSHI` fijo en `:441,495,522` [H]); y `--env-seed0 N` (por defecto, igual a `--seed`: comportamiento actual). Hoy `--seed` siembra a la vez el entrenamiento (`torch.manual_seed(a.seed)`, `rl.py:434` [H]) y los entornos (`(a.seed + game_no[lane]) % 2**32`, `:500` [H]): con `--seed 0` las partidas de entrenamiento empezarían en la semilla 0 e invadirían el bloque de la réplica E41. DWM usa siempre `--seed 0 --env-seed0 1000000` en los dos brazos ([00](00_INDICE.md) §6.5).

Comprobaciones exigidas (T-RL-01…05): el mando aplicado se conserva en (1) construcción de columnas, (2) historia inicial, (3) copia entre *rollouts*, (4) cálculo de valores, (5) *bootstrap* final, (6) reset y terminal, (7) desplazamiento de ventajas; (8) el gradiente 0,25 se comprueba en el ejemplo sintético completamente especificado de T-RL-01 (Bernoulli(0,5), recompensa igual a la acción aplicada, línea base independiente 0,5 ⇒ gradiente del logit 0,25; una línea base que observa la acción lo anula), no en el PPO completo; (9) **referencia con caché reconstruida**: `rl.py:292-304` puntúa la política de referencia reutilizando *snapshots* de la caché del actor; cuando los pesos divergen esa caché no es la que generaría la referencia. T-RL-05 compara sus logits con una reconstrucción independiente sobre las mismas observaciones.

Receta literal (los dos brazos solo difieren en `--critic-ctrl`; mismo pool, referencia, pasos y checkpoint de partida):

```bash
cd $G/melee-llm-dwm/train
$PY -m farm.rl dwm-fox-d2-fix  --character FOX --init $DWM_CKPT/students/CD2_s0 --ref $DWM_CKPT/students/CD2_s0 --pool self:32,phillip:plat/FOX:32 --frames 2048 --steps 200 --lr 3e-5 --delay 2 --own --shift --critic-ctrl applied --publish 0 --seed 0 --env-seed0 1000000
$PY -m farm.rl dwm-fox-d2-orig --character FOX --init $DWM_CKPT/students/CD2_s0 --ref $DWM_CKPT/students/CD2_s0 --pool self:32,phillip:plat/FOX:32 --frames 2048 --steps 200 --lr 3e-5 --delay 2 --own --shift --critic-ctrl chosen  --publish 0 --seed 0 --env-seed0 1000000
```

`--publish 0` evita la publicación de carriles que el entrenador activa por defecto (`:389`). La selección de checkpoint usa un panel fijo de rivales y versiones anteriores, no un único duelo (ciclos entre checkpoints, [09](09_RIESGOS_Y_CASUISTICAS.md)).

## 11. Configuración, registro y reproducibilidad

- **Configs** JSON planos con `_origen`; una config sellada lleva su `.sha256`.
- **`run.json`** por entrenamiento: argv, `code_rev`, shas de entradas, entorno, semilla, **GPU-h = tiempo de ocupación de la GPU** (la energía, si se quiere, es tiempo × potencia y se expresa en kWh), pico de VRAM y RSS, posiciones/s de los primeros 200 pasos.
- **Determinismo**: semillas explícitas y `cudnn.deterministic` offline; en la granja, exactitud solo con un proceso y `tape=1`.
- **`compute_log.jsonl`**: una línea por ejecución (GPU-h, horas de granja, partidas, frames).
- **Lanzamiento**: `scripts/launch_bg.sh EXP JOBS` (interfaz nueva, §7; la de `S18/farm_scripts/launch_bg.sh` recibe nombres de script y añade `.sh` [H]: no es compatible con un comando completo). Lo invoca `camp.sh`; usa `setsid nohup`, lanza `supervisor run --exp EXP --jobs JOBS` sobre el contrato sellado y escribe `$DWM_RUNS/EXP/supervisor.log` y `supervisor.pid`; T-LAUNCH-01 comprueba que el proceso sobrevive al cierre de la sesión y que un segundo lanzamiento del mismo `EXP` se rechaza.
- **Memoria y disco**: `scripts/mem_guard.sh` exige `MemAvailable` ≥ RSS máximo medido en `profile.json` × procesos concurrentes + 2 GB (el umbral provisional de 3 GB solo vale hasta que exista el perfil); disco ≥ 20 GB libres antes de campaña y alarma a < 15 GB ([08](08_INFRA_Y_COMPUTO.md) §3.2 y §6).

## 12. Orden de construcción

```text
env/sync/aislamiento (T-ISO, T-SEAL) → contract + supervisor + análisis → scripted + handshake de RemoteBrain
→ rngtape + TapeStep (tres pruebas) → ObsRing + ArmA + Checker DWM (T-PAR-02, -05, -08) → parser verdadero + E-full / E-matched (T-PAR-10)
→ copy_matches_from (T-SHADOW-06) → ShadowSim + Es → Ea, Xp, Xz → Observer: telemetría y simlog
→ windows/to_nc61 + PresentModel + ArmModel con S → students (C0, CD2) → geometrías, L0, encoders, L2-Z, H, H-RND, H-SUP, q-lim
→ bank v2, gym, cache_cross → CM, CQ-pad, CQ-full, dagger → P, exploit → bot_present → (pista) PPO
```

Cada paso tiene su tarea en [10](10_ROADMAP_AGENTE.md).
