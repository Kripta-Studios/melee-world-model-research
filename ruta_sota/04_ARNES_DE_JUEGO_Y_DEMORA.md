# 04 · Arnés de juego y demora impuesta (R4, segunda pasada)

**Conclusión.** El arnés que sirve primero a A0 y A1 (RES-1) se construye en la granja (`train/farm`), no en `melee_llm/sim/runner.py`. A0 ya se puede lanzar sin escribir código: `farm.run` admite `faynt:VARIANTE,delay=N[,own=1]/FOX` contra los rivales Phillip y Faynt-Expert. A1 necesita tres piezas nuevas en la granja, especificadas en el §6:

- un anillo de estados del simulador por carril;
- un lote sombra donde desarrollar D frames;
- un `FayntPresentBrain` que sustituya el `Game` en el mismo punto que `own`.

Todo exige Linux, CUDA, una cadena de compilación C y los datos extraídos de la ISO (C-9). Las cifras 48/0/42/20/0 de 48 de E32 no son de Faynt Fox publicado (RC-1). La prueba de cordura del arnés usa las referencias reales de RES-6.

**Revisiones.**

| Repositorio | Revisión | Uso |
|---|---|---|
| melee-llm (clon de `sources/`) | `f274f930508af32498912d4583ed6040c7d196b9` | Todas las citas de líneas de este documento |
| melee-llm (inventario `ops/clone_inventory.txt`) | `7e179081c6cbab139d860c998b1452ad3dee047c` | No coincide con el clon (RC-3) |
| melee-llm (`main` remota) | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` | Revisión que se fija para el arnés (RES-8, §9) |
| melee-brute (clon) | `9662ec973b9e077ff7b0ff89d6db950f53c11653` | — |
| melee-brute (fijada por melee-llm) | `090e54b048b7d51e82f9f6b551046c2ca8b130c7` | — |
| slippi-ai | `5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b` | — |

Las consultas externas están en [anexos/R4_consultas_externas.txt](anexos/R4_consultas_externas.txt).

## 0. Convención de demora y forma de implementarla

**Convención canónica (RES-2).** El mando elegido tras leer el frame F se aplica en F + 1 + D. Es la de la granja (`train/farm/faynt.py:213-216`). El presente que necesita la política es s_{F+D}.

**Implementación recomendada (PROPUESTA, coincide con 03 §1).** Demora de observación. En el frame real t = F + D el arnés le da a la política la información de x_{t−D} y aplica su mando en t + 1. La información disponible y el frame de aterrizaje son los mismos que en la granja de Mateo, así que es la misma tarea (`docs/delay.md:8`). Los brazos a y a′ deben dar mandos idénticos frame a frame a `FayntBrain(delay=D[, own=1])` con la misma semilla; es la prueba T3 de [03](03_PREDICTOR_DEL_PRESENTE.md) §7.

**Por qué importa la forma.** Con la demora de acción, los mandos del rival entre F + 1 y F + D todavía no existen en el instante F. Con la demora de observación ya existen en el arnés en el instante t, porque son u^opp_{t−D+1..t} y están en `Frame.inputs` de los frames recientes (`run.py:109, 136`). Esto tiene tres consecuencias:

- **E-real** (dinámica exacta con mandos reales) se calcula contra **cualquier** rival, no solo contra Phillip, y su resultado debe ser x_t byte a byte. Es la prueba de integración (RES-3).
- **b-exacto-Phillip-cola** de R10 §4 coincide con E-real y no necesita `peek_n`: los mandos que Phillip tenía encolados son exactamente los que ya se aplicaron. `peek_n` solo hace falta si se conserva la forma de demora de acción (§6.4).
- Basta un anillo de D + 1 estados por carril. No hace falta mirar al futuro.

## 1. Cómo se integra un `Agent` nuevo en melee-llm

| Vía | Contrato | Dónde juega | Para A0 y A1 |
|---|---|---|---|
| A. `Agent` en proceso | `melee_llm/agents/base.py:16-47` (`setup`, `ready`, `on_game_start`, `begin`, `step`, `on_game_end`, `close`) | Dolphin (`runner.py:185-299`) y el simulador de una partida (`sim/runner.py:31-89`) | No: corre en el venv principal, que no tiene torch |
| B. `BotAgent` en subproceso | `melee_llm/bots/agent.py:69-185`. El padre reenvía eventos Slippi crudos (L135-144) y aplica el mando del hijo (L146-165). El hijo (`server.py:97-134`) reconstruye el `GameState` con su libmelee (L41-58), y el padre exige `reply["frame"] == gs.frame` (L162-163) | Dolphin y el simulador de una partida | No para A1. Es la vía R-bot de 03, para confirmar después en Dolphin |
| C. `Brain` de la granja | `train/farm/common.py:105-169`: `reader(port)` y `decide(states, frame)` por lotes. `Frame` lleva obs, inputs, `has_input`, `fresh`, `active` y eventos (L35-43). Faynt corre en el coordinador (`run.py:59-64`); Phillip y HAL en procesos auxiliares (`remote.py:49-124`) | Solo el simulador | **Sí.** Es donde ya existen la demora y `own` (`faynt.py:212-253`) |

Pasos de registro para la vía B (los mismos que siguieron Faynt, Phillip y MIMIC):

1. Escribir `melee_llm/bots/bot_<n>.py` con una clase `Bot` (la importa `server.py:105-107`).
2. Añadir la subclase de `BotAgent` y su entrada en `BOTS` (`bots/__init__.py:59-67, 104`).
3. Añadir el tipo a `KINDS` (`players.py:25-32`). `make()` le pasa un único `arg` (L50-52).
4. Añadir un `Entrant` (`bench/entrants.py:80-141`; `docs/bench.md:112-126`).

Trampas comprobadas en el código:

- **`own` no se puede pedir por spec en la vía B.** `Faynt.init_config` mete el `arg` entero en `model` (`bots/__init__.py:66-67`; error en `bot_faynt.py:44-46`). Hay que construir `Faynt(own=True)` directamente.
- **Las rutas de venv son POSIX** (`.venv/bin/python`, `bots/__init__.py:20, 42, 53, 64`).
- **El banco juega solo en Dolphin** (`bench/game.py:83-104`).

Para añadir un participante a la granja (vía C), hace falta:

- un tipo en `KINDS` (`run.py:32`);
- una rama en `brain()` (`run.py:59-64`), o una entrada en `remote.KINDS` (`remote.py:18-21`) si corre en otro venv;
- una clase `Brain` con `reader` y `decide`.

## 2. Demora: qué existe, dónde y cómo se combina con la de Phillip

| Pieza | Código | Semántica | ¿Configurable? |
|---|---|---|---|
| Faynt en la granja | `train/farm/faynt.py:212-253`; cola `queued [asiento, D+1, mando]` (L229, L248-253) | Demora de acción **que el modelo desconoce** | `faynt:VARIANTE,delay=D[,own=1]/PJ` (`run.py:7`). No existe en `7e179081` |
| `own` en la granja | `faynt.py:245-246`: `p0.controller` pasa a ser el último mando **elegido** | Solo cambia la entrada «mi mando» | `own=1` |
| `own` en el bot B | `bot_faynt.py:59, 110-111, 118` | Igual, pero sin cola de demora | Solo `Faynt(own=True)` |
| Phillip, bot B y granja | `bot_phillip.py:37-42` y `farm/phillip.py:87-95`, los dos con `console_delay=0` | Demora nativa del modelo, que lee de sus metadatos (R10 §1.4) | No |
| slippi-ai | `eval_lib.py:129-139`: la cola mide `policy.delay − console_delay`; `peek_n` en L165-166; `step` = `push` + `pop` (L184-202) | `console_delay` resta de la cola interna | Solo dentro de slippi-ai |
| HAL | `bot_hal.py:75-93`, `farm/hal.py:39-49`, de 0 a 11 | Demora conocida por el modelo | `delay=N` |
| RL de la granja (`main`) | `farm/rl.py@ef8ff4ac`: `--delay N`, currículo, escalera `--advance`; `own` activo por defecto con demora | Misma semántica que `farm.faynt` | Ver §9 |

**¿Se suman?** Sí. Una demora externa sobre Phillip con `console_delay=0` se añadiría a `policy.delay`. **El arnés no envuelve nunca a Phillip.**

Demoras nativas según `index-v1.json` en `a5045c53` (anexo):

| Modelo | Demora |
|---|---|
| `gm`, `super-gm`, `plat` | 21 |
| `fox_d18_ditto_v4`, `fox_d18_vs_yoshi_v3` | 18 |
| `fox_d21_ditto_v6.2` | 21 |
| `fox_d24_ditto_v4` | 24 |

**Alcance de «igual demora» (RES-9).** Con un Fox publicado, la simetría solo existe en D = 18 contra `fox_d18_ditto_v4`. En D = 21, `gm` y `plat` darían simetría, pero esa demora no está en la rejilla. En D = 4, 6 y 12 la comparación contra Phillip es asimétrica, porque nuestro agente tiene menos demora, y debe declararse así.

## 3. Pesos y licencias (no se ha descargado nada)

| Bot | Pesos (revisión de HF) | Licencia | Condiciones | Dispositivo en el código |
|---|---|---|---|---|
| Faynt | `frisson-labs/Faynt-10M-Arena@96929127f522c3fe3fc4721bb6fd6f0236e06888`, `Faynt-10M-Expert@2314a8c675503f8325653b6dc407b8d4ef6d62c4`. Se cargan con `AutoModel.from_pretrained(..., trust_remote_code=True)` (`bot_faynt.py:52`, `faynt.py:224`). Descarga: `docs/bots.md:106-109` | LICENSE MIT sin cláusulas | La ficha pide «Offline use only. Do not use or adapt Faynt for Slippi Online» (README L33). Se trata como vinculante (RC-6). El código remoto se ejecuta: hay que fijar el SHA | Bot B en CPU (`bot_faynt.py:50`); granja **en CUDA** (`faynt.py:224`, grafo CUDA L70-166) |
| Phillip | `vladfi/phillip-models@a5045c5347ec6788a0d6f0801cb8483b3e8d47ce` (188 ONNX) | MIT | La granja crea copias por lotes en `/mnt/data/melee/phillip-batched` y las valida fila a fila (`farm/phillip.py:20-68`) | ONNX en CPU (`farm/phillip.py:90`) |
| MIMIC | `erickfm/MIMIC@992200ab91bd402894b0e9d5183304c956aaa15d` | MIT | **No ejecutar `setup.sh`: descarga una ISO** (`docs/bots.md:81`). No está en la granja (`run.py:32`) | **CUDA** (`bot_mimic.py:30, 39, 68`) |

melee-llm, melee-brute y melee-sim-light no tienen licencia (`gh api` devuelve `null`; `melee-brute/CONTRIBUTING.md:113-116`). Solo se pueden usar en local.

El checkpoint `step 1000` de `yoshi-rl-1` no está publicado. `rl_eval` lo lee de un `data/train/runs` local (`rl_eval.py:27-45`) y la API de HF devuelve 0 modelos del autor `mateo19182`.

## 4. Requisitos de plataforma (C-9)

| Requisito | Fuente | Qué bloquea |
|---|---|---|
| ISO NTSC 1.02 GALE01 rev 2, de la que se extrae `data/raw` | `sim/world.py:18-29`; `docs/simulator.md:113-116`; `melee-brute/README.md:53-68`; `agent_docs/ENVIRONMENT.md:11-12` | Todo juego: simulador, granja y Dolphin. Sin ISO solo queda el banco en lazo abierto, `bots/bench.py` sobre `.slp` (`docs/bots.md:29-37`) |
| Linux | Granja: `fcntl` (`farm/phillip.py:26`), `/mnt/...` (L20) y `LIVE = ~/projects/ai/melee-llm` (`common.py:23`). Take-back y búsqueda de melee-brute (BRUTE.md L19 y L152, cita de R10) | A0 y A1 |
| Compilador C: GCC, GNU Make, binutils | BRUTE.md L13 (cita de R10); `make python-release` para la librería optimizada (`common.py:28-32`) | Compilar melee-brute |
| GPU con CUDA | `faynt.py:224` y el grafo CUDA | Faynt en la granja |
| `uv` | `farm/phillip.py:34` (conversión a lotes) | Phillip en la granja |
| CPU del juego (`cpu:9`) | Solo en Dolphin: `sim/runner.py:25-28` | No puede usarse en el cribado en simulador |

La máquina del usuario es Windows 11 con una RTX 5070 Ti de portátil (`HECHO.md:96`). Haría falta WSL2 o Linux nativo, y ninguno de los dos está verificado.

## 5. A0 y cordura del arnés: comandos (PROPUESTA, INFERIDOS del código, no ejecutados)

**Cordura (RES-6).** Hay que comprobar que el arnés reproduce las referencias reales del autor:

| Prueba | Referencia del autor |
|---|---|
| Faynt Arena Fox contra `phillip:gm` sin demora | 64/64 en la granja (`E29…md:43`) |
| Faynt Expert Fox contra `phillip:gm` | 4/64 (`E29…md:45`) |
| Faynt Arena **Yoshi** contra `phillip:fox_d18_vs_yoshi_v3` | Granja con semilla 10.000 (`yoshi-rl-1-evals.jsonl`, paso 0): 11/48 sin demora; con D = 1 y D = 10, 0/48 (`E32…md:122`). En E29, 4/64 con otra semilla (L46). `own=1` con Arena no está medido |

```sh
# Linux + CUDA; MSL_DATA_DIR con data/raw; MELEE_SIM = checkout de melee-brute fijado y compilado (common.py:24-32);
# árbol de melee-llm en ef8ff4ac en ~/projects/ai/melee-llm (LIVE, common.py:23)
cd train; RUN="env PYTHONPATH=. ../vendor/Faynt-Tournament/.venv/bin/python -m farm.run"
$RUN faynt:10M-Arena/FOX phillip:gm/FOX --games 64 --lanes 64 --seed 10000 --out ../data/r4/sanity_e29
for D in 0 1 10; do
  $RUN "faynt:10M-Arena,delay=$D/YOSHI" phillip:fox_d18_vs_yoshi_v3/FOX --games 48 --lanes 48 --seed 10000 --out ../data/r4/sanity_y_d$D
done
# A0 (R10 §4): D ∈ {0,1,2,4,6,12,18} × {tal cual, own=1} × 3 rivales = 42 celdas × 48
for D in 0 1 2 4 6 12 18; do for O in "" ",own=1"; do
  for B in phillip:fox_d18_ditto_v4/FOX phillip:plat/FOX faynt:10M-Expert/FOX; do
    $RUN "faynt:10M-Arena,delay=$D$O/FOX" "$B" --games 48 --lanes 48 --seed 10000 \
      --out "../data/r4/a0/d${D}${O:+_own}_$(echo $B | tr ':/' '__')"
  done; done; done
```

- **`--lanes` igual a `--games`.** El puerto va ligado al carril (`run.py:79`). Si se juegan más partidas que carriles, las siguientes caen en carriles libres (`run.py:161-164`) y se rompen los pares 2k/2k+1 con cambio de puerto.
- **Faynt contra Faynt.** Con dos specs distintos se crean dos `FayntBrain`, porque la granja agrupa por `(kind, spec)` en `run.py:80-86`.
- **Criterio que decide el tamaño del cribado (RES-7, PROPUESTA de R10).** Si `own=1` con D = 4 gana 24 o más de 48 contra `plat`, el cribado sube a 200 partidas por celda.
- **Coste (EST).** Según el autor, 48 partidas tardan entre 4,4 y 5,4 minutos en la 3090 (anexo; Yoshi, sin demora). La estimación de R10 para A0 es 2.016 partidas × unos 10.000 frames ÷ unos 1.000 frames/s, alrededor de 5,6 h de pared. No está medida en Fox ni en la GPU del usuario.

## 6. A1 en la granja: anillo de estados, lote sombra y `FayntPresentBrain` (PROPUESTA, sin aplicar)

### 6.1 Brazos de A1 (RES-3, nombres de 03 y de R10 §4)

En todos los brazos Faynt recibe un único `Game`, y su caché ve un presente por frame: es la regla R1 de [03](03_PREDICTOR_DEL_PRESENTE.md), que evita bifurcar la caché.

| Brazo | Mandos del rival en t−D+1 … t | Mandos propios | Qué es |
|---|---|---|---|
| **E-real** | Los reales, tomados de `Frame.inputs` | Los reales | **Prueba de integración**: el estado sombra en t debe ser igual a `frame.obs[lane]` byte a byte, y sus brazos deben reproducir d. Es idéntico a «b-exacto-Phillip-cola» de R10 (§0) |
| **b-exacto-persist** | u^opp_{t−D} repetido D veces, es decir, el último mando observado | Los reales | Presente exacto con el rival más simple posible |
| **b-exacto-imitación** | Muestras de K agentes pasivos `fox_d18_imitation_v3` que observan desde el puerto del rival (§6.4). Se sortea k* | Los reales | El «q derivado de políticas publicadas» de R10 §4. Plan de reserva de RES-3 |
| a, a′, d | — | — | Los mismos del §5, con `FayntBrain` |

### 6.2 Cambios en `train/farm/run.py`

Por cada lote de carriles que pida un brain con `wants_state = True`:

```diff
@@ def play(a, b, games, lanes=64, ...):
     env = msl.EnvBatch(batch_size=lanes, length=RING, action_format="raw", data_dir=str(DATA),
                        ucf_cardinals_1_0_enabled=ucf)
+    ring_depth = max((getattr(br, "max_delay", 0) for _, br in brains if getattr(br, "wants_state", False)), default=0) + 1
+    ring = msl.EnvBatch(batch_size=lanes * ring_depth, length=RING, action_format="raw", data_dir=str(DATA),
+                        ucf_cardinals_1_0_enabled=ucf) if ring_depth > 1 else None
@@     while active.any():
             obs = env.current_frame
+            if ring is not None:   # estado completo del frame actual en la ranura (lane, frame mod depth)
+                slot = [lane * ring_depth + (frames_of[lane] % ring_depth) for lane in np.flatnonzero(active)]
+                ring.copy_matches_from(env, slot, list(np.flatnonzero(active)))
             frame = Frame(obs, inputs, has_input, fresh, active, events)
+            frame.ring, frame.ring_depth, frame.frames_of = ring, ring_depth, frames_of
```

Además, `frames_of[lane]` se pone a 0 en `configure`/`reset_matches` (`run.py:95-103, 167-169`) y se incrementa tras cada `env.step`.

`copy_matches_from` entre lotes compatibles está en la API de melee-brute (`API.md:18, 40`) y también en la revisión fijada `090e54b`. Que dos `EnvBatch` con la misma configuración sean «compatibles» es INFERIDO; es la medición M6 de 03.

### 6.3 `FayntPresentBrain(FayntBrain)` en un fichero nuevo, `train/farm/present.py`

```python
class FayntPresentBrain(FayntBrain):
    """Spec `faynt_present:VARIANTE,delay=D,arm=ereal|persist|imit[,k=K]/FOX`. Demora de observación (04 §0)."""
    wants_state = True
    def __init__(self, spec, seats, seed=0, check=False, graph=True):
        super().__init__(spec, seats, seed, check, graph)        # delay=0 en la cola de FayntBrain: la demora va aquí
        self.max_delay = self.D = ...; self.arm = ...
        self.inputs_hist = collections.defaultdict(lambda: collections.deque(maxlen=self.D + 1))  # filas crudas por carril
        self.shadow = None  # EnvBatch(len(seats)) creado al primer frame con los datos de DATA
    def decide(self, states, frame):
        # 1. inputs_hist[lane].append(frame.inputs[lane]) para cada carril activo (u_t de ambos puertos, run.py:109,136)
        # 2. si quedan menos de D frames de partida: mando neutro (equivale a queued=NEUTRAL, faynt.py:229)
        # 3. shadow.copy_matches_from(frame.ring, [i], [ranura de (lane, t-D)])
        # 4. para j en 1..D: fila propia = inputs_hist[lane][j][mi puerto]; fila del rival según el brazo
        #    (ereal: inputs_hist[lane][j][su puerto]; persist: inputs_hist[lane][0][su puerto]; imit: muestra k*);
        #    shadow.raw_action_view[shadow.t, i]["players"][p-1] = fila; shadow.step(máscara); se para si llega a terminal
        # 5. gs_hat = deepcopy(builder del carril).build(shadow.current_frame[i], última fila)    (common.py:143-146)
        #    game_hat = deepcopy(parser del asiento)(gs_hat)  # el Parser asigna ranuras de ítems con estado (03 §2.6b)
        # 6. own: game_hat = game_hat._replace(p0=game_hat.p0._replace(controller=controller_of(último mando elegido)))
        #    Es el mismo punto de sustitución que bot_faynt.py:110-111 y faynt.py:245-246 (03 §2.4)
        # 7. ereal: assert np.array_equal(shadow.current_frame[i], frame.obs[lane]) (prueba T2 de 03)
        # 8. self.last_read[i] = game_hat; acciones = self.step(self.last_read, reset); press(...)  (faynt.py:248-253)
```

- **Coherencia con 03.** El presente sintético se inyecta en el mismo sitio en las dos rutas: el `Game` de slippi-ai antes de `_tensors`/`step`. En la vía B es `bot_faynt.py:109-112`; en la granja, `faynt.py:244-248`. En la granja no hacen falta eventos Slippi, porque el `GameState` sale de `StateBuilder` sobre la fila del simulador (`common.py:129-147`). E28 y E29 comprobaron con `--check` que es idéntico al que se reconstruye desde eventos (`docs/simulator.md:88-90`).
- **Información.** El lote sombra arranca en el estado completo de t−D, RNG incluido (`world.py:48-52`), y solo recibe mandos que el arnés ya conoce en t. Lo de E-real es privilegiado y se declara así; persist e imitación no reciben nada posterior a t−D del rival.
- **Coste (EST).** Por frame real: copia al anillo, más K_ejecutadas × D pasos sombra, más un paso de Faynt. Con 48 carriles, D = 12 y un estado por carril (R1): 576 pasos sombra por frame ÷ unos 39.300 frames/s (cifra de E31 citada por R10) ≈ 15 ms, más la copia. La copia se toma de la referencia de 300 µs por copia de carril de `docs/simulator.md:28`: 48 × 0,3 ≈ 14 ms. Una partida de unos 10.000 frames con 48 carriles a la vez daría unos 10.000 × 29 ms ≈ 5 min de pared por celda, más Faynt. Sin medir: es la M6 de 03.

### 6.4 Rival por imitación, y alternativa `peek_n`

- **Imitación sin desarrollar la política.** Un `PhillipBrain` pasivo con `fox_d18_imitation_v3` observa desde el puerto del rival y no pulsa nada. Tras su paso en el frame F, el mando sacado de la cola aterriza en F+1 y `peek_n(n)` devuelve los que aterrizarían en F+2 … F+1+n (`eval_lib.py:165-166, 184-202`). En el frame t = F+D esos D mandos ya cubren t−D+1 … t, siempre que D − 1 ≤ 18. Para K cadenas basta con K filas de lote independientes. El arreglo es INFERIDO del código y no se ha probado.
- **Cambios necesarios.** `PhillipBrain` necesita asientos pasivos y una salida extra con los mandos sacados de la cola, decodificados con `controller_head.decode_controller` (`farm/phillip.py:121`) y convertidos en filas crudas mediante un `SimController` de usar y tirar. `remote.serve()` debe enviar `{"rows": …, "peek": …}` y `RemoteBrain.collect()` debe devolverlo (`remote.py:71-75, 119-121`). La cola se borra al empezar una partida (`_forget`, `farm/phillip.py:102-108`).
- **Alternativa con demora de acción.** Si se mantuviera la forma de demora de acción, «b-exacto-Phillip-cola» exigiría leer con `peek_n` la cola del **rival real**, y solo con D ≤ `policy.delay`. Con la forma de demora de observación del §0 no hace falta.

## 7. `WorldView` en `melee_llm/sim/runner.py` (secundario: vía A o B, una partida, sin lotes)

Con RES-1 este cambio ya no está en el camino crítico; solo serviría para jugar una partida suelta con el `World` del simulador. Tiene tres restricciones:

- el agente no puede avanzar ni restaurar el `World` compartido, porque `step` publica en el *tap* (`world.py:88-110`) y `restore` suelta los mandos (L115-125);
- la instantánea incluye el RNG;
- `runner.play(mode="sim")` no pasa semilla (`runner.py:200-202`, `sim/runner.py:43`) y `match.py` no tiene `--seed` (L21-33).

```diff
--- a/melee_llm/sim/runner.py  (f274f930; sin cambios hasta ef8ff4ac)
+class WorldView:
+    """Solo lectura: anillo de instantáneas World.save() y World privado para desarrollarlas."""
+    def __init__(self, world, depth=64): self._w, self._ring = world, collections.deque(maxlen=depth)
+    def tick(self, gs): self._ring.append((gs.frame, self._w.save()))
+    def snapshot(self, age): return self._ring[-1 - age]          # demora de observación: age = D
+    def fork(self, characters): return World(characters, self._w.stage, 0, self._w.costumes, max_frame=self._w.max_frame)
@@ def play(...):
+    watchers = [a for a in agents.values() if hasattr(a, "attach_world")]
+    view = WorldView(world) if watchers else None
+    ... tras setup: for a in watchers: a.attach_world(view)
+    ... en el bucle, antes de begin(): if view: view.tick(gs)
--- a/melee_llm/runner.py
-        return play_sim(agents, stage, games, observer=observer, meta=meta)
+        return play_sim(agents, stage, games, seed=seed, observer=observer, meta=meta)   # y `seed=None` en la firma
```

Los agentes que no implementan `attach_world` no se ven afectados. El coste de `World.save()` por frame (`env.save(0)` más `deepcopy(gs)`) no está medido.

**Envoltorio `DelayedAgent` para las vías A y B (PROPUESTA).** Entrega a `inner` un `SimController` intermedio con el mismo `slippi_tap` (`agent.py:107`), pone en cola los mandos (D + 1 neutros al empezar, `on_game_start`) y aplica la cabeza con `apply_controller` (`agent.py:59-66`). Nunca se aplica a Phillip.

## 8. Una fila por partida (esquema)

Es la fila de la granja (`run.py:150-154`) más los campos que necesita la ruta. Formato JSONL.

| Campo | Regla |
|---|---|
| `run_id`, `cell_id`, `game_index`, `pair_id = game_index // 2` | Pares con el mismo escenario y el puerto cambiado (§5) |
| `phase` (`sanity`, `A0`, `A1`, …), `arm` (`a`, `a_own`, `e_real`, `b_exact_persist`, `b_exact_imit`, `b_direct_U`, `b_direct_q`, `b_oracle_L`, `d`) | Nombres de RES-3 |
| `delay_D`, `delay_form` (`action` u `observation`), `own`, `K`, `k_rule` | §0 |
| `a_spec`, `b_spec`, `a_char`, `b_char`, `a_port`, `b_native_delay` | `b_native_delay` se toma de `index-v1.json` |
| `stage`, `seed = seed_base + game_index`, `ucf` | `run.py:99` |
| `score` (1, 0,5 o 0), `stocks_a`, `stocks_b`, `percent_a`, `percent_b`, `stock_margin`, `frames`, `timeout` | Desempate por tiempo: stocks y después porcentaje (`run.py:149`) |
| `ereal_mismatch_frames` | Solo en E-real; debe ser 0 |
| `backend` (`farm`, `sim`, `dolphin_fast`, `dolphin_realtime`) | — |
| `deadline_ms`, `missed_pct`, `p99_latency_ms`, `fallback_counts` | `null` cuando no hay plazo (§10) |
| `weights` | Revisión de HF y sha256 de cada fichero cargado |
| `code` | Ver RES-8 abajo |
| `status` (`ok`, `error`, `void`), `wall_s`, `host` | `host` es un identificador opaco |

**RES-8.** El campo `code` registra:

- `melee_llm` = `ef8ff4ac…` o un SHA posterior anotado;
- el SHA de `melee_brute` **del checkout `MELEE_SIM`**, que no tiene por qué ser el `090e54b` fijado en `pyproject.toml`: la granja antepone `SIM` en `sys.path` (`common.py:24-27`), así que esa copia tiene prioridad;
- el sha256 de `libmelee_core.so`;
- el sha256 de `data/manifest.json`;
- el SHA del repo propio.

PROPUESTA: un `harness.lock.json` en el repo propio con esos valores, comprobado al arrancar cada ejecución.

## 9. Avance de `main` de melee-llm respecto a lo clonado

| Tramo | Cambios |
|---|---|
| `7e179081` → `f274f930` | Aparecen `delay=N` y `own=1` en la granja, `own` en `bot_faynt.py` y las tablas de E32 con demora |
| `f274f930` → `ef8ff4ac` (PR #112-#114) | Solo `farm/rl.py` (`--delay`, currículo, escalera `--advance/--window`, `own` por defecto con demora) y `rl_eval.py` (`--delay`, filas con el campo `delay`). Nada del arnés |
| PR #114 (cuerpo, DOCUMENTADO POR EL AUTOR) | `yoshi-rl-2-delay` «improved within each level (2 frames 0.66 → 0.78 wins, 4 frames 0.07 → 0.15) but won nothing from 6 frames on» |
| E33 | Sin documento en `docs/experiments` |
| Rama `student` (`963f3dd`) y PR #99 (abierto) | Solo `train/haltrain/*` y E25 |

Conforme a RES-8, el arnés se fija en `ef8ff4ac`.

## 10. Envoltorio de plazo: qué hay y qué falta

| Dónde | Qué hay | Límite |
|---|---|---|
| `pilot/e0_timing/rt_strict.py` (propio) | `RTStrict` (L221-366): presupuesto, hilo o proceso, cadena de respaldo (L38-39, 304-317) y traza (L330-348) | Contrato propio: `gs["frame"]` (L251) y `controller.write` (L325-326). `D` no impone demora (L254). En modo hilo se pasa del plazo entre 5 y 7 ms en el p99; falta la campaña con la máquina descargada (`PENDIENTE.md:16, 106-108`) |
| melee-llm, bots escritos | `botwriter/agent.py:78-194`, 16 ms | Solo Linux (L72-75, 92, 136) |
| melee-llm, bots aprendidos | Nada: `agent.py:150` se bloquea; `realtime` espera (`runner.py:29`) | — |
| Simulador y granja | Sin reloj | Todo A0 y A1 es «sin plazo» |

Falta, por orden:

1. `RTStrictAgent(Agent)` para Dolphin.
2. La campaña con la máquina descargada.
3. Un «plazo emulado» opcional en el simulador, que rompe el determinismo y se declara aparte.
4. Los campos de plazo de la fila (§8).

A0 y A1 no lo necesitan.

## 11. Correcciones a la ruta

| Afirmación | Veredicto | Fuente |
|---|---|---|
| Las cifras de E32 serían de Faynt | Del paso 1000 de un Yoshi propio de Mateo, no publicado (RC-1) | `E32…md:113-122`; `rl_eval.py:15, 45` |
| T 2.3, «deben salir 48/48, 0/48 y 42/48» | Falsa. Hay que sustituirla por las referencias de RES-6 (§5) | §3 y §5 |
| T «fase 2 solo con CPU», «una sola cosa: la ISO» | Falsa (C-9): además hacen falta Linux, CUDA y compilador C | §4 |
| `cpu:9` como cordura en el cribado en simulador | Incompatible | `sim/runner.py:25-28` |
| Faynt, «MIT con restricción» | La licencia es MIT; la restricción está en la ficha y se respeta (RC-6) | HF LICENSE y README L33 |
| «b-exacto exige pasar el `World` al agente» | En la vía útil el cambio va en `farm/run.py` (anillo y lote sombra), no en `sim/runner.py`; también hacen falta copias del `StateBuilder` y del `Parser` | §6 |
| b-oráculo como contraste (RSH) | Con dinámica exacta coincide con d: es E-real, la prueba del arnés (RES-3) | §6.1 |
| «Implementar la demora como envoltorio» | Pendiente y correcto. Se propone en forma de demora de observación (§0) | §2 |

## 12. Backlog

| # | Tarea | Depende de | Coste (EST) |
|---|---|---|---|
| R4-1 | Decidir la plataforma (Linux o WSL2 con CUDA y compilador C) | Usuario | 0,5 días |
| R4-2 | Montar melee-llm `ef8ff4ac`, compilar melee-brute en `MELEE_SIM`, extraer la ISO, descargar Arena, Expert, `fox_d18_ditto_v4`, `plat`, `gm`, `fox_d18_vs_yoshi_v3` y `fox_d18_imitation_v3`; escribir `harness.lock.json` | R4-1, ISO | 1 día |
| R4-3 | Cordura (RES-6, §5) | R4-2 | Menos de 1 h de GPU |
| R4-4 | A0: 42 celdas × 48 partidas | R4-3 | Unas 5,6 h de pared (R10) |
| R4-5 | Anillo y lote sombra en `run.py`; M6 (coste de copiar y avanzar) | R4-2 | 1 a 2 días |
| R4-6 | `FayntPresentBrain` con E-real, T2 (sombra = obs) y T3 (a y a′ iguales a `FayntBrain`) | R4-5 | 2 a 3 días |
| R4-7 | A1: persist, más imitación con Phillip pasivo y `peek` en `remote.py` | R4-6 | 1 a 2 días de código, más las celdas de A1 |
| R4-8 | `WorldView`, semilla en `runner.play`/`match.py`, `DelayedAgent` y `RTStrictAgent` (vías A y B, Dolphin) | Después de A1 | 2 a 3 días |

SUPUESTO sobre R3: el `Game` sustituido conserva `character`, `stage` y `nana` del `Game` parseado ([03](03_PREDICTOR_DEL_PRESENTE.md) §4.2). En b-exacto los ítems salen del propio estado sombra, de modo que RES-5 solo afecta a b-directo.

SUPUESTO sobre R5: las celdas de A0 y A1 son pares con cambio de puerto y `--lanes` igual a `--games`.

## Reconciliación con R10 y con otros roles

| Ítem | Estado |
|---|---|
| RC-1, C-1 | Incorporada en la conclusión, §3 y §11 |
| C-2, RES-6 | Incorporada en el §5 (E29 sin demora; Arena Yoshi 11 → 0 → 0) |
| RC-2, C-9 | Incorporada en el §4 (Linux, compilador, CUDA, ISO; `cpu:9` solo en Dolphin) |
| RC-3, C-17, RES-8 | Incorporada en la cabecera, §8 (lock con el SHA de `MELEE_SIM`) y §9 |
| RC-4 | Incorporada en los §4 y §5 |
| RC-5, C-8, RES-9 | Incorporada en el §2. El brazo c no es de R4 |
| RC-6 | Incorporada en el §3 |
| RC-7, C-3, RES-3 | Incorporada en el §6.1 (E-real es la prueba del arnés; persist e imitación son el plan de reserva) |
| RES-1 | Incorporada: §5 (A0) y §6 (A1 en la granja). `WorldView` queda como secundario en el §7 |
| RES-2 | Incorporada en el §0. **Matiz**: la convención temporal es la de RES-2, pero la implementación recomendada es la demora de observación (como 03), y con ella «b-exacto-Phillip-cola» de R10 §4 coincide con E-real y no necesita `peek_n`. `peek_n` solo hace falta si se implementa como demora de acción (§6.4) |
| C-4 | Incorporada en el §6.1 |
| C-5, RES-5 | No aplica a R4 (los ítems de b-directo los define 03); en b-exacto salen del estado sombra |
| C-13 | Incorporada en parte: se usa R1 (una evaluación de Faynt) y no se bifurca la caché. El coste de K con bifurcación es de 03 |
| C-14 | Incorporada en el §9 (PR #112 y #114) |
| RES-7 | Incorporada en el criterio de A0 del §5. Los tamaños son de R5 |
| Coherencia con 03 §2 | El punto de sustitución es el mismo (`Game` antes de `step`): `bot_faynt.py:109-112` en R-bot y `faynt.py:244-248` en R-granja. La «ristra de checkpoints por carril» que 03 dejaba a R4 se especifica en el §6.2: no existe hoy (`Frame`, `common.py:35-43`) |
| RES-4, RES-10, RES-11, RC-8, RC-9, C-6, C-7, C-10, C-11, C-12, C-15, C-16 | No aplican a R4; el documento está en español |

## Qué no se pudo verificar

- Ningún comando se ha ejecutado. No se conocen la semilla ni el comando exacto de la tabla de demora de E32.
- No he leído la fuente de Faynt-Tournament, MIMIC, melee-sim-light ni HAL: no están en `sources/`. Tampoco el código remoto de Faynt.
- `copy_matches_from` entre dos `EnvBatch` creados por separado, el coste por carril de la copia y del paso sombra (M6), y que `StateBuilder` y `Parser` admitan `deepcopy`.
- El funcionamiento del `PhillipBrain` pasivo y de `peek_n` sobre el ONNX por lotes.
- WSL2 con CUDA en la máquina del usuario.
- Los frames medios de una partida de Fox contra Fox en la granja: el coste de A0 depende de ellos.

## Qué cambiaría esta conclusión

- Si E-real no reproduce `frame.obs` byte a byte, b-exacto queda fuera y A1 se reduce a a, a′ y d.
- Si `copy_matches_from` entre lotes no funciona, habrá que usar `env.save(lane)` y `restore`, o un `checkpoint` en sitio dentro de una copia por carril (`API.md:43-58`). Es más caro y quizá solo viable en Linux.
- Si el usuario prefiere la fase 1 offline antes que A0 y A1 (alternativa de RES-1), este arnés pasa a ir después y el §7 recupera prioridad para Dolphin.
- Si Mateo publica `step 1000` o E33 con filas por partida, el §5 ganaría una réplica exacta y el brazo c.
