# Adaptador caché propia (A6/E1) ↔ `Game` de Faynt (T-12)

Código: [`adapter_faynt.py`](adapter_faynt.py) (funciones puras, solo numpy), [`adapter_parity.py`](adapter_parity.py) (prueba de paridad y error de ítems), [`tests/test_adapter_faynt.py`](tests/test_adapter_faynt.py). Especificación: [03](../../ruta_sota/03_PREDICTOR_DEL_PRESENTE.md) §2, §4.3 y §7 (T1).

Fuentes de Faynt leídas sin hacer checkout: melee-llm `f274f930` (`melee_llm/bots/bot_faynt.py`, `train/farm/faynt.py`) y slippi-ai `5ada33e` (`slippi_ai/types.py`, `slippi_db/parse_libmelee.py`, `slippi_db/parse_peppi.py`, `slippi_db/parsing_utils.py`).

## 1. Qué consume Faynt y dónde se sustituye

`bot_faynt.py` L78-101 convierte en tensores, del `Game` de slippi-ai, solo: por jugador `CORE = (percent, facing, x, y, action, invulnerable, character, jumps_left, shield_strength, on_ground)`, `controller` y `nana` (con `exists`); y `stage`, `randall.{x,y}`, `fod_platforms.{left,right}` y 15 ranuras de ítems con `exists, type, state, x, y`. Velocidades, hitstun, hitlag, `action_frame` y stocks **no** entran.

| Ruta | Línea donde se sustituye el `Game` | Clase real que hay que instanciar |
|---|---|---|
| Granja (vía canónica, 03 §2 y 04 §6.3) | `train/farm/faynt.py` L244-247: `game = self.parsers[i](states[lane])` y el `_replace` de `own`; el valor que acaba en `self.last_read[i]` (L247) antes de `self.step(...)` (L248) | `slippi_ai.types.Game` y sus hijos: `to_slippi(present_game(...), slippi_ai.types)` |
| Bot en vivo (vía B, solo Dolphin) | `melee_llm/bots/bot_faynt.py` L109-112: `game = self.parser.get_game(gs)` y el `_replace`, antes de `self._tensors(game)` | ídem |

Las clases espejo de `adapter_faynt.py` (`Game`, `Player`, `Nana`, `Controller`, `Stick`, `Buttons`, `Randall`, `FoDPlatforms`, `Item`, `Items`) tienen los mismos nombres y el mismo orden de campos que `slippi_ai/types.py` L37-135 (lo comprueba `test_field_order_matches_slippi_ai_types` leyendo el fichero con `ast`). `to_slippi` construye las reales por nombre, sin importar slippi-ai en este repositorio. Para un presente especulativo, las ranuras de ítems se asignan con una **copia** del asignador del `Parser` de s_F (`present_items`, 03 §2).

## 2. Correspondencia campo a campo

Fila de caché = disposición `e1common.raw_rows` `[2, NC = 33]`; columna 0 = p0 de Faynt (yo), columna 1 = p1 (rival), igual que `FayntBrain.reader` (`Parser(ports=(port, 3 - port))`). Referencia «directa» = `slippi_db/parse_peppi.py` L46-119 aplicado al frame A6 (`a6_frame_to_game`).

| Campo de Faynt | Tipo | De dónde sale en la caché | Transformación (`game_from_row`) | Unidades | ¿Lo predice el encoder base? | Paridad (§4) |
|---|---|---|---|---|---|---|
| `pN.percent` | uint16 | `percent` (Post 0x16, f4) | truncar, acotar a 0..999 | % | sí (Δ continuo two-hot) | exacta |
| `pN.facing` | bool | `facing` (signo −1/0/+1) | `> 0` | — | sí (3 clases) | exacta |
| `pN.x`, `pN.y` | f32 | `pos_x`, `pos_y` | copia | unidades de mundo | sí (Δ) | exacta |
| `pN.action` | uint16 | `action` | redondear; en el presente predicho, OTHER → acción de s_F (contada en `PresentStats`) | id de action state | sí (179 de train + OTHER); en val no hay ninguna acción fuera del vocabulario (0 de 6.476.776 frames) | exacta |
| `pN.invulnerable` | bool | `hurtbox` (0/1/2) | `!= 0`, como `parse_peppi.py` L58-70 | — | sí (3 clases) | exacta frente a peppi; frente a libmelee, INFERIDO |
| `pN.character` | uint8 | **no está en la caché** | constante de la partida, por contexto (`characters=`); en el presente, la de s_F | id interno (Fox = 1) | no | exacta si la partida no cambia de personaje (Zelda/Sheik sí cambiaría) |
| `pN.jumps_left` | uint8 | `jumps_left` | redondear, acotar | saltos | sí (7 clases) | exacta |
| `pN.shield_strength` | f32 | `shield` | acotar a [0, 60] | escudo | sí (Δ) | exacta |
| `pN.on_ground` | bool | `airborne` | `== 0` | — | sí (2 clases) | exacta |
| `pN.controller.main_stick.{x,y}` | f32 | `joy_x`, `joy_y` (procesado, rejilla −80..80) | v/80/2 + 0,5 (`parse_peppi.py` L37-38) | [0, 1] | no: es entrada (p0 = `u^self_{F+D}` exacto; p1 = cadena del rival o persistencia) | exacta (error máximo 0) |
| `pN.controller.c_stick.{x,y}` | f32 | `cstick_x`, `cstick_y` | ídem | [0, 1] | no | exacta |
| `pN.controller.shoulder` | f32 | `trig_l`, `trig_r` (**físicos** 0..140) y bits físicos | gatillo lógico: 49/140 si Z; si no, 1 si L o R digital; si no, max(L, R) si ≥ 43/140; si no, 0 (§3) | [0, 1] | no | exacta |
| `pN.controller.buttons.{A,B,X,Y,Z,L,R,D_UP}` | bool | `buttons_phys` (**físicos**) | procesados: A = A ∨ Z; el resto igual (§3) | — | no | exacta |
| `pN.nana.*` (11 campos) | — | **no está** | vacía (`exists = False`); Ice Climbers lanza `NotImplementedError` | — | no | exacta en el corpus (todo Fox) |
| `stage` | uint8 | `index.json` (`stage`, id externo 2/3/8/28/31/32) | nombre por `melee_llm/sim/state.py` L26 (SOPORTADO) → valor de `melee.Stage` (tabla INFERIDA; en el arnés, `stage_value_fn=lambda n: melee.Stage[n].value`) | id interno | no | exacta por construcción; el valor numérico, sin verificar |
| `randall.{x,y}` | f32 | **no está**; se deriva de `frame_id` | solo Yoshi's Story: `melee.randall_position(frame)` (`parse_libmelee.py` L128-132), inyectado como `randall_fn`; sin él, NaN | unidades de mundo | no (determinista dado F + D) | `frame_id` = índice local de la caché en el 100 % de los frames (§4); el valor no se compara porque libmelee no está aquí |
| `fod_platforms.{left,right}` | f32 | **no está, ni en A6** (el NPZ no guarda el evento de FoD) | 0; en el presente, las de s_F | altura | no | ambos caminos dan 0: **pérdida en Fountain of Dreams sin medir** |
| `items.item_k.exists` | bool | `projectiles.npy` `active` (4 ranuras, solo ítems de los dos jugadores) | identidad reconstruida (`CacheItemTracker`) y ranura con `ItemAssigner` | — | **no**: `next_raw` los anula (`models.py` L352-355); en el presente, política I1 | §4 |
| `items.item_k.type` | uint16 | `type` | copia | id de ítem | no | §4 |
| `items.item_k.state` | uint8 | **no está** | 0 | estado | no | §4 |
| `items.item_k.x`, `.y` | f32 | `pos_x`, `pos_y` del ítem | copia | unidades de mundo | no | §4 |

**Campos de la caché que Faynt no lee:** las cinco velocidades, `action_frame`, `hitlag_left`, `hitstun_left`, `hitstun_flag`, `stocks`, el reparto entre `trig_l` y `trig_r`, y `owner`, `vel_x`, `vel_y` de los proyectiles.

**Pérdida de información que habrá que medir (no hay correspondencia o no se predice):**

1. **Ítems** en el presente aprendido: ningún encoder los predice. Con I1 se recuperan los existentes en F; los nacidos en F+1…F+D no aparecen (§4).
2. **`items.state`**, los ítems sin dueño de los dos jugadores (tipo 210 en el corpus) y el quinto ítem en adelante: no están en la caché. Afecta a la historia leída de la caché, no al arnés, que lee los ítems de s_F de su propio `Parser`.
3. **Ranuras de ítems** desde la caché: sin `spawn_id`, la identidad se reconstruye por continuidad balística y el orden de asignación puede diferir.
4. **`fod_platforms`**: ausente incluso en A6.
5. **`randall`**: no está, pero es determinista dado el frame; no se pierde si se inyecta `melee.randall_position`.
6. **`character`, `stage`, `nana`**: constantes de la partida, por contexto; Nana no se representa.
7. **Mandos del rival** en el presente: no se predicen (son la cadena de q-seq o la persistencia de `u^opp_F`; 03 §4.2).

## 3. Mandos procesados a partir de los físicos

La caché guarda botones y gatillos físicos; Faynt lee los procesados (`parse_peppi.py` L114-117: «Use processed buttons»). Reglas medidas en el NPZ A6 de 40 partidas de train (782.780 frames), sin excepción:

- botón procesado A = A físico ∨ Z físico; B, X, Y, Z, L, R y D_UP procesados = físicos;
- gatillo lógico = 49/140 si Z; si no, 140/140 si L o R digital; si no, max(L, R) físico si ≥ 43/140; si no, 0. Las otras dos ordenaciones de las reglas fallan en 969 y 1.279 frames.

En sentido inverso, `ctrl14_from_faynt_packed` convierte el mando muestreado por Faynt (`out.controller`, lógico) a las 14 columnas de la caché para encolarlo como `u^self`: el gatillo lógico pasa a `trig_l` y `trig_r = 0`. Es aproximado (no distingue Z de un gatillo analógico de 49), pero la regla directa lo devuelve al mismo gatillo lógico salvo en ese caso.

## 4. Paridad sobre replays de train y val

`adapter_parity.py --n-train 30 --n-val 30 --stride 2 --seed 0`: 324.081 frames de train y 274.747 de val, en las dos perspectivas. Detalle y comando en [ruta_sota/anexos/T12_T07_adaptador_y_analisis.md](../../ruta_sota/anexos/T12_T07_adaptador_y_analisis.md) §3.

- **Frame → caché.** `a6_frame_to_row` coincide celda a celda con la caché en disco, con 0 diferencias; los proyectiles, también. `frame_id` es el índice local en el 100 % de los frames.
- **Frame → caché → `Game` frente a frame → `Game` directo.** Error 0 en todos los campos de jugador, en todos los mandos (botones, sticks y gatillo) y en `stage`. Ítems por ranura: 7,8 % de discrepancia en train y 3,7 % en val, por los ítems sin dueño, `state` y las ranuras sin `spawn_id` (pérdidas 2 y 3 de §2).
- **I1 frente a los ítems reales en F + D** (val):
  - el láser de Fox que sobrevive tiene error de posición 0 hasta el p99 a D = 6, 12 y 18;
  - recall de láseres 0,75, 0,56 y 0,38, limitado por los nacidos en la ventana;
  - precisión de láseres 0,84, 0,76 y 0,67 con I1, frente a 0,74, 0,55 y 0,37 con I0.

## 5. Validación con libmelee real (WSL, 2026-11-24)

Entorno: Faynt-Tournament `d2096176`, slippi-ai `5ada33e9`, `melee==0.47.6`, Python 3.12.3 y solo CPU. La prueba opcional `TestRealLibmelee.test_replay_matches_slippi_ai_parser` leyó 3.000 `GameState` consecutivos de un `.slp` local y comparó `GameState → fila → Game` contra `slippi_db.parse_libmelee.Parser`, el camino real que consume Faynt. Resultado: 0 discrepancias en las hojas de `Game`, incluidos jugadores, mandos procesados, escenario, Randall, plataformas de FoD y las 15 ranuras de ítems.

Replay exacto: SHA-1 `fff56e6acd4d3df15511a4676534e5e264d55c00`; SHA-256 `905070e316ca9017af1a0ded725b9ee6167b9a741f8cd97049dce51dc4289b7e`. La prueba recalcula y exige ambos hashes antes de leer frames. Su pertenencia se comprobó leyendo exclusivamente `D:/melee-data/cache/e1_v1_trval_items/index.json`: entrada única con `split: val`, `stage: 8`, `n: 12205`; el índice declara `splits: [train, val]` y `contains_test: false`. No se consultó el índice de test ni la reserva.

La inspección de las clases reales demostró un defecto: `Projectile` expone `expiration_frames`, no `frame`. Antes de la corrección los 3.695 proyectiles observados tenían `ItemObs.timer = NaN`; ahora conservan el temporizador. Lo fija `test_projectile_expiration_frames_becomes_item_timer`, que instancia `melee.Projectile` real.

Prueba reproducible (copiar primero el replay a ext4 evita la lentitud de leerlo frame a frame desde NTFS):

```sh
F=/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament
L=/home/alvaro/projects/ai/melee-llm
cp /ruta/al/replay.slp /tmp/t12-live.slp
PYTHONPATH="$L/vendor/slippi-ai" T12_SLP=/tmp/t12-live.slp T12_MAX_FRAMES=3000 \
  "$F/.venv/bin/python" -X utf8 -m unittest \
  pilot.e1.tests.test_adapter_faynt.TestRealLibmelee.test_replay_matches_slippi_ai_parser -v
```

Quedan como pérdidas deliberadas del camino a la caché (no incompatibilidades de atributos): `percent` entero, `hurtbox` 1 frente a 2 indistinguibles, `hitstun_flag` aproximado y el reparto físico L/R de gatillos, porque libmelee entrega el gatillo lógico repetido en `l_shoulder` y `r_shoulder`. La equivalencia con peppi de los ítems sin dueño no se midió en este replay concreto.
