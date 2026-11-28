"""T-12 · Adaptador entre la caché propia (A6/E1) y el `Game` que Faynt convierte en tensores.

Funciones puras (solo numpy) en los dos sentidos:

- frame real -> fila de caché: `a6_frame_to_row` (frame A6 parseado con peppi por pilot/e0, idéntico a
  `export_cache.convert` + `e1common.raw_rows`) y `gamestate_to_row` (libmelee `GameState`, por duck typing;
  validado con libmelee 0.47.6 y un replay real en WSL).
- fila de caché (real o predicha) -> `Game`: `game_from_row` y, para el presente predicho de 03 §4.3,
  `present_game` (parte del `Game` de s_F y aplica `_replace`).
- camino directo de referencia (sin caché): `a6_frame_to_game`, que reproduce `slippi_db/parse_peppi.py`
  (slippi-ai 5ada33e) sobre los campos del NPZ A6. Es el término de comparación de la prueba de paridad.
- ítems: `ItemAssigner` (copia del algoritmo de `slippi_db/parsing_utils.py` L60-86), políticas I0 e I1
  (03 §4.3) y conversión a las 15 ranuras de Faynt.

No importa código de Faynt ni de slippi-ai. Las clases de abajo son espejos con los MISMOS nombres y el mismo orden
de campos que `slippi_ai/types.py` (L37-135); `to_slippi(game, types_module)` construye las clases reales en el
arnés. Punto de sustitución (03 §2.2 y 04 §6.3):

- granja: `train/farm/faynt.py` L244-247 (`game = self.parsers[i](states[lane])` y `_replace` de `own`); el `Game`
  que se guarda en `self.last_read[i]` (L247) es el que se sustituye por `to_slippi(present_game(...), slippi_ai.types)`.
- bot en vivo: `melee_llm/bots/bot_faynt.py` L109-112 (`game = self.parser.get_game(gs)` y `_replace`), antes de
  `self._tensors(game)` (L112).

Convenciones:
- Fila de caché = disposición `e1common.raw_rows`: [2, NC] con NC = 33 (12 continuos, acción, facing, airborne,
  jumps_left, stocks, hurtbox, 14 de mando, hitstun_flag). Columna 0 = p0 de Faynt (yo), columna 1 = p1 (rival):
  es la perspectiva de `data.persp` y la de `FayntBrain.reader` (`Parser(ports=(port, 3 - port))`, faynt.py L232-235).
- Mandos de la caché: 8 bits FÍSICOS (orden A B X Y Z L R D_UP), sticks procesados en la rejilla entera -80..80 y
  gatillos FÍSICOS 0..140. Faynt lee mandos PROCESADOS (`parse_peppi.py` L109-118): botones procesados y gatillo
  lógico. Las reglas `processed_*` se comprobaron sobre 782.780 frames de train (ver ADAPTER.md §3).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import sys
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402  (solo constantes de disposición de la fila)

# ---------------------------------------------------------------- espejos de slippi_ai/types.py (mismo orden)
FAYNT_BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")       # bot_faynt.py L23; types.Buttons L37-45
MAX_ITEMS = 15                                                    # types.py L94
ITEM_FIELDS_FAYNT = ("exists", "type", "state", "x", "y")         # bot_faynt.py L99-100


class Buttons(NamedTuple):
    A: np.bool_
    B: np.bool_
    X: np.bool_
    Y: np.bool_
    Z: np.bool_
    L: np.bool_
    R: np.bool_
    D_UP: np.bool_


class Stick(NamedTuple):
    x: np.float32
    y: np.float32


class Controller(NamedTuple):
    main_stick: Stick
    c_stick: Stick
    shoulder: np.float32
    buttons: Buttons


class Nana(NamedTuple):
    exists: np.bool_
    percent: np.uint16
    facing: np.bool_
    x: np.float32
    y: np.float32
    action: np.uint16
    invulnerable: np.bool_
    character: np.uint8
    jumps_left: np.uint8
    shield_strength: np.float32
    on_ground: np.bool_


class Player(NamedTuple):
    percent: np.uint16
    facing: np.bool_
    x: np.float32
    y: np.float32
    action: np.uint16
    invulnerable: np.bool_
    character: np.uint8
    jumps_left: np.uint8
    shield_strength: np.float32
    on_ground: np.bool_
    controller: Controller
    nana: Nana


class Randall(NamedTuple):
    x: np.float32
    y: np.float32


class FoDPlatforms(NamedTuple):
    left: np.float32
    right: np.float32


class Item(NamedTuple):
    exists: np.bool_
    type: np.uint16
    state: np.uint8
    x: np.float32
    y: np.float32


Items = NamedTuple("Items", [(f"item_{i}", Item) for i in range(MAX_ITEMS)])


class Game(NamedTuple):
    p0: Player
    p1: Player
    stage: np.uint8
    randall: Randall
    fod_platforms: FoDPlatforms
    items: Items


EMPTY_NANA = Nana(np.bool_(False), np.uint16(0), np.bool_(False), np.float32(0), np.float32(0), np.uint16(0),
                  np.bool_(False), np.uint8(0), np.uint8(0), np.float32(0), np.bool_(False))
EMPTY_ITEM = Item(np.bool_(False), np.uint16(0), np.uint8(0), np.float32(0), np.float32(0))
EMPTY_ITEMS = Items(*([EMPTY_ITEM] * MAX_ITEMS))
MIRROR_CLASSES = (Buttons, Stick, Controller, Nana, Player, Randall, FoDPlatforms, Item, Items, Game)


def to_slippi(x, types_module):
    """Espejo -> clases reales de `slippi_ai.types` por nombre de clase (duck typing; no importa slippi_ai aquí).

    En el arnés: `import slippi_ai.types as T; game = to_slippi(present_game(...), T)`."""
    if isinstance(x, MIRROR_CLASSES):
        cls = getattr(types_module, type(x).__name__)
        return cls(*[to_slippi(v, types_module) for v in x])
    return x


def flatten(x, prefix="") -> dict:
    """Game espejo (o real) -> {ruta: valor hoja}, p. ej. 'p0.controller.buttons.A'."""
    if hasattr(x, "_fields"):
        out = {}
        for k, v in zip(x._fields, x):
            out.update(flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: x}


def leaf_values(x, out=None) -> list:
    """Hojas en el orden de `flatten(x)` (sin las rutas; rápido para comparar muchos frames)."""
    out = [] if out is None else out
    for v in x:
        if isinstance(v, tuple):
            leaf_values(v, out)
        else:
            out.append(v)
    return out


# ---------------------------------------------------------------- escenario y personaje
# Ids externos (cabecera Slippi / caché: E.STAGES) -> nombre de `melee.Stage`. La correspondencia nombre->id
# externo es la de melee-llm `melee_llm/sim/state.py` L26 (SOPORTADO). El valor numérico interno que guarda Faynt
# (`np.uint8(game.stage.value)`, parse_libmelee.py L154) es el de `melee.enums.Stage`; la tabla de respaldo de abajo
# se verificó con libmelee 0.47.6. En el arnés se prefiere `stage_value=lambda name: melee.Stage[name].value`.
STAGE_NAME_BY_EXTERNAL = {2: "FOUNTAIN_OF_DREAMS", 3: "POKEMON_STADIUM", 8: "YOSHIS_STORY", 28: "DREAMLAND",
                          31: "BATTLEFIELD", 32: "FINAL_DESTINATION"}
STAGE_VALUE_INFERRED = {"FINAL_DESTINATION": 0x19, "BATTLEFIELD": 0x18, "POKEMON_STADIUM": 0x12,
                        "DREAMLAND": 0x1A, "FOUNTAIN_OF_DREAMS": 0x08, "YOSHIS_STORY": 0x06}
ICE_CLIMBERS_INTERNAL = (0x0E, 0x0F)   # Popo / Nana (id interno); su Nana no se representa en la caché


def stage_value(stage_external: int, stage_value_fn: Optional[Callable[[str], int]] = None) -> np.uint8:
    name = STAGE_NAME_BY_EXTERNAL[int(stage_external)]
    return np.uint8((stage_value_fn or STAGE_VALUE_INFERRED.__getitem__)(name))


def randall_of(stage_external: int, frame_id: int, randall_fn=None) -> Randall:
    """parse_libmelee.py L128-132: solo en Yoshi's Story; `randall_fn` = `melee.randall_position` en el arnés.

    Sin `randall_fn` (libmelee no está aquí) devuelve NaN en Yoshi's Story para que nadie lo tome por real."""
    if STAGE_NAME_BY_EXTERNAL[int(stage_external)] != "YOSHIS_STORY":
        return Randall(np.float32(0.0), np.float32(0.0))
    if randall_fn is None:
        return Randall(np.float32(np.nan), np.float32(np.nan))
    y, x_left, x_right = randall_fn(int(frame_id))
    return Randall(np.float32((x_left + x_right) / 2), np.float32(y))


# ---------------------------------------------------------------- mandos
TRIG_DEADZONE = 43        # gatillo lógico = 0 por debajo de 43/140 (comprobado en datos, ADAPTER.md §3)
TRIG_Z = 49               # Z fuerza el gatillo lógico a 49/140 (escudo ligero de Z)
_BIT = {n: i for i, n in enumerate(FAYNT_BUTTONS)}  # mismo orden que common.BUTTON_NAMES


def processed_buttons(bits8) -> np.ndarray:
    """Bits físicos [.., 8] -> botones procesados [.., 8]: A procesado = A | Z; el resto, igual."""
    b = np.asarray(bits8).astype(bool).copy()
    b[..., _BIT["A"]] |= b[..., _BIT["Z"]]
    return b


def processed_trigger(trig_l, trig_r, bits8) -> np.ndarray:
    """Gatillos físicos 0..140 y bits físicos -> gatillo lógico [0, 1] (Pre 0x29, lo que lee `shoulder`)."""
    b = np.asarray(bits8).astype(bool)
    mx = np.maximum(np.asarray(trig_l, np.float64), np.asarray(trig_r, np.float64))
    analog = np.where(mx >= TRIG_DEADZONE, mx, 0.0)
    v = np.where(b[..., _BIT["Z"]], TRIG_Z, np.where(b[..., _BIT["L"]] | b[..., _BIT["R"]], 140.0, analog))
    return (v / 140.0).astype(np.float32)


def stick_libmelee(v_int) -> np.ndarray:
    """Eje procesado en la rejilla -80..80 -> convención libmelee [0, 1] (parse_peppi.py L37-38)."""
    return (np.asarray(v_int, np.float32) / np.float32(80.0) / np.float32(2.0) + np.float32(0.5)).astype(np.float32)


def controller_from_ctrl14(c) -> Controller:
    """14 columnas de mando de la caché (8 bits físicos, joy x/y, cstick x/y, trig_l, trig_r) -> Controller.

    Versión escalar (Python puro, mismo resultado que `processed_buttons`/`processed_trigger`/`stick_libmelee`;
    la prueba unitaria lo comprueba)."""
    c = [float(v) for v in (c.tolist() if hasattr(c, "tolist") else c)]
    bits = [v > 0.5 for v in c[:8]]
    bits[0] = bits[0] or bits[4]                                   # A procesado = A | Z
    mx = max(c[12], c[13])
    if bits[4]:
        trig = TRIG_Z
    elif bits[5] or bits[6]:
        trig = 140.0
    else:
        trig = mx if mx >= TRIG_DEADZONE else 0.0
    st = [np.float32(np.float32(v) / np.float32(80.0) / np.float32(2.0) + np.float32(0.5)) for v in c[8:12]]
    return Controller(main_stick=Stick(st[0], st[1]), c_stick=Stick(st[2], st[3]),
                      shoulder=np.float32(np.float32(trig) / np.float32(140.0)),
                      buttons=Buttons(*(np.bool_(v) for v in bits)))


def ctrl14_from_faynt_packed(packed) -> np.ndarray:
    """`out.controller.as_packed_tensor()` de Faynt (main x/y, c x/y, shoulder, A B X Y Z L R D_UP; bot_faynt.py
    L117) -> 14 columnas de caché. El mando de Faynt es LÓGICO; se guarda como físico: gatillo -> trig_l (trig_r = 0)
    y botones tal cual. Es la inversa aproximada para encolar `u^self` en el formato del predictor."""
    p = np.asarray(packed, np.float64)
    out = np.zeros(E.N_CTRL, np.float32)
    out[:8] = p[5:13] > 0.5
    for j in range(4):
        out[8 + j] = np.clip(np.round((p[j] - 0.5) * 2 * 80), -80, 80)
    out[12] = np.clip(np.round(p[4] * 140), 0, 140)
    return out


# ---------------------------------------------------------------- fila de caché -> Player / Game
def _u16_percent(v) -> np.uint16:
    v = float(v)
    if not math.isfinite(v):
        v = 0.0
    return np.uint16(min(max(math.trunc(v), 0), 999))     # parse_peppi: percent.astype(uint16) = truncar


def player_from_row(r, character: int, controller: Optional[Controller] = None) -> Player:
    """Fila de un jugador [NC] (real o predicha) -> Player. Discretos redondeados y acotados; Nana vacía."""
    if int(character) in ICE_CLIMBERS_INTERNAL:
        raise NotImplementedError("Ice Climbers: la caché no tiene a Nana; el adaptador no la representa")
    r = r.tolist() if hasattr(r, "tolist") else list(r)
    shield = r[_CI["shield"]]
    return Player(
        percent=_u16_percent(r[_CI["percent"]]),
        facing=np.bool_(r[E.I_FAC] > 0),                               # parse_peppi: direction > 0
        x=np.float32(r[_CI["pos_x"]]),
        y=np.float32(r[_CI["pos_y"]]),
        action=np.uint16(_iclip(r[E.I_ACT], 0, 65535)),
        invulnerable=np.bool_(_iclip(r[E.I_HRT], 0, 255) != 0),       # parse_peppi: hurtbox_state != 0
        character=np.uint8(character),
        jumps_left=np.uint8(_iclip(r[E.I_JMP], 0, 255)),
        shield_strength=np.float32(min(max(shield, 0.0), 60.0) if math.isfinite(shield) else 0.0),
        on_ground=np.bool_(_iclip(r[E.I_AIR], 0, 255) == 0),          # parse_peppi: not airborne
        controller=controller if controller is not None else controller_from_ctrl14(r[E.CTRL0:E.CTRL0 + E.N_CTRL]),
        nana=EMPTY_NANA)


_CI = {c: i for i, c in enumerate(E.CONT)}


def _iclip(v, lo, hi) -> int:
    """Redondeo a entero (mitad a par, como np.round) acotado; NaN -> lo."""
    v = float(v)
    return lo if not math.isfinite(v) else int(min(max(round(v), lo), hi))


def game_from_row(row, *, characters: Sequence[int], stage_external: int, frame_id: int,
                  items: Optional[Items] = None, randall_fn=None, fod=(0.0, 0.0), stage_value_fn=None,
                  controllers: Optional[Sequence[Controller]] = None) -> Game:
    """Fila de caché [2, NC] en perspectiva (0 = p0 de Faynt) -> Game espejo.

    Campos que la caché no tiene y llegan por contexto: `characters` (constante de la partida), `stage_external`
    (index.json), `frame_id` (índice local de la caché = frame_id A6 si la partida es contigua desde 0; se
    comprueba en la paridad), `items` (de una política de ítems), `fod` (plataformas de FoD, ausentes en A6)."""
    row = np.asarray(row)
    ctl = controllers or (None, None)
    return Game(p0=player_from_row(row[0], characters[0], ctl[0]),
                p1=player_from_row(row[1], characters[1], ctl[1]),
                stage=stage_value(stage_external, stage_value_fn),
                randall=randall_of(stage_external, frame_id, randall_fn),
                fod_platforms=FoDPlatforms(np.float32(fod[0]), np.float32(fod[1])),
                items=items if items is not None else EMPTY_ITEMS)


@dataclasses.dataclass
class PresentStats:
    """Contadores de 03 §4.3: tasa de acción OTHER sustituida por la de s_F (10 §1.3, consecuencia 5)."""
    n: int = 0
    other_fallback: int = 0


def present_game(sF_game: Game, pred_row, *, own_ctrl14, opp_ctrl14, items: Items, frame_id_present: int,
                 stage_external: int, action_is_other=(False, False), randall_fn=None,
                 stats: Optional[PresentStats] = None) -> Game:
    """Presente predicho s_{F+D} para Faynt (tabla de 03 §4.3), partiendo del Game parseado de s_F con `_replace`.

    - x, y, percent, shield_strength, facing, jumps_left, on_ground, invulnerable: de `pred_row` [2, NC].
    - action: predicha; si la cabeza dio OTHER (`action_is_other[p]`), la de s_F (y se cuenta en `stats`).
    - p0.controller = u^self_{F+D} (último mando encolado, exacto); p1.controller = paso D de la cadena del rival o
      la persistencia (lo decide el brazo; aquí llega ya como 14 columnas).
    - items: los de la política (I0/I1); randall con el frame F+D; fod_platforms, stage, character y nana de s_F.
    """
    pred_row = np.asarray(pred_row)
    players = []
    for p, (old, ctrl) in enumerate(((sF_game.p0, own_ctrl14), (sF_game.p1, opp_ctrl14))):
        new = player_from_row(pred_row[p], int(old.character), controller_from_ctrl14(ctrl))
        action = old.action if action_is_other[p] else new.action
        if stats is not None:
            stats.n += 1
            stats.other_fallback += int(bool(action_is_other[p]))
        players.append(old._replace(x=new.x, y=new.y, percent=new.percent, shield_strength=new.shield_strength,
                                    facing=new.facing, jumps_left=new.jumps_left, on_ground=new.on_ground,
                                    invulnerable=new.invulnerable, action=action, controller=new.controller))
    return sF_game._replace(p0=players[0], p1=players[1], items=items,
                            randall=randall_of(stage_external, frame_id_present, randall_fn)
                            if STAGE_NAME_BY_EXTERNAL[int(stage_external)] == "YOSHIS_STORY" else sF_game.randall)


def other_mask_from_vocab(pred_action_index, vocab_actions: Sequence[int]):
    """Índice de la cabeza de acción (n_act = len(vocab)+1, el último es OTHER) -> (ids de acción, máscara OTHER).

    Para OTHER devuelve -1 en el id: el llamador usa entonces la acción de s_F (`present_game`)."""
    idx = np.asarray(pred_action_index, np.int64)
    ids = np.asarray(list(vocab_actions) + [-1], np.int64)[idx]
    return ids, ids < 0


# ---------------------------------------------------------------- frame real -> fila de caché
def a6_frame_to_row(frame: dict) -> np.ndarray:
    """Un frame A6 (dict campo -> array [2] en orden de puerto, campos del NPZ de parse_a6) -> fila [2, NC].

    Admite dimensiones iniciales ([n, 2] -> [n, 2, NC]) con el mismo código. Equivale fila a fila a
    `export_cache.convert` + `e1common.raw_rows` (se comprueba en la paridad contra la caché en disco)."""
    shape = np.shape(frame["pos_x"])
    R = np.zeros(shape + (E.NC,), np.float32)
    for i, c in enumerate(E.CONT):
        R[..., i] = np.asarray(frame[c], np.float32)
    R[..., E.I_ACT] = np.asarray(frame["action"]).astype(np.uint16)
    R[..., E.I_FAC] = np.sign(np.asarray(frame["facing"])).astype(np.int8)
    R[..., E.I_AIR] = np.asarray(frame["airborne"]).astype(np.uint8)
    R[..., E.I_JMP] = np.asarray(frame["jumps_left"]).astype(np.uint8)
    R[..., E.I_STK] = np.asarray(frame["stocks"]).astype(np.uint8)
    R[..., E.I_HRT] = np.asarray(frame["hurtbox"]).astype(np.uint8)
    bp = np.asarray(frame["buttons_phys"]).astype(np.int64)
    masks = (0x0100, 0x0200, 0x0400, 0x0800, 0x0010, 0x0040, 0x0020, 0x0008)   # common.BUTTONS (A..D_UP)
    for j, m in enumerate(masks):
        R[..., E.CTRL0 + j] = (bp & m) != 0
    for j, (src, scale) in enumerate((("joy_x", 80), ("joy_y", 80), ("cstick_x", 80), ("cstick_y", 80),
                                      ("trig_l_phys", 140), ("trig_r_phys", 140))):
        R[..., E.CTRL0 + 8 + j] = np.round(np.asarray(frame[src], np.float64) * scale)
    R[..., E.I_HS] = (np.asarray(frame["flags4"]).astype(np.int64) & 0x02) != 0
    return R


def gamestate_to_row(gs, ports: Sequence[int]) -> np.ndarray:
    """libmelee `GameState` -> fila [2, NC] en el orden `ports` (ports[0] = p0). Duck typing.

    Atributos verificados con libmelee 0.47.6 (T1 de 03 §7):
    `players[p].position.{x,y}`, `speed_air_x_self`, `speed_y_self`, `speed_x_attack`, `speed_y_attack`,
    `speed_ground_x_self`, `percent`, `shield_strength`, `action_frame`, `hitlag_left`, `hitstun_frames_left`,
    `action.value`, `facing` (bool), `on_ground`, `jumps_left`, `stock`, `invulnerable`, y
    `controller_state.{button, main_stick, c_stick, l_shoulder, r_shoulder}`.
    Pérdidas conocidas frente a A6: `percent` entero en libmelee; `hurtbox` 1 frente a 2 indistinguibles
    (se escribe 1 si `invulnerable`); `hitstun_flag` = hitstun_frames_left > 0; gatillos físicos sustituidos por
    `l_shoulder`/`r_shoulder` de libmelee (si son lógicos, la regla de gatillo deja de ser exacta).
    """
    R = np.zeros((2, E.NC), np.float32)
    ci = {c: i for i, c in enumerate(E.CONT)}
    for k, port in enumerate(ports):
        p = gs.players[port]
        vals = dict(pos_x=p.position.x, pos_y=p.position.y, vel_air_x_self=p.speed_air_x_self,
                    vel_y_self=p.speed_y_self, vel_x_attack=p.speed_x_attack, vel_y_attack=p.speed_y_attack,
                    vel_ground_x_self=p.speed_ground_x_self, percent=p.percent, shield=p.shield_strength,
                    action_frame=p.action_frame, hitlag_left=p.hitlag_left, hitstun_left=p.hitstun_frames_left)
        for c, v in vals.items():
            R[k, ci[c]] = float(v)
        R[k, E.I_ACT] = int(p.action.value)
        R[k, E.I_FAC] = 1 if p.facing else -1
        R[k, E.I_AIR] = 0 if p.on_ground else 1
        R[k, E.I_JMP] = int(p.jumps_left)
        R[k, E.I_STK] = int(p.stock)
        R[k, E.I_HRT] = 1 if p.invulnerable else 0
        cs = p.controller_state
        for j, name in enumerate(FAYNT_BUTTONS):
            R[k, E.CTRL0 + j] = bool(_button(cs, name))
        for j, v in enumerate((cs.main_stick[0], cs.main_stick[1], cs.c_stick[0], cs.c_stick[1])):
            R[k, E.CTRL0 + 8 + j] = np.clip(np.round((float(v) - 0.5) * 2 * 80), -80, 80)
        R[k, E.CTRL0 + 12] = np.clip(np.round(float(cs.l_shoulder) * 140), 0, 140)
        R[k, E.CTRL0 + 13] = np.clip(np.round(float(cs.r_shoulder) * 140), 0, 140)
        R[k, E.I_HS] = float(p.hitstun_frames_left) > 0
    return R


def _button(cs, name):
    """`cs.button` de libmelee es un dict {melee.Button: bool}; se busca por nombre ('BUTTON_A') sin importar melee."""
    for k, v in cs.button.items():
        if getattr(k, "name", str(k)) in (f"BUTTON_{name}", name):
            return v
    return False


# ---------------------------------------------------------------- camino directo de referencia (parse_peppi)
_A6_GAME_KEYS = ("buttons", "joy_x", "joy_y", "cstick_x", "cstick_y", "trigger", "percent", "facing", "pos_x",
                 "pos_y", "action", "hurtbox", "character", "jumps_left", "shield", "airborne")


def a6_frame_to_game(frame: dict, *, stage_external: int, items: Optional[Items] = None, perspective=(0, 1),
                     randall_fn=None, stage_value_fn=None) -> Game:
    """Frame A6 -> Game con la semántica de `slippi_db/parse_peppi.py` L46-119 (camino peppi de slippi-ai).

    Usa los campos PROCESADOS del NPZ (`buttons`, `trigger`, joystick y C-stick procesados) y `character`; no pasa
    por la caché. `perspective` = (columna de p0, columna de p1)."""
    players = []
    for col in perspective:
        f = {k: frame[k][col] for k in _A6_GAME_KEYS}
        b = int(f["buttons"])
        btn = Buttons(*(np.bool_(b & m) for m in (0x0100, 0x0200, 0x0400, 0x0800, 0x0010, 0x0040, 0x0020, 0x0008)))
        half = np.float32(2.0)
        ctl = Controller(main_stick=Stick(np.float32(f["joy_x"]) / half + np.float32(0.5),
                                          np.float32(f["joy_y"]) / half + np.float32(0.5)),
                         c_stick=Stick(np.float32(f["cstick_x"]) / half + np.float32(0.5),
                                       np.float32(f["cstick_y"]) / half + np.float32(0.5)),
                         shoulder=np.float32(f["trigger"]), buttons=btn)
        players.append(Player(percent=np.float32(f["percent"]).astype(np.uint16), facing=np.bool_(f["facing"] > 0),
                              x=np.float32(f["pos_x"]), y=np.float32(f["pos_y"]), action=np.uint16(f["action"]),
                              invulnerable=np.bool_(f["hurtbox"] != 0), character=np.uint8(f["character"]),
                              jumps_left=np.uint8(f["jumps_left"]), shield_strength=np.float32(f["shield"]),
                              on_ground=np.bool_(not f["airborne"]), controller=ctl, nana=EMPTY_NANA))
    return Game(p0=players[0], p1=players[1], stage=stage_value(stage_external, stage_value_fn),
                randall=randall_of(stage_external, int(frame["frame_id"]), randall_fn),
                fod_platforms=FoDPlatforms(np.float32(0), np.float32(0)),   # A6 no guarda el evento de FoD
                items=items if items is not None else EMPTY_ITEMS)


# ---------------------------------------------------------------- ítems
@dataclasses.dataclass(frozen=True)
class ItemObs:
    """Un ítem observado. `owner` en ranura de perspectiva (0 = yo, 1 = rival, -1 = sin dueño de los dos)."""
    spawn_id: int
    owner: int
    type: int
    state: int
    x: float
    y: float
    vx: Optional[float] = None
    vy: Optional[float] = None
    timer: Optional[float] = None


# Third-party notice, scoped only to ItemAssigner.__init__ and ItemAssigner.assign:
# derived from slippi_db/parsing_utils.py lines 60-86 at the fixed revision
# https://github.com/vladfi1/slippi-ai/blob/5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b/slippi_db/parsing_utils.py#L60-L86
# License text: https://github.com/vladfi1/slippi-ai/blob/5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b/LICENSE
# LICENSE SHA-256: a632127717250e9d7d32a7451f8fecb668da1003e333850a4808bcce38348112
# ItemAssigner.clone is a local addition outside that scope. This notice does
# not select or imply a license for the rest of this repository.
ITEM_ASSIGNER_UPSTREAM_NOTICE = """MIT License

Copyright (c) 2020 Vlad Firoiu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


class ItemAssigner:
    """Algoritmo derivado de `slippi_db/parsing_utils.py` L60-86 (ranuras estables por spawn_id)."""

    def __init__(self, num_slots: int = MAX_ITEMS):
        self.item_assignments: dict = {}
        self.free_slots = list(range(num_slots))
        self.free_slots.reverse()

    def clone(self) -> "ItemAssigner":
        """Copia barata (equivale a copy.deepcopy: claves y ranuras son enteros)."""
        c = ItemAssigner.__new__(ItemAssigner)
        c.item_assignments, c.free_slots = dict(self.item_assignments), list(self.free_slots)
        return c

    def assign(self, item_ids) -> list:
        ids_set = set(item_ids)
        for item_id in list(self.item_assignments):
            if item_id not in ids_set:
                self.free_slots.append(self.item_assignments.pop(item_id))
        slots = []
        for item_id in item_ids:
            if item_id not in self.item_assignments:
                slot = self.free_slots.pop()
                self.item_assignments[item_id] = slot
                slots.append(slot)
            else:
                slots.append(self.item_assignments[item_id])
        return slots


def items_to_faynt(items: Sequence[ItemObs], assigner: ItemAssigner) -> tuple:
    """Lista de ítems -> (Items de 15 ranuras, {spawn_id: ranura}). MUTA `assigner` (como `Parser.get_game`).

    Para un presente especulativo se pasa `copy.deepcopy(assigner)` (03 §2: nunca el del flujo principal)."""
    slots = assigner.assign([it.spawn_id for it in items])
    d, where = {}, {}
    for slot, it in zip(slots, items):
        d[f"item_{slot}"] = Item(np.bool_(True), np.uint16(it.type), np.uint8(it.state), np.float32(it.x),
                                 np.float32(it.y))
        where[it.spawn_id] = slot
    return EMPTY_ITEMS._replace(**d), where


def items_I0(items_F: Sequence[ItemObs], D: int) -> list:
    """I0 (03 §4.3): ítems de s_F congelados D frames."""
    return list(items_F)


def items_I1(items_prev: Sequence[ItemObs], items_F: Sequence[ItemObs], D: int, *, velocity="two_positions",
             expire=True) -> list:
    """I1, persistencia balística (03 §4.3, variante primaria).

    - Cada ítem de s_F conserva su spawn_id (y por tanto su ranura) y avanza D frames a velocidad constante.
    - Velocidad: `two_positions` (la de 03: diferencia de sus dos últimas posiciones, s_{F-1} y s_F); si el ítem
      nace en F se usa la velocidad informada (`vx`, `vy`) si existe y, si no, 0. `reported` usa siempre `vx, vy`.
    - Caducidad (`expire`): si el temporizador (`timer`, frames hasta expirar, Item 0x1E) bajó entre F-1 y F, el
      ítem desaparece cuando timer_F + D·Δtimer < 1 (en los datos, un láser se ve por última vez con timer = 1).
      Sin dos lecturas del temporizador no se caduca. No se crean ítems nuevos ni se eliminan los que chocan.
    """
    prev = {it.spawn_id: it for it in items_prev}
    out = []
    for it in items_F:
        p = prev.get(it.spawn_id)
        if velocity == "two_positions" and p is not None:
            vx, vy = it.x - p.x, it.y - p.y
        elif it.vx is not None and it.vy is not None:
            vx, vy = it.vx, it.vy
        else:
            vx = vy = 0.0
        if expire and it.timer is not None and p is not None and p.timer is not None:
            dt = it.timer - p.timer
            if dt < 0 and it.timer + D * dt < 1:
                continue
        out.append(dataclasses.replace(it, x=it.x + D * vx, y=it.y + D * vy))
    return out


ITEM_POLICIES = {"I0": lambda prev, cur, D: items_I0(cur, D), "I1": items_I1,
                 "I1_sin_caducidad": lambda prev, cur, D: items_I1(prev, cur, D, expire=False)}


def present_items(policy: str, items_prev, items_F, D: int, assigner_after_F: ItemAssigner) -> Items:
    """Ítems del presente para Faynt: política sobre la historia y ranuras con una COPIA del asignador de s_F."""
    return items_to_faynt(ITEM_POLICIES[policy](items_prev, items_F, D), copy.deepcopy(assigner_after_F))[0]


def a6_items_by_row(z, perspective=(0, 1)) -> list:
    """NPZ A6 -> lista por fila (índice en frame_id) de [ItemObs] en el orden del flujo (el que ve el Parser).

    Owner físico 0..3 -> ranura de perspectiva con `meta_json.ports` (como build_cache.extract_projectiles)."""
    import json
    n = len(z["frame_id"])
    out = [[] for _ in range(n)]
    if "item_row" not in z:
        return out
    ports = json.loads(str(z["meta_json"])).get("ports", [0, 1])
    phys_to_slot = {ports[perspective[0]]: 0, ports[perspective[1]]: 1}
    cols = {k: np.asarray(z[k]) for k in ("item_row", "item_owner", "item_type", "item_state", "item_pos_x",
                                          "item_pos_y", "item_vel_x", "item_vel_y", "item_timer", "item_spawn_id")}
    for j in range(len(cols["item_row"])):
        out[int(cols["item_row"][j])].append(ItemObs(
            spawn_id=int(cols["item_spawn_id"][j]), owner=phys_to_slot.get(int(cols["item_owner"][j]), -1),
            type=int(cols["item_type"][j]), state=int(cols["item_state"][j]), x=float(cols["item_pos_x"][j]),
            y=float(cols["item_pos_y"][j]), vx=float(cols["item_vel_x"][j]), vy=float(cols["item_vel_y"][j]),
            timer=float(cols["item_timer"][j])))
    return out


def gamestate_items(gs, ports: Sequence[int]) -> list:
    """libmelee `gs.projectiles` -> [ItemObs].

    Contrato verificado con libmelee 0.47.6: `spawn_id`, `owner` (puerto 1-4), `type.value`, `subtype`,
    `position.{x,y}`, `speed.{x,y}` y `expiration_frames` como temporizador.
    """
    slot = {ports[0]: 0, ports[1]: 1}
    out = []
    for p in gs.projectiles:
        out.append(ItemObs(spawn_id=int(p.spawn_id), owner=slot.get(int(p.owner), -1), type=int(p.type.value),
                           state=int(p.subtype), x=float(p.position.x), y=float(p.position.y),
                           vx=float(p.speed.x), vy=float(p.speed.y), timer=float(p.expiration_frames)))
    return out


class CacheItemTracker:
    """Ítems de la caché (`projectiles.npy`, [4, 7]: active, owner, type, x, y, vx, vy) -> [ItemObs] con
    identidades SINTÉTICAS. La caché no guarda spawn_id ni estado: la identidad se reconstruye emparejando cada
    ítem con uno del frame anterior del mismo tipo y dueño tal que x_{t-1} + v ≈ x_t (con v de t-1 o de t). Es la
    pérdida de información que mide la paridad (ranuras, `state` = 0, ítems sin dueño y > 4 ítems)."""

    def __init__(self, tol: float = 1e-2, flip_owner: bool = False):
        # flip_owner: la caché guarda el dueño en orden de puerto; con la perspectiva del puerto alto se invierte.
        self.tol, self.prev, self.next_id, self.flip = tol, [], 1, flip_owner

    def step(self, proj) -> list:
        proj = np.asarray(proj, np.float64)
        cur, used = [], set()
        for k in range(len(proj)):
            if proj[k, 0] < 0.5:
                continue
            owner, typ, x, y, vx, vy = int(proj[k, 1]), int(proj[k, 2]), *proj[k, 3:7]
            owner = 1 - owner if self.flip else owner
            sid = None
            for j, p in enumerate(self.prev):
                if j in used or p.owner != owner or p.type != typ:
                    continue
                for ux, uy in ((p.vx, p.vy), (vx, vy)):
                    if abs(p.x + ux - x) <= self.tol and abs(p.y + uy - y) <= self.tol:
                        sid = p.spawn_id
                        break
                if sid is not None:
                    used.add(j)
                    break
            if sid is None:
                sid, self.next_id = self.next_id, self.next_id + 1
            cur.append(ItemObs(spawn_id=sid, owner=owner, type=typ, state=0, x=x, y=y, vx=vx, vy=vy))
        self.prev = cur
        return cur
