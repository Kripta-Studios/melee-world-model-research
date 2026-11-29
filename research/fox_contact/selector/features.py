"""Feature ABI shared by the v2 trainer and the live raw-Slippi adapter.

The feature extractor intentionally uses only information available at the
decision frame.  In particular it never consumes the branch-reactive rival
commands stored after the first candidate frame in the v2 archive.
"""
from __future__ import annotations

import numpy as np

OFFSETS = (-1, -2, -4, -8, -16)
BUTTON_MASKS = (0x0010, 0x0020, 0x0040, 0x0100, 0x0200, 0x0400)
PAD_FIELDS = ("buttons", "main_x", "main_y", "c_x", "c_y", "l", "r")
FEATURE_VERSION = "contact-causal-v2"


def _safe(x: float) -> float:
    return float(np.nan_to_num(float(x), nan=0.0, posinf=0.0, neginf=0.0))


def _v2_player(p) -> list[float]:
    inv = int(p["hurtbox_state"])
    return [_safe(p["pos_x"]), _safe(p["pos_y"]),
            _safe(p["speed_air_x_self"]), _safe(p["speed_ground_x_self"]),
            _safe(p["speed_y_self"]), _safe(p["speed_x_attack"]),
            _safe(p["speed_y_attack"]), _safe(p["percent"]),
            _safe(p["shield_hp"]), min(_safe(p["action_frame"]), 200.0),
            _safe(p["hitstun"]), _safe(p["hitlag"]), _safe(p["stocks"]),
            _safe(p["jumps_left"]), 1.0 if int(p["facing"]) else -1.0,
            1.0 - _safe(p["on_ground"]),
            float(inv == 0), float(inv == 1), float(inv >= 2),
            float(min(int(p["action_id"]), 511))]


def _raw_player(p) -> list[float]:
    inv = int(p["invuln"])
    return [_safe(p["pos"][0]), _safe(p["pos"][1]),
            *[_safe(x) for x in p["vel"]], _safe(p["percent"]),
            _safe(p["shield"]), min(_safe(p["state_age"]), 200.0),
            _safe(p["hitstun"]), _safe(p["hitlag"]), _safe(p["stocks"]),
            _safe(p["jumps"]), _safe(p["facing"]), _safe(p["airborne"]),
            float(inv == 0), float(inv == 1), float(inv >= 2),
            float(min(int(p["action"]), 511))]


def _v2_pad(p) -> list[float]:
    b = int(p["buttons"])
    return [_safe(p["main_x"]) / 80, _safe(p["main_y"]) / 80,
            _safe(p["c_x"]) / 80, _safe(p["c_y"]) / 80,
            _safe(p["l"]) / 140, _safe(p["r"]) / 140,
            *[float(bool(b & q)) for q in BUTTON_MASKS]]


def _raw_pad(p) -> list[float]:
    b = int(p["buttons"])
    return [_safe(p["stick"][0]) / 80, _safe(p["stick"][1]) / 80,
            _safe(p["cstick"][0]) / 80, _safe(p["cstick"][1]) / 80,
            _safe(p["trigger"][0]) / 140, _safe(p["trigger"][1]) / 140,
            *[float(bool(b & q)) for q in BUTTON_MASKS]]


def _state_features(players, pads, stage: int, kind: str) -> list[float]:
    pf = _v2_player if kind == "v2" else _raw_player
    cf = _v2_pad if kind == "v2" else _raw_pad
    out: list[float] = []
    n = len(players)
    if n < 1:
        raise ValueError("at least one history frame is required")
    for off in OFFSETS:
        i = max(0, n + off)
        a, b = pf(players[i][0]), pf(players[i][1])
        out.extend(a); out.extend(b)
        # Explicit relative geometry and damage makes the small-data model less
        # dependent on discovering subtraction with axis-aligned trees.
        out.extend((b[0] - a[0], b[1] - a[1], abs(b[0] - a[0]),
                    b[7] - a[7], b[8] - a[8], b[10] - a[10]))
    for side in (0, 1):
        now, old = pf(players[-1][side]), pf(players[max(0, n - 4)][side])
        out.extend(now[i] - old[i] for i in (0, 1, 7, 9))
        for off in (-1, -2):
            out.extend(cf(pads[max(0, n + off)][side]))
    out.extend((float(stage == 31), float(stage == 32)))
    return out


def _candidate_features(own_seq, rival_root, logp: float, kind: str) -> list[float]:
    cf = _v2_pad if kind == "v2" else _raw_pad
    out: list[float] = []
    # Rival input is deliberately persisted from the decision frame. The v2
    # branch's later reactive rival commands are counterfactual future data.
    rival = cf(rival_root)
    for own in own_seq:
        out.extend(cf(own)); out.extend(rival)
    b = int(own_seq[0]["buttons"])
    out.extend(float(bool(b & q)) for q in BUTTON_MASKS)
    out.append(_safe(logp))
    return out


def v2_feature(history_slots, history_actions, candidate_plan, stage: int,
               logp: float) -> np.ndarray:
    players = [[history_slots[t, 0], history_slots[t, 1]]
               for t in range(len(history_slots))]
    pads = [[history_actions[t, 0], history_actions[t, 1]]
            for t in range(len(history_actions))]
    state = _state_features(players, pads, int(stage), "v2")
    own = [candidate_plan[t, 0] for t in range(4)]
    return np.asarray(state + _candidate_features(own, history_actions[-1, 1], logp, "v2"),
                      dtype=np.float32)


def _v2_players_array(p):
    """Vectorised exact equivalent of `_v2_player` for verifier/training batches."""
    inv=p["hurtbox_state"].astype(np.int16)
    values=[p["pos_x"],p["pos_y"],p["speed_air_x_self"],p["speed_ground_x_self"],p["speed_y_self"],
            p["speed_x_attack"],p["speed_y_attack"],p["percent"],p["shield_hp"],
            np.minimum(p["action_frame"],200),p["hitstun"],p["hitlag"],p["stocks"],p["jumps_left"],
            np.where(p["facing"]!=0,1.,-1.),1-p["on_ground"],inv==0,inv==1,inv>=2,
            np.minimum(p["action_id"],511)]
    return np.nan_to_num(np.stack(values,-1).astype(np.float32),nan=0.,posinf=0.,neginf=0.)


def _v2_pads_array(p):
    b=p["buttons"].astype(np.uint16)
    values=[p["main_x"]/np.float32(80),p["main_y"]/np.float32(80),p["c_x"]/np.float32(80),p["c_y"]/np.float32(80),
            p["l"]/np.float32(140),p["r"]/np.float32(140),*[((b&q)!=0) for q in BUTTON_MASKS]]
    return np.nan_to_num(np.stack(values,-1).astype(np.float32),nan=0.,posinf=0.,neginf=0.)


def v2_feature_matrix(history_slots,history_actions,candidate_plans,stages,logp):
    """All roots × candidates in the same row order as repeated `v2_feature`."""
    n,c=candidate_plans.shape[:2];chunks=[]
    for off in OFFSETS:
        i=max(0,history_slots.shape[1]+off);p=_v2_players_array(history_slots[:,i])
        chunks.extend((p[:,0],p[:,1],np.stack((p[:,1,0]-p[:,0,0],p[:,1,1]-p[:,0,1],
                       np.abs(p[:,1,0]-p[:,0,0]),p[:,1,7]-p[:,0,7],p[:,1,8]-p[:,0,8],p[:,1,10]-p[:,0,10]),-1)))
    now=_v2_players_array(history_slots[:,-1]);old=_v2_players_array(history_slots[:,max(0,history_slots.shape[1]-4)])
    pads=_v2_pads_array(history_actions)
    for side in (0,1):
        chunks.extend(((now[:,side]-old[:,side])[:,(0,1,7,9)],pads[:,-1,side],pads[:,-2,side]))
    chunks.append(np.stack((np.asarray(stages)==31,np.asarray(stages)==32),-1).astype(np.float32))
    state=np.concatenate(chunks,-1)
    own=_v2_pads_array(candidate_plans[...,0]);rival=pads[:,-1,1][:,None,None,:]
    rival=np.broadcast_to(rival,(n,c,4,rival.shape[-1]))
    sequence=np.stack((own,rival),-2).reshape(n,c,-1)
    b=candidate_plans[:,:,0,0]["buttons"].astype(np.uint16)
    bits=np.stack([((b&q)!=0) for q in BUTTON_MASKS],-1).astype(np.float32)
    action=np.concatenate((sequence,bits,np.asarray(logp,dtype=np.float32)[...,None]),-1)
    return np.concatenate((np.repeat(state[:,None,:],c,axis=1),action),-1).reshape(n*c,-1).astype(np.float32)


def live_feature(history, candidate_seq, stage: int, logp: float) -> np.ndarray:
    players = [[f["me"], f["opp"]] for f in history]
    pads = [[f["me_pad"], f["opp_pad"]] for f in history]
    state = _state_features(players, pads, int(stage), "raw")
    return np.asarray(state + _candidate_features(candidate_seq, history[-1]["opp_pad"], logp, "raw"),
                      dtype=np.float32)


def raw_pad_dtype() -> np.dtype:
    return np.dtype([("buttons", "<u2"), ("stick", "i1", 2),
                     ("cstick", "i1", 2), ("trigger", "u1", 2)])


def choice_to_raw(choice: dict[str, int], centers: np.ndarray) -> np.void:
    """Decode the four meleebot heads to the exact RawFrames pad ABI."""
    from meleebot import features as fe
    out = np.zeros((), dtype=raw_pad_dtype())
    out["stick"] = np.rint(centers[int(choice["stick"])]).astype(np.int8)
    c = int(choice["cstick"])
    out["cstick"] = (0, 0) if c == 0 else np.rint(fe.CSTICK_DIRS[c - 1] * 80).astype(np.int8)
    bits = int(choice["buttons"]); physical = 0
    for i, b in enumerate((0x0100, 0x0200, 0x0010, 0x0400, 0x0040)):
        if bits >> i & 1: physical |= b
    out["buttons"] = physical
    out["trigger"] = (140 if bits >> 4 & 1 else int(fe.SHOULDER_LEVELS[int(choice["shoulder"])]), 0)
    return out
