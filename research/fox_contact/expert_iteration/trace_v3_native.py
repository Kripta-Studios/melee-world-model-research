#!/usr/bin/env python3
"""Execute each v3 option in melee-sim and record observable realization."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

from v3_repertoire import HORIZON, Executor, Macro


def snap(slot):
    return {k: (bool(slot[k]) if k in ("on_ground", "facing") else
                int(slot[k]) if k in ("action_id", "action_frame", "jumps_left", "stocks") else float(slot[k]))
            for k in ("pos_x", "pos_y", "action_id", "action_frame", "jumps_left", "stocks", "on_ground", "facing")}


def step(raw, pair):
    if raw.t >= raw.length: raw.reset_cursor()
    raw.raw_action_view[raw.t]["players"][0, :2] = pair
    raw.step()


def active(raw, pair):
    for _ in range(300):
        step(raw, pair)
        if int(raw.current_frame[0]["frame_id"]) >= 0: return
    raise RuntimeError("match did not become active")


def seek_offstage(raw, pair, side, edge):
    dtype = pair.dtype
    for _ in range(240):
        me = raw.current_frame[0]["slots"][side]
        outward = -80 if float(me["pos_x"]) < 0 else 80
        pair[side] = np.zeros((), dtype=dtype); pair[side]["main_x"] = outward
        step(raw, pair)
        me = raw.current_frame[0]["slots"][side]
        if abs(float(me["pos_x"])) > edge + .5 or float(me["pos_y"]) < 0: return True
    return False


def seek_ledge(raw, pair, side, edge):
    if not seek_offstage(raw, pair, side, edge): return False
    dtype = pair.dtype
    # Try several fall delays before the inward jump; this creates a real ledge
    # capture rather than mutating simulator state.
    for attempt,delay in enumerate((2,5,8,12)):
        if attempt and not seek_offstage(raw,pair,side,edge): return False
        for age in range(90):
            me=raw.current_frame[0]["slots"][side]; row=np.zeros((),dtype=dtype)
            inward=-80 if float(me["pos_x"])>0 else 80
            if age>=delay:
                row["main_x"]=inward
                if age<delay+2 and int(me["jumps_left"])>0: row["buttons"]=0x0400
            pair[side]=row; step(raw,pair)
            action=int(raw.current_frame[0]["slots"][side]["action_id"])
            if 252 <= action <= 263: return True
            if int(raw.current_frame[0]["slots"][side]["stocks"])<4-attempt: break
    return False


def realized(option, before, after, path, precondition):
    actions = {p["action_id"] for p in path}
    if not precondition: return False
    if option == Macro.JUMP_PULSE: return max(p["pos_y"] for p in path) > before["pos_y"] + .5
    if option == Macro.DRIFT_INWARD: return abs(after["pos_x"]) < abs(before["pos_x"])
    if option == Macro.UP_B: return len(actions) > 1 and max(p["pos_y"] for p in path) > before["pos_y"]
    if option == Macro.LEDGE_EXIT: return after["action_id"] not in range(252, 264)
    if option in (Macro.SHINE, Macro.BAIR, Macro.FINISHER): return len(actions) > 1
    return True


def one(source, option, seed, stage=32, edge=85.565):
    sys.path.insert(0, str(source)); from meleebot.rl.env import SelfPlay
    from meleebot.schema import CHARACTERS
    fox = CHARACTERS.index("FOX"); env = SelfPlay(1, lambda rng, i: (stage, fox, fox), seed=seed, max_frame=1200, ring=256)
    raw = env.env; dtype = raw.raw_action_view.dtype["players"].base; pair = np.zeros(2, dtype=dtype)
    try:
        active(raw, pair); precondition = True
        if option in (Macro.DRIFT_INWARD, Macro.UP_B): precondition = seek_offstage(raw, pair, 0, edge)
        elif option == Macro.LEDGE_EXIT: precondition = seek_ledge(raw, pair, 0, edge)
        slots = raw.current_frame[0]["slots"][:2]; before = snap(slots[0]); executor=Executor(); executor.start(option)
        path = [before]
        for _ in range(HORIZON[option]):
            slots=raw.current_frame[0]["slots"][:2]; row=executor.step(dtype,slots,0,stage)
            pair[0] = row; pair[1] = np.zeros((), dtype=dtype); step(raw, pair); path.append(snap(raw.current_frame[0]["slots"][0]))
        # Observe delayed jump-squat / Firefox travel without issuing another option.
        for _ in range(50):
            pair[:]=np.zeros(2,dtype=dtype); step(raw,pair); path.append(snap(raw.current_frame[0]["slots"][0]))
        after = path[-1]
        return {"option": option.name, "seed": seed, "precondition_reached": precondition,
                "realized": realized(option, before, after, path, precondition), "before": before,
                "after": after, "action_ids": [p["action_id"] for p in path],
                "max_y_delta": max(p["pos_y"] for p in path)-before["pos_y"],
                "inward_x_delta": abs(before["pos_x"])-abs(after["pos_x"])}
    finally: env.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument("--source",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--seed",type=int,default=96400)
    a=p.parse_args(); rows=[one(a.source,o,a.seed+int(o)) for o in Macro]
    result={"schema":"fox_contact_expert_iteration_v3_native_trace.v1","stage":"FINAL_DESTINATION",
            "rows":rows,"realized":sum(r["realized"] for r in rows),"total":len(rows),
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"realized":result["realized"],"total":result["total"],"failures":[r["option"] for r in rows if not r["realized"]]}))
if __name__=="__main__": main()
