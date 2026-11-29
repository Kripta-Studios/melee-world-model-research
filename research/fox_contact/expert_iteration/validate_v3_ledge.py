#!/usr/bin/env python3
"""Find a natural ledge hang, checkpoint it, and branch LEDGE_EXIT vs NOOP."""
from __future__ import annotations
import argparse, hashlib, itertools, json, platform, sys
from pathlib import Path
import numpy as np

from v3_repertoire import Executor, HORIZON, Macro

EDGE = range(252, 264)


def sha_bytes(value) -> str:
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def step(raw, pair):
    if raw.t >= raw.length: raw.reset_cursor()
    raw.raw_action_view[raw.t]["players"][0, :2] = pair
    raw.step()


def state(raw):
    p=raw.current_frame[0]["slots"][0]
    return {"frame_id":int(raw.current_frame[0]["frame_id"]),"action_id":int(p["action_id"]),
            "action_frame":int(p["action_frame"]),"x":float(p["pos_x"]),"y":float(p["pos_y"]),
            "stocks":int(p["stocks"]),"jumps":int(p["jumps_left"]),"ground":bool(p["on_ground"])}


def restore(raw, workspace):
    raw.rollback(0, workspace)
    if raw.t >= raw.length: raw.reset_cursor()
    raw.observe()


def seek_root(raw, pair, edge):
    while int(raw.current_frame[0]["frame_id"]) < 0: step(raw,pair)
    for _ in range(240):
        p=raw.current_frame[0]["slots"][0]; row=np.zeros((),dtype=pair.dtype)
        row["main_x"]=-80 if float(p["pos_x"])<0 else 80; pair[0]=row; step(raw,pair)
        p=raw.current_frame[0]["slots"][0]
        if abs(float(p["pos_x"]))>edge+.3 and not bool(p["on_ground"]):
            return raw.checkpoint(0),state(raw)
    raise RuntimeError("failed to reach natural offstage root")


def find_hang(raw, pair, root, root_state):
    dtype=pair.dtype; initial_stock=root_state["stocks"]; attempts=0
    # Search transparent jump-only and up-B recovery scripts from one exact root.
    plans=[{"kind":"jump","delay":d,"jump":d,"b":-1,"aim_y":0} for d in range(0,25,2)]
    plans += [{"kind":"up_b","delay":d,"jump":j,"b":b,"aim_y":y}
              for d,j,b,y in itertools.product(range(0,21,4),(-1,0,4,8),range(0,41,5),(-80,-40,0,40,80))
              if j < 0 or j < b]
    for plan in plans:
        attempts+=1; restore(raw,root); pair[:]=np.zeros(2,dtype=dtype)
        catch=None
        for age in range(200):
            p=raw.current_frame[0]["slots"][0]; row=np.zeros((),dtype=dtype)
            inward=-80 if float(p["pos_x"])>0 else 80
            if plan["kind"]=="jump" and age>=plan["delay"]: row["main_x"]=inward
            if plan["jump"]>=0 and plan["jump"]<=age<plan["jump"]+2:
                row["buttons"],row["main_x"]=0x0400,inward
            if plan["b"]>=0 and age>=plan["b"]:
                row["main_x"],row["main_y"]=inward,plan["aim_y"]
                if age<plan["b"]+2: row["buttons"]=0x0200
            pair[0]=row; pair[1]=np.zeros((),dtype=dtype); step(raw,pair)
            now=state(raw)
            if now["action_id"]==252 and catch is None:
                catch={"workspace":raw.checkpoint(0),"state":now,"age":age}
            if now["action_id"]==253:
                return {"plan":plan,"attempts":attempts,"catch":catch,
                        "hang":{"workspace":raw.checkpoint(0),"state":now,"age":age}}
            if now["stocks"]<initial_stock or (now["ground"] and age>20): break
    raise RuntimeError(f"no natural ledge hang in {attempts} plans")


def branch(raw,pair,workspace,macro):
    restore(raw,workspace); before=state(raw); restored_sha=sha_bytes(raw.current_frame)
    dtype=pair.dtype; ex=Executor(); ex.start(macro); trace=[before]
    for _ in range(HORIZON[macro]):
        slots=raw.current_frame[0]["slots"][:2]; pair[0]=ex.step(dtype,slots,0,32)
        pair[1]=np.zeros((),dtype=dtype); step(raw,pair); trace.append(state(raw))
    for _ in range(24):
        pair[:]=np.zeros(2,dtype=dtype); step(raw,pair); trace.append(state(raw))
    hang_frames=sum(r["action_id"] in (252,253) for r in trace[1:])
    return {"macro":macro.name,"restored_frame_sha256":restored_sha,"trace":trace,
            "hang_frames_after_root":hang_frames,"left_hang_state":hang_frames<len(trace)-1,
            "end":trace[-1]}


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=96500);a=p.parse_args()
    sys.path.insert(0,str(a.source));from meleebot.rl.env import SelfPlay
    from meleebot.schema import CHARACTERS
    fox=CHARACTERS.index("FOX");env=SelfPlay(1,lambda rng,i:(32,fox,fox),seed=a.seed,max_frame=3000,ring=256)
    raw=env.env;dtype=raw.raw_action_view.dtype["players"].base;pair=np.zeros(2,dtype=dtype);a.out_dir.mkdir(parents=True,exist_ok=False)
    try:
        root,root_state=seek_root(raw,pair,85.565); found=find_hang(raw,pair,root,root_state)
        catch,hang=found["catch"],found["hang"]
        np.save(a.out_dir/"natural_catch_checkpoint.npy",catch["workspace"],allow_pickle=False)
        np.save(a.out_dir/"natural_hang_checkpoint.npy",hang["workspace"],allow_pickle=False)
        root_frame_sha=sha_bytes(raw.current_frame) if False else sha_bytes(hang["workspace"])
        ledge=branch(raw,pair,hang["workspace"],Macro.LEDGE_EXIT)
        noop=branch(raw,pair,hang["workspace"],Macro.NOOP)
        checkpoint_sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
        result={"schema":"fox_contact_expert_iteration_v3_ledge_validation.v1","seed":a.seed,"stage":"FINAL_DESTINATION",
          "provenance":"natural native simulation from spawn: walk offstage, parameterized own-Fox recovery; no state mutation",
          "offstage_root":root_state,"recovery_plan":found["plan"],"attempts":found["attempts"],
          "catch_state":catch["state"],"hang_state":hang["state"],"hang_checkpoint_array_sha256":root_frame_sha,
          "checkpoint_files":{"catch":{"file":"natural_catch_checkpoint.npy","sha256":checkpoint_sha(a.out_dir/"natural_catch_checkpoint.npy")},
                              "hang":{"file":"natural_hang_checkpoint.npy","sha256":checkpoint_sha(a.out_dir/"natural_hang_checkpoint.npy")}},
          "branches":{"ledge_exit":ledge,"noop":noop},
          "same_root":ledge["restored_frame_sha256"]==noop["restored_frame_sha256"],
          "validated":ledge["left_hang_state"] and noop["hang_frames_after_root"]>ledge["hang_frames_after_root"],
          "runtime":{"platform":platform.platform(),"numpy":np.__version__},
          "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (a.out_dir/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
        print(json.dumps({"validated":result["validated"],"same_root":result["same_root"],"attempts":found["attempts"],"plan":found["plan"],"ledge_hang_frames":ledge["hang_frames_after_root"],"noop_hang_frames":noop["hang_frames_after_root"]},sort_keys=True))
    finally:env.close()
if __name__=="__main__":main()
