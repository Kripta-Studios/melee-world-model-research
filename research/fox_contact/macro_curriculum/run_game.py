#!/usr/bin/env python3
"""One frozen Dolphin Base cell for contextual champion or exact Duelist prior."""
from __future__ import annotations
import argparse, hashlib, json
from dataclasses import asdict
from pathlib import Path
import melee
from melee_llm.agents.base import Agent
from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term

HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Candidate(Agent):
    def __init__(self,arm,metrics): super().__init__(character=melee.Character.FOX); self.arm=arm; self.metrics=metrics
    @property
    def name(self): return f"fox_contact:macro_curriculum_{self.arm}"
    def setup(self,controller,port,opponent_port):
        super().setup(controller,port,opponent_port)
        if self.arm=="learned":
            from research.fox_contact.macro_curriculum.arena_adapter import MacroCurriculumAgent
            wrapped=MacroCurriculumAgent(HERE/"result.json"); wrapped.setup(controller,port,opponent_port)
            self.policy=wrapped.policy
        elif self.arm in ("learned_ledge", "contested_ledge", "learned_ledge_fixed"):
            from research.fox_contact.macro_curriculum.ledge_policy import ContestedLedgePolicy, LedgeContextPolicy
            from research.fox_contact.macro_curriculum.learned_ledge_fixed import FixedNairLedgePolicy
            weights = json.loads((HERE / "result.json").read_bytes())["incumbent_weights"]
            policy = {"learned_ledge": LedgeContextPolicy, "contested_ledge": ContestedLedgePolicy,
                      "learned_ledge_fixed": FixedNairLedgePolicy}[self.arm]
            self.policy = policy(port, opponent_port, weights, style=self.arm)
            self.policy.setup(controller)
        else:
            from research.fox_contact.duelist.policy import DuelistPolicy
            self.policy=DuelistPolicy(port,opponent_port,style="frozen_v1"); self.policy.setup(controller)
    def step(self,gs): self.policy.step(gs)
    def on_game_end(self,gs): self.metrics.write_text(json.dumps(self.policy.telemetry(),indent=2,sort_keys=True)+"\n")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--iso",required=True); ap.add_argument("--arm",choices=("control","learned","learned_ledge","contested_ledge","learned_ledge_fixed"),required=True)
    ap.add_argument("--stage",choices=("BATTLEFIELD","FINAL_DESTINATION"),required=True); ap.add_argument("--candidate-port",type=int,choices=(1,2),required=True)
    ap.add_argument("--candidate-seed",type=int,required=True); ap.add_argument("--opponent-seed",type=int,required=True)
    ap.add_argument("--slippi-port",type=int,required=True); ap.add_argument("--out",type=Path,required=True); a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False); opp=3-a.candidate_port
    candidate=Candidate(a.arm,a.out/"candidate_metrics.json")
    spec=f"faynt:10M-Base,device=cpu,threads=1,seed={a.opponent_seed}"
    opponent=make(spec,"FOX",log_dir=a.out/f"p{opp}_logs")
    paths = [HERE / "run_game.py", HERE / "policy.py", HERE / "arena_adapter.py",
             HERE / "result.json", HERE.parent / "duelist" / "policy.py"]
    if a.arm in ("learned_ledge", "contested_ledge", "learned_ledge_fixed"):
        paths.append(HERE / "ledge_policy.py")
    if a.arm == "learned_ledge_fixed":
        paths.append(HERE / "learned_ledge_fixed.py")
    hashes = {p.relative_to(HERE.parent).as_posix(): sha(p) for p in paths}
    exit_on_term(); results=play({a.candidate_port:candidate,opp:opponent},a.iso,melee.Stage[a.stage],mode="fast",games=1,
      replay_dir=a.out/"replays",slippi_port=a.slippi_port,meta={"source":"macro_curriculum_base_ab","arm":a.arm,
      "stage":a.stage,"candidate_port":a.candidate_port,"candidate_seed":a.candidate_seed,"opponent_seed":a.opponent_seed,
      "specs":{a.candidate_port:candidate.name,opp:spec},"code_sha256":hashes})
    payload={"schema":"fox_contact_macro_curriculum_dolphin_game.v1","arm":a.arm,"opponent":"faynt:10M-Base",
      "stage":a.stage,"candidate_port":a.candidate_port,"candidate_seed":a.candidate_seed,"opponent_seed":a.opponent_seed,
      "slippi_port":a.slippi_port,"code_sha256":hashes,"result":asdict(results[0])}
    (a.out/"result.json").write_text(json.dumps(payload,indent=2,sort_keys=True,default=float)+"\n")
    print(json.dumps(payload,sort_keys=True,default=float))
if __name__=="__main__": main()
