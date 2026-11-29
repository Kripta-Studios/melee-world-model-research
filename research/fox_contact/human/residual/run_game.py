"""Run a frozen Duelist control or its thresholded human attack residual."""
from __future__ import annotations
import argparse, hashlib, json
from dataclasses import asdict
from pathlib import Path
import melee
from melee_llm.agents.base import Agent
from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term
from research.fox_contact.duelist.policy import DuelistPolicy
from .policy import ConditionalResidualDuelistPolicy, ResidualDuelistPolicy

HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Candidate(Agent):
 def __init__(self,arm,weights,metrics): super().__init__(character=melee.Character.FOX);self.arm=arm;self.weights=weights;self.metrics=metrics
 @property
 def name(self): return f"fox_contact:{self.arm}"
 def setup(self,controller,port,opponent_port):
  super().setup(controller,port,opponent_port)
  self.policy=(DuelistPolicy(port,opponent_port) if self.arm=="control" else (ConditionalResidualDuelistPolicy(port,opponent_port,self.weights) if self.arm=="conditional" else ResidualDuelistPolicy(port,opponent_port,self.weights)));self.policy.setup(controller)
 def step(self,gs): self.policy.step(gs)
 def on_game_end(self,gs): self.metrics.write_text(json.dumps(self.policy.telemetry(),indent=2,sort_keys=True)+"\n")
def main():
 p=argparse.ArgumentParser();p.add_argument("--iso",required=True);p.add_argument("--arm",choices=("control","residual","conditional"),required=True);p.add_argument("--weights",type=Path,required=True);p.add_argument("--stage",choices=("BATTLEFIELD","FINAL_DESTINATION"),default="BATTLEFIELD");p.add_argument("--candidate-port",type=int,choices=(1,2),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--slippi-port",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 op=3-a.candidate_port;c=Candidate(a.arm,a.weights,a.out/"candidate_metrics.json");opp=make("cpu:9","FOX",log_dir=a.out/f"p{op}_logs")
 freeze={"schema":"fox-contact-human-residual-game-freeze-v1","arm":a.arm,"seed":a.seed,"candidate_port":a.candidate_port,
  "stage":a.stage,"teacher_sha256":"125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9","weights_sha256":sha(a.weights),
  "code_sha256":{q.name:sha(q) for q in (HERE/"policy.py",HERE/"run_game.py")}}
 (a.out/"freeze.json").write_text(json.dumps(freeze,indent=2,sort_keys=True)+"\n");exit_on_term()
 r=play({a.candidate_port:c,op:opp},a.iso,melee.Stage[a.stage],mode="fast",games=1,replay_dir=a.out/"replays",slippi_port=a.slippi_port,
  meta={"source":"fox_contact_human_residual","arm":a.arm,"seed":a.seed,"candidate_port":a.candidate_port,"freeze":freeze})
 payload={**freeze,"result":asdict(r[0])};(a.out/"result.json").write_text(json.dumps(payload,indent=2,sort_keys=True,default=float)+"\n");print(json.dumps(payload,sort_keys=True,default=float))
if __name__=="__main__":main()
