"""Join balanced match outcome with recovery selector telemetry."""
import argparse, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research"/"fox_bench"))
from score import summarize

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',required=True,type=Path);p.add_argument('--metrics',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--seed',type=int,default=13000);a=p.parse_args()
 candidate='faynt:10M-Arena,tactical=recovery/FOX';opponent='faynt:10M-Arena/FOX'
 outcome=summarize(a.results,candidate,opponent,a.seed,48);metrics=json.loads(a.metrics.read_text())
 if metrics.get('schema')!='faynt_recovery_metrics.v1' or metrics.get('mode')!='recovery':raise ValueError('wrong telemetry')
 if metrics.get('policy_mask')!=['main_stick.x'] or metrics.get('other_proposal_policy')!='abstain':raise ValueError('wrong selector contract')
 out={'schema':'fox_recovery_head_to_head_result.v1','outcome':outcome,'selector':metrics,
      'interpretation':'paired exploratory head-to-head; observational offline model does not identify causal effects'}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':main()
