from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import model as M

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',required=True); p.add_argument('--calibration-cache',required=True)
    p.add_argument('--out',required=True); p.add_argument('--games',type=int,default=64); a=p.parse_args()
    arrs,games=M.load_cache(a.cache); chosen=M.select_val_games(games,a.games)
    if len(chosen)<a.games: raise ValueError(f'only {len(chosen)} val games')
    packed={k:[] for k in M.FIELDS}; manifest=[]; start=0
    for g in chosen:
        sl=slice(g['start'],g['start']+g['n'])
        for k in M.FIELDS: packed[k].append(np.asarray(arrs[k][sl]))
        manifest.append(dict(sha1=g['sha1'],split='val',stage=g['stage'],start=start,n=g['n']))
        start+=g['n']
    # Calibration of the fixed manual guard from the original smoke train only.
    ca,cg=M.load_cache(a.calibration_cache); ex=[M.game_examples(ca,g) for g in cg if g['split']=='train']
    Y=np.concatenate([x[2] for x in ex]); H=np.concatenate([x[4] for x in ex])
    rates={str(int(b)):float(Y[H==b].mean()) for b in (False,True)}
    payload={k:np.concatenate(v) for k,v in packed.items()}
    payload['manifest_json']=np.array(json.dumps({'schema':'fox_recovery_expanded_val_v1','games':manifest,
        'selection':'first 64 by sha256(sha1) over val only','contains_test':False,'guard_rates':rates}))
    np.savez_compressed(a.out,**payload)
    print(json.dumps({'games':len(chosen),'frames':start,'guard_rates':rates,'out':a.out}))
if __name__=='__main__': main()
