from __future__ import annotations
import argparse,json,platform,time
from collections import Counter
from pathlib import Path
import numpy as np
import model as M

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    t0=time.perf_counter(); z=np.load(a.data,allow_pickle=False); meta=json.loads(str(z['manifest_json']));
    if meta.get('contains_test') or any(g['split']!='val' for g in meta['games']): raise ValueError('non-val data')
    arrs={k:z[k] for k in M.FIELDS}; wz=np.load(a.weights,allow_pickle=False); m=M.Logistic(3);m.coef=wz['coef'];m.mean=wz['mean'];m.sd=wz['sd']
    support={(int(c),int(ac)):int(n) for c,ac,n in wz['support']}; rates={bool(int(k)):v for k,v in meta['guard_rates'].items()}
    rows=[]
    for g in meta['games']:
        f,act,y,cell,hand=M.game_examples(arrs,g); pr=m.predict(f,act); guard=np.array([rates[bool(x)] for x in hand])
        p0,p1=m.predict(f,np.zeros(len(f))),m.predict(f,np.ones(len(f)))
        choice=np.array([M.select_action(x0,x1,cell=c,support=support,min_support=30,margin=.05) for x0,x1,c in zip(p0,p1,cell)])
        rows.append({'game':g['sha1'][:10],'model':M.metrics(y,pr),'guard':M.metrics(y,guard),
          'eligible':float((choice>=0).mean()),'intervention':float(((choice>=0)&(choice!=act)).mean())})
    macro=lambda who,key:float(np.mean([r[who][key] for r in rows if r[who][key] is not None]))
    summary={'model':{k:macro('model',k) for k in ('auc','brier','logloss')},'guard':{k:macro('guard',k) for k in ('auc','brier','logloss')},
      'brier_game_wins':sum(r['model']['brier']<r['guard']['brier'] for r in rows),'eligible':float(np.mean([r['eligible'] for r in rows])),
      'intervention':float(np.mean([r['intervention'] for r in rows]))}
    rules={'macro_auc_ge_0_60':summary['model']['auc']>=.6,'brier_beats_guard_majority':summary['brier_game_wins']>len(rows)/2,
      'eligible_ge_0_05':summary['eligible']>=.05,'intervention_le_0_25':summary['intervention']<=.25}
    out={'schema':'fox_recovery_expanded_val_result_v1','scope':'fixed weights; 64 deterministic val games; no test; non-causal',
      'environment':{'platform':platform.platform(),'numpy':np.__version__},'games':len(rows),'summary':summary,'per_game':rows,
      'gate':{'status':'PASS' if all(rules.values()) else 'STOP','rules':rules,'failed':[k for k,v in rules.items() if not v]},
      'elapsed_seconds':time.perf_counter()-t0}
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps({k:out[k] for k in ('games','summary','gate')},indent=2))
    if out['gate']['status']!='PASS':raise SystemExit(2)
if __name__=='__main__':main()
