"""Agregado pareado W0-S-direct: prereg frente a prereg16+items, h=4/8 en eventos."""
from __future__ import annotations
import argparse, csv, hashlib, json, os
import numpy as np

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def js(path):
    with open(path,encoding="utf8") as f:return json.load(f)

def load_run(path,arm):
    c,t=js(os.path.join(path,"config.json")),js(os.path.join(path,"timing.json"))
    kind,label=("prereg16","w0direct_prereg16_items") if arm=="alt" else ("prereg","w0direct_prereg")
    req=dict(arm="w0s_direct",enc_kind=kind,label=label,batch=128,max_steps=300,anchor_stride=4,
             regime="I_full",precision="fp32",attn="math",tf32=False)
    bad={k:(c.get(k),v) for k,v in req.items() if c.get(k)!=v}
    if bad or c.get("offsets")!=[4,8] or c.get("eval_variants")!=["oracle_u"] or t.get("steps")!=300:
        raise ValueError(f"run no comparable {path}: {bad}")
    rows={}
    with open(os.path.join(path,"metrics_per_game.csv"),encoding="utf8") as f:
        for r in csv.DictReader(f):
            if (r["model"]==f"{label}@I_full_oracle_u" and r["family"]=="dyn" and r["field"]=="action"
                    and int(r["h"]) in (4,8) and r["subset"].startswith("event@")):
                k=(r["subset"].split("@",1)[1],int(r["h"]))
                if k in rows: raise ValueError(f"duplicado {k}")
                rows[k]=float(r["acc"])
    if len(rows)!=12: raise ValueError(f"métricas incompletas {path}: {len(rows)}")
    names=("config.json","metrics_per_game.csv","timing.json","ckpt.pt")
    mf={n:sha256(os.path.join(path,n)) for n in names}
    cost={k:t[k] for k in ("train_seconds","step_ms_p50","samples_per_s_overall","vram_peak_alloc_mb","total_seconds")}
    cost.update(run=os.path.abspath(path),seed=int(c["seed"]),arm=arm,n_params=int(c["n_params"]),
                code_sha256_16=c["env"]["code_sha256_16"])
    return c,rows,mf,cost

def summarize(base,alt,cache,projectiles,out):
    idx=js(os.path.join(cache,"index.json")); counts={s:sum(g["split"]==s for g in idx["games"]) for s in ("train","val","test")}
    if idx.get("contains_test") or counts!={"train":20,"val":6,"test":0}: raise ValueError(counts)
    if tuple(np.load(projectiles,mmap_mode="r").shape)!=(idx["n_rows"],4,7): raise ValueError("sidecar desalineado")
    vals,mfs,costs={},{},[]
    for arm,paths in (("base",base),("alt",alt)):
        for seed,path in enumerate(paths):
            c,r,mf,cost=load_run(path,arm)
            if int(c["seed"])!=seed: raise ValueError("orden de semillas")
            vals[arm,seed]=r;mfs[os.path.abspath(path)]=mf;costs.append(cost)
    games=sorted({g for r in vals.values() for g,_ in r})
    expected={(g,h) for g in games for h in (4,8)}
    if len(games)!=6 or any(set(r)!=expected for r in vals.values()): raise ValueError("pares incompletos")
    d=np.array([[[vals["alt",s][g,h]-vals["base",s][g,h] for h in (4,8)] for g in games] for s in range(3)])
    rng=np.random.default_rng(20261121);B=10000;boot=np.empty((B,2));hier=np.empty((B,2))
    for b in range(B):
        gi=rng.integers(0,6,6);boot[b]=d[:,gi].mean((0,1));si=rng.integers(0,3,3);gi=rng.integers(0,6,6);hier[b]=d[si][:,gi].mean((0,1))
    hs={}
    for j,h in enumerate((4,8)):
        hs[str(h)]=dict(prereg_mean=float(np.mean([vals["base",s][g,h] for s in range(3) for g in games])),
          prereg16_items_mean=float(np.mean([vals["alt",s][g,h] for s in range(3) for g in games])),delta=float(d[:,:,j].mean()),
          delta_by_seed=d[:,:,j].mean(1).tolist(),ci95_game_cluster=np.quantile(boot[:,j],[.025,.975]).tolist(),
          ci97_5_game_cluster=np.quantile(boot[:,j],[.0125,.9875]).tolist(),ci95_hierarchical=np.quantile(hier[:,j],[.025,.975]).tolist())
    pairs=[dict(seed=s,game=g,h4=float(d[s,i,0]),h8=float(d[s,i,1])) for s in range(3) for i,g in enumerate(games)]
    manifest=dict(cache=os.path.abspath(cache),projectiles=os.path.abspath(projectiles),split_counts=counts,
      cache_hashes={n:sha256(os.path.join(cache,n)) for n in ("index.json","vocab.json")},projectiles_sha256=sha256(projectiles),
      games=[{k:g[k] for k in ("sha1","split","start","n")} for g in idx["games"]],run_hashes=mfs)
    result=dict(status="exploratory train/val window",contrast="prereg16_items - prereg",horizons=hs,paired_deltas=pairs,costs=costs,manifest=manifest)
    os.makedirs(out,exist_ok=True)
    for name,obj in (("summary.json",result),("manifest.json",manifest)):
        with open(os.path.join(out,name),"w",encoding="utf8") as f:json.dump(obj,f,indent=2);f.write("\n")
    with open(os.path.join(out,"paired_deltas.csv"),"w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=("seed","game","h4","h8"));w.writeheader();w.writerows(pairs)
    print(json.dumps(hs,indent=2));return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--base-runs",nargs=3,required=True);p.add_argument("--alt-runs",nargs=3,required=True)
    p.add_argument("--cache",required=True);p.add_argument("--projectiles",required=True);p.add_argument("--out-dir",required=True);a=p.parse_args()
    summarize(a.base_runs,a.alt_runs,a.cache,a.projectiles,a.out_dir)
if __name__=="__main__":main()
