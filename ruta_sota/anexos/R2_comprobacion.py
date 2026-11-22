import hashlib, json, sys
idx = json.load(open("D:/melee-data/cache/e1_v1_trval/index.json", encoding="utf-8"))
games = idx["games"] if isinstance(idx, dict) and "games" in idx else idx
def bucket(s): return int(hashlib.sha256(("A6-split-v1|" + s).encode()).hexdigest()[:8], 16) / 2**32
splits = {}
for g in games: splits[g["split"]] = splits.get(g["split"], 0) + 1
val = [g for g in games if g["split"] == "val"]
tr = [g for g in games if g["split"] == "train"]
assert all(0.606 <= bucket(g["sha1"]) < 0.697 for g in val)
vA = sum(bucket(g["sha1"]) < 0.6515 for g in val)
excl = set(json.load(open("evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json", encoding="utf-8"))["games"])
inspected = [g for g in val if g["sha1"][:10] in excl]
iA = sum(bucket(g["sha1"]) < 0.6515 for g in inspected)
f10 = sum(bucket(g["sha1"]) < 0.0606 for g in tr); f30 = sum(bucket(g["sha1"]) < 0.1818 for g in tr)
fr10 = sum(g["n"] for g in tr if bucket(g["sha1"]) < 0.0606); fr30 = sum(g["n"] for g in tr if bucket(g["sha1"]) < 0.1818); frall = sum(g["n"] for g in tr)
print(json.dumps(dict(splits=splits, val=len(val), val_A_bucket_lt_0_6515=vA, val_B=len(val)-vA,
  inspected_cal_games_in_val=len(inspected), inspected_in_A=iA, inspected_in_B=len(inspected)-iA,
  train=len(tr), train_frac10_games=f10, train_frac30_games=f30,
  train_frames_10=fr10, train_frames_30=fr30, train_frames_100=frall), indent=1))
# EST de coste (fuente: VALIDATION_COST_PROJECTION.md, perfil q base 45.064 s / 2000 pasos)
s = 45.064/2000*48828
print("q_50M_run_s", round(s,1), "h", round(s/3600,3), "min", round(s/60,1))
print("q_11runs_h", round(11*s/3600,2), "usd_0.89", round(11*s/3600*0.89,2))
print("q_local_run_h(x8.42)", round(s*8.42/3600,2), "11runs_local_h", round(11*s*8.42/3600,1))
