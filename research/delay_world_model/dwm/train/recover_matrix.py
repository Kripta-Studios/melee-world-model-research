"""Finish the fixed suffix after the first F1 worker's control-pairing error."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from dwm.registry import access
from dwm.registry.records import records, canonical, sha, file_sha
from dwm.train import matrix_source as proof, receive_matrix, pack_worker, pack_matrix, recipes, pilot, lease
from dwm.train.pack_development import local_root


def corrected(files,completed):
    """Keep even data bindings, numerical imports and workflow invocation byte-identical."""
    original=json.loads(files["effective.json"])
    update=dict(files)
    update["effective.json"]=canonical(dict(original,skip_prefix=completed))
    update["dwm/train/run_matrix.py"]=Path(__file__).with_name("worker_matrix.py").read_bytes()
    compile(update["dwm/train/run_matrix.py"],"run_matrix.py","exec")
    if {k for k in files if files[k]!=update[k]}!={"effective.json","dwm/train/run_matrix.py"}:
        raise ValueError("unapproved change in continuation")
    return update


def parity(worker,files):
    work=Path(tempfile.mkdtemp(prefix="resume_parity_",dir=local_root()))
    pack_worker.emit(work,files)
    if pack_worker.verify_parity(work)!=worker["parity"]:
        raise ValueError("numerical change in packaging")
    print("verified continuation parity",sha(worker["parity"]))


def continuation(partial,*,create):
    doc,original,worker,files=proof.original()
    ev=partial["evidence"]
    order=receive_matrix.complete_order()
    if (ev["source"]!=original or partial["budget_sha256"]!=sha(doc) or ev["complete"]
            or partial["order"]!=order or ev["ordered"]!=order[:12] or partial["remaining"]!=order[12:]):
        raise ValueError("not the reviewed continuation")
    updated=corrected(files,ev["ordered"])
    body=dict(worker,files={k:hashlib.sha256(v).hexdigest() for k,v in updated.items()},
              resumed_worker=sha(worker),prefix_sha256=sha(partial))
    location=local_root()/("continue_"+sha(partial)+".json")
    if create:
        parity(worker,updated)
        pack=dict(updated)
        pack["worker.json"]=canonical(body)
        digest=pack_worker.archive(local_root(),pack)
        final=dict(original,archive=digest,worker_sha256=sha(body),prefix_sha256=sha(partial),
                   previous=ev["allocation"],resumed_worker=sha(worker))
        pilot.sealed(location,final)
    transfer=proof.sealed(location)
    new,new_files=proof.check_release(transfer)
    expected=dict(original,archive=transfer["archive"],worker_sha256=sha(body),prefix_sha256=sha(partial),
                  previous=ev["allocation"],resumed_worker=sha(worker))
    if transfer!=expected or new!=body or new_files!=updated:
        raise ValueError("continuation changed after verification")
    return transfer


def stage(name,*,create=False):
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if (exp/"matrix_provider.json").exists() or (exp/"runs.json").exists():
        raise ValueError("matrix already completed")
    partial,_=receive_matrix.prefix(name,publish=False)
    t=continuation(partial,create=create)
    rows=records(access.registry()/"runpod_costs.jsonl")
    lease.remaining(rows)
    for received in rows:
        if received["event"]=="received" and received["success"]:
            r=next(k for k in rows if k["event"]=="reserved" and k["lease"]==received["lease"])
            if r["transfer"].get("prefix_sha256")==sha(partial):
                raise ValueError("continuation already present")
    worker,_=proof.check_release(t)
    return pack_matrix.payload(t,local_root()/("code_"+t["archive"]+".tar"),worker)


def check_request(transfer,paths,items):
    """Revalidate everything under the deployment lock before charging any time."""
    if stage(transfer["previous"])!=(transfer,paths,items):
        raise ValueError("requested a different schedule")
    doc,_,_,_=proof.original()
    frozen=doc["frozen"]
    hours=0.
    for key in receive_matrix.complete_order()[12:]:
        alias=key.rsplit("_s",1)[0]
        if not doc["runs"][alias]["control"]:
            hours+=frozen["common_steps"]*frozen["common_batch"]/doc["runs"][alias]["first_200_positions_s"]/3600
    return doc,hours


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--previous")
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument("--test-only",action="store_true")
    opts.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.test_only:
        _,_,worker,files=proof.original()
        parity(worker,corrected(files,receive_matrix.complete_order()[:12]))
        return
    if not args.previous:
        parser.error("--previous required for continuation")
    payload=stage(args.previous,create=not args.execute)
    doc,hours=check_request(*payload)
    print("continuation",sha(payload[0]),"GPU hours projected",hours,flush=True)
    if args.execute:
        lease.deploy(*payload)


if __name__=="__main__":
    main()
