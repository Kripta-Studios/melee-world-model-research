"""F1 code allow-list. Keep local authority, indexes, checkpoints and credentials off the worker."""
from __future__ import annotations
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap

from dwm.registry import access,gates
from dwm.registry.records import records,canonical,publication,code_revision,file_sha,sha
from dwm.train import recipes
from dwm.train.pack_development import local_root


def select(path,names):
    """Retain the original definition text including decorators. Never import data loaders."""
    wanted=set(names.split())
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid code input")
    src=path.read_text().splitlines(keepends=True)
    found=set()
    parts=[]
    def take(name,node):
        if name not in wanted:
            return
        if name in found:
            raise ValueError("repeated declaration "+name)
        line=min([node.lineno]+[x.lineno for x in getattr(node,"decorator_list",[])])
        parts.append(textwrap.dedent("".join(src[line-1:node.end_lineno])))
        found.add(name)
    for node in ast.parse("".join(src)).body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)):
            take(node.name,node)
            if isinstance(node,ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub,ast.FunctionDef):
                        take(node.name+"."+sub.name,sub)
        elif isinstance(node,ast.Assign) and len(node.targets)==1:
            t=node.targets[0]
            if isinstance(t,ast.Name):
                take(t.id,node)
            elif isinstance(t,ast.Tuple):
                take(",".join(e.id for e in t.elts),node)
    if found!=wanted:
        raise ValueError(f"unavailable declarations {sorted(wanted-found)} in {path.name}")
    return "\n\n".join(parts)+"\n"


def approved(rev):
    if not access.done("T-F1-01"):
        raise ValueError("data not approved")
    cmd=gates.commands()["G-ENCODER-BASE"]
    entries=[r for r in records(gates.gate_log()) if r["gate"]=="G-ENCODER-BASE" and
             r["code_rev"]==rev and r["command"]==cmd]
    if not entries or not entries[-1]["passed"]:
        raise ValueError("unapproved source revision")
    return sha(entries[-1])


def active_tree():
    return Path(os.environ["G"])/"dwm-code"


def approved_source():
    """The live training revision and the transfer tools are separate, named inputs."""
    from dwm.registry.records import tree
    warehouse=active_tree()
    other=warehouse.parent/"melee-llm-dwm"
    source=Path(os.environ["DWM"])
    for path in (warehouse,other,source):
        if path.is_symlink() or not path.is_dir() or path!=path.resolve():
            raise ValueError("unapproved code directory")
    rev=sha({"DWM":tree(warehouse),"MD":tree(other)})
    approved(rev)
    # The reference check uses the staged copy. Require every numerical source
    # and validator, and every configuration, to match the gated one byte for byte.
    critical=(
        "dwm/contract.py dwm/registry/access.py dwm/registry/records.py dwm/registry/gates.py "
        "dwm/registry/gate_commands.json dwm/data/windows.py dwm/data/mirror.py "
        "dwm/data/statistics.py dwm/data/leak.py dwm/eval/probes.py "
        "dwm/models/inverse.py dwm/models/encoders.py dwm/models/regularizers.py dwm/models/heads.py "
        "dwm/train/encoder_data.py dwm/train/recipes.py dwm/train/pilot.py dwm/train/train_encoder.py "
        "configs/matrix_F1.json").split()+["configs/enc_"+x+".json" for x in recipes.VARIANTS]
    for name in critical:
        if file_sha(source/name)!=file_sha(warehouse/name):
            raise ValueError("different numerical source "+name)
    return rev


def auxiliary_sources():
    from dwm.data.leak import authority
    anchor=authority()
    ex=Path(anchor.HERE)
    external={f:file_sha(ex/f) for f in ("e1common.py","models.py","data.py","lewm_module.py")}
    tools=Path(__file__).parent
    aux={name:file_sha(tools/name) for name in
         ("pack_development.py","pack_worker.py","worker_flow.py","worker_pilot.py","worker_check.py",
          "worker_bindings.py","worker_io.py")}
    return dict(preexisting=external,packaging=aux)


def sources():
    from dwm.data.leak import authority
    anchor=authority()
    ex=Path(anchor.HERE)
    base=active_tree()
    helpers=Path(__file__).parent
    d=base/"dwm"
    files={}
    for ns in ("dwm","dwm/train","dwm/registry","dwm/models","dwm/data","mathlib"):
        files[ns+"/__init__.py"]=""
    def copy(k,path):
        if path.is_symlink() or not path.is_file():
            raise ValueError("unapproved module")
        files[k]=path.read_text()
    # Pure Torch module, including the original license and source revision.
    copy("mathlib/lewm_module.py",ex/"lewm_module.py")
    files["mathlib/fields.py"]=select(ex/"e1common.py",
        "I_ACT,I_FAC,I_AIR,I_JMP,I_STK,I_HRT CTRL0 N_CTRL I_HS NC ITEM_FIELDS ITEM_SLOTS ITEM_DIM "
        "ITEM0 NC_WITH_ITEMS DISC_HEADS STAGES")
    files["mathlib/labels.py"]=("import torch\nfrom mathlib import fields as E\n"+
                                  select(ex/"data.py","Vocab event_labels q_targets"))
    files["mathlib/networks.py"]=(
        "from __future__ import annotations\nimport math\nimport torch\nimport torch.nn as nn\n"
        "import torch.nn.functional as Fn\nfrom mathlib import fields as E, lewm_module as LW\n"+
        select(ex/"models.py","MODEL_DISC N_EV STATE_DIM_BASE CTRL_DIM mlp Feat EncBlock "
               "Prereg16Encoder symlog symexp TwoHot StateHeads CtrlHeads"))
    files["mathlib/numerical.py"]=(
        "from mathlib import networks,labels\n"
        "def numerical_module(name):\n    return {'models':networks,'data':labels}[name]\n")
    for p in ("regularizers","encoders","inverse","heads"):
        name=f"dwm/models/{p}.py"
        copy(name,base/name)
        line="from dwm.data.leak import e1_module"
        if files[name].count(line)!=1:
            raise ValueError("unexpected import contract")
        files[name]=files[name].replace(line,"from mathlib.numerical import numerical_module as e1_module")
    files["dwm/registry/records.py"]=("import json,os,datetime as dt,hashlib\nfrom pathlib import Path\n"+
        select(d/"registry/records.py","utc canonical sha file_sha append publication"))
    files["dwm/contract.py"]=(select(d/"contract.py","D_TRAIN")+
        "def assert_d_allowed(D,phase):\n"
        "    if type(D) is not int or D not in (4,6,12): raise ValueError('unsupported delay')\n")
    files["dwm/data/windows.py"]=(
        "import numpy as np\nfrom dataclasses import dataclass\n"
        "from dwm.train.worker_bindings import eval_anchors\n"+
        select(d/"data/windows.py","to_nc61 perspective validate_indices ReplayBlock.gather Selection draw"))
    for name in ("encoder_data","recipes","worker_bindings","worker_check"):
        p=f"dwm/train/{name}.py"
        copy(p,helpers/(name+".py") if name.startswith("worker_") else base/p)
    files["dwm/train/train_encoder.py"]=(
        "from __future__ import annotations\n"
        "import argparse,hashlib,math,os,platform,random,resource,sys,time\nfrom pathlib import Path\n"
        "import numpy as np\nimport torch\nfrom dwm.train import recipes\n"
        "from dwm.models.encoders import EncoderObjective,count_modules\n"
        "from dwm.train.encoder_data import Training,Validation\n"
        "from dwm.registry.records import append,canonical,file_sha,publication,sha,utc\n"
        "from dwm.train.worker_bindings import compare_train_key,data,log_cost,safe_disk,code_revision\n"+
        select(d/"eval/probes.py","weight_digest")+"\n"+
        select(d/"train/train_encoder.py","initialize training_environment max_rss barrier norms Engine "
               "scalar checkpoint run main")+"\nif __name__=='__main__': main()\n")
    copy("dwm/train/pilot.py",helpers/"worker_pilot.py")
    copy("workflow.py",helpers/"worker_flow.py")
    for alias in recipes.VARIANTS:
        p="configs/enc_"+alias+".json"
        copy(p,base/p)
    copy("configs/matrix_F1.json",base/"configs/matrix_F1.json")
    for k,value in files.items():
        if not re.fullmatch(r"[\w/]+\.(py|json)",k) or any(t in value for t in
                ("/mnt/","/home/","C:\\","D:\\","load_cache(",".env\"","token=","RUNPOD_API")):
            raise ValueError("unexpected content in "+k)
        if k.endswith(".py"):
            compile(value,k,"exec")
        else:
            json.loads(value)
    return {k:x.encode("utf8") for k,x in files.items()}


def emit(folder,files):
    for name,body in sorted(files.items()):
        f=folder/name
        if f.is_symlink() or not f.resolve().is_relative_to(folder.resolve()):
            raise ValueError("invalid output")
        if not f.exists():
            publication(f,body)
        if f.read_bytes()!=body:
            raise ValueError("different source in worker")
    if set(x.relative_to(folder).as_posix() for x in folder.rglob("*") if x.is_file())!=set(files):
        raise ValueError("foreign worker files")


def verify_parity(directory):
    """Two fresh interpreters. Never import the stripped modules into the local authority."""
    env={k:os.environ[k] for k in ("PATH","HOME","DWM","PYTHONPATH","G","DWM_REG","DWM_EXP","MD","E0_DATA")
         if k in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",HF_HUB_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
    def run(cwd):
        out=subprocess.run([sys.executable,"-B","-m","dwm.train.worker_check"],
             check=True,stdout=subprocess.PIPE,cwd=cwd,env=env,timeout=1200)
        return json.loads(out.stdout)
    original=run(env["DWM"])
    env.update(DWM=str(directory),PYTHONPATH=str(directory))
    packaged=run(directory)
    if set(original)!=set(recipes.VARIANTS) or original!=packaged:
        raise ValueError("differing model, draws, gradients or optimizer state")
    return original


def archive(root,files):
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode="w") as tar:
        for name,value in sorted(files.items()):
            info=tarfile.TarInfo(name)
            info.size=len(value)
            info.mode=0o600
            tar.addfile(info,io.BytesIO(value))
    digest=hashlib.sha256(stream.getvalue()).hexdigest()
    f=root/("code_"+digest+".tar")
    if not f.exists():
        publication(f,stream.getvalue())
    if file_sha(f)!=digest:
        raise ValueError("archive changed")
    return digest


def build(*,test_only):
    root=local_root()
    rev=approved_source()
    bindings=auxiliary_sources()
    files=sources()
    print("compiled",len(files),"allow-listed items",flush=True)
    work=Path(tempfile.mkdtemp(prefix="parity_",dir=root))
    emit(work,files)
    parity=verify_parity(work)
    if approved_source()!=rev or bindings!=auxiliary_sources():
        raise ValueError("source changed")
    print("paired",len(parity),"recipes",sha(parity),flush=True)
    if test_only:
        return
    gate=approved(rev)
    path=root/"development.json"
    payload=json.loads(path.read_bytes())
    for item in payload["files"].values():
        f=root/item["name"]
        if f.is_symlink() or f.parent!=root or file_sha(f)!=item["compressed_sha256"]:
            raise ValueError("changed data")
    receipt=dict(schema="dwm-worker/1",stage="T-F1-03",source_revision=rev,gate=gate,
                 files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},parity=parity,
                 data_sha256=file_sha(path),source_files=bindings)
    files["worker.json"]=canonical(receipt)
    digest=archive(root,files)
    transfer=dict(worker_sha256=sha(receipt),archive=digest,source_revision=rev,gate=gate,
                  development=receipt["data_sha256"],stage=receipt["stage"])
    dest=root/("transfer_"+rev+".json")
    if not dest.exists():
        publication(dest,canonical(transfer))
    if dest.read_bytes()!=canonical(transfer):
        raise ValueError("conflicting transfer")
    print("ready",sha(transfer),digest)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--test-only",action="store_true")
    build(**vars(cli.parse_args()))
