"""Receive only pre-committed chunks, run the single packaged job and return its artifacts.

The transport has no general command endpoint, arbitrary filename or URL input.
Only a digest of a one-use, in-memory transfer capability reaches the pod config.
"""
from __future__ import annotations
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

CHUNK=4*1024*1024


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def decoded(archive,dest):
    """Only flat, regular source members with a complete content manifest."""
    with tarfile.open(archive,mode="r:") as tar:
        seen=set()
        members=tar.getmembers()
        if len(members)>90 or len(members)<2:
            raise ValueError("unexpected archive")
        for m in members:
            if (not m.isfile() or m.name in seen or ".." in m.name.split("/")
                    or not re.fullmatch(r"(?:[a-zA-Z0-9_]+/)*[\w-]+\.(?:py|json|sh)",m.name)
                    or m.size>1_000_000):
                raise ValueError("invalid archive member")
            seen.add(m.name)
        for m in members:
            p=dest/m.name
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("xb") as out,tar.extractfile(m) as body:
                shutil.copyfileobj(body,out)
    doc=json.loads((dest/"worker.json").read_bytes())
    if set(doc["files"])!=seen-{"worker.json"}:
        raise ValueError("unapproved file in worker")
    for name,value in doc["files"].items():
        if digest(dest/name)!=value:
            raise ValueError("source digest mismatch")


class Job:
    def __init__(self,root,spec):
        self.spec=spec
        self.root=Path(root)
        self.root.mkdir(mode=0o700,parents=False,exist_ok=False)
        for d in ("data","code","wheels","out"):
            (self.root/d).mkdir(mode=0o700)
        self.files=[]
        for item in spec["inputs"]:
            name=item["name"]
            if not re.fullmatch(r"(?:data/(?:rpar_train|val_a)\.f32\.gz|data/development\.json|data/gym_train\.pt|"
                                r"wheels/[a-zA-Z0-9_.,-]+\.whl|code\.tar)",name):
                raise ValueError("disallowed input")
            p=self.root/name
            if (p in self.files or not 1<=item["size"]<=2**31 or
                    not re.fullmatch("[0-9a-f]{64}",item["sha256"])):
                raise ValueError("unbounded input")
            self.files.append(p)
        self.phase="receiving"
        self.lock=threading.Lock()
        self.outputs=[]
        self.manifest=[]
        self.began=time.monotonic()
        self.log=self.root/"progress.log"
        self.exit_code=None

    def offsets(self):
        return [p.stat().st_size if p.exists() else 0 for p in self.files]

    def write(self,i,offset,body):
        with self.lock:
            if (self.phase!="receiving" or not 0<=i<len(self.files) or not 0<len(body)<=CHUNK
                    or offset!=self.offsets()[i] or offset+len(body)>self.spec["inputs"][i]["size"]):
                raise ValueError("unexpected chunk")
            with self.files[i].open("ab") as out:
                out.write(body)
            return offset+len(body)

    def start(self):
        with self.lock:
            if self.phase!="receiving":
                return
            if [x["size"] for x in self.spec["inputs"]]!=self.offsets():
                raise ValueError("incomplete inputs")
            self.phase="verifying"
            threading.Thread(target=self.execute,daemon=True).start()

    def status(self):
        tail=""
        if self.log.exists():
            with self.log.open("rb") as src:
                src.seek(max(0,self.log.stat().st_size-2500))
                tail=src.read(2500).decode("utf8",errors="replace")
        return {"state":self.phase,"exit":self.exit_code,"offsets":self.offsets(),
                "elapsed":int(time.monotonic()-self.began),"tail":tail,
                "outputs":self.manifest if self.phase in ("success","failed") else []}

    def collect(self):
        # Only known model products, ordinary files, strict size and path bounds.
        paths=[(self.root/"out","")]
        paths.extend((Path("/tmp")/("dwm_smoke_enc_"+name),"smoke/"+name+"/")
                     for name in self.spec["variants"])
        for parent,prefix in paths:
            if not parent.is_dir() or parent.is_symlink():
                continue
            for path in sorted(parent.rglob("*")):
                if path.is_dir():
                    continue
                name=prefix+path.relative_to(parent).as_posix()
                if (path.is_symlink() or not path.resolve().is_relative_to(parent.resolve())
                        or not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[\w.-]+\.(?:pt|json|jsonl|sha256)",name)
                        or path.stat().st_size>200*2**20):
                    raise ValueError("unexpected artifact")
                self.add(path,name)
        for name in ("progress.log","receipts.jsonl"):
            path=self.root/name
            if path.exists() and not path.is_symlink():
                self.add(path,name)

    def add(self,path,name):
        if len(self.outputs)>=1500 or path.is_symlink() or not path.is_file():
            raise ValueError("result bundle out of scope")
        self.outputs.append(path)
        self.manifest.append(dict(name=name,size=path.stat().st_size,sha256=digest(path)))

    def execute(self):
        with self.log.open("xb") as log:
            try:
                for p,info in zip(self.files,self.spec["inputs"],strict=True):
                    if digest(p)!=info["sha256"]:
                        raise ValueError("bad input checksum")
                code=self.root/"code"
                decoded(self.root/"code.tar",code)
                if digest(code/"worker.json")!=self.spec["worker"]:
                    raise ValueError("unapproved receipt")
                self.phase="running"
                env={k:v for k,v in os.environ.items() if k in {
                    "PATH","HOME","LD_LIBRARY_PATH","NVIDIA_VISIBLE_DEVICES","NVIDIA_DRIVER_CAPABILITIES",
                    "CUDA_VISIBLE_DEVICES","CUDA_HOME","LANG","LC_ALL","VIRTUAL_ENV"}}
                env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",DWM=str(code),
                           PYTHONPATH=str(code),DWM_WORKER_DIGEST=self.spec["worker"],
                           CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                           PIP_DISABLE_PIP_VERSION_CHECK="1",PIP_NO_INDEX="1",HF_HUB_OFFLINE="1")
                self.exit_code=subprocess.run([sys.executable,"-B","-u","workflow.py"],cwd=code,
                     env=env,stdout=log,stderr=subprocess.STDOUT,timeout=self.spec["runtime_limit"]).returncode
            except Exception as exc:
                self.exit_code=1
                log.write(("worker error "+type(exc).__name__+"\n").encode())
        self.phase="collecting"
        try:
            self.collect()
        except Exception:
            self.exit_code=2
        self.phase="success" if self.exit_code==0 else "failed"


def handler(job):
    class Service(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def respond(self,value,status=200):
            binary=type(value) is bytes
            body=value if binary else json.dumps(value,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/octet-stream" if binary else "application/json")
            self.send_header("Cache-Control","private, no-store, no-transform")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def dispatch(self):
            self.connection.settimeout(35)
            auth=self.headers.get("X-Transfer","")
            if not hmac.compare_digest(hashlib.sha256(auth.encode()).hexdigest(),job.spec["grant"]):
                return self.respond({},403)
            try:
                if self.command=="GET" and self.path=="/state":
                    return self.respond(job.status())
                length=int(self.headers.get("Content-Length","0"))
                if self.command=="POST" and self.path=="/start" and length==0:
                    job.start()
                    return self.respond({"accepted":True})
                pattern=re.fullmatch(r"/(input|output)/(\d{1,4})/(\d{1,12})",self.path)
                if pattern:
                    action,i,offset=pattern[1],int(pattern[2]),int(pattern[3])
                    if action=="input" and self.command=="POST" and 0<length<=CHUNK:
                        data=self.rfile.read(length)
                        if (len(data)!=length or hashlib.sha256(data).hexdigest()!=
                                self.headers.get("X-Checksum","")):
                            raise ValueError("bad transport checksum")
                        return self.respond({"received":job.write(i,offset,data)})
                    if (action=="output" and self.command=="GET" and job.phase in ("success","failed")
                            and 0<=i<len(job.outputs) and offset<job.manifest[i]["size"]):
                        with job.outputs[i].open("rb") as src:
                            src.seek(offset)
                            return self.respond(src.read(CHUNK))
                return self.respond({},404)
            except (ValueError,TypeError,OSError):
                return self.respond({},400)

        do_GET=do_POST=dispatch
    return Service


def serve(spec):
    if "ANTHROPIC_API_KEY" in os.environ:
        raise RuntimeError("unexpected provider environment")
    os.umask(0o077)
    job=Job("/workspace/f1",spec)
    server=ThreadingHTTPServer(("0.0.0.0",8301),handler(job))
    server.serve_forever()
