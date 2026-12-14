"""Runpod F1 resource ownership, upper cost bound and cleanup. No account-wide mutation."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import ssl
import time

from dwm.registry import access
from dwm.registry.records import records,append,canonical,sha,file_sha,publication,code_revision,utc
from dwm.train import recipes
from dwm.train.pack_development import local_root
from dwm.train.pack_worker import approved
from dwm.train.worker_io import CHUNK

IMAGE="runpod/pytorch@sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1"
GPU="NVIDIA GeForce RTX 4090"
DEADLINE=dt.datetime(2026,12,14,1,33,53,tzinfo=dt.timezone.utc).timestamp()
CONTAINER,VOLUME=40,40
MAX_RATE=1.05
CAP,RESERVE=22.,2.
HARD_SECONDS=10200
WHEELS=[["numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl","15720599","704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507"],["zstandard-0.25.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl","5546993","5a56ba0db2d244117ed744dfa8f6f5b366e14148e00de44723413b2f3938a902"]]
ID=r"[a-z0-9][a-z0-9-]{5,47}"


def bound(seconds):
    if not math.isfinite(seconds) or seconds<0:
        raise ValueError("invalid duration")
    # Include storage and bill a buffer for provider and wall clock granularity.
    return math.ceil((seconds+120)*MAX_RATE/3600*10000)/10000


def remaining(rows):
    costs={}
    billed={}
    for row in rows:
        key=row["lease"]
        if row["event"]=="reserved":
            if key in costs:
                raise ValueError("duplicate resource request")
            costs[key]=None
        elif row["event"]=="closed":
            amount=row["charged_upper_usd"]
            if key not in costs or costs[key] is not None or not math.isfinite(amount) or amount<0:
                raise ValueError("inconsistent billing record")
            costs[key]=amount
        elif row["event"]=="provider_billing":
            amount=float(row["totals"]["totalAmount"])
            if key not in costs or not math.isfinite(amount) or amount<0:
                raise ValueError("unrecognized or invalid provider bill")
            billed[key]=max(amount,billed.get(key,0.))
    if any(v is None for v in costs.values()):
        raise RuntimeError("an earlier request has not been reconciled")
    return CAP-RESERVE-math.fsum(max(cost,billed.get(key,0.)) for key,cost in costs.items())


def lease_time(rows,now,requested=HARD_SECONDS):
    available=remaining(rows)
    seconds=int(min(requested,DEADLINE-now-900,available*3600/MAX_RATE-122))
    if seconds<3600 or bound(seconds)>available:
        raise ValueError("insufficient time or remaining authorized credit")
    return seconds


class ServiceError(RuntimeError):
    def __init__(self,status):
        self.status=status
        super().__init__("service status "+str(status))


def request(host,method,endpoint,headers,body=None,*,timeout=25,maximum=12*2**20,binary=False):
    """No redirects, proxy credentials, dumps or logging of HTTP bodies."""
    if host!="api.runpod.io" and not re.fullmatch(ID+r"-8301\.proxy\.runpod\.net",host):
        raise ValueError("unauthorized connection")
    channel=http.client.HTTPSConnection(host,timeout=timeout,context=ssl.create_default_context())
    try:
        channel.request(method,endpoint,body=body,headers=headers)
        response=channel.getresponse()
        if response.status not in (200,201,204):
            raise ServiceError(response.status)
        if response.status==204:
            return {}
        payload=response.read(maximum+1)
        if len(payload)>maximum:
            raise ServiceError("size")
        if binary:
            return payload
        try:
            return json.loads(payload)
        except (json.JSONDecodeError,UnicodeDecodeError):
            raise ServiceError("invalid response") from None
    except (OSError,http.client.HTTPException):
        raise ServiceError("network") from None
    finally:
        channel.close()


def api(method,path,body=None):
    if not re.fullmatch(r"/(?:catalog/gpus\?include=AVAILABILITY&product=POD&cloud=SECURE|"
                        r"pods(?:/[a-z0-9-]+(?:/action)?)?|billing/pods\?podId=[a-z0-9-]+&bucketSize=hour&lastN=24)",path):
        raise ValueError("unexpected provider endpoint")
    # This is the single user-authorized field. Do not source the file or
    # propagate provider credentials to subprocesses, worker config or logs.
    cfg=Path(os.environ["G"])/"w/.env"
    if cfg.is_symlink() or not cfg.is_file():
        raise ValueError("missing provider configuration")
    with cfg.open("rb") as stream:
        values=[line.split(b"=",1)[1].strip().strip(b"'").strip(b'"')
                for line in stream if line.startswith(b"RUNPOD_API_KEY=")]
    if len(values)!=1 or not re.fullmatch(rb"[A-Za-z0-9._-]{30,180}",values[0]):
        raise ValueError("missing or duplicate provider setup")
    return request("api.runpod.io",method,"/v2"+path,
                   {"Authorization":"Bearer "+values[0].decode("ascii"),
                    "Content-Type":"application/json","Accept":"application/json"},
                   None if body is None else canonical(body),timeout=30)


def catalog(provider):
    doc=provider("GET","/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE")
    item,=[x for x in doc["gpus"] if x["id"]==GPU]
    price=float(item["price"]["secure"])
    if (item.get("availability") not in {"LOW","MEDIUM","HIGH"} or not item["secure"]
            or item["memory"]<24 or not 0<price<=1. or price+.03>MAX_RATE):
        raise ValueError("GPU unavailable or out of budget")
    return price


def designed_request(name,until,code,spec):
    if not re.fullmatch(r"f1-[0-9a-f]{24}",name):
        raise ValueError("unscoped allocation")
    endpoint=code+"\nserve("+repr(spec)+")\n"
    compile(endpoint,"transfer","exec")
    stop=dt.datetime.fromtimestamp(until,tz=dt.timezone.utc).isoformat(timespec="seconds")
    return dict(name=name,cloud="SECURE",gpu=dict(id=GPU,count=1,minCudaVersion="12.8"),
                disk=CONTAINER,image=IMAGE,ports=["8301/http"],startSsh=False,startJupyter=False,
                mounts={"persistent":{"size":VOLUME,"path":"/workspace"}},
                entrypoint=["python3","-B","-u","-c"],cmd=[endpoint],
                stopAt=stop,restarts={"policy":"NEVER","terminateOnExit":False})


class Lease:
    def __init__(self,ledger,name,*,provider=api):
        self.ledger=ledger
        self.name=name
        self.provider=provider
        self.id=None
        self.until=None
        self.rate=None
        self.started=None
        self.no_match=False
        self.limit=HARD_SECONDS

    def note(self,event,**data):
        append(self.ledger,dict(event=event,lease=self.name,utc=utc(),**data))

    def assign(self,reply):
        if reply.get("name")!=self.name or not re.fullmatch(ID,reply.get("id","")):
            raise ValueError("wrong allocation identity")
        self.id=reply["id"]
        self.note("created",pod_id=self.id)
        self.check(reply)

    def check(self,pod):
        if pod["id"]!=self.id or pod["name"]!=self.name:
            raise RuntimeError("ownership mismatch")
        rate=float(pod["cost"])
        mount=pod["mounts"].get("persistent",{})
        if (pod["cloud"]!="SECURE" or not 0<rate<=1. or rate+.03>MAX_RATE
                or pod["gpu"]["id"]!=GPU or pod["gpu"]["count"]!=1
                or pod["disk"]!=CONTAINER or mount.get("size")!=VOLUME
                or mount.get("path")!="/workspace" or pod["mounts"].get("network")
                or pod["mounts"].get("global") or pod.get("image")!=IMAGE
                or abs(dt.datetime.fromisoformat(pod["stopAt"]).timestamp()-self.until)>2):
            raise ValueError("allocation differs from the fixed budget or image")
        self.rate=rate

    def pod(self):
        if not self.id:
            raise ValueError("no allocated pod")
        try:
            rec=self.provider("GET","/pods/"+self.id)
        except ServiceError as exc:
            if exc.status==404:
                return None
            raise
        if rec["name"]!=self.name or rec["id"]!=self.id:
            raise ValueError("never modify a different pod")
        return rec

    def verify_time(self,margin=600):
        if time.time()>self.until-margin or time.time()-self.started>self.limit:
            raise TimeoutError("reserved download and cleanup time")
        if shutil.disk_usage("/mnt/c").free<15*2**30:
            raise OSError("insufficient download space")

    def ready(self):
        end=time.monotonic()+360
        while time.monotonic()<end:
            self.verify_time()
            p=self.pod()
            if p is None or p["status"] in ("ERROR","EXITED","TERMINATED"):
                raise RuntimeError("worker unavailable at startup")
            self.check(p)
            if p["status"]=="RUNNING":
                self.note("running",pod_id=self.id,compute_usd_per_hour=self.rate)
                print("Runpod running",GPU,self.rate,"USD/h",flush=True)
                return
            time.sleep(5)
        raise TimeoutError("startup limit")

    def deploy(self,body):
        # Exactly one POST. Never replay a possibly accepted allocation request.
        try:
            pod=self.provider("POST","/pods",body)
        except ServiceError as exc:
            if exc.status in {400,401,403,404,409,413,422,429}:
                self.no_match=True
            raise
        self.assign(pod)
        self.ready()

    def find_request(self):
        # Recover an ambiguous create by the random, pre-recorded name only.
        # Nothing about other resources is printed or stored.
        if self.no_match:
            return
        matches=[(r["id"],r["name"]) for r in self.provider("GET","/pods")["pods"]
                 if r["name"]==self.name]
        if len(matches)==1 and re.fullmatch(ID,matches[0][0]):
            self.id=matches[0][0]
            self.note("reconciled",pod_id=self.id)
        elif matches:
            raise RuntimeError("ambiguous allocation identity")

    def terminate(self):
        """Stop the single matching allocation, confirm EXITED and delete its local disk."""
        if not self.id and not self.no_match:
            for i in range(5):
                if i:
                    time.sleep(8)
                try:
                    self.find_request()
                    if self.id:
                        break
                except ServiceError:
                    pass
            if not self.id:
                raise RuntimeError("unresolved provider request requires reconciliation")
        if self.no_match:
            self.note("closed",pod_id=None,charged_upper_usd=0.,seconds=0,provider_usd=None,
                      removed=True,exited=False,allocated=False)
            return
        stopped=False
        started=time.monotonic()
        last_stop=-100.
        for _ in range(50):
            try:
                status=self.pod()
                if status is None or status["status"]=="TERMINATED":
                    break
                state=status["status"]
                if state=="EXITED" or time.monotonic()-started>80:
                    if state=="EXITED" and not stopped:
                        stopped=True
                        self.note("exited",pod_id=self.id)
                    self.provider("DELETE","/pods/"+self.id)
                elif time.monotonic()-last_stop>=12:
                    last_stop=time.monotonic()
                    self.provider("POST","/pods/"+self.id+"/action",{"action":"stop"})
            except ServiceError:
                pass
            time.sleep(3)
        else:
            raise RuntimeError("deletion not confirmed")
        elapsed=max(0.,time.time()-self.started)
        reported=None
        try:
            data=self.provider("GET",f"/billing/pods?podId={self.id}&bucketSize=hour&lastN=24")
            rows=data["records"]
            if rows and all(r["podId"]==self.id for r in rows):
                reported=sum(float(r["totalAmount"]) for r in rows)
                if not math.isfinite(reported) or reported<0:
                    reported=None
        except (ServiceError,KeyError,ValueError,TypeError):
            pass
        maximum=max(bound(elapsed),reported or 0.)
        self.note("closed",pod_id=self.id,charged_upper_usd=maximum,seconds=round(elapsed,3),
                  provider_usd=reported,exited=stopped,removed=True,allocated=True,
                  volume="removed with host-local pod")
        print("Runpod removed, volume removed, EXITED",stopped,"provider amount",reported,
              "conservative debit USD",maximum,flush=True)


def flat_file(root,name,size,checksum):
    p=root/name
    if (p.is_symlink() or p.resolve()!=root.resolve()/name or not p.is_file()
            or p.stat().st_size!=int(size) or file_sha(p)!=checksum):
        raise ValueError("unapproved transfer payload")
    return dict(name=name,size=int(size),sha256=checksum)


def stage():
    from dwm.train.pack_worker import approved_source, sources, archive, auxiliary_sources
    root=local_root()
    if (Path(os.environ["DWM_EXP"])/"F1/budget.json").exists():
        raise ValueError("pilot already sealed")
    rev=approved_source()
    t=root/("transfer_"+rev+".json")
    if t.is_symlink() or not t.is_file():
        raise ValueError("run package assembly and parity before billing")
    transfer=recipes.parse(t)
    if (transfer["source_revision"]!=rev or transfer["stage"]!="T-F1-03"
            or transfer["gate"]!=approved(rev)):
        raise ValueError("unapproved training revision")
    payload=recipes.parse(root/"development.json")
    if (sha(payload)!=transfer["development"] or not any(
            x.get("event")=="staged" and x.get("sha256")==sha(payload) and x.get("stop")=="STOP-3"
            for x in records(access.access_log()))):
        raise ValueError("unknown data seal")
    # Verify source declarations and parity against the separately sealed code.
    files=sources()
    import tarfile
    tar=root/("code_"+transfer["archive"]+".tar")
    if tar.is_symlink() or file_sha(tar)!=transfer["archive"]:
        raise ValueError("invalid code archive")
    with tarfile.open(tar,mode="r:") as src:
        body=src.extractfile("worker.json").read(200000)
    receipt=json.loads(body)
    if (sha(receipt)!=transfer["worker_sha256"] or receipt["source_revision"]!=rev
            or receipt["data_sha256"]!=sha(payload) or receipt["gate"]!=approved(rev)
            or receipt["source_files"]!=auxiliary_sources()
            or set(receipt["parity"])!=set(recipes.VARIANTS) or receipt["stage"]!="T-F1-03"
            or receipt["files"]!={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}):
        raise ValueError("different numerical source or missing parity")
    files["worker.json"]=canonical(receipt)
    if archive(root,files)!=transfer["archive"]:
        raise ValueError("archive contents changed")
    items=[dict(name="code.tar",size=tar.stat().st_size,sha256=transfer["archive"])]
    paths=[tar]
    data=root/"development.json"
    items.append(dict(flat_file(root,data.name,data.stat().st_size,sha(payload)),name="data/"+data.name))
    paths.append(data)
    for split,n in (("rpar_train",512),("val_a",128)):
        entry=payload["files"][split]
        name=split+".f32.gz"
        if entry["name"]!=name or entry["games"]!=n:
            raise ValueError("unapproved development selection")
        items.append(dict(flat_file(root,name,entry["bytes"],entry["compressed_sha256"]),name="data/"+name))
        paths.append(root/name)
    for fn,size,digest in WHEELS:
        name="wheels/"+fn
        items.append(flat_file(root,name,size,digest))
        paths.append(root/name)
    if len(paths)!=6 or sum(i["size"] for i in items)>500*2**20:
        raise ValueError("unexpected transfer volume")
    return transfer,paths,items


def printable(tail):
    # The only progress lines emitted directly to the terminal are numeric metrics.
    approved=re.compile(r"^(?:"+"|".join(recipes.VARIANTS)+
          r") [0-2] (smoke|pilot|matrix) \d+ \d+ [\d.]+ positions/s$")
    return [l for l in tail.splitlines() if approved.fullmatch(l)
            or re.fullmatch(r"readout \d+ \d+ [\d.]+",l)][-1:]


class Transport:
    def __init__(self,lease,capability,destination,*,connect=request):
        self.lease=lease
        self.host=lease.id+"-8301.proxy.runpod.net"
        self.grant=capability
        self.destination=destination
        self.connect=connect

    def send(self,path,data=None,*,binary=False):
        headers={"X-Transfer":self.grant,"Cache-Control":"no-store"}
        if data is not None:
            headers.update({"X-Checksum":hashlib.sha256(data).hexdigest(),
                            "Content-Type":"application/octet-stream"})
        return self.connect(self.host,"POST" if data is not None else "GET",path,headers,data,
                            binary=binary,timeout=45,maximum=(CHUNK if binary else 2**20))

    def status(self,*,tries=6):
        for i in range(tries):
            self.lease.verify_time(120)
            try:
                reply=self.send("/state")
                if reply.get("state") in {"receiving","verifying","running","collecting","success","failed"}:
                    return reply
            except ServiceError as exc:
                if exc.status in (401,403):
                    raise
            if i+1<tries:
                time.sleep(4)
        raise TimeoutError("transfer endpoint unavailable")

    def upload(self,paths,items):
        status=self.status(tries=30)
        if status["state"]!="receiving" or status["offsets"]!=[0]*len(paths):
            raise ValueError("worker not fresh")
        for i,(p,item) in enumerate(zip(paths,items,strict=True)):
            pos=0
            attempts=0
            with p.open("rb") as stream:
                while pos<item["size"]:
                    self.lease.verify_time(1200)
                    stream.seek(pos)
                    data=stream.read(CHUNK)
                    if not data:
                        raise ValueError("source changed")
                    try:
                        end=self.send(f"/input/{i}/{pos}",data)["received"]
                    except ServiceError:
                        attempts+=1
                        if attempts>6:
                            raise
                        end=self.status()["offsets"][i]
                        if end==pos:
                            continue
                    if end!=pos+len(data):
                        raise ValueError("wrong chunk offset")
                    pos=end
            print("transferred",i+1,len(paths),pos,flush=True)
        for i in range(3):
            try:
                self.send("/start",b"")
                return
            except ServiceError:
                if self.status()["state"]!="receiving":
                    return
        raise RuntimeError("job start not confirmed")

    def monitor(self):
        old=None
        last_check=0
        while True:
            self.lease.verify_time()
            now=time.monotonic()
            if now-last_check>90:
                p=self.lease.pod()
                if not p or p["status"]!="RUNNING":
                    raise RuntimeError("worker stopped")
                self.lease.check(p)
                last_check=now
            status=self.status()
            new=(status["state"],*printable(status["tail"]))
            if new!=old:
                print("remote",*new,"elapsed s",status["elapsed"],flush=True)
                old=new
            if status["state"] in ("success","failed"):
                return status
            time.sleep(10)

    def download(self,status):
        files=status["outputs"]
        if (len(files)>1500 or sum(f["size"] for f in files)>6*2**30
                or len({f["name"] for f in files})!=len(files)):
            raise ValueError("unexpected release manifest")
        for i,row in enumerate(files):
            name=row["name"]
            if (not re.fullmatch(r"(?:[a-zA-Z0-9_-]+/)*[\w-]+(?:\.jsonl?|\.json\.sha256|\.pt|\.log)",name)
                    or name.endswith(".log") and name!="progress.log"
                    or ".." in name or not re.fullmatch("[a-f0-9]{64}",row["sha256"])
                    or type(row["size"]) is not int or not 0<=row["size"]<=200*2**20):
                raise ValueError("unexpected result file")
            f=self.destination/name
            if not f.resolve().is_relative_to(self.destination.resolve()):
                raise ValueError("unexpected result destination")
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open("xb") as dst:
                while dst.tell()<row["size"]:
                    self.lease.verify_time(45)
                    for retry in range(6):
                        try:
                            data=self.send(f"/output/{i}/{dst.tell()}",binary=True)
                            if len(data)!=min(CHUNK,row["size"]-dst.tell()):
                                raise ServiceError("size")
                            break
                        except ServiceError:
                            if retry==5:
                                raise
                            time.sleep(2)
                    dst.write(data)
                dst.flush()
                os.fsync(dst.fileno())
            if file_sha(f)!=row["sha256"]:
                raise ValueError("result integrity failure")
        publication(self.destination/"received.json",canonical(files))
        print("verified downloads",len(files),sum(f["size"] for f in files),"bytes",flush=True)
        return sha(files)


def deploy(transfer,paths,items):
    """Call only from the foreground client. Stop and verify removal even on exceptions."""
    if min(shutil.disk_usage(p).free for p in ("/mnt/c",os.environ["G"]))<22*2**30:
        raise OSError("insufficient return storage")
    ledger=access.registry()/"runpod_costs.jsonl"
    name="f1-"+secrets.token_hex(12)
    root=Path(os.environ["DWM_CKPT"])/"offsite"/name
    if root.resolve()!=Path(os.environ["G"]).resolve()/"dwm-ckpt/offsite"/name:
        raise ValueError("unexpected return storage")
    root.mkdir(exist_ok=False,mode=0o700,parents=True)
    grant=secrets.token_urlsafe(36)
    code=Path(__file__).with_name("worker_io.py").read_text()
    with ledger.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        price=catalog(api)
        lease=Lease(ledger,name)
        now=time.time()
        rows=records(ledger) if ledger.exists() else []
        planned=HARD_SECONDS
        if transfer["stage"]=="T-F1-04":
            if "prefix_sha256" in transfer:
                from dwm.train.recover_matrix import check_request
                doc,est=check_request(transfer,paths,items)
                minimum=3600
            else:
                from dwm.train.pack_matrix import ready
                doc,_=ready()
                frozen=doc["frozen"]
                est=frozen["estimates_gpu_h"][str(frozen["common_steps"])]
                minimum=4*3600
            if not math.isfinite(est) or est<=0 or transfer["budget_sha256"]!=sha(doc):
                raise ValueError("unapproved projection")
            planned=max(minimum,int(est*1.6*3600)+2400)
            if planned>8*3600:
                raise ValueError("single matrix job too long")
        elif transfer["stage"]=="T-F1-06":
            from dwm.train.pack_gym import check_request
            check_request(transfer,paths,items)
            planned=10800
        elif transfer["stage"]!="T-F1-03":
            raise ValueError("unexpected work")
        duration=lease_time(rows,now,requested=planned)
        if duration!=planned:
            raise ValueError("full stage would exceed time or cost cap")
        lease.limit=duration
        lease.started=now
        lease.until=int(now)+duration
        spec=dict(inputs=items,grant=hashlib.sha256(grant.encode()).hexdigest(),
                  worker=transfer["worker_sha256"],runtime_limit=duration-1200,
                  variants=list(recipes.VARIANTS) if transfer["stage"]=="T-F1-03" else [])
        config=designed_request(name,lease.until,code,spec)
        def interrupt(signum,frame):
            raise InterruptedError("foreground request interrupted")
        before={s:signal.signal(s,interrupt) for s in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT)}
        lease.note("reserved",maximum=bound(duration),seconds=duration,rate=price,transfer=transfer,
                   io_sha256=hashlib.sha256(code.encode()).hexdigest(),
                   manager_sha256=file_sha(Path(__file__)),started=now,stop_at=lease.until)
        try:
            print("allocated budget",name,bound(duration),"USD maximum, including storage buffer",flush=True)
            lease.deploy(config)
            client=Transport(lease,grant,root)
            client.upload(paths,items)
            lease.note("uploaded",payload_sha256=sha(items),bytes=sum(r["size"] for r in items))
            result=client.monitor()
            received=client.download(result)
            lease.note("received",sha256=received,success=result["state"]=="success")
            if result["state"]!="success" or result["exit"]!=0:
                raise RuntimeError("worker failed, evidence downloaded")
        finally:
            for s in before:
                signal.signal(s,signal.SIG_IGN)
            try:
                lease.terminate()
            finally:
                for s,handler in before.items():
                    signal.signal(s,handler)
    print("evidence stored",root,flush=True)


def reconcile(name):
    """Recover only a pending allocation explicitly recorded in this project's ledger."""
    ledger=access.registry()/"runpod_costs.jsonl"
    if not re.fullmatch(r"f1-[0-9a-f]{24}",name):
        raise ValueError("unregistered allocation")
    with ledger.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=[r for r in records(ledger) if r["lease"]==name]
        if not rows or rows[0]["event"]!="reserved" or any(r["event"]=="closed" for r in rows):
            raise ValueError("no open allocation")
        lease=Lease(ledger,name)
        lease.started=rows[0]["started"]
        lease.until=rows[0]["stop_at"]
        ids={r["pod_id"] for r in rows if r.get("pod_id")}
        if len(ids)>1:
            raise ValueError("inconsistent ownership")
        if ids:
            lease.id=ids.pop()
        lease.terminate()


def main():
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--execute",action="store_true")
    flags.add_argument("--reconcile")
    args=parser.parse_args()
    access.need("STOP-3","F1 offsite")
    if args.reconcile:
        reconcile(args.reconcile)
        return
    spec,paths,items=stage()
    print("verified local inputs",len(items),sum(x["size"] for x in items),"bytes",sha(spec),flush=True)
    if args.execute:
        deploy(spec,paths,items)


if __name__=="__main__":
    main()
