"""Offline contracts for transport, accounting and cleanup. No provider request."""
from __future__ import annotations
import hashlib
from http.server import ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import pytest

from dwm.registry.records import records,file_sha,sha,canonical
from dwm.train import lease,worker_io
from dwm.train.pack_worker import archive


def test_transfer_cost_and_concurrent_request_bounds():
    assert lease.CAP==22 and lease.RESERVE>=2
    n=lease.lease_time([],lease.DEADLINE-24*3600)
    assert n==10200 and lease.bound(n)<=3.02
    assert lease.bound(3600)>0.89+80*.1/(28*24)
    pending={"lease":"f1-demo","event":"reserved"}
    with pytest.raises(RuntimeError):
        lease.lease_time([pending],0)
    for charge in (-1.,float("nan"),20.,21.9):
        closed=dict(pending,event="closed",charged_upper_usd=charge)
        with pytest.raises(ValueError):
            lease.lease_time([pending,closed],0)
    rows=[pending,dict(pending,event="closed",charged_upper_usd=18.5)]
    assert lease.bound(lease.lease_time(rows,0))<=1.5
    with pytest.raises(ValueError):
        lease.lease_time([],lease.DEADLINE-1200)
    for n in (float("inf"),float("nan"),-1):
        with pytest.raises(ValueError):
            lease.bound(n)
    for price in (-1,0,1.1,float("nan")):
        with pytest.raises(ValueError):
            lease.catalog(lambda *args:dict(gpus=[dict(id=lease.GPU,secure=True,availability="HIGH",
                          memory=24,price=dict(secure=price))]))


class Provider:
    def __init__(self):
        self.events=[]
        self.pod=None
        self.fail=False

    def __call__(self,op,path,body=None):
        self.events.append((op,path))
        if (op,path)==("POST","/pods"):
            self.pod={**body,"id":"abcde01123","cost":.89,"status":"RUNNING"}
            if self.fail:
                raise lease.ServiceError("network")
            return self.pod
        if (op,path)==("GET","/pods"):
            return {"pods":[self.pod,dict(name="another",id="never-touch")]}
        if path.startswith("/billing/"):
            return dict(records=[dict(podId="abcde01123",totalAmount=.007)])
        assert path in ("/pods/abcde01123","/pods/abcde01123/action")
        if op=="GET":
            if not self.pod:
                raise lease.ServiceError(404)
            return self.pod
        if op=="POST":
            assert body=={"action":"stop"}
            self.pod["status"]="EXITED"
        elif op=="DELETE":
            assert self.pod["status"]=="EXITED"
            self.pod=None
        return {}


@pytest.mark.parametrize("ambiguous",[False,True])
def test_transfer_lifecycle_interruption_cleanup(tmp_path,monkeypatch,ambiguous):
    p=Provider()
    p.fail=ambiguous
    monkeypatch.setattr(lease.time,"sleep",lambda s:None)
    monkeypatch.setattr(lease.shutil,"disk_usage",lambda s:SimpleNamespace(free=100*2**30))
    ledger=tmp_path/"charges.jsonl"
    name="f1-"+"a"*24
    active=lease.Lease(ledger,name,provider=p)
    active.started=time.time()
    active.until=int(active.started)+10200
    config=lease.designed_request(name,active.until,"def serve(x): pass\n",{})
    assert "stopAt" in config and config["mounts"]=={"persistent":{"size":40,"path":"/workspace"}}
    assert config["restarts"]["policy"]=="NEVER" and config["gpu"]["count"]==1
    assert config["ports"]==["8301/http"] and not config["startSsh"] and not config["startJupyter"]
    assert config["image"].endswith("3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1")
    active.note("reserved")
    with pytest.raises((lease.ServiceError,InterruptedError)):
        try:
            active.deploy(config)
            raise InterruptedError("synthetic transfer interruption")
        finally:
            active.terminate()
    assert p.pod is None
    assert p.events.count(("POST","/pods"))==1
    assert p.events.count(("DELETE","/pods/abcde01123"))==1
    assert ("GET","/pods/abcde01123") in p.events[p.events.index(("DELETE","/pods/abcde01123"))+1:]
    rows=records(ledger)
    assert rows[-1]["event"]=="closed" and rows[-1]["removed"] and rows[-1]["exited"]
    assert rows[-1]["provider_usd"]==.007 and 19<lease.remaining(rows)<20
    active.id="never-touch"
    with pytest.raises(ValueError):
        active.assign(dict(name="another",id="never-touch"))


def local_connection(port):
    def send(host,method,endpoint,headers,body=None,*,binary=False,**kw):
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=10)
        try:
            conn.request(method,endpoint,headers=headers,body=body)
            res=conn.getresponse()
            data=res.read()
            if res.status!=200:
                raise lease.ServiceError(res.status)
            return data if binary else json.loads(data)
        finally:
            conn.close()
    return send


def test_transfer_roundtrip_with_lost_receipt_and_integrity(tmp_path):
    grant="synthetic-only"
    dummy=("from pathlib import Path\n"
           "p=Path('../data/development.json')\n"
           "Path('../out/example.json').write_bytes(p.read_bytes())\n").encode()
    receipt={"files":{"workflow.py":hashlib.sha256(dummy).hexdigest()}}
    files={"workflow.py":dummy,"worker.json":canonical(receipt)}
    blob=archive(tmp_path,files)
    src=tmp_path/("code_"+blob+".tar")
    data=tmp_path/"development.json"
    data.write_bytes(b"X"*(worker_io.CHUNK+111))
    inputs=[dict(name="code.tar",size=src.stat().st_size,sha256=file_sha(src)),
            dict(name="data/development.json",size=data.stat().st_size,sha256=file_sha(data))]
    spec=dict(grant=hashlib.sha256(grant.encode()).hexdigest(),inputs=inputs,
              worker=sha(receipt),runtime_limit=30,variants=[])
    job=worker_io.Job(tmp_path/"syn",spec)
    httpd=ThreadingHTTPServer(("127.0.0.1",0),worker_io.handler(job))
    t=threading.Thread(target=httpd.serve_forever,daemon=True)
    t.start()
    original=local_connection(httpd.server_port)
    lost=[]
    def with_interruption(host,method,endpoint,*args,**kw):
        result=original(host,method,endpoint,*args,**kw)
        if endpoint=="/input/1/0" and not lost:
            lost.append(True)
            raise lease.ServiceError("network")
        return result
    fake=SimpleNamespace(id="abcde01123",verify_time=lambda *args:None)
    try:
        dest=tmp_path/"received"
        transport=lease.Transport(fake,grant,dest,connect=with_interruption)
        with pytest.raises(lease.ServiceError) as err:
            lease.Transport(fake,"wrong",dest,connect=original).status(tries=1)
        assert err.value.status==403
        with pytest.raises(lease.ServiceError):
            transport.send("/start",b"")
        with pytest.raises(lease.ServiceError):
            transport.send("/input/1/7",b"bad")
        transport.upload([src,data],inputs)
        end=time.monotonic()+35
        while time.monotonic()<end:
            result=transport.status()
            if result["state"] in ("failed","success"):
                break
            time.sleep(.2)
        assert result["state"]=="success" and result["exit"]==0 and len(lost)==1
        assert transport.download(result)==sha(result["outputs"])
        assert file_sha(data)==file_sha(dest/"example.json")
        with pytest.raises(ValueError):
            transport.download(dict(outputs=[dict(name="../ignored.pt",size=3,sha256="0"*64)]))
        with pytest.raises(ValueError):
            worker_io.Job(tmp_path/"bad",dict(spec,inputs=[dict(inputs[0],name="not-approved.json")]))
        with pytest.raises(ValueError):
            job.write(1,0,b"x")
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=10)
