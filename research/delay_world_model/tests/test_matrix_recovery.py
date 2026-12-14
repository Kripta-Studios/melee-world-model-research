"""Negative controls for importing exactly the runs made by the two F1 workers."""
import json
from pathlib import Path
import pytest

from dwm.registry.records import file_sha,canonical
from dwm.train import worker_matrix as wm, recover_matrix as recovery, receive_matrix as rx
from dwm.train import matrix_archive, recipes, lease


def test_prefix_is_mandatory_and_contiguous():
    matrix=recipes.matrix(Path("configs/matrix_F1.json"))
    order=rx.complete_order()
    assert wm.remaining(matrix,[])==order
    assert wm.remaining(matrix,order[:12])==["inv64_s0","rnd64_s0","sup64_s0","inv_k4_s0"]
    for bad in (order,order[1:12],order[:3]*2,order[-1:]):
        with pytest.raises(ValueError):
            wm.remaining(matrix,bad)


def test_control_has_no_training_draw_but_same_initialization():
    init,draws={},{}
    run=dict(control=False,initial_encoder_sha256="pre",updates=5000,iterations=5000,first_draw="first")
    wm.check_pair(run,128,0,init,draws)
    rnd=dict(run,control=True,updates=0,iterations=0,first_draw=None)
    wm.check_pair(rnd,128,0,init,draws)
    wm.check_pair(dict(rnd,initial_encoder_sha256="short"),64,0,init,draws)
    assert draws=={0:"first"}
    for bad in (dict(rnd,first_draw="first"),dict(rnd,updates=1),dict(rnd,iterations=1),
                dict(rnd,initial_encoder_sha256="wrong"),dict(run,first_draw=None),
                dict(run,first_draw="new")):
        with pytest.raises(ValueError):
            wm.check_pair(bad,128,0,init,draws)


def test_continuation_does_not_change_training_code():
    old={"effective.json":canonical({"test":11}),"dwm/train/run_matrix.py":b"old",
         "workflow.py":b"same","dwm/train/train_encoder.py":b"same data and optimizer",
         "dwm/train/worker_bindings.py":b"matching source"}
    new=recovery.corrected(old,rx.complete_order()[:12])
    assert old["dwm/train/run_matrix.py"]==b"old"
    assert json.loads(new["effective.json"])=={"test":11,"skip_prefix":rx.complete_order()[:12]}
    assert old.keys()==new.keys()
    assert {k for k in old if old[k]!=new[k]}=={"effective.json","dwm/train/run_matrix.py"}


def test_deployment_requires_downloaded_product_hashes(tmp_path):
    p=tmp_path/"enc"/"rnd128_s0"
    p.mkdir(parents=True)
    for name in rx.PRODUCTS:
        (p/name).write_bytes(b"ok")
    (tmp_path/"progress.log").write_bytes(b"ValueError: pairing lost\n")
    (tmp_path/"receipts.jsonl").write_bytes(b"{}\n")
    receipt=tmp_path/"received.json"
    files=[dict(name=f.relative_to(tmp_path).as_posix(),sha256=file_sha(f),size=f.stat().st_size)
           for f in tmp_path.rglob("*") if f.is_file()]
    receipt.write_bytes(canonical(files))
    record={"sha256":file_sha(receipt)}
    rx.inventory(tmp_path,record,["rnd128_s0"],complete=False)
    with pytest.raises(ValueError):
        rx.inventory(tmp_path,record,["rnd128_s0"],complete=True)
    (p/"final.pt").write_bytes(b"no")
    with pytest.raises(ValueError,match="altered file"):
        rx.inventory(tmp_path,record,["rnd128_s0"],complete=False)


def test_history_requires_read_only_verified_directories(tmp_path):
    from dwm.registry.records import tree,sha
    d=tmp_path/"dwm-code"
    m=tmp_path/"melee-llm-dwm"
    for folder in (d,m):
        folder.mkdir()
        (folder/"example.py").write_text("i=1\n")
    expected=sha({"DWM":tree(d),"MD":tree(m)})
    with pytest.raises(ValueError):
        matrix_archive.check_directory(tmp_path,expected,historical=True)
    paths=[tmp_path,*tmp_path.rglob("*")]
    original={x:x.stat().st_mode for x in paths}
    try:
        for path in paths:
            path.chmod(original[path]&~0o222)
        assert matrix_archive.check_directory(tmp_path,expected,historical=True)==d
        with pytest.raises(ValueError):
            matrix_archive.check_directory(tmp_path,"0"*64,historical=True)
    finally:
        for path in paths:
            path.chmod(original[path])


def test_provider_billing_never_decreases_reservation():
    entries=[dict(event="reserved",lease="ours"),dict(event="closed",lease="ours",charged_upper_usd=1)]
    limit=lease.remaining(entries)
    for amount,want in ((.1,limit),(1.,limit),(1.6,limit-.6)):
        bill=dict(event="provider_billing",lease="ours",totals={"totalAmount":amount})
        assert lease.remaining(entries+[bill,bill])==pytest.approx(want)
    with pytest.raises(ValueError):
        lease.remaining(entries+[dict(bill,lease="different")])
