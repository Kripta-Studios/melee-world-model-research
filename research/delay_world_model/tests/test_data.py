"""T-ALIGN-01..03 and T-DATA-01..03/09, including the actual permitted replays."""
import ast
import json
import os
from pathlib import Path
import random

import numpy as np
import pytest

from dwm.data import alignment, leak, windows as w
from dwm.registry import access
from dwm.registry.records import sha


def synthetic(n=1024, games=1):
    raw = np.broadcast_to(np.arange(n,dtype=np.float32)[:,None,None], (n,2,33)).copy()
    raw[:,1,18:32] += 10000
    return w.ArrayBlock([raw.copy() for _ in range(games)])


def test_known_jump_filter_fixture():
    t = np.arange(120)
    action = np.full((120,2), 14, int)
    buttons = np.zeros_like(action)
    buttons[[2,15,28,40,52,68,85,100,119],0] = 0x400
    buttons[15:18,0] |= 0x800
    # Guard the negative frame, boundary, held inputs and prior grounded state.
    t[15] = -1
    action[27,0] = 24
    action[[2,15,28,40,53,66],0] = 24
    action[99,0] = 99
    action[12,1], buttons[6,1] = 24, 0x800
    assert alignment.jump_lags(t,buttons,action) == {0:1, 1:1, -2:1, "none":1, 6:1}


@pytest.mark.data
def test_jump_edge_alignment_filters():
    test_known_jump_filter_fixture()
    expected = json.loads((access.registry()/"baselines/jump_e0_train_va.json").read_bytes())
    result = alignment.restricted()
    assert result == expected and result["games"] == {"train":180,"val_a":10}
    assert result["count"] > 0 and result["lags"]["0"] > 0
    assert result["count"] == sum(result["lags"].values())


def test_window_alignment():
    from own import data as original
    blk = synthetic()
    anchor = np.array([4,100,155,190])
    d = np.array([0,2,12,6])
    sel = w.Selection(np.zeros(4,int), anchor, np.zeros(4,int), d)
    batch = w.sample_windows(blk,None,4,selection=sel)
    assert batch["win61"].shape == (4,16,2,61)
    assert batch["own_queue"].shape == (4,12,15)
    np.testing.assert_array_equal(batch["D"],d)
    np.testing.assert_array_equal(batch["history_mask"],anchor[:,None]+np.arange(-15,1)>=0)
    assert not batch["win61"][~batch["history_mask"]].any()
    assert not batch["own_queue"][~batch["queue_mask"]].any()
    assert "opp_seq_true" not in batch
    for b,(f,delay) in enumerate(zip(anchor,d)):
        q = batch["own_queue14"][b,batch["queue_mask"][b]]
        assert q.shape == (delay,14)
        np.testing.assert_array_equal(q,np.tile(np.arange(f+1,f+delay+1)[:,None],(1,14)))
        assert np.all(batch["own_queue"][b,:delay,14] == 1)
        assert np.all(batch["u_star"][b] == f+delay+1)
        for i in range(1,13):
            assert batch["target_mask"][i][b] == (i <= delay)
            assert batch["targets"][i][b,0,0] == (f+i if i<=delay else 0)
    # Independent reference, unmodified training implementation in MD/train/own.
    frames = np.zeros(1024,dtype=[("pad","f4",(14,)),("f","i4")])
    frames["f"] = np.arange(1024)
    frames["pad"] = np.arange(1024)[:,None]
    for delay in (0,2,12):
        items = original.windows(frames,dict(character=1,opponent=1,stage=31,rank=0,won=True),
                                 [delay],random.Random(1))
        first = next(items)
        f = first["frames"]["f"].astype(int)
        sel = w.Selection(np.zeros_like(f), f, np.zeros_like(f), np.full_like(f,delay))
        ours = w.sample_windows(blk,None,len(f),selection=sel)
        np.testing.assert_array_equal(ours["u_star"],first["target"])
        last = ours["own_queue14"][:,delay-1] if delay else ours["win61"][:,-1,0,18:32]
        np.testing.assert_array_equal(last,first["pad"])


def test_state_horizon_is_D_not_D_plus_1():
    blk = synthetic()
    for d in (0,1,2,6,12):
        b = w.sample_windows(blk,None,1,selection=w.Selection(*map(np.array, [[0],[350],[0],[d]])),oracle=True)
        final = b["targets"][d] if d else b["win61"][:,-1]
        assert final[0,0,0] == 350+d and b["u_star"][0,0] == 351+d
        chain = np.arange(d+1)[None,:,None]+10351
        truncated = w.state_chain(chain,d)
        assert truncated.shape[-2] == d
        np.testing.assert_array_equal(truncated[0,:,0],b["opp_seq_true"][0,:d,0])
        assert not b["opp_seq_true"][0,d:].any()


@pytest.mark.data
def test_splits_disjoint_by_metadata():
    meta = leak.inventory()
    assert meta["counts"] == {"train":2199,"val_a":163,"val_b":170,"test":1128,"independent":822}
    c = leak.Catalog()
    assert len(set(g["sha1"] for g in c.selection("train")+c.selection("val_a"))) == 2362
    assert len(c.selection("rpar_val_a")) == 60
    assert all(leak.partition(g["sha1"]) == "val_a" for g in c.selection("rpar_val_a"))
    assert [g["sha1"] for g in c.selection("val_a",128)] == sorted(g["sha1"] for g in c.selection("val_a"))[:128]


def test_load_cache_rejects_test_without_flag(tmp_path, monkeypatch):
    legacy = leak.e1_module("data")
    e = leak.authority()
    (tmp_path/"index.json").write_text(json.dumps(dict(split_key=e.SPLIT_KEY,games=[dict(split="test")])))
    def spy(*a, **k):
        pytest.fail("mapped data before access check")
    monkeypatch.setattr(np,"load",spy)
    monkeypatch.setattr(np,"memmap",spy)
    with pytest.raises(e.TestSplitAccess):
        legacy.load_cache(str(tmp_path))
    for split in ("test","retired","independent","E0","E1"):
        with pytest.raises(access.AccessDenied):
            w.load_cache(split)
    if not access.opened("STOP-B"):
        with pytest.raises(access.AccessDenied):
            w.load_cache("val_b")
    for path in (Path(os.environ["DWM"])/"dwm").rglob("*.py"):
        tree = ast.parse(path.read_text())
        assert not any(isinstance(n,ast.keyword) and n.arg == "allow_test" for n in ast.walk(tree)), path
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and getattr(n.func,"attr",getattr(n.func,"id",None))=="load_cache":
                assert len(n.args) <= 1, path


def test_anchor_margins():
    block = synthetic(700,20)
    block.games[1]["sha1"],block.games[0]["sha1"] = block.games[0]["sha1"],block.games[1]["sha1"]
    rng = np.random.default_rng(20261212)
    expected = np.array([(i, f) for i in [1,0,*range(2,20)] for f in rng.choice(
        np.arange(135,700-120-19,4),16,replace=False)])
    for d in (0,1,2,4,6,12,18):
        a,b = w.eval_anchors(block,d), w.eval_anchors(block,d)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,expected)
        assert np.all(a[:,1] >= 135) and np.all(a[:,1]+19 < 700-120)
        assert len(np.unique(a,axis=0)) == 16*20
    with pytest.raises(ValueError):
        w.eval_anchors(synthetic(300),2)


@pytest.mark.data
def test_nc33_plus_items_to_nc61():
    old, e = leak.e1_module("data"), leak.authority()
    catalog = leak.Catalog()
    with w.load_cache("rpar_train",limit=10,catalog=catalog,packed=False) as blk:
        rng = np.random.default_rng(20261212)
        tested = 0
        for i, g in enumerate(blk.games):
            # Historical Block is restricted to this one authorized game.
            fields = blk.raw(i,0,g["n"])
            x = e.raw_rows(fields)
            expected = old.Block(fields,[dict(g,start=0)]).R.numpy()
            indices = rng.integers(135,g["n"]-140,size=100)[:,None]+np.arange(-15,1)
            ours = w.to_nc61(x[indices],fields["projectiles"][indices])
            np.testing.assert_array_equal(ours,expected[indices])
            import torch
            ports = rng.integers(2,size=len(ours))
            reference = old.persp(torch.from_numpy(expected[indices]),torch.from_numpy(ports))
            np.testing.assert_array_equal(w.perspective(ours,ports),reference.numpy())
            tested += len(ours)
        assert tested == 1000
    base = json.loads((catalog.base/"index.json").read_bytes())
    for col in ("sha1","start","n","stage"):
        side = json.loads((catalog.side/"index.json").read_bytes())
        side["games"][0][col] = "0"*40 if col=="sha1" else side["games"][0][col]+1
        with pytest.raises((ValueError,access.AccessDenied)):
            leak.alignment(base,side)


def test_sampling_cannot_cross_games():
    blk = synthetic(700,4)
    for i,rows in enumerate(blk.rows):
        rows[:,:,0] += 1000*i
    for _ in range(2):
        sample = w.sample_windows(blk,np.random.default_rng(44),1024,oracle=True)
        end = sample["win61"][:,-1,0,0]
        np.testing.assert_array_equal(end//1000,sample["win61"][:,0,0,0]//1000)
        assert np.all(end%1000 >= 135) and np.all(end%1000 + 13 < 700-120)
        assert set(sample["D"].tolist()) == set(w.D_TRAIN)
        for i,labels in sample["targets"].items():
            mask = sample["target_mask"][i]
            np.testing.assert_array_equal(labels[mask,0,0],end[mask]+i)
            assert not labels[~mask].any()
        assert np.isfinite(sample["win61"]).all()
    with pytest.raises(IndexError):
        w.sample_windows(blk,None,1,selection=w.Selection(*map(np.array, [[0],[695],[1],[6]])))


def test_unapproved_source_fails_before_load(monkeypatch, isolated):
    def fail(*a, **k):
        pytest.fail("raw access")
    for name in ("val_b","rpar_val","E1","unknown"):
        monkeypatch.setattr(w,"Catalog",fail)
        with pytest.raises(access.AccessDenied):
            w.load_cache(name)

@pytest.mark.data
def test_e1_common_anchor_support_and_guard():
    """Exercise all 128 permitted evaluation games using only their metadata."""
    catalog = leak.Catalog()
    with w.load_cache("val_a", limit=128, packed=False, catalog=catalog) as va:
        anchors = w.eval_anchors(va, 0)
        np.testing.assert_array_equal(anchors, w.eval_anchors(va, 12))
        rng = np.random.default_rng(20261212)
        expected = np.asarray([(i,f) for i,g in enumerate(va.games)
                               for f in rng.choice(np.arange(135,g["n"]-139,4),16,replace=False)])
        np.testing.assert_array_equal(anchors, expected)
        assert anchors.shape == (2048,2) and len(np.unique(anchors,axis=0)) == 2048
        if not access.opened("STOP-5"):
            with pytest.raises(access.AccessDenied):
                from dwm.contract import D_HELD
                w.eval_anchors(va, D_HELD[0])
        with pytest.raises(ValueError):
            w.eval_anchors(va, 0, margin=119)
        assert va._raw is None and va._packed is None


@pytest.mark.data
def test_derivative_integrity_and_prefix(tmp_path, monkeypatch):
    """Build and corrupt a disposable two-game copy. Never write into a source cache."""
    catalog = leak.Catalog()
    monkeypatch.setenv("E0_DATA",str(tmp_path))
    (tmp_path/"cache").mkdir()
    with w.load_cache("rpar_train", limit=2, packed=False, catalog=catalog) as src:
        desc = w.destination(src)
        assert desc.is_relative_to(tmp_path)
        pairs = np.array([0,1,1,0])
        times = np.array([[135,136],[143,144],[150,151],[143,144]])
        before = src.gather(pairs,times)
        w.pack(src)
        assert src._packed is not None
        np.testing.assert_array_equal(before,src.gather(pairs,times))
        with w.load_cache("rpar_train",limit=1,packed=False,catalog=catalog) as child:
            child.use_prefix(src)
            np.testing.assert_array_equal(before[:1],child.gather(pairs[:1],times[:1]))
            assert len(child._packed) == src.games[0]["n"]
            with pytest.raises((IndexError, ValueError)):
                child.gather(pairs[1:2],times[1:2])
        with w.load_cache("val_a",limit=1,packed=False,catalog=catalog) as foreign:
            with pytest.raises(ValueError):
                foreign.use_prefix(src)
    old = (desc/"manifest.json").read_bytes()
    with (desc/"rows.npy").open("r+b") as dst:
        dst.seek(-1,2)
        b = dst.read(1)
        dst.seek(-1,2)
        dst.write(bytes([b[0]^1]))
    with pytest.raises(ValueError,match="packed data changed"):
        w.load_cache("rpar_train", limit=2, catalog=catalog)
    assert (desc/"manifest.json").read_bytes() == old


def test_copy_is_exclusive_and_seals_content(tmp_path,monkeypatch):
    from dwm.data import mirror
    from dwm.registry.records import file_sha,canonical
    monkeypatch.setenv("G",str(tmp_path))
    monkeypatch.setenv("DWM_DATA",str(tmp_path/"dwm-data"))
    src = tmp_path/"only-train"
    src.write_bytes(b"synthetic "*10)
    digest = file_sha(src)
    dst = mirror.locate("rpar_train", digest)
    mirror.copy_checked(src,dst,digest)
    assert src.read_bytes()==dst.read_bytes()
    assert not dst.stat().st_mode & 0o222
    mirror.copy_checked(src,dst,digest)
    src.write_bytes(b"another")
    with pytest.raises(ValueError):
        mirror.copy_checked(src,dst,file_sha(src))
    assert file_sha(dst)==digest
    with pytest.raises(ValueError):
        mirror.locate("rpar_train","../../")
    with pytest.raises(ValueError):
        mirror.locate("val_b",digest)
    link = tmp_path/"link"
    link.symlink_to(dst)
    with pytest.raises(ValueError):
        mirror.copy_checked(src,link,digest)
    ref = tmp_path/"pinned"
    ref.write_bytes(canonical({"digest":digest}))
    mirror.verify_pinned(ref,{"digest":digest})
    with pytest.raises(ValueError):
        mirror.verify_pinned(ref,{"digest":file_sha(src)})
    with pytest.raises(ValueError):
        mirror.check_capacity(mirror.BUDGET+1)
    from types import SimpleNamespace
    monkeypatch.setattr(mirror.shutil,"disk_usage",lambda path:SimpleNamespace(free=20<<30))
    with pytest.raises(OSError):
        mirror.check_capacity(1024)
    monkeypatch.setattr(w,"load_cache",lambda *a,**kw:pytest.fail("rejected before loader"))
    for split in ("val_b","rpar_val","test","independent","_"):
        with pytest.raises(access.AccessDenied):
            mirror.stage(split)
        with pytest.raises(access.AccessDenied):
            mirror.load(split)


def test_faynt_inputs_source_translation_and_pre_read_guard(tmp_path,monkeypatch):
    from dwm.data.faynt_inputs import translated_path,Originals
    digest = "a"*40
    for folder,relative in (("D:/melee-data\\parsed","parsed"),("D:/melee-data\\e1\\parsed","e1/parsed")):
        path = tmp_path/relative/(digest+".npz")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.touch()
        assert translated_path(dict(sha1=digest,source_dir=folder),tmp_path)==path.resolve()
    for folder in ("C:/temp","D:/other",r"D:/melee-data\parsed\..\parsed","D:/melee-data/test"):
        with pytest.raises(ValueError):
            translated_path(dict(sha1=digest,source_dir=folder),tmp_path)
    for split in ("val_b","test","rpar_val","retired","independent","val_a"):
        with pytest.raises(access.AccessDenied):
            Originals(split)
    loader = object.__new__(Originals)
    loader.split = "train"
    loader.authority = {}
    seen = []
    monkeypatch.setattr(Path,"read_bytes",lambda p:seen.append(p))
    with pytest.raises(access.AccessDenied):
        loader.read(dict(sha1=digest,split="val",source_dir="D:/melee-data/parsed"))
    assert not seen


def test_faynt_inputs_synthetic_alignment_and_own_codec():
    from dwm.data import faynt_inputs as a6
    from melee_llm.bots.bot_faynt import controller_of
    from dwm.data.faynt_parity import flat
    ad = leak.e1_module("adapter_faynt")
    fields = set(ad._A6_GAME_KEYS).union(ad.E.CONT,a6.NOMINAL)
    n = 300
    columns = {k:np.zeros((n,2),np.float32) for k in fields}
    columns.update(frame_id=np.arange(-3,n-3),meta_json=json.dumps({"ports":[0,3]}))
    for k in ("flags4","buttons","buttons_phys"):
        columns[k] = columns[k].astype(np.int64)
    columns["action"][:] = 14
    columns["character"][:] = 1
    columns["facing"][:] = 1
    columns["pos_x"][:] = np.arange(n)[:,None]
    columns["joy_x"][:] = np.arange(n)[:,None]/n
    columns["trigger"][:] = .34
    columns["buttons"][:] = 0x100
    columns["buttons_phys"][:] = 0x10
    columns["item_row"] = np.array([4,4,5])
    columns["item_owner"] = np.array([3,0,3])
    columns["item_spawn_id"] = np.array([8,3,8])
    for key in a6.ITEM_NAMES:
        columns.setdefault(key,np.arange(3)+1)
    g = a6.A6Game(columns,stage=31,adapter=ad)
    assert g.n==n-3 and np.array_equal(g.item_ids[1,:2],[8,3])
    assert np.array_equal(g.item_ids[2,:2],[8,-1])
    assert g.rows[1,0,34]==0 and g.rows[1,0,41]==1
    f = np.array([[0,1,2],[60,61,62]])
    d,p = np.array([[0],[6]]),np.array([[1],[0]])
    b = g.bc(f,p,d)
    assert not b["extra"]["queue_mask"][0].any()
    assert np.all(b["extra"]["queue_mask"][1].sum(-1)==6)
    assert b["extra"]["history_mask"][0,0].sum()==1
    assert b["game"]["p0"]["controller"]["buttons"]["A"].all()
    assert not b["game"]["p0"]["controller"]["buttons"]["Z"].any()
    np.testing.assert_array_equal(b["game"]["p0"]["x"],f+3)
    for val,add in ((b["game"]["p0"]["controller"],0),(b["target"],1)):
        expected = np.float32(columns["joy_x"][f+3+d+add,p])/2+np.float32(.5)
        np.testing.assert_array_equal(val["main_stick"]["x"],expected)
    packed = np.array([.1243,.7534,.037,.991,.33333,1.,1.,0.,0.,1.,0.,0.,0.],np.float32)
    exact = controller_of(packed)
    recovered = g.game(np.array(60),np.array(1),last_chosen13=packed)["p0"]["controller"]
    for k,v in flat(exact):
        np.testing.assert_array_equal(v,dict(flat(recovered))[k])
    # Poison the rival, future state fields, own label and everything after the label.
    before = g.bc(np.array([60]),0,6)
    g.columns["pos_x"][61:]+=999
    g.columns["joy_x"][61:,1]+=99
    g.columns["joy_x"][67:,0]+=.5
    g.rows[61:,1] = -70.
    g.rows[61:,0,:18] = 400.
    g.rows[67:,0,18:32] = 50.
    after = g.bc(np.array([60]),0,6)
    for group in ("game","extra"):
        for key,value in flat(before[group]):
            np.testing.assert_array_equal(value,dict(flat(after[group]))[key])
    assert not np.array_equal(before["target"]["main_stick"]["x"],after["target"]["main_stick"]["x"])
    with pytest.raises(ValueError):
        g.bc(np.array([60]),0,18)


@pytest.mark.data
def test_faynt_inputs_from_original_train_files():
    from dwm.data.faynt_parity import replay_panel
    out = replay_panel()
    assert out["total"]>0
    assert len(out["files"])>=6
    assert any(v["active_projectiles"]>0 for v in out["files"].values())
    assert all(v["failures"]==0 for v in out["fields"].values())
    assert out["fields"]["fod_platforms.left"]["availability"]=="absent"


@pytest.mark.data
@pytest.mark.sim
def test_faynt_inputs_parity_by_field(fx_trace):
    from dwm.data.faynt_parity import publish
    out = publish(fx_trace)
    assert out["parser"]["seat_frames"]==8000
    assert not out["errors"],out["errors"]
    for part in ("fields","own_feedback"):
        for k,r in out["parser"][part].items():
            if k.startswith("fod_platforms."):
                assert r["compared"]==0 and r["availability"]=="absent"
                continue
            assert r["compared"]==r["expected"]==8000
            if r["availability"]=="reproducible":
                assert r["atol"]==0 and r["exact_mismatches"]==0
            else:
                assert r["availability"]=="approximate" and 0<r["atol"]<=np.finfo(np.float32).eps
                assert not r["identity_on_observed_values"]
    assert out["parser"]["fields"]["p0.x"]["nonzero"]>0
    assert out["availability"]["projectile_identity"].startswith("recorded spawn_id")


def test_simlog_rejects_reserved_rivals(isolated, monkeypatch):
    """T-DATA-04. Exercise the guard with a synthetic registry and no player files."""
    from dwm.data import simlog
    from simlog_cases import inventory

    rivals = inventory(isolated["DWM_REG"])
    simlog.check_rival("phillip:plat/FOX", rivals["plat"]["sha256"])
    local = "faynt:10M-Base,delay=1,own=1,tape=1/FOX"
    simlog.check_rival(local, sha("base"))
    for name in ("fox_d18_ditto_v4", "fox_d18_imitation_v3", "held_fixture"):
        digest = rivals[name]["sha256"]
        with pytest.raises(ValueError, match="reserved"):
            simlog.check_rival(f"phillip:{name}/FOX", digest)
        with pytest.raises(ValueError, match="reserved"):
            simlog.check_rival(f"phillip:{name}/FOX")
        # A non-Phillip spec has no expected remote hash to mismatch. It must
        # be the reservation by identity that rejects this alias.
        with pytest.raises(ValueError, match="reserved"):
            simlog.check_rival(local, digest)
        with pytest.raises(ValueError, match="reserved"):
            simlog.check_rival(local, rivals[name]["batched_sha256"])
    folder = isolated["G"] / "dwm-simlog"
    monkeypatch.setenv("DWM_SIMLOG_DIR", str(folder))
    for spec, kind in (("phillip:held_fixture/FOX", "phillip"), (local, "faynt")):
        target = folder / kind
        with pytest.raises(ValueError, match="reserved"):
            simlog.SimLog(target, match_configs=[dict(seed=20008, stage=31)], metadata=[{}],
                          delays=[(0, 1)], kinds=[("present", kind)], rival_spec=spec,
                          rival_sha=rivals["held_fixture"]["sha256"])
        assert not target.exists()


@pytest.fixture(scope="module")
def simlog_games(tmp_path_factory):
    """One native run per match. Each assertion uses the reloaded fragments."""
    from dwm.fixtures import require_fixtures
    from simlog_cases import DELAYS, inventory, recordings

    require_fixtures()
    folder = tmp_path_factory.mktemp("simlog")
    registry = folder / "registry"
    registry.mkdir()
    inventory(registry)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DWM_SIMLOG_DIR", str(folder))
        patch.setattr(access, "registry", lambda: registry)
        cases = list(recordings(folder))
    assert len(cases) == 8
    assert sorted(ref["cfg"].seed for _, ref in cases) == list(range(20008, 20016))
    assert {ref["delays"][0] for _, ref in cases} == set(DELAYS)
    assert {ref["delays"][1] for _, ref in cases if not ref["remote"]} == set(DELAYS)
    assert sum(ref["remote"] for _, ref in cases) == 1
    return cases


@pytest.mark.sim
def test_simlog_schema_and_application_frame(simlog_games):
    """T-DATA-05. Include reset, every emission and the final post-step observation."""
    from simlog_cases import check_game

    for game, reference in simlog_games:
        check_game(game, reference)


@pytest.mark.sim
def test_second_perspective_rebuilds_own_queue(simlog_games):
    """T-DATA-08. A causal second perspective needs that port's real delay and choices."""
    from simlog_cases import check_second

    for game, reference in simlog_games:
        check_second(game, reference)


