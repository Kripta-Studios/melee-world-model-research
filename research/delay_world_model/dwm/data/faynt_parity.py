"""Independent, field-level comparison of processed A6 data and FX-TRACE."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np

from dwm.data import faynt_inputs as fit, leak, windows
from dwm.registry.records import canonical, file_sha, publication, sha

PRE_KEYS = dict(buttons="processed_buttons",buttons_phys="buttons",joy_x="main_x",joy_y="main_y",
                cstick_x="c_x",cstick_y="c_y",trigger="trigger",trig_l_phys="l",trig_r_phys="r")
POST_KEYS = dict(pos_x="x",pos_y="y",vel_air_x_self="speed_air_x",vel_y_self="speed_y",
                 vel_x_attack="speed_attack_x",vel_y_attack="speed_attack_y",
                 vel_ground_x_self="speed_ground_x",hitlag_left="hitlag",hitstun_left="misc_as",
                 jumps_left="jumps",**{k:k for k in ("character","action","action_frame","facing",
                      "percent","shield","stocks","flags4","hurtbox","airborne")})
ITEM_MAP = dict(item_type="type",item_owner="owner",item_state="state",item_spawn_id="spawn_id",
                item_timer="timer",item_pos_x="x",item_pos_y="y",item_vel_x="vel_x",item_vel_y="vel_y")


def events_as_a6(trace,lane):
    """Build the candidate from PreFrame/PostFrame bytes, independently of libmelee."""
    from melee_llm.sim import slippi
    n = len(trace["obs"])
    raw = {name:np.zeros((n,2),np.int64 if name in ("buttons","buttons_phys","flags4") else np.float32)
           for name in (*PRE_KEYS,*POST_KEYS)}
    ids = trace["obs"][:,lane]["frame_id"].astype(np.int64)
    objects = {k:[] for k in fit.ITEM_NAMES}
    sizes = None
    for i,f in enumerate(ids):
        a,b = trace["offsets"][2*i+lane:2*i+lane+2]
        sizes,events = slippi.decode(trace["events"][a:b].tobytes(),sizes)
        seen = set()
        for code,fields in events:
            if fields["frame"]!=f:
                raise ValueError("event and state are misaligned")
            if code==slippi.ITEM:
                objects["item_row"].append(i)
                for k,v in ITEM_MAP.items():
                    objects[k].append(fields[v])
                continue
            if fields["follower"]:
                raise ValueError("unexpected follower on Fox fixture")
            port = fields["port"]
            if port not in (0,1) or (port,code) in seen:
                raise ValueError("invalid physical port or duplicate frame")
            seen.add((port,code))
            keys = PRE_KEYS if code==slippi.PRE else POST_KEYS
            for key,source in keys.items():
                raw[key][i,port] = fields[source]
        if seen!={(p,c) for p in (0,1) for c in (slippi.PRE,slippi.POST)}:
            raise ValueError("incomplete Slippi row")
    raw["frame_id"] = ids
    raw["meta_json"] = json.dumps(dict(ports=[0,1]))
    for k,v in objects.items():
        raw[k] = np.asarray(v,np.int64 if k in ("item_row","item_type","item_state","item_spawn_id",
                                                "item_owner") else np.float32)
    return raw


def flat(thing,path=""):
    if hasattr(thing,"_asdict"):
        thing = thing._asdict()
    if isinstance(thing,dict):
        for k,v in thing.items():
            yield from flat(v,(path+"." if path else "")+k)
    else:
        yield path,np.asarray(thing)


def flatten_game(game):
    """Expand all 15 tracked slots, just as in the parser's named tuple."""
    values = {}
    for key,v in flat(game):
        if key.startswith("items."):
            for i in range(15):
                values[f"items.item_{i}."+key.split(".")[1]] = v[...,i]
        else:
            values[key] = v
    return values


def classification(key):
    if key.startswith("fod_platforms."):
        return "absent", None
    # The Slippi parser rescales a cast float. The conversion in A6 is float32.
    if ".stick." in key or ".main_stick." in key or ".c_stick." in key:
        return "approximate",float(np.finfo(np.float32).eps)
    return "reproducible",0.


def compare(fields,actual,reference,*,available=None):
    if set(actual)!=set(reference):
        raise AssertionError(("different schemas",sorted(set(actual)^set(reference))))
    for k,t in reference.items():
        a = np.asarray(actual[k])
        b = np.asarray(t)
        if a.shape!=b.shape:
            raise AssertionError((k,a.shape,b.shape))
        classification_name,tol = classification(k)
        covered = (np.ones_like(a,dtype=bool) if available is None or k not in available
                   else np.broadcast_to(available[k],a.shape))
        rec = fields.setdefault(k,dict(availability=classification_name,atol=tol,rtol=0,
                      dtype=str(a.dtype),expected=0,compared=0,eligible=0,exact_mismatches=0,
                      nonzero=0,max_abs_error=0.,failures=0))
        rec["expected"]+=int(b.size)
        if classification_name=="absent":
            if np.count_nonzero(a):
                raise AssertionError("FoD must be explicitly unavailable")
            continue
        rec["eligible"]+=int(covered.sum())
        aa = a[covered].astype(np.float64)
        bb = b[covered].astype(np.float64)
        if not (np.isfinite(aa).all() and np.isfinite(bb).all()):
            raise ValueError("nonfinite parser comparison")
        err = np.abs(aa-bb)
        rec["compared"]+=int(err.size)
        rec["max_abs_error"] = max(rec["max_abs_error"],float(err.max(initial=0)))
        rec["nonzero"]+=int(np.count_nonzero(bb))
        rec["exact_mismatches"]+=int(np.count_nonzero(err))
        rec["failures"]+=int((err>tol).sum())


def trace_panel(trace,adapter):
    from dwm.fixtures import COUNT
    from melee_llm.bots.server import Replayer
    from melee_llm.bots.bot_faynt import controller_of,NEUTRAL_PAD
    from slippi_db.parse_libmelee import Parser
    if trace["obs"].shape!=(COUNT,2) or COUNT!=2000:
        raise ValueError("expected the registered two-lane FX-TRACE")
    fields,own_fields = {},{}
    n,active = 0,0
    for lane,stage in enumerate((31,32)):
        cols = events_as_a6(trace,lane)
        candidate = fit.A6Game(cols,stage=stage,adapter=adapter,first=int(cols["frame_id"][0]),
                               expected=COUNT)
        all_f = np.arange(COUNT)
        truth = [{},{}]
        own = [{},{}]
        readers = [Parser(ports=(1,2)),Parser(ports=(2,1))]
        decoder = Replayer()
        for i in range(COUNT):
            start,end = trace["offsets"][2*i+lane:2*i+lane+2]
            gs = decoder.feed([("game_event",trace["events"][start:end].tobytes())])
            if (gs is None or gs.frame!=candidate.ids[i] or
                    gs.stage.value!=adapter.stage_value(stage) or sorted(gs.players)!=[1,2]):
                raise AssertionError(("unaligned parser trace",lane,i))
            observed = sorted(int(o.spawn_id) for o in gs.projectiles)
            expected = sorted(int(k) for k in candidate.item_ids[i] if k>=0)
            if observed!=expected:
                raise AssertionError(("different projectile identities",lane,i,observed,expected))
            active+=len(observed)
            for p,reader in enumerate(readers):
                ref = reader.get_game(gs)
                for name,val in flat(ref):
                    truth[p].setdefault(name,[]).append(val.item())
                chosen = NEUTRAL_PAD if i==0 else trace["chosen"][i-1,lane,p]
                for name,val in flat(controller_of(chosen),"p0.controller"):
                    own[p].setdefault(name,[]).append(val.item())
                n+=1
        for p in (0,1):
            values = flatten_game(candidate.game(all_f,p))
            source = {k:np.asarray(v) for k,v in truth[p].items()}
            compare(fields,values,source)
            feedback = np.concatenate((np.asarray(NEUTRAL_PAD,dtype=np.float32)[None],
                                       trace["chosen"][:-1,lane,p]),axis=0)
            corrected = candidate.game(all_f,p,last_chosen13=feedback)
            own_source = {k:np.asarray(v) for k,v in own[p].items()}
            compare(own_fields,dict(flat(corrected["p0"]["controller"],"p0.controller")),own_source)
    if n!=COUNT*4 or len(fields)<130 or len(own_fields)!=13:
        raise AssertionError("incomplete coverage")
    for group in (fields,own_fields):
        for key,row in group.items():
            if row["expected"]!=n or row["compared"]!=row["eligible"]:
                raise AssertionError("incomplete coverage "+key)
            row["all_zero_reference"] = row["nonzero"]==0
            row["identity_on_observed_values"] = (row["availability"]=="reproducible" and
                               row["compared"]==n and row["exact_mismatches"]==0)
            if key.startswith("items.") and active==0 or key.startswith("randall.") or ".nana." in key:
                row["identity_on_observed_values"] = False
                row["scope"] = "no active examples on this trace"
    return dict(seat_frames=n,fields=fields,own_feedback=own_fields,
                projectile_observations=active,reference="slippi_db.parse_libmelee.Parser via Replayer",
                input="raw Slippi pre/post/item events, independently decoded")


def replay_panel():
    """Check original A6 controls independently of the cache and compare NC61 separately."""
    from dwm.registry import access
    from dwm.data.leak import Catalog
    import melee
    catalog = Catalog()
    src = fit.Originals("train",catalog)
    records = src.games
    source_files = {}
    raw_fields = {}
    # Exercise both path layouts and every tournament stage, including FoD/Yoshi.
    which = sorted({next(i for i,r in enumerate(records) if r["stage"]==stage)
                    for stage in windows.STAGES} |
                   {next(i for i,r in enumerate(records) if r["source_dir"]==folder)
                    for folder in {r["source_dir"] for r in records}})
    total = 0
    with windows.ReplayBlock(catalog,"train") as cache:
        for i in which:
            r = records[i]
            sample = src.read(r)
            np.testing.assert_array_equal(sample.ids,np.arange(r["n"]))
            # Check all rows and both ports. No derivative is used as the label for BC.
            expected = cache.gather(np.array([i]),np.arange(r["n"])[None])[0]
            np.testing.assert_array_equal(sample.rows,expected)
            access.require("train",phase="F4-01",game_sha=r["sha1"])
            path = fit.translated_path(r)
            if sample.source_sha!=file_sha(path):
                raise ValueError("NPZ mutated during comparison")
            with np.load(path,allow_pickle=False) as archive:
                pos = np.flatnonzero(archive["frame_id"]>=0)
                data = {k:archive[k][pos] for k in src.ad._A6_GAME_KEYS}
                raw_ids = archive["frame_id"][pos]
                if "item_row" in archive.files:
                    rows = archive["item_row"]
                    lookup = archive["item_spawn_id"]
                    sets = {}
                    for row,spawn in zip(rows,lookup,strict=True):
                        sets.setdefault(int(row),set()).add(int(spawn))
                    for f,j in enumerate(pos):
                        ids = set(int(x) for x in sample.item_ids[f] if x>=0)
                        if ids!=sets.get(int(j),set()):
                            raise AssertionError(("bad A6 projectile identity",i,f))
            for p in (0,1):
                indices = np.arange(135,r["n"]-135,29)
                game = flatten_game(sample.game(indices,p))
                expected = {}
                for f in indices:
                    # Independent E1 path, directly from original processed columns.
                    ref = src.ad.a6_frame_to_game({**{k:v[f] for k,v in data.items()},
                                 "frame_id":raw_ids[f]},stage_external=r["stage"],perspective=(p,1-p),
                                 stage_value_fn=lambda x:melee.Stage[x].value,
                                 randall_fn=melee.randall_position)
                    for key,v in flat(ref):
                        if not key.startswith("items."):
                            expected.setdefault(key,[]).append(v.item())
                first = {k:v for k,v in game.items() if not k.startswith("items.")}
                compare(raw_fields,first,{k:np.asarray(v) for k,v in expected.items()})
                # Verify both supervised indices independently using original fields.
                d = np.resize([0,1,2,4,6,12],len(indices))
                b = sample.bc(indices,p,d)
                for ctrl,offset in ((b["game"]["p0"]["controller"],0),(b["target"],1)):
                    at = indices+d+offset
                    np.testing.assert_array_equal(ctrl["shoulder"],data["trigger"][at,p].astype(np.float32))
                    for key,mask in zip(fit.BUTTONS,fit.MASKS,strict=True):
                        np.testing.assert_array_equal(ctrl["buttons"][key],(data["buttons"][at,p]&mask)!=0)
                    for key,original in (("main_stick","joy"),("c_stick","cstick")):
                        for axis in ("x","y"):
                            x = data[f"{original}_{axis}"][at,p].astype(np.float32)
                            np.testing.assert_array_equal(ctrl[key][axis],x/np.float32(2)+np.float32(.5))
                bound = windows.Selection(np.full(len(d),i),indices,np.full(len(d),p),d)
                wm = windows.sample_windows(cache,None,len(d),selection=bound)
                for k,v in windows.model_inputs(wm).items():
                    np.testing.assert_array_equal(v,b["extra"][k])
                total+=len(indices)
            source_files[r["sha1"]] = dict(directory=r["source_dir"],stage=r["stage"],
                  frames=sample.n,sha256=sample.source_sha,countdown_rows=int(pos[0]),
                  active_projectiles=int(sample.items["exists"].sum()),sidecar_drops=sample.dropped)
    if {r["stage"] for r in source_files.values()}!=set(windows.STAGES) or total==0:
        raise AssertionError("insufficient A6 evidence")
    if len({r["directory"] for r in source_files.values()})!=2:
        raise AssertionError("both Windows layouts are required")
    if any(v["failures"] or v["expected"]!=total for v in raw_fields.values()):
        raise AssertionError("original field check failed")
    return dict(schema="dwm-a6-bc/1",files=source_files,total=total,fields=raw_fields,
                queue_regime="proxy offline",controller="Faynt controller_of, processed A6 as chosen13 proxy",
                scope="A6 columns and E1 cache, independent live parser parity reported separately")


def publish(trace):
    from dwm.fixtures import locations
    from dwm.registry.records import code_revision
    from dwm.registry.runtime import preflight
    preflight()
    first = replay_panel()
    second = trace_panel(trace,leak.e1_module("adapter_faynt"))
    report = dict(schema="dwm-faynt-inputs/1",code_rev=code_revision(),npz=first,parser=second,
                  trace_sha256=file_sha(locations()[0]/"trace_v1.npz"),
                  availability=dict(fod="absent in A6, always filled with two zeros",
                    projectile_identity="recorded spawn_id in original A6, approximate in CacheItemTracker",
                    nana="absent, Fox scope only",randall="recomputed for Yoshi, outside FX-TRACE",
                    own="BC proxy offline, exact chosen13 on recorded SIM seats"),
                  errors={k:v["failures"] for part in ("fields","own_feedback")
                          for k,v in second[part].items() if v["failures"]})
    file = Path(os.environ["DWM_EXP"])/"F4"/("faynt_inputs_"+sha(report)[:16]+".json")
    if not file.exists():
        publication(file,canonical(report))
    if file.is_symlink() or file_sha(file)!=sha(report):
        raise ValueError("invalid parity report")
    print("A6 availability and parser coverage",file,sha(report))
    return report
