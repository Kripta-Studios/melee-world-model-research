"""Verify the WSL1 gate logs, technical prefixes and input equivalence, without scores.

Pass a sealed journal filename relative to experiments/F0. The journal binds
the checked command, exit and log SHA for each stage. The profile is not read.
"""
from argparse import ArgumentParser
import ast
import math
import os
from pathlib import Path
import re

from dwm.farm import sites, campaign, integrity
from dwm.registry import gates
from dwm.registry.records import records, code_revision, canonical, sha, file_sha, publication

REV = "58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6"
ARMS = ("A", "A0", "E-full", "E-matched", "Ea", "Es", "Xp", "Xz", "N2")
COUNTS = {"G-ARNES": (66, 14), "G-RNG": (4, 1), "G-ORACULOS": (4, 8), "G-SOMBRA": (37,),
          "G-ESTADISTICA": (1, 18), "G-SUPERVISOR": (39,), "G-VIGIA": (1,)}
STATUS = re.compile(r"\b\d+ (passed|failed|skipped|errors?|xfailed|xpassed)\b")
PASSED = re.compile(r"^=*\s*(\d+) passed(?:, \d+ (?:deselected|warnings?))* in ([\d.]+)s(?: \([\d:]+\))?\s*=*$")
HEX = re.compile(r"[0-9a-f]{64}")
ROOT = Path(os.environ["DWM_DATA"]) / "technical"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verified_log(journal):
    check(re.fullmatch(r"[a-zA-Z0-9_-]+_[a-f0-9]{16}\.json", journal), "journal path")
    path = integrity.experiment("F0") / journal
    check(path.resolve(strict=True) == Path(__file__).resolve().parent / journal, "journal directory")
    obj = integrity.strict_json(path.read_bytes())
    check(file_sha(path) == sha(obj) and path.stem.endswith("_" + sha(obj)[:16]), "journal digest")
    check(obj["scope"] == "T-F0-12" and obj["schema"] == "dwm/F0/journal/1", "journal type")
    results = []
    for item in obj["attempts"]:
        if item["exit"] != 0:
            continue
        name = item["log"]
        check(re.fullmatch(r"test-F0-12-WSL1-[A-Za-z0-9_-]+\.[A-Za-z0-9]{8}", name), "log path")
        f = ROOT / name
        check(f.resolve(strict=True) == f and f.stat().st_size == item["nbytes"], "wrong file")
        data = f.read_bytes()
        check(file_sha(f) == item["digest"] and data == f.read_bytes(), "log changed")
        lines = data.decode().splitlines()
        check("revision " + REV in lines and REV in item["printed_revisions"], "different source")
        results.append((item, lines))
    return sha(obj), results


def validate_shadow(lines):
    a, b = "T-SHADOW-01 checkpoint ", "T-SHADOW-02 checkpoint "
    native = "Es checkpoint evidence "
    first = [ast.literal_eval(x[len(a):]) for x in lines if x.startswith(a)]
    second = [ast.literal_eval(x[len(b):]) for x in lines if x.startswith(b)]
    traces = [integrity.strict_json(x[len(native):]) for x in lines if x.startswith(native)]
    check(len(first) == len(second) == len(traces) == 4, "incomplete checkpoint evidence")
    result = []
    for d, ra, rb, trace in zip((1, 6, 12, 18), first, second, traces, strict=True):
        expected = dict(D=d, pairs=10000, synthetic=d == 18)
        check(ra == dict(expected, cursors=["lag_end", "lag_restart", "main"]), "delayed cursor test")
        check(rb == dict(expected, es_mismatch_frames=0), "physical or canonical parity")
        check(len(trace) == 8, "eight lanes required")
        for t in trace:
            check(t["pairs"] == 1250 and t["method"] == "checkpoint/full/v1", "snapshot coverage")
            h = t["reference"]["original"]
            check(HEX.fullmatch(h) and h == t["projected"]["original"], "checkpoint mismatch")
        result.append(dict(**rb, native_evidence_sha256=sha(trace)))
    return result


def gate_report(inputs):
    commands = gates.commands()
    rows = records(gates.gate_log())
    out, shadow = {}, None
    check(set(COUNTS) == set(gates.PROFILE) | {"G-VIGIA"}, "unexpected gate list")
    for gate, counts in COUNTS.items():
        row = next(r for r in reversed(rows) if r["gate"] == gate and r["code_rev"] == REV)
        check(row["exit_code"] == 0 and row["passed"] is True and "identity" not in row, gate)
        check(row["command"] == commands[gate], "wrong command")
        marker = f"{gate} PASS {REV}"
        item, lines = [(item, lines) for item, lines in inputs if marker in lines][-1]
        check('dwm.registry.gates run "$gate"' in item["command"] and gate in item["command"], "gate loop")
        start, = [i for i, x in enumerate(lines) if x.startswith("launch " + gate + " ")]
        end, = [i for i, x in enumerate(lines) if x == marker]
        segment = lines[start + 1:end]
        summaries = [x for x in segment if STATUS.search(x)]
        check(row["summary"] == summaries and len(summaries) == len(counts), "summary count for " + gate)
        for expected, line in zip(counts, summaries, strict=True):
            m = PASSED.fullmatch(line)
            check(m and int(m[1]) == expected and float(m[2]) > 0, "pytest total for " + gate)
        # The 1-test child of G-ESTADISTICA is already counted by its parent.
        n = counts[-1] if gate == "G-ESTADISTICA" else sum(counts)
        out[gate] = dict(passed=n, log_sha256=item["digest"], evidence_sha256=sha(row), utc=row["fecha_utc"])
        if gate == "G-SOMBRA":
            shadow = validate_shadow(segment)
        print(gate, n, sha(row))
    check(sum(v["passed"] for k, v in out.items() if k != "G-VIGIA") == 191, "gate coverage")
    return out, shadow


def startup(lines):
    statuses = [s for s in lines if STATUS.search(s)]
    check(len(statuses) == 2, "wrong startup status count")
    for n, line in zip((9, 1), statuses, strict=True):
        m = PASSED.fullmatch(line)
        check(m and int(m[1]) == n and float(m[2]) > 0, "incomplete startup tests")
    prefixes = [integrity.strict_json(s) for s in lines if s.startswith("{") and '"technical_prefix"' in s]
    check(tuple(p["arm"] for p in prefixes) == ARMS, "wrong or incomplete prefix panel")
    from dwm.farm.historical import _EXPECTED
    for p in prefixes:
        arm = p["arm"]
        d = 0 if arm == "A0" else 12
        ticks = 128 + d
        first = 0 if arm in {"N2", "A0", "E-full"} else 12
        check(p["kind"] == "technical_prefix" and p["design_D"] == d and p["lanes"] == 8, arm)
        check(p["campaign_seed"] == 1 and p["ucf"] is True and p["seeds"] == list(range(20008, 20016)), arm)
        check(p["policy_ports"] == [1, 2] * 4 and len(p["stages"]) == 8, arm)
        keys = ("MB", "Arena/config.json", "Arena/model.safetensors")
        check(p["hashes"] == {k: _EXPECTED[k] for k in keys} and p["hashes"]["MB"] == sites.LIBRARY, arm)
        check(p["ticks"] == ticks and p["window_ticks"] == 128 and p["physical_frames"] == ticks * 8, arm)
        check(p["first_decision_tick"] == p["observation_delay"] == first, arm)
        check(p["policy_decisions"] == (ticks - first) * 8, arm)
        check(p["actuation_delay"] == (12 if arm == "N2" else 0), arm)
        check(p["emitted_choices"] == p["policy_decisions"] - p["pending_choices"], arm)
        check(p["pending_choices"] == (96 if arm == "N2" else 0), arm)
        for k in ("trajectory_sha256", "tape_sha256"):
            check(HEX.fullmatch(p[k]), arm)
        for k in ("fallback_frames", "wm_fail", "es_mismatch_frames", "pad_fill_steps"):
            check(p[k] == 0, arm + " " + k)
        check(math.isclose(p["prefix_fps"] * p["prefix_ms"] / 1000, p["physical_frames"]), arm)
        check(0 < p["tick_ms_p50"] <= p["tick_ms_p99"] and p["fps"] > 0 and p["load_ms"] > 0, arm)
        sh = p["shadow"]
        if arm in ("Es", "Xp", "Xz"):
            check(sh["batches"] == 128 and sh["frames"] == 1024 and 0 < sh["ms_total"] <= p["prefix_ms"], arm)
            check(sh["verified_pairs"] == (1024 if arm == "Es" else None), arm)
        else:
            check(sh is None, arm)
    check(sum(p["physical_frames"] for p in prefixes) == 9984, "frame total")
    check(sum(p["policy_decisions"] for p in prefixes) == 9408, "decision total")
    plat, = [s for s in lines if s.startswith("plat transport, fixture only ")]
    m = re.fullmatch(r"plat transport, fixture only 48 active seat frames (\d+) rss peak (\d+) commands ([0-9a-f]{64})", plat)
    check(m and int(m[1]) == 2140 and int(m[2]) > 0, "plat active-seat or RAM evidence")
    return dict(prefixes=prefixes, plat_active_seat_frames=int(m[1]), plat_commands_sha256=m[3], plat_peak=int(m[2]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, action="append")
    parser.add_argument("--guardar", action="store_true")
    args = parser.parse_args()
    check(code_revision() == REV, "current revision")
    journals, inputs = [], []
    for name in args.journal:
        digest, logs = verified_log(name)
        journals.append(digest)
        inputs.extend(logs)
    check(len(set(journals)) == len(journals), "duplicate journal")
    proof, shadow = gate_report(inputs)
    startup_item, startup_lines = [(i, s) for i, s in inputs if "tests/test_arm_startup.py" in i["command"]][-1]
    check("tests/test_profile_remote.py" in startup_item["command"], "missing plat coverage")
    started = startup(startup_lines)
    designs = {}
    revision = campaign.revisions()
    inventory = campaign.Inventory()
    for exp in sites.LOCAL_TECHNICAL:
        sites.require_local(exp)
        gates.check(exp)
        origin = campaign.load_contract(sites.origin(exp))
        planned = campaign.construct(exp, campaign.decisions_for(exp), inventory, revision)
        sites.compare_design(planned, origin)
        if (integrity.experiment(exp) / "contract.json").is_file():
            check(campaign.load_contract(exp) == planned, "sealed design differs from forecast")
        designs[exp] = dict(input_sha256=sha(origin), contract_sha256=sha(planned),
                            games=sum(c["games"] for c in planned["cells"].values()))
    check(code_revision() == REV, "source changed")
    result = dict(schema="dwm/F0/profile-gates-wsl1/1", code_rev=REV, library=sites.LIBRARY,
                  site=sites.location(), journals=journals, startup_log_sha256=startup_item["digest"],
                  profile_gates_total=191, watcher_total=1, startup_tests=10,
                  gates=proof, shadow=shadow, startup=started, designs=designs)
    print("191 profile tests, 1 watcher, 10 startup tests, 9984 frames, 9408 decisions, 2140 fixture seat frames")
    if args.guardar:
        path = integrity.experiment("F0") / ("puertas_WSL1_" + sha(result)[:16] + ".json")
        if not path.exists():
            publication(path, canonical(result))
        check(file_sha(path) == sha(result), "report digest")
        print(path.name, sha(result))


if __name__ == "__main__":
    main()
