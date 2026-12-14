"""Independent arithmetic and tamper checks for the 05/08 resource amendment."""
import copy

import pytest

from dwm.farm import costs, integrity, profile
from dwm.registry.records import canonical, sha


def _cell(arm, opponent, wall, n=48):
    games = [{"physical_frames": 200 if i % 2 else 100} for i in range(n)]
    gpu = dict(reserved_peak_bytes=1024**3, min_sampled_free_bytes=2*1024**3,
               pid_vram_sampled_peak_bytes=None)
    latency = dict(n=188, mean_ms=1.5, p50_ms=1.25, p99_ms=2, total_ms=282)
    resource = dict(ticks=200, measured_s=wall+5, rss_budget_bytes=3*1024**3, gpu=gpu,
                    shadow_ms=latency if arm in ("Es", "Xp") else None,
                    es_verification_ms=latency if arm == "Es" else None)
    return dict(n=n, cell_id=sha([arm, opponent, n]), summary_sha256=sha([wall]), arm=arm,
                design_D=6 if opponent == "base" else 12, rival_id=opponent, games=games,
                median_frames_per_game=150, physical_frames=150*n, wall_s=wall, fps=n*150/wall,
                load_s=3, resources=resource,
                thermal=dict(before=dict(wait_s=30, confirmed=True), delta_sw_us=10000, delta_hw_us=0))


def _data():
    return dict(schema="dwm-profile/1", games=336, jobs=1, code_rev="c"*64,
                max_rss_bytes=3*1024**3, memory_budget_bytes=5*1024**3,
                smoke=dict(games=8, cells=[_cell("A", "base", 10_000, n=8)]),
                cells=[_cell("A", "arena", 12), _cell("A", "base", 24), _cell("A", "plat", 48),
                       _cell("E-full", "arena", 6), _cell("E-matched", "arena", 18),
                       _cell("Es", "arena", 999), _cell("Xp", "arena", 36)])


def test_leaves_admit_prespecified_budget_and_do_not_mix_fps():
    data = _data()
    pristine = copy.deepcopy(data)
    result = costs.estimate(data)
    assert data == pristine
    assert result["profile_sha256"] == sha(pristine)
    assert result["fps"] == 7*48*150 / (12+24+48+6+18+999+36)
    assert len(result["references"]) == 7
    assert result["references"]["Es"]["occupancy"] == .75
    assert result["references"]["E-full"]["d"] == 12
    t = result["totals"]
    for name, count in (("F0a–c", 624), ("Campaña 1", 3072), ("Ampliaciones de Campaña 1", 960),
                        ("F4b y F4c", 1056), ("F4b–f", 1776), ("F4b–e", 1584), ("F5-1/2/3", 5904),
                        ("F6-1 (6)", 4224), ("Núcleo Fox", 16416), ("Tabla Fox", 17136),
                        ("Tabla Fox con N2", 17232), ("Ampliado", 23792),
                        ("Ampliado con extensiones", 24752)):
        assert t[name]["games"] == count
        assert t[name]["games"] == sum(result["panels"][p]["games"] for p in t[name]["panels"])
    panels = result["panels"]
    assert t["F0a–c"]["play_s"] == 3*6 + 6*12 + 4*48
    assert t["F0a–c"]["total_s"] == 3*6 + 6*12 + 4*48 + 13*35
    assert panels["F3a"]["play_s"] == 2*12 + 2*6 + 4*18 + 4*36
    assert panels["F3a-q"]["play_s"] == 4*36
    assert panels["F4b"]["play_s"] == 3*12 + 11*24
    assert panels["F5-2"]["play_s"] == 18*(24+48)
    assert panels["F6-1 (5)"]["play_s"] == 76*48
    assert panels["F6-C"]["play_s"] == 57*48
    assert panels["F6-R (7)"]["play_s"] == 56*48
    assert panels["F5-Y (2500)"]["launches"] == 53
    assert panels["F5-Y (2500)"]["play_s"] == 2500
    assert panels["F5-Y (2500)"]["equal_batch_time_s"] == 53*48
    assert t["Núcleo Fox"]["launches"] == (16416-432)//48 + 24
    assert result["smoke"]["play_s"] == 10000
    assert result["smoke"]["n"] == 8
    assert costs.render(result) == costs.render(costs.estimate(dict(data, cells=data["cells"][::-1]))).replace(
        sha(dict(data, cells=data["cells"][::-1])).encode(), sha(data).encode())


def test_launch_overhead_and_sensitivities_exclude_one_another():
    data = _data()
    traj = costs.estimate(data)["panels"]["SIM-TRAJ"]
    assert traj["games"] == 432 and traj["launches"] == 24
    assert traj["play_s"] == 216*(24+48)/48
    assert traj["equal_batch_time_s"] == 12*(24+48)
    assert traj["other_s"] == 24*2
    assert traj["load_s"] == 24*3
    assert traj["wait_s"] == 24*30
    assert traj["total_s"] == traj["play_s"] + 24*35
    assert traj["historical_s"] == pytest.approx(216*23694*(1/300+1/150))
    assert traj["full_clock_s"] == pytest.approx(216*28923*(1/300+1/150))
    assert traj["full_ticks_s"] == pytest.approx(12*28923*(24+48)/200)
    data["cells"][0]["thermal"].update(delta_sw_us=None, delta_hw_us=None)
    report = costs.render(costs.estimate(data)).decode()
    for word in ("s/d", "Xp · sombra", "Es · cotejo", "SIM-TRAJ", "Reserva".lower(), "16416",
                 "24752", "23.694", "28.923", sha(data)):
        assert word in report
    assert "Xp · cotejo" not in report


@pytest.mark.parametrize("damage", ["jobs", "missing", "duplicate", "wall", "fps", "thermal", "ticks",
                                   "overhead", "frames", "median", "smoke", "design"])
def test_bad_profiling_data_refused(damage):
    data = _data()
    first = data["cells"][0]
    if damage == "jobs":
        data["jobs"] = 2
    elif damage == "missing":
        data["cells"].pop()
    elif damage == "duplicate":
        data["cells"][1] = first
    elif damage == "wall":
        first["wall_s"] = float("nan")
    elif damage == "fps":
        first["fps"] += .001
    elif damage == "thermal":
        first["thermal"] = None
    elif damage == "ticks":
        first["resources"]["ticks"] -= 1
    elif damage == "overhead":
        first["load_s"] = 6
    elif damage == "frames":
        first["games"][0]["physical_frames"] += 1
    elif damage == "median":
        first["median_frames_per_game"] = 1
    elif damage == "smoke":
        data["smoke"]["cells"][0] = first
    elif damage == "design":
        first["design_D"] = 6
    with pytest.raises(ValueError):
        costs.estimate(data)


def test_immutable_chain_from_profile_to_costs(tmp_path, monkeypatch):
    data = _data()
    monkeypatch.setattr(integrity, "experiment", lambda exp: tmp_path)
    monkeypatch.setattr(profile, "build", lambda exp, path: data)
    with pytest.raises(ValueError, match="missing seal"):
        costs.publish()
    integrity.sealed(tmp_path, "profile.sha256", {"profile.json": canonical(data)})
    report = costs.publish()
    assert costs.publish() == report
    saved = integrity.verified_bundle(tmp_path, "COSTES_05_08.sha256",
                                      ("COSTES_05_08.json", "COSTES_05_08.md"))
    assert integrity.strict_json(saved["COSTES_05_08.json"]) == report
    assert saved["COSTES_05_08.md"] == costs.render(report)
    (tmp_path / "COSTES_05_08.md").write_bytes(b"edited")
    with pytest.raises(FileExistsError, match="differs"):
        costs.publish()
    data["jobs"] = 2
    with pytest.raises(ValueError, match="changed"):
        costs.publish()
