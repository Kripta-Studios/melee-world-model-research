"""Shared fixed fixtures. Real recordings are made explicitly, never on import."""
import pytest


@pytest.fixture
def fx_sentinel():
    from dwm.fixtures import sentinel
    return sentinel


@pytest.fixture
def fx_toy():
    from dwm.fixtures import Identity, AddControl
    return Identity(), AddControl()


@pytest.fixture
def fx_trace():
    from dwm.fixtures import load_fixture
    return load_fixture("trace_v1")


@pytest.fixture
def fx_tape():
    from dwm.fixtures import load_fixture
    return load_fixture("tape_v1")["u"]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    from pathlib import Path
    g = tmp_path / "G"
    work = g / "w/research/delay_world_model"
    values = {"G": g, "DWM_REG": work / "registry", "DWM_EXP": work / "experiments",
              "DWM_RUNS": g / "dwm-runs", "DWM_CKPT": g / "dwm-ckpt", "DWM_DATA": g / "dwm-data"}
    for key, path in values.items():
        Path(path).mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(key, str(path))
    reg = values["DWM_REG"]
    for name in ("access_log", "test_gates", "task_log"):
        (reg / (name + ".jsonl")).touch()
    (reg / "arms.json").write_text("[]")
    return values


class ToyInventory:
    def native(self, name):
        from dwm.registry.records import sha
        return name, sha(name)

    def model(self, arm, seed=0, character="FOX"):
        from dwm.registry.records import sha
        key = f"/toy/{arm}_{character}_s{seed}"
        return key, sha(key)

    def rival(self, request):
        from dwm.registry.records import sha
        rid = request.rival
        if rid in ("arena", "base"):
            delay = 0 if rid == "arena" else request.d
            name, digest = self.native("10M-" + rid.title())
            return f"faynt:{name},delay={delay},own=1,pseed=2,tape=1/FOX", delay, digest
        return f"phillip:{rid}/FOX", 21 if rid in ("plat", "gm") else 18, sha(rid)


@pytest.fixture
def make_contract():
    from dwm.farm.campaign import construct
    from dwm.registry.records import sha
    def make(exp="F0a", **kw):
        choices = {"C*": "CM", "C_info": "CQ-full", "W*": "H", "W-cand": "H",
                   "H2b": True, "n_seeds": 7, **kw}
        return construct(exp, choices, ToyInventory(),
                         {k: sha(k) for k in ("code_rev", "sim_rev", "adapter_rev",
                                              "data_sha", "sim_binary_sha", "env")})
    return make


@pytest.fixture
def fake_results():
    from farm.run import stage_of
    from dwm.farm.integrity import cell_id
    from dwm.registry.records import canonical, sha

    def rows(cell, attempt=1):
        for i in range(cell["games"]):
            s = (i % 3) / 2
            yield dict(a=cell["a"], b=cell["b"], stage=stage_of(i, cell["stages"]),
                       a_char=cell["a_char"], b_char=cell["b_char"], ucf=True,
                       seed=cell["seed0"] + i, a_port=1 + i % 2, score=s, sim=True,
                       stocks_a=2 + int(s == 1), stocks_b=2 + int(s == 0),
                       pct_a=12., pct_b=12., frames=212, timeout=True, attempt_id=attempt,
                       rival_delay=cell["rival_delay"], es_mismatch_frames=0, exec_mode="sim-tape",
                       wm_fail=0, fallback_frames=0, fallback_action="game_F", traj_hash=sha(i),
                       rng_sig=sha([i, 1]), logical_frames=212 - cell["delay_D"], physical_frames=212,
                       status="ok", telemetry={})
    def write(path, cell, attempt=1, mutate=None):
        data = list(rows(cell, attempt))
        if mutate:
            mutate(data)
        (path / "results.jsonl").write_bytes(b"".join(canonical(r)+b"\n" for r in data))
        (path / "summary.json").write_bytes(canonical(dict(cell_id=cell_id(cell), games=cell["games"],
                                                            attempt_id=attempt)))
        return 0
    write.rows = rows
    return write
