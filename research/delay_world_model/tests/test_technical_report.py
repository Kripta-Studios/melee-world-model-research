"""Exercise CAMP's technical reports through the synthetic worker boundary."""
import os

import pytest

from dwm.eval import analyze
from dwm.farm import campaign, integrity, launch, supervisor
from dwm.registry import access, report
from dwm.registry.records import canonical, publication, sha
from test_launch import ready, _arguments, _persist, _rows


def _archive(exp, ready, fake_results):
    root, _ = ready(exp)
    # CAMP reloads the sealed JSON before collecting, in canonical cell order.
    contract = campaign.load_contract(exp)
    archive = integrity.experiment(exp)

    def worker(path, cell, attempt):
        publication(path / "worker.pid", f"{os.getpid()}\n".encode())
        ctx = launch.guard(**_arguments(cell, path))
        if exp == "F0-smoke" and attempt == 1:
            return 1
        if cell["rival_id"] == "plat":
            registry = integrity.strict_json((access.registry() / "rivals.json").read_bytes())
            launch.check_rival(ctx, delay=cell["rival_delay"], profile=registry["plat"]["profile"],
                               seed=cell["seed0"], seats=[(i, 2-i%2) for i in range(cell["games"])])
        else:
            launch.check_rival(ctx, delay=cell["rival_delay"])
        rows = _rows(fake_results, ctx)
        for r in rows:
            r["wall_s"] = 1.5
        _persist(path, rows)
        launch.finish(ctx, rows, frames=sum(r["physical_frames"] for r in rows), wall_s=2., load_s=.25)
        return 0

    supervisor.run_cells(root, contract, 1, worker)
    supervisor.collect(root, contract, root / "rows.jsonl")
    for name in ("rows.jsonl", "attempts.jsonl", "manifest.json"):
        publication(archive / name, (root / name).read_bytes())
    return root, archive


@pytest.mark.parametrize("exp,n,batch", [("F0-smoke", 8, 8), ("F0-profile", 336, 48)])
def test_technical_report_uses_batch_clock(ready, fake_results, exp, n, batch):
    _, archive = _archive(exp, ready, fake_results)
    summaries = analyze.technical_summaries(exp)
    data = analyze.load(archive / "prereg.json", [archive / "rows.jsonl"])
    assert data["games"] == n and data["contrasts"] == {}
    assert len(data["cells"]) == len(summaries) == n // batch
    for row in data["cells"]:
        summary = summaries[row["cell_id"]]
        assert row["summary_sha256"] == sha(summary)
        assert row["physical_frames"] == batch * 212
        assert row["batch_fps"] == batch * 212 / 2.
        assert row["load_s"] == .25 and row["wall_s"] == 2.
        assert "score" not in row and "fps" not in row
    publication(archive / "analysis.json", canonical(data))
    report.build(exp)
    report.check(exp)
    text = (archive / "REPORT.md").read_text(encoding="utf-8")
    assert "sin selección ni inferencia competitiva" in text
    assert "Wilson" not in text and "Score" not in text
    assert f"{batch * 106:.4f}" in text


def test_technical_report_replays_and_checks_all_links(ready, fake_results):
    exp = "F0-smoke"
    root, archive = _archive(exp, ready, fake_results)
    data = analyze.load(archive / "prereg.json", [archive / "rows.jsonl"])
    analysis = archive / "analysis.json"
    publication(analysis, canonical(data))
    report.build(exp)
    output = archive / "REPORT.md"
    original = output.read_bytes()
    output.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="exact rendering"):
        report.check(exp)
    output.write_bytes(original)
    key = data["cells"][0]["cell_id"]
    path = supervisor.attempt_path(root, key, 2)
    for altered in (dict(data, prereg_sha="0"*64), dict(data, cells=[dict(data["cells"][0], batch_fps=99.)])):
        analysis.write_bytes(canonical(altered))
        output.write_bytes(report.render(exp, altered))
        with pytest.raises(ValueError, match="technical analysis"):
            report.check(exp)
    analysis.write_bytes(canonical(data))
    output.write_bytes(original)
    for file in (archive / "manifest.json", archive / "attempts.jsonl", archive / "rows.jsonl",
                 archive / "PREREG.md", archive / "contract.json", path / "summary.json",
                 path / "manifest.json", path / "results.jsonl"):
        raw = file.read_bytes()
        file.write_bytes(raw + b" ")
        with pytest.raises((ValueError, FileExistsError)):
            report.check(exp)
        file.write_bytes(raw)
    # Matching edits to both copies still differ from the original worker.
    rows = (archive / "rows.jsonl").read_bytes()
    for dst in (archive, root):
        (dst / "rows.jsonl").write_bytes(rows.replace(b'"wall_s":1.5', b'"wall_s":1.6'))
    with pytest.raises(ValueError, match="reconstruction"):
        analyze.technical_summaries(exp)
    (archive / "contract.json").unlink()
    with pytest.raises(ValueError):
        report.check(exp)
