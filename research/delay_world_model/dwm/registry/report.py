"""Verify report evidence before closing an experiment."""
import argparse
import json
from pathlib import Path
import re
from dwm.contract import D_HELD
from dwm.farm.integrity import experiment, strict_json
from dwm.farm.sites import TECHNICAL as _TECHNICAL
from dwm.registry import access
from dwm.registry.records import utc, canonical, publication, file_sha, sha




def scan_held(value, *, path=(), before_stop_b=False):
    """Inspect reported evaluation dimensions. Never count unrelated numbers as delays."""
    if isinstance(value, dict):
        if value.get("synthetic") is True or value.get("label") == "synthetic":
            return
        for key, child in value.items():
            name = key.lower()
            if name in {"d", "delay", "delay_d", "design_d", "eval_d", "delays", "horizons", "eval_delays"}:
                sequence = child if isinstance(child, list) else [child]
                if any(str(x) in {str(d) for d in D_HELD} for x in sequence):
                    raise access.AccessDenied("STOP-5", "/".join((*path, key)))
            if re.fullmatch(r"(?:d|delay)[_=-]?(3|8|18)", name) or (
                    path and path[-1].lower() in {"by_delay", "by_d", "by_horizon", "delays"} and name in {"3", "8", "18"}):
                raise access.AccessDenied("STOP-5", "/".join((*path, key)))
            if before_stop_b and (key in access.B_SPLITS or name in {"split", "dataset"} and
                                  isinstance(child, str) and child in access.B_SPLITS):
                raise access.AccessDenied("STOP-B", "/".join((*path, key)))
            scan_held(child, path=(*path, key), before_stop_b=before_stop_b)
    elif isinstance(value, list):
        for item in value:
            scan_held(item, path=path, before_stop_b=before_stop_b)


def check_no_held(root, *, force=False):
    if not force and access.opened("STOP-5"):
        return
    before_b = not access.opened("STOP-B")
    for path in Path(root).rglob("*.json"):
        if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("foreign report")
        scan_held(strict_json(path.read_text(encoding="utf-8")), path=(path.name,), before_stop_b=before_b)


def required_sections(path, sections):
    body = Path(path).read_text(encoding="utf-8")
    headings = {m.casefold() for m in re.findall(r"^#{1,6}\s+(.+)$", body, re.MULTILINE)}
    missing = [section for section in sections if section.casefold() not in headings]
    if missing:
        raise ValueError(f"Missing report sections {missing}")


def analysis(exp):
    root = experiment(exp)
    if exp in _TECHNICAL:
        from dwm.eval.analyze import load
        path = root / "analysis.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing technical analysis")
        payload = load(root / "prereg.json", [root / "rows.jsonl"])
        if path.read_bytes() != canonical(payload):
            raise ValueError("technical analysis differs from sealed evidence")
        return payload
    from dwm.eval.prereg import verify
    prereg = verify(exp)
    payload = strict_json((root / "analysis.json").read_text())
    if payload["exp_id"] != exp or payload["contract_sha"] != prereg["contract_sha"]:
        raise ValueError("analysis not bound to sealed contract")
    if payload["games"] != prereg["games"]:
        raise ValueError("analysis is incomplete")
    if file_sha(root / "rows.jsonl") != payload["rows_sha"]:
        raise ValueError("rows changed after analysis")
    if set(payload.get("input_sha", {})) != set(prereg["analysis_inputs"]):
        raise ValueError("missing joint provenance")
    for source, digest in payload["input_sha"].items():
        access.check_phase(source)
        if file_sha(experiment(source) / "rows.jsonl") != digest:
            raise ValueError("joint rows changed after analysis")
    if set(payload["contrasts"]) != {x["id"] for x in prereg["contrasts"]}:
        raise ValueError("contrast coverage differs from preregistration")
    for item in payload["contrasts"].values():
        if item.get("verdict") not in {"equivalencia", "superioridad", "inferioridad", "inconcluso", "no evaluable"}:
            raise ValueError("missing or invalid verdict")
    return payload


def render(exp, data):
    if exp in _TECHNICAL:
        lines = [f"# Informe técnico de {exp}", "", "## Protocolo", "",
                 f'Se completaron {data["games"]} partidas con un proceso, sin selección ni inferencia competitiva.',
                 f'Contrato SHA-256 `{data["contract_sha"]}`. Prerregistro SHA-256 `{data["prereg_sha"]}`.',
                 "", "## Rendimiento por lote", "",
                 "La tasa divide la suma de fotogramas físicos por el tiempo de ejecución del lote. "
                 "La carga se indica por separado. Las partidas simultáneas comparten el tiempo de ejecución.",
                 "", "| Brazo | D de diseño | Rival | D rival | Partidas | Fotogramas físicos | Carga (s) | Lote (s) | Fotogramas/s |",
                 "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in data["cells"]:
            lines.append(f'| {r["arm"]} | {r["design_D"]} | {r["rival_id"]} | {r["rival_delay"]} | '
                         f'{r["n"]} | {r["physical_frames"]} | {r["load_s"]:.4f} | '
                         f'{r["wall_s"]:.4f} | {r["batch_fps"]:.4f} |')
        lines += ["", f"Análisis SHA-256 `{sha(data)}`.", "", "## Qué no se pudo verificar", "",
                  "Esta ejecución técnica no permite concluir qué política juega mejor."]
        return ("\n".join(lines) + "\n").encode()
    def num(x):
        return "—" if x is None else f"{x:.4f}"
    def interval(x):
        return "—" if x is None else f"[{num(x[0])}, {num(x[1])}]"
    lines = [f"# Resultados de {exp}", "", "## Protocolo", "",
             f'Se completaron {data["games"]} partidas. Contrato SHA-256 `{data["contract_sha"]}`.',
             "", "El score por partida es la medida primaria. Las victorias estrictas tienen intervalo de Wilson. "
             "El intervalo del score usa remuestreo por semilla. Las huellas íntegras de las trayectorias "
             "y los resultados operativos se conservan en `analysis.json`.", "", "## Resultados"]
    for fmt in sorted({c["format"] for c in data["cells"]}):
        lines += ["", "### " + fmt, "",
                  "| Brazo y condición | N | V-D-E | Wilson V/N | Score | IC95 | N × score | Margen | Tiempo agotado | Score en esos casos | f/s | Saturación | Trayectorias únicas | Score único |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in data["cells"]:
            if r["format"] != fmt:
                continue
            lines.append(f'| {r["name"]} | {r["n"]} | {r["wins"]}-{r["losses"]}-{r["draws"]} | '
                         f'{interval(r["wilson_win"])} | {num(r["score"])} | {interval(r["score_ci"])} | '
                         f'{r["score_total"]} | {num(r["stock_margin"])} | {r["timeouts"]} | '
                         f'{num(r["score_timeout"])} | {num(r["fps"])} | {"sí" if r["saturation"] else "no"} | '
                         f'{r["per_trajectory"]["n"]} | {num(r["per_trajectory"]["estimate"])} |')
    lines += ["", "## Contrastes", ""]
    for key, value in data["contrasts"].items():
        lines.append(f'- {key} · {value["verdict"]} · {value["information"]} · Δ {num(value["estimate"])} '
                     f'· IC95 {interval(value["ci95"])} · p {num(value["p"])} '
                     f'· IC95 independiente {interval(value["independent_ci95"])} '
                     f'· varianza de diferencias {num(value.get("pair_difference_variance"))} '
                     f'· Δ por trayectoria {num(value.get("per_trajectory"))}')
    if not data["contrasts"]:
        lines.append("Uso técnico o descriptivo, sin contrastes de hipótesis.")
    for key in ("reliability", "verdicts", "theses", "deviations", "not_shown", "diagnostics"):
        if key in data:
            lines += ["", "## " + key, "", json.dumps(data[key], ensure_ascii=False, sort_keys=True)]
    lines += ["", "## Qué no se pudo verificar", ""]
    lines += ["- " + line for line in data.get("unverified", [])] or ["No se han verificado resultados fuera del protocolo medido."]
    return ("\n".join(lines) + "\n").encode()


def build(exp):
    access.check_phase(exp)
    root = experiment(exp)
    data = analysis(exp)
    report = root / "REPORT.md"
    if exp in _TECHNICAL and report.is_symlink():
        raise ValueError("linked technical report")
    content = render(exp, data)
    if report.exists():
        if report.read_bytes() != content:
            raise FileExistsError("report differs, amendment required")
    else:
        publication(report, content)


def check(exp, required=(), pending=(), no_held=False, *, write_manifest=False):
    root = experiment(exp)
    if exp == "F1":
        from dwm.registry import report_f1
        digest = report_f1.verify(root, required, pending, write_manifest=write_manifest)
        print("verified report F1", digest, "18 variants, 98 replay evaluations, no held data")
        return
    if write_manifest:
        raise ValueError("--write-manifest requires check --exp F1")
    report = root / "REPORT.md"
    if exp in _TECHNICAL and (report.is_symlink() or not report.is_file()):
        raise ValueError("missing technical report")
    if not report.exists() and exp == "F4":
        report = root / "CSTAR.md"
    required_sections(report, ("qué no se pudo verificar", *required))
    if exp in _TECHNICAL or (root / "contract.json").exists():
        access.check_phase(exp)
        data = analysis(exp)
        if exp in _TECHNICAL and report.read_bytes() != render(exp, data):
            raise ValueError("technical report differs from exact rendering")
        if exp == "F6-1" and required and not data.get("theses"):
            raise ValueError("missing joint hypothesis verdicts")
    if no_held or exp.startswith(("F1", "F2", "F3", "F4")):
        check_no_held(root, force=no_held)
    if pending:
        text = report.read_text().casefold()
        for item in pending:
            if not any(item.casefold() in line and "pendiente" in line for line in text.splitlines()):
                raise ValueError(f"missing pending item {item}")
    print("verified report", exp)


def close(exp):
    required = ("verdicts", "theses", "deviations", "not_shown") if exp == "F6-1" else ()
    check(exp, required)
    root = experiment(exp)
    if (root / "CLOSED.json").exists():
        raise FileExistsError("analysis already closed")
    extra = {}
    if exp == "F6-1":
        from dwm.eval.prereg import verify
        prior = verify(exp)
        if prior["decisions"]["H2b"]:
            access.check_phase("F6-2")
            data, joint = analysis(exp), analysis("F6-2")
            if (not joint.get("holm_joint") or joint["parent_prereg_sha"] != sha(prior)
                    or joint["previous_contrasts"] != data["contrasts"]):
                raise ValueError("H2b requires joint family closure")
            original = render(exp, data)
            extra["joint_analysis_sha"] = file_sha(experiment("F6-2") / "analysis.json")
            data.update(verdicts=joint["verdicts"], theses=joint["theses"],
                        contrasts={**data["contrasts"], **joint["contrasts"]})
            data["diagnostics"].update(extra)
            content = render(exp, data)
            report, backup = root / "REPORT.md", root / "REPORT.pre_holm.md"
            if report.read_bytes() not in (original, content):
                raise ValueError("report changed before family closure")
            if not backup.exists():
                publication(backup, original)
            if backup.read_bytes() != original:
                raise ValueError("invalid pre-Holm report")
            if report.read_bytes() != content:
                staging = root / ".REPORT.joint.tmp"
                if not staging.exists():
                    publication(staging, content)
                if staging.read_bytes() != content:
                    raise ValueError("staged report changed")
                staging.replace(report)
    payload = dict(exp_id=exp, utc=utc(), analysis_sha=file_sha(root / "analysis.json"),
                   report_sha=file_sha(root / "REPORT.md"), **extra)
    publication(root / "CLOSED.json", canonical(payload))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "check", "close"])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--require", default="")
    parser.add_argument("--pending", default="")
    parser.add_argument("--no-held", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    if args.write_manifest and (args.command != "check" or args.exp != "F1"):
        parser.error("--write-manifest requires check --exp F1")
    if args.command == "check":
        check(args.exp, list(filter(None, args.require.split(","))),
              list(filter(None, args.pending.split(","))), args.no_held, write_manifest=args.write_manifest)
    elif args.command == "close":
        close(args.exp)
    else:
        build(args.exp)


if __name__ == "__main__":
    main()
