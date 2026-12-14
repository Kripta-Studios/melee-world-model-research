"""Inspect only matchup identifiers on a fixed list of prior execution manifests."""
from pathlib import Path
import os
import re
from dwm.registry.records import file_sha
from dwm.farm.integrity import strict_json

SOURCES = [
    "fox_neutral2/cpu9_control/replays/manifest.json",
    "fox_neutral2/dolphin4/manifest.json",
    "fox_neutral2/official_phillip_gm4/manifest.json",
    "fox_neutral2/replays/manifest.json",
    "own_fox/game/manifest_step1000.json",
    "own_fox/game/manifest_step25300_cpu9.json",
    "own_fox/game/manifest_step5300_cpu9.json",
    "own_fox/game/replays/manifest.json",
    "own_fox/game/replays_step25300/manifest.json",
    "own_fox/rl/run_s37003_u2048_clean/run.json"
]
NAMES = ("gm", "plat", "fox_d18_ditto_v4", "fox_d18_imitation_v3", "fox_d18_vs_yoshi_v3")
ALIASES = {"fox_d18_ditto_v4": ("ditto_v4",), "fox_d18_imitation_v3": ("imitation_v3",),
           "fox_d18_vs_yoshi_v3": ("anti_yoshi",)}
LABELS = {"a", "b", "player", "opponent", "model", "rival_id", "rival", "bot", "model_name",
          "a_spec", "b_spec", "name", "controller", "agent", "policy", "spec"}
WEIGHTS = {"model_sha", "model_sha256", "weights_sha256", "rival_sha", "a_sha", "b_sha",
           "opponent_sha", "checkpoint_sha256", "ckpt_sha"}


def identifiers(manifest):
    """Ignore outcome fields, replay paths and free text. Emit only model identifiers."""
    def fields(mapping):
        if not isinstance(mapping, dict):
            return
        for key in LABELS | WEIGHTS:
            val = mapping.get(key)
            if isinstance(val, str):
                yield val
            elif isinstance(val, dict):
                yield from fields(val)
        for key, digest in mapping.get("effective_hashes", {}).items():
            if key.lower().endswith((".onnx", ".safetensors", ".pt", ".pth")):
                yield key
                if isinstance(digest, str):
                    yield digest
        ports = mapping.get("ports", {})
        for player in ports.values() if isinstance(ports, dict) else ports:
            yield from fields(player)
    yield from fields(manifest)
    games = manifest.get("games", [])
    for game in games if isinstance(games, list) else ():
        yield from fields(game)
        if isinstance(game, dict):
            yield from fields(game.get("cell"))


def evidence(rivals, sources):
    reports = {}
    for model, meta in rivals.items():
        labels = (model, *ALIASES.get(model, ()))
        matcher = re.compile(r"(?<![a-z0-9_])(?:phillip[_:])?(?:"+"|".join(map(re.escape, labels))+
                             r")(?![a-z0-9_])", flags=re.I)
        by_sha, by_name, unknown = [], [], []
        for source, tokens in sources.items():
            if not tokens:
                unknown.append(source)
            elif any(x.lower() == meta["sha256"].lower() for x in tokens):
                by_sha.append(source)
            elif any(matcher.search(x) for x in tokens):
                by_name.append(source)
        status = ("confirmado por sha" if by_sha else "coincidencia nominal sin sha" if by_name else
                  "desconocido" if len(unknown) == len(sources) else "sin evidencia en el alcance revisado")
        reports[model] = dict(state=status, by_sha=by_sha, by_name=by_name, missing_identity=unknown,
                              review_before_f6=bool(meta["reserved"] and (by_sha or by_name)))
    return reports


def audit(rivals):
    root = Path(os.environ["G"]) / "w/research"
    items, inspected = {}, {}
    for relative in SOURCES:
        path = root / relative
        if not path.is_file():
            items[relative] = []
            inspected[relative] = None
            continue
        if (path.resolve() != root.resolve()/relative or path.is_symlink() or
                not path.resolve().is_relative_to(root.resolve())):
            raise ValueError("foreign history manifest")
        digest = file_sha(path)
        doc = strict_json(path.read_bytes())
        items[relative] = sorted(set(identifiers(doc)))
        if file_sha(path) != digest:
            raise ValueError("historical manifest changed")
        inspected[relative] = dict(sha256=digest, model_fields=bool(items[relative]))
    return dict(schema="dwm-rival-history/1", scope=inspected, matches=evidence(rivals, items),
                excludes=["barrido vivo", "repositorios externos", "prerregistros sin prueba de ejecución",
                          "filas de resultados", "datos cerrados", "replays", "historial sin manifiesto"],
                limitation="La falta de coincidencia en estas fuentes no demuestra que un rival sea inédito.")


def report(history):
    lines = ["# Auditoría de rivales", "",
             "Solo se contrastan nombres, alias y huellas de modelos en metadatos de ejecuciones locales.",
             history["limitation"], "", "| Modelo | Estado | Por sha | Por nombre | Fuentes sin identidad |",
             "|---|---|---:|---:|---:|"]
    for name, result in history["matches"].items():
        lines.append(f'| {name} | {result["state"]} | {len(result["by_sha"])} | {len(result["by_name"])} | '
                     f'{len(result["missing_identity"])} |')
    lines += ["", "## Alcance", "", "La auditoría se limita a estos manifiestos. "
              "Las coincidencias nominales requieren verificación antes de usar una reserva. "
              "Las coincidencias por huella requieren reclasificar al rival y buscar sustituto antes de F6.", ""]
    lines += [f'- `{path}` · ' + (v["sha256"] if v else "ausente") for path, v in history["scope"].items()]
    lines += ["", "Se excluyen " + ", ".join(history["excludes"]) + ".", ""]
    return "\n".join(lines).encode()
