"""Sellado y verificación metadata-only del reemplazo independiente de test de E1.

No evalúa partidas ni inspecciona resultados. La cohorte se decide solo por el plan fijado, filtros
administrativos, bucket A6, identidad exacta y fingerprint de casi duplicado.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402

import splits as SP  # noqa: E402

SCHEMA_PLAN = "E1-independent-test-plan-v1"
SCHEMA_SEAL = "E1-independent-test-seal-v1"
SCHEMA_CACHE = "E1-independent-test-cache-integrity-v1"
SCHEMA_OPENING = "E1-independent-test-opening-v1"
PLAN_HASH_LF = "e7d28c2b42ab0cc74ccb3a0b45595ff9bf00a1c27632c74d61ee777d1b29af62"
ARCHIVE_LOCK_HASH_LF = "bd02f864565e9643a079c522408de54e52872612583a04c29b1ea1216f74ae3c"
PLAN_DEFAULT = os.path.join(E.REPO, "evidence", "E1", "independent_test_plan.json")
SEAL_DEFAULT = os.path.join(E.REPO, "evidence", "E1", "independent_test_seal.json")
ARCHIVE_LOCK_DEFAULT = os.path.join(E.REPO, "evidence", "E1", "independent_archive_lock.json")
REFERENCE_SPLITS = os.path.join(E.REPO, "evidence", "E1", "splits.jsonl")
ORIGINAL_PREREGISTRATION = os.path.join(E.REPO, "evidence", "E1", "preregistration.json")
OPENING_DEFAULT = os.path.join(E.REPO, "evidence", "E1", "independent_test_opening.json")

ARCHIVE_FIELDS = {"kind", "tarball", "order", "size_bytes", "lfs_oid_sha256", "xet_hash", "archive_sha256",
                  "status", "revision"}
GAME_FIELDS = {"kind", "tarball", "member_index", "member_path_sha256", "member_size", "sha1", "start_seed",
               "prefix_hash", "prefix_hash_n_rows", "n_frames", "stage", "slippi_version", "parsed_sha256",
               "eligible", "revision"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path: str) -> str:
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read().replace(b"\r\n", b"\n"))


def bucket(sha1: str) -> float:
    return SP.bucket(sha1)


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL inválido en {path}:{lineno}") from exc
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _hex(value, n, label):
    if not isinstance(value, str) or len(value) != n or any(c not in "0123456789abcdef" for c in value.lower()):
        raise ValueError(f"{label} no es hexadecimal de {n} caracteres")
    if value != value.lower():
        raise ValueError(f"{label} debe estar normalizado a minúsculas")


def validate_plan(plan, require_committed_hash=False, path=None):
    if plan.get("schema") != SCHEMA_PLAN:
        raise ValueError(f"schema de plan no admitido: {plan.get('schema')}")
    required = ("dataset", "revision", "ordered_tarballs", "minimum_complete_archives", "min_test_games",
                "min_reduced_test_games", "stage_ids", "stream_cap_bytes_cumulative", "prior_streamed_bytes",
                "reference_splits_sha256_lf", "original_preregistration_sha256_lf")
    missing = [key for key in required if key not in plan]
    if missing:
        raise ValueError(f"faltan claves del plan: {missing}")
    _hex(plan["revision"], 40, "revision")
    _hex(plan["reference_splits_sha256_lf"], 64, "reference_splits_sha256_lf")
    _hex(plan["original_preregistration_sha256_lf"], 64, "original_preregistration_sha256_lf")
    tarballs = plan["ordered_tarballs"]
    if not tarballs or len(set(tarballs)) != len(tarballs):
        raise ValueError("ordered_tarballs vacío o duplicado")
    if not 1 <= int(plan["minimum_complete_archives"]) <= len(tarballs):
        raise ValueError("minimum_complete_archives inválido")
    if not 0 < int(plan["min_reduced_test_games"]) <= int(plan["min_test_games"]):
        raise ValueError("umbrales de tamaño inválidos")
    if int(plan["prior_streamed_bytes"]) >= int(plan["stream_cap_bytes_cumulative"]):
        raise ValueError("el plan no deja presupuesto de streaming")
    if require_committed_hash:
        if path is None or sha256_lf(path) != PLAN_HASH_LF:
            raise ValueError(f"hash LF del plan distinto del fijado {PLAN_HASH_LF}")
        if sha256_lf(REFERENCE_SPLITS) != plan["reference_splits_sha256_lf"]:
            raise ValueError("el inventario histórico fijado cambió")
        if sha256_lf(ORIGINAL_PREREGISTRATION) != plan["original_preregistration_sha256_lf"]:
            raise ValueError("el preregistro original fijado cambió")
        archive_lock(plan)
    return plan


def archive_lock(plan):
    if sha256_lf(ARCHIVE_LOCK_DEFAULT) != ARCHIVE_LOCK_HASH_LF:
        raise ValueError("hash LF del lock oficial de tarballs cambió")
    lock = read_json(ARCHIVE_LOCK_DEFAULT)
    if (lock.get("schema") != "E1-independent-archive-lock-v1" or lock.get("dataset") != plan["dataset"]
            or lock.get("revision") != plan["revision"]):
        raise ValueError("lock oficial incompatible con dataset/revisión del plan")
    rows = lock.get("archives", [])
    if [row.get("tarball") for row in rows] != plan["ordered_tarballs"]:
        raise ValueError("lock oficial no coincide con el orden de tarballs fijado")
    return {row["tarball"]: row for row in rows}


def _validate_inventory(plan, records, locked_archives=None):
    archives, games, members, sha_identity = {}, [], set(), {}
    allowed_tarballs = plan["ordered_tarballs"]
    for lineno, row in enumerate(records, 1):
        kind = row.get("kind")
        allowed = ARCHIVE_FIELDS if kind == "archive" else GAME_FIELDS if kind == "game" else None
        if allowed is None:
            raise ValueError(f"kind inválido en inventario:{lineno}")
        extra = set(row) - allowed
        missing = allowed - set(row)
        if extra or missing:
            raise ValueError(f"esquema cerrado incumplido en inventario:{lineno}; extra={sorted(extra)}, "
                             f"faltan={sorted(missing)}")
        if row["tarball"] not in allowed_tarballs or row["revision"] != plan["revision"]:
            raise ValueError(f"procedencia fuera del plan en inventario:{lineno}")
        if kind == "archive":
            if row["tarball"] in archives:
                raise ValueError(f"registro de archive duplicado: {row['tarball']}")
            if int(row["order"]) != allowed_tarballs.index(row["tarball"]):
                raise ValueError(f"orden de archive incoherente: {row['tarball']}")
            if row["status"] not in ("complete", "unavailable"):
                raise ValueError(f"status de archive inválido: {row['status']}")
            if int(row["size_bytes"]) < 0:
                raise ValueError("size_bytes negativo")
            _hex(row["lfs_oid_sha256"], 64, "lfs_oid_sha256")
            _hex(row["xet_hash"], 64, "xet_hash")
            _hex(row["archive_sha256"], 64, "archive_sha256")
            if row["status"] == "complete" and row["archive_sha256"] != row["lfs_oid_sha256"]:
                raise ValueError(f"SHA256 descargado no coincide con LFS OID: {row['tarball']}")
            if locked_archives is not None:
                locked = locked_archives[row["tarball"]]
                for key in ("size_bytes", "lfs_oid_sha256", "xet_hash"):
                    if row[key] != locked[key]:
                        raise ValueError(f"{key} de {row['tarball']} no coincide con el lock oficial")
            archives[row["tarball"]] = row
        else:
            _hex(row["sha1"], 40, "sha1")
            _hex(row["member_path_sha256"], 64, "member_path_sha256")
            _hex(row["parsed_sha256"], 64, "parsed_sha256")
            if row["prefix_hash"] is not None:
                _hex(row["prefix_hash"], 64, "prefix_hash")
            if int(row["prefix_hash_n_rows"]) != 600:
                raise ValueError("fingerprint distinto de prefix600")
            if (not isinstance(row["member_index"], int) or row["member_index"] < 0
                    or not isinstance(row["member_size"], int) or row["member_size"] <= 0):
                raise ValueError("identidad administrativa de miembro inválida")
            member_key = row["tarball"], row["member_index"]
            if member_key in members:
                raise ValueError(f"member_index duplicado en {row['tarball']}: {row['member_index']}")
            members.add(member_key)
            if int(row["stage"]) not in set(map(int, plan["stage_ids"])) or row["eligible"] is not True:
                raise ValueError("juego no elegible en inventario de candidatos")
            identity = (str(row["start_seed"]), row["prefix_hash"], row["parsed_sha256"], int(row["stage"]),
                        int(row["n_frames"]))
            if row["sha1"] in sha_identity and sha_identity[row["sha1"]] != identity:
                raise ValueError(f"identidad contradictoria para sha1 {row['sha1']}")
            sha_identity[row["sha1"]] = identity
            games.append(row)
    for game in games:
        archive = archives.get(game["tarball"])
        if archive is None or archive["status"] != "complete":
            raise ValueError(f"juego sin archive completo: {game['sha1']}")
    return archives, games


def _historical_identities(rows):
    exact, near = set(), set()
    for row in rows:
        sha1 = row.get("sha1")
        if sha1:
            exact.add(sha1)
        prefix = row.get("prefix_hash")
        seed = row.get("start_seed")
        if prefix is not None and seed is not None:
            near.add((str(seed), prefix))
    return exact, near


def select_cohort(plan, records, historical_rows, locked_archives=None):
    validate_plan(plan)
    archives, games = _validate_inventory(plan, records, locked_archives)
    historical_exact, historical_near = _historical_identities(historical_rows)
    raw_by_tarball = defaultdict(list)
    for game in games:
        raw_by_tarball[game["tarball"]].append(game)

    def deduplicate_prefix(prefix_games):
        accepted, rejected = [], defaultdict(int)
        exact_seen, near_groups = set(), defaultdict(list)
        archive_order = {name: i for i, name in enumerate(plan["ordered_tarballs"])}
        for game in sorted(prefix_games, key=lambda row: (archive_order[row["tarball"]], row["member_index"],
                                                           row["member_path_sha256"])):
            sha1 = game["sha1"]
            near = (str(game["start_seed"]), game["prefix_hash"])
            if game["prefix_hash"] is None:
                rejected["incomplete_fingerprint"] += 1
            elif sha1 in historical_exact:
                rejected["historical_exact"] += 1
            elif near in historical_near:
                rejected["historical_near"] += 1
            elif sha1 in exact_seen:
                rejected["new_exact"] += 1
            elif bucket(sha1) < 0.697:
                rejected["bucket_train_or_val"] += 1
            else:
                exact_seen.add(sha1)
                near_groups[near].append(game)
        for group in near_groups.values():
            accepted.append(min(group, key=lambda row: row["sha1"]))
            rejected["new_near"] += len(group) - 1
        accepted.sort(key=lambda row: (archive_order[row["tarball"]], row["sha1"]))
        return accepted, rejected

    selected, rejected, prefix_games = [], defaultdict(int), []
    complete, cumulative = [], int(plan["prior_streamed_bytes"])
    min_archives = int(plan["minimum_complete_archives"])
    target = int(plan["min_test_games"])
    cap = int(plan["stream_cap_bytes_cumulative"])
    stopped = None
    for tarball in plan["ordered_tarballs"]:
        archive = archives.get(tarball)
        if archive is None:
            break
        if archive["status"] == "unavailable":
            if len(complete) < min_archives:
                raise ValueError(f"archive mínimo no disponible: {tarball}")
            continue
        size = int(archive["size_bytes"])
        if cumulative + size > cap:
            stopped = "byte_cap"
            break
        cumulative += size
        complete.append(tarball)
        prefix_games.extend(raw_by_tarball[tarball])
        selected, rejected = deduplicate_prefix(prefix_games)
        if len(complete) >= min_archives and len(selected) >= target:
            stopped = "target"
            break
    if len(complete) < min_archives:
        raise ValueError(f"solo {len(complete)} archives completos; se exigen {min_archives}")
    if stopped is None:
        known = {row["tarball"] for row in archives.values()}
        if known != set(plan["ordered_tarballs"]):
            raise ValueError("inventario termina antes de justificar target, agotamiento o tope")
        stopped = "exhausted"
    n = len(selected)
    status = "full" if n >= target else "reduced" if n >= int(plan["min_reduced_test_games"]) else "blocked"
    identity = [{key: game[key] for key in ("sha1", "start_seed", "prefix_hash", "parsed_sha256", "stage",
                                             "n_frames", "tarball", "member_index", "member_path_sha256")}
                for game in selected]
    cohort_sha256 = sha256_bytes(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
    return dict(games=identity, n_games=n, status=status, stop_reason=stopped, complete_archives=complete,
                cumulative_stream_bytes=cumulative, rejected=dict(sorted(rejected.items())),
                cohort_sha256=cohort_sha256)


def _sidecar(path):
    return path + ".sha256"


def _write_sidecar(path):
    with open(_sidecar(path), "w", encoding="ascii", newline="\n") as fh:
        fh.write(f"{sha256_file(path)}  {os.path.basename(path)}\n")


def _verify_sidecar(path):
    try:
        with open(_sidecar(path), encoding="ascii") as fh:
            line = fh.read().strip()
        digest, name = line.split(None, 1)
    except (OSError, ValueError) as exc:
        raise ValueError(f"sidecar SHA256 ausente o inválido para {path}") from exc
    if name.strip().lstrip("*") != os.path.basename(path) or digest != sha256_file(path):
        raise ValueError(f"integridad SHA256 inválida para {path}")


def _portable_seal_ref(seal_path, target_path):
    """Referencia portable respecto al sello; usa `/` independientemente del host."""
    base = os.path.dirname(os.path.abspath(seal_path))
    return os.path.relpath(os.path.abspath(target_path), base).replace(os.sep, "/")


def _resolve_seal_ref(seal_path, reference):
    """Resuelve sellos portables y conserva compatibilidad con referencias absolutas antiguas."""
    if os.path.isabs(reference):
        return os.path.normpath(reference)
    parts = reference.replace("\\", "/").split("/")
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(seal_path)), *parts))


def opening_identity(seal_path, final_run_plan_path, frozen_models_path, train_layout_sha256,
                     train_vocab_sha256, cache_dir):
    """Identidad inmutable de una apertura; no contiene resultados del test."""
    return dict(schema=SCHEMA_OPENING,
                independent_test_seal_sha256=sha256_file(seal_path),
                cohort_sha256=verify_seal(seal_path, require_committed_plan=True)["cohort_sha256"],
                final_run_plan_sha256=sha256_file(final_run_plan_path),
                frozen_models_sha256=sha256_file(frozen_models_path),
                train_layout_sha256=train_layout_sha256,
                train_vocab_sha256=train_vocab_sha256,
                cache_dir=os.path.abspath(cache_dir))


def claim_opening(path, identity):
    """Crea el registro una vez; una reanudación exactamente igual es idempotente."""
    payload = json.dumps(identity, sort_keys=True, indent=2) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        existing = read_json(path)
        if existing != identity:
            raise ValueError("el test independiente ya fue abierto con otra cohorte/selección")
        _verify_sidecar(path)
        return existing
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
    _write_sidecar(path)
    return identity


def verify_opening(path, *, seal_path=None, cache_dir=None):
    _verify_sidecar(path)
    record = read_json(path)
    if record.get("schema") != SCHEMA_OPENING:
        raise ValueError("schema de apertura independiente inválido")
    if seal_path and record.get("independent_test_seal_sha256") != sha256_file(seal_path):
        raise ValueError("la apertura no corresponde al sello independiente")
    if cache_dir and record.get("cache_dir") != os.path.abspath(cache_dir):
        raise ValueError("la apertura no corresponde a esta caché")
    return record


def assert_test_unopened(path=OPENING_DEFAULT):
    if os.path.exists(path):
        raise E.TestSplitAccess("el test independiente ya fue abierto; quedan prohibidos nuevos entrenamientos")


def create_seal(plan_path, inventory_path, historical_paths, out_path, require_committed_plan=False):
    plan = validate_plan(read_json(plan_path), require_committed_hash=require_committed_plan, path=plan_path)
    records = read_jsonl(inventory_path)
    if require_committed_plan and not any(sha256_lf(path) == plan["reference_splits_sha256_lf"]
                                          for path in historical_paths):
        raise ValueError("los históricos no incluyen el inventario E0/E1 fijado por el plan")
    history = []
    for path in historical_paths:
        history.extend(read_jsonl(path))
    locked = archive_lock(plan) if require_committed_plan else None
    cohort = select_cohort(plan, records, history, locked)
    if cohort["status"] == "blocked":
        raise ValueError(f"cohorte independiente bloqueada: {cohort['n_games']} < {plan['min_reduced_test_games']}")
    seal = dict(schema=SCHEMA_SEAL, plan_path=_portable_seal_ref(out_path, plan_path),
                plan_sha256_lf=sha256_lf(plan_path),
                archive_lock_sha256_lf=(ARCHIVE_LOCK_HASH_LF if require_committed_plan else None),
                inventory_path=_portable_seal_ref(out_path, inventory_path),
                inventory_sha256=sha256_file(inventory_path),
                historical=[dict(path=_portable_seal_ref(out_path, path), sha256_lf=sha256_lf(path))
                            for path in historical_paths], **cohort)
    write_json(out_path, seal)
    _write_sidecar(out_path)
    return seal


def verify_seal(seal_path, require_committed_plan=False):
    _verify_sidecar(seal_path)
    seal = read_json(seal_path)
    if seal.get("schema") != SCHEMA_SEAL:
        raise ValueError("schema de sello independiente inválido")
    plan_path = _resolve_seal_ref(seal_path, seal["plan_path"])
    inventory_path = _resolve_seal_ref(seal_path, seal["inventory_path"])
    if sha256_lf(plan_path) != seal["plan_sha256_lf"] or sha256_file(inventory_path) != seal["inventory_sha256"]:
        raise ValueError("plan o inventario cambió después del sello")
    if require_committed_plan and seal["plan_sha256_lf"] != PLAN_HASH_LF:
        raise ValueError("el sello no usa el plan independiente fijado")
    plan = validate_plan(read_json(plan_path), require_committed_hash=require_committed_plan, path=plan_path)
    history = []
    paths = []
    for item in seal["historical"]:
        historical_path = _resolve_seal_ref(seal_path, item["path"])
        if sha256_lf(historical_path) != item["sha256_lf"]:
            raise ValueError(f"inventario histórico cambió: {item['path']}")
        paths.append(historical_path)
        history.extend(read_jsonl(historical_path))
    if require_committed_plan and not any(item["sha256_lf"] == plan["reference_splits_sha256_lf"]
                                          for item in seal["historical"]):
        raise ValueError("el sello omite el inventario histórico fijado")
    locked = archive_lock(plan) if require_committed_plan else None
    if require_committed_plan and seal.get("archive_lock_sha256_lf") != ARCHIVE_LOCK_HASH_LF:
        raise ValueError("el sello no referencia el lock oficial de tarballs")
    rebuilt = select_cohort(plan, read_jsonl(inventory_path), history, locked)
    for key in ("games", "n_games", "status", "stop_reason", "complete_archives", "cumulative_stream_bytes",
                "rejected", "cohort_sha256"):
        if seal.get(key) != rebuilt.get(key):
            raise ValueError(f"sello independiente no reproduce {key}")
    return seal


def write_cache_integrity(cache_dir, seal_path, out_path=None, require_committed_plan=True):
    seal = verify_seal(seal_path, require_committed_plan=require_committed_plan)
    index_path = os.path.join(cache_dir, "index.json")
    index = read_json(index_path)
    wanted = [(game["sha1"], game["parsed_sha256"], int(game["stage"])) for game in seal["games"]]
    got = [(game["sha1"], game.get("parsed_sha256"), int(game["stage"]))
           for game in index["games"] if game["split"] == "test"]
    if got != wanted:
        raise ValueError("la caché no contiene exactamente la cohorte independiente sellada")
    files = {}
    for name in sorted(index.get("fields", {})):
        filename = name + ".npy"
        files[filename] = sha256_file(os.path.join(cache_dir, filename))
    files["vocab.json"] = sha256_file(os.path.join(cache_dir, "vocab.json"))
    manifest = dict(schema=SCHEMA_CACHE, independent_test_seal_sha256=sha256_file(seal_path),
                    index_sha256=sha256_file(index_path), files=files)
    out_path = out_path or os.path.join(cache_dir, "independent_test_cache_integrity.json")
    write_json(out_path, manifest)
    _write_sidecar(out_path)
    return out_path


def verify_cache(cache_dir, seal_path, integrity_path=None, require_committed_plan=True):
    seal = verify_seal(seal_path, require_committed_plan=require_committed_plan)
    integrity_path = integrity_path or os.path.join(cache_dir, "independent_test_cache_integrity.json")
    _verify_sidecar(integrity_path)
    manifest = read_json(integrity_path)
    if manifest.get("schema") != SCHEMA_CACHE or manifest.get("independent_test_seal_sha256") != sha256_file(seal_path):
        raise ValueError("manifiesto de integridad no corresponde al sello independiente")
    index_path = os.path.join(cache_dir, "index.json")
    if manifest.get("index_sha256") != sha256_file(index_path):
        raise ValueError("index.json cambió después del sellado de caché")
    for filename, digest in manifest.get("files", {}).items():
        if sha256_file(os.path.join(cache_dir, filename)) != digest:
            raise ValueError(f"archivo de caché alterado: {filename}")
    index = read_json(index_path)
    test_games = [game for game in index.get("games", []) if game.get("split") == "test"]
    got = [(game.get("sha1"), game.get("parsed_sha256"), int(game["stage"])) for game in test_games]
    wanted = [(game["sha1"], game["parsed_sha256"], int(game["stage"])) for game in seal["games"]]
    if got != wanted:
        raise ValueError("test de caché no coincide con la cohorte independiente")
    if any(game.get("split") not in ("train", "val", "test") for game in index.get("games", [])):
        raise ValueError("split desconocido en caché independiente")
    return seal, index


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=PLAN_DEFAULT)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--historical", action="append", required=True)
    ap.add_argument("--out", default=SEAL_DEFAULT)
    args = ap.parse_args(argv)
    seal = create_seal(args.plan, args.inventory, args.historical, args.out, require_committed_plan=True)
    print(json.dumps({key: seal[key] for key in ("n_games", "status", "stop_reason", "cohort_sha256")}))


if __name__ == "__main__":
    main()
