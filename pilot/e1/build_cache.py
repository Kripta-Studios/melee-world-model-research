"""Exporta las partidas de E1 (split A6-split-v1-E1) a una caché memmap con el MISMO formato que la de E0.

- Fuentes: uno o varios directorios de `.npz` parseados (`$E0_DATA/parsed` y, si existe, `$E0_DATA/e1/parsed`) y
  sus `splits.jsonl` (`evidence/E0/splits.jsonl` y, si existe, `evidence/E1/splits.jsonl`). Se deduplica por sha1 y
  se saltan las filas `excluded`.
- Conversión: `export_cache.convert` de E0 (solo frame_id >= 0; sticks y gatillos en la rejilla entera).
- Salida: `<out>/<campo>.npy` [N, 2], `index.json` (sha1, split, stage, start, n) y `vocab.json` (de train, con
  `floors.build_vocab` de E0).
- Por defecto solo train y val. El test A6 anterior está retirado. El test nuevo solo puede añadirse mediante
  `--independent-test-seal`, checkpoints congelados y el plan independiente fijado.

Uso:
  python -X utf8 pilot/e1/build_cache.py --out $E0_DATA/cache/e1_v1_trval
  python -X utf8 pilot/e1/build_cache.py --out $E0_DATA/cache/e1_smoke --max-train 20 --max-val 6
  python -X utf8 pilot/e1/build_cache.py --out $E0_DATA/cache/e1_smoke_items --max-train 20 --max-val 6 \
    --projectiles --reference-cache $E0_DATA/cache/e1_smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402
import independent_test as IT  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import export_cache as XC  # noqa: E402  (pilot/e0/models/export_cache.py)
import floors as FL  # noqa: E402


def extract_projectiles(z, slots=E.ITEM_SLOTS):
    """Empaqueta los proyectiles jugables como ``[N, slots, 7]`` float32.

    Los NPZ indexan los ítems contra la fila original (incluida la cuenta
    atrás), mientras que la caché solo conserva ``frame_id >= 0``. ``item_owner``
    usa el puerto físico 0..3: se remapea con ``meta_json.ports`` a las ranuras
    0/1 del modelo. Solo las fixtures legadas sin ``meta_json`` usan directamente
    owner 0/1. Los objetos sin un puerto participante no son proyectiles de los
    dos jugadores.
    El ``spawn_id`` da slots estables dentro de cada frame; si hay más de
    ``slots`` se conservan los menores de forma determinista.
    """
    playable = np.asarray(z["frame_id"]) >= 0
    out = np.zeros((int(playable.sum()), slots, E.ITEM_DIM), dtype=np.float32)
    empty_stats = dict(active=0, frames_with_projectiles=0, dropped=0, ignored_unowned=0)
    if "item_row" not in z:
        return out, empty_stats

    rows = np.asarray(z["item_row"], dtype=np.int64)
    owner = np.asarray(z["item_owner"], dtype=np.int64)
    if "meta_json" in z:
        ports = json.loads(str(z["meta_json"])).get("ports")
        if (not isinstance(ports, list) or len(ports) != 2 or len(set(ports)) != 2
                or not all(isinstance(p, int) and 0 <= p <= 3 for p in ports)):
            raise ValueError(f"meta_json.ports inválido para proyectiles: {ports!r}")
        owner_slot = np.full(owner.shape, -1, dtype=np.int64)
        for slot, physical_port in enumerate(ports):
            owner_slot[owner == physical_port] = slot
    else:
        # Compatibilidad limitada a fixtures sintéticas anteriores al metadato.
        owner_slot = np.where((owner == 0) | (owner == 1), owner, -1)
    in_bounds = (rows >= 0) & (rows < len(playable))
    on_playable = np.zeros(len(rows), dtype=bool)
    on_playable[in_bounds] = playable[rows[in_bounds]]
    owned = owner_slot >= 0
    ignored_unowned = int((in_bounds & on_playable & ~owned).sum())
    valid = in_bounds & on_playable & owned
    if not valid.any():
        empty_stats["ignored_unowned"] = ignored_unowned
        return out, empty_stats

    item_indices = np.flatnonzero(valid)
    spawn = (np.asarray(z["item_spawn_id"], dtype=np.int64)
             if "item_spawn_id" in z else np.arange(len(rows), dtype=np.int64))
    order = np.lexsort((item_indices, spawn[item_indices], rows[item_indices]))
    item_indices = item_indices[order]
    playable_index = np.full(len(playable), -1, dtype=np.int64)
    playable_index[playable] = np.arange(playable.sum())

    fields = ("item_type", "item_pos_x", "item_pos_y", "item_vel_x", "item_vel_y")
    arrays = [np.asarray(z[name]) for name in fields]
    counts = np.zeros(len(out), dtype=np.int64)
    dropped = 0
    for j in item_indices:
        frame = playable_index[rows[j]]
        slot = counts[frame]
        counts[frame] += 1
        if slot >= slots:
            dropped += 1
            continue
        out[frame, slot, 0] = 1.0
        out[frame, slot, 1] = owner_slot[j]
        out[frame, slot, 2:] = [a[j] for a in arrays]

    return out, dict(active=int(np.minimum(counts, slots).sum()),
                     frames_with_projectiles=int((counts > 0).sum()), dropped=int(dropped),
                     ignored_unowned=ignored_unowned)


def assert_reference_games(games, reference_games):
    """Exige la misma secuencia (hash, split y frames) que la caché pareada."""
    key = lambda g: (g["sha1"], g["split"], int(g["n"]))  # noqa: E731
    got = [key(g) for g in games]
    want = [key(g) for g in reference_games]
    if got != want:
        raise AssertionError(f"los juegos seleccionados no coinciden con la caché de referencia: "
                             f"seleccionados={got[:3]} referencia={want[:3]}")


def verify_test_access(splits_wanted, allow_test=False, frozen_checkpoints=None,
                       frozen_file=E.FROZEN_MODELS, independent_test_seal=None):
    """El test A6 anterior está retirado; solo admite la cohorte independiente sellada."""
    if "test" in splits_wanted:
        raise E.TestSplitAccess("el test A6 anterior está retirado y no puede exportarse")
    if independent_test_seal:
        if not allow_test or not frozen_checkpoints:
            raise E.TestSplitAccess("el test independiente exige --allow-test y checkpoints sellados")
        E.verify_frozen_checkpoints(frozen_checkpoints, frozen_file=frozen_file)
        return IT.verify_seal(independent_test_seal, require_committed_plan=True)
    return None


def select_games(parsed_dirs, split_files, splits_wanted, max_per_split):
    rows = E.read_split_rows(split_files)
    sel = []
    for sha1, r in sorted(rows.items()):
        if r["excluded"]:
            continue
        sp = r[E.SPLIT_KEY]
        if sp != E.expected_split(sha1):
            raise E.TestSplitAccess(f"split incoherente para {sha1}")
        if sp not in splits_wanted:
            continue
        path = next((os.path.join(d, sha1 + ".npz") for d in parsed_dirs
                     if os.path.exists(os.path.join(d, sha1 + ".npz"))), None)
        if path is None:
            continue
        sel.append(dict(sha1=sha1, split=sp, stage=int(r["stage"]), path=path))
    out = []
    for sp in splits_wanted:
        gs = [g for g in sel if g["split"] == sp]
        lim = max_per_split.get(sp, 0)
        out += gs[:lim] if lim else gs
    return out, rows


def validate_train_layout(games, index_path):
    """Compara identidad, etapa, longitud y offsets antes de tocar ningún NPZ reservado."""
    expected = IT.read_json(index_path)
    keys = ("sha1", "split", "stage", "start", "n")
    wanted = [{key: game[key] for key in keys} for game in expected.get("games", [])
              if game.get("split") == "train"]
    start, got = 0, []
    for game in games:
        if game["split"] == "train":
            got.append(dict(sha1=game["sha1"], split="train", stage=game["stage"], start=start, n=game["n"]))
            start += game["n"]
    if not wanted or got != wanted:
        raise E.TestSplitAccess("layout train disponible no coincide exactamente con el congelado")
    return IT.sha256_file(index_path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed-dir", action="append", default=None)
    ap.add_argument("--splits-file", action="append", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--projectiles", action="store_true",
                    help="añade projectiles.npy [N,4,7] sin cambiar el formato por defecto")
    ap.add_argument("--reference-cache",
                    help="exige exactamente los mismos sha1/splits/frames y orden que esta caché")
    ap.add_argument("--allow-test", action="store_true",
                    help="SOLO para la evaluación final de E1 (final_eval.py); queda registrado")
    ap.add_argument("--frozen-checkpoint", action="append", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--independent-test-seal", default=None,
                    help="sello de la cohorte independiente; el test A6 anterior nunca se acepta")
    ap.add_argument("--cache-integrity-out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--frozen-vocab", default=None,
                    help="vocab.json de train ya usado para construir los checkpoints")
    ap.add_argument("--train-layout-index", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--opening-record", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    t0 = time.time()
    wanted = [s.strip() for s in a.splits.split(",") if s.strip()]
    independent_seal = verify_test_access(wanted, a.allow_test, a.frozen_checkpoint,
                                          independent_test_seal=a.independent_test_seal)
    if independent_seal and not a.frozen_vocab:
        raise E.TestSplitAccess("construir test independiente exige el vocabulario train congelado")
    if independent_seal and (not a.train_layout_index or not a.opening_record):
        raise E.TestSplitAccess("construir test independiente exige layout train y apertura persistente")
    frozen_vocab = None
    if a.frozen_vocab:
        with open(a.frozen_vocab, encoding="utf-8") as fh:
            frozen_vocab = json.load(fh)
    parsed = a.parsed_dir or [d for d in E.PARSED_DIRS_DEFAULT if os.path.isdir(d)]
    games, rows = select_games(parsed, a.splits_file, wanted,
                               dict(train=a.max_train, val=a.max_val, test=a.max_test))
    E.assert_split_allowed(games, allow_test=False, context=f"build_cache:{a.out}", split_rows=rows)
    for g in games:
        with np.load(g["path"]) as z:
            g["n"] = int((z["frame_id"] >= 0).sum())
    train_layout_index_sha256 = None
    if independent_seal:
        train_layout_index_sha256 = validate_train_layout(games, a.train_layout_index)
        IT.verify_opening(a.opening_record, seal_path=a.independent_test_seal, cache_dir=a.out)
    if independent_seal:
        for sealed in independent_seal["games"]:
            path = next((os.path.join(d, sealed["sha1"] + ".npz") for d in parsed
                         if os.path.exists(os.path.join(d, sealed["sha1"] + ".npz"))), None)
            if path is None:
                raise E.TestSplitAccess(f"falta NPZ independiente sellado: {sealed['sha1']}")
            if E.sha256_file(path) != sealed["parsed_sha256"]:
                raise E.TestSplitAccess(f"NPZ independiente alterado: {sealed['sha1']}")
            with np.load(path) as z:
                n = int((z["frame_id"] >= 0).sum())
            games.append(dict(sha1=sealed["sha1"], split="test", stage=int(sealed["stage"]), path=path,
                              parsed_sha256=sealed["parsed_sha256"], n=n))
        E.log_test_access(f"build_cache_independent:{a.out}", len(independent_seal["games"]))
    if a.reference_cache:
        with open(os.path.join(a.reference_cache, "index.json"), encoding="utf-8") as fh:
            assert_reference_games(games, json.load(fh)["games"])
    N = sum(g["n"] for g in games)
    os.makedirs(a.out, exist_ok=True)
    mm = {k: np.lib.format.open_memmap(os.path.join(a.out, k + ".npy"), mode="w+", dtype=C.DTYPES[k], shape=(N, 2))
          for k in C.ALL_FIELDS}
    projectiles_mm = (np.lib.format.open_memmap(os.path.join(a.out, "projectiles.npy"), mode="w+", dtype="f4",
                                                shape=(N, E.ITEM_SLOTS, E.ITEM_DIM))
                      if a.projectiles else None)
    projectile_stats = dict(active=0, frames_with_projectiles=0, dropped=0, ignored_unowned=0)
    s = 0
    for i, g in enumerate(games):
        with np.load(g["path"]) as z:
            if json.loads(str(z["meta_json"]))["sha1"] != g["sha1"]:
                raise E.TestSplitAccess(f"npz con identidad incoherente: {g['path']}")
            o = XC.convert(z)
            if projectiles_mm is not None:
                projectiles, ps = extract_projectiles(z)
                if len(projectiles) != g["n"]:
                    raise ValueError(f"proyectiles desalineados para {g['sha1']}")
        for k in C.ALL_FIELDS:
            mm[k][s:s + g["n"]] = o[k]
        if projectiles_mm is not None:
            projectiles_mm[s:s + g["n"]] = projectiles
            for k, v in ps.items():
                projectile_stats[k] += v
        g["start"] = s
        g["source_dir"] = os.path.dirname(g.pop("path"))
        s += g["n"]
        if (i + 1) % 100 == 0:
            print(f"[{time.time()-t0:5.0f}s] {i+1}/{len(games)}", flush=True)
    for v in mm.values():
        v.flush()
    if projectiles_mm is not None:
        projectiles_mm.flush()
    info = dict(games=games, n_rows=N, split_key=E.SPLIT_KEY, split_name=E.SPLIT_NAME, splits=wanted,
                contains_test=any(g["split"] == "test" for g in games), parsed_dirs=parsed,
                splits_files=[p for p in (a.splits_file or E.SPLITS_FILES_DEFAULT) if os.path.exists(p)],
                fields={**{k: C.DTYPES[k] for k in C.ALL_FIELDS},
                        **({"projectiles": "f4[N,4,7]"} if a.projectiles else {})},
                projectile_fields=list(E.ITEM_FIELDS) if a.projectiles else None,
                projectile_stats=projectile_stats if a.projectiles else None,
                independent_test_seal_sha256=(IT.sha256_file(a.independent_test_seal)
                                              if a.independent_test_seal else None),
                frozen_vocab_sha256=(E.sha256_file(a.frozen_vocab) if a.frozen_vocab else None),
                train_layout_index_sha256=train_layout_index_sha256,
                reference_cache=os.path.abspath(a.reference_cache) if a.reference_cache else None,
                note="formato idéntico a la caché de E0 (export_cache.convert); frame_id>=0")
    E.dump_json(os.path.join(a.out, "index.json"), info)
    # vocabulario SOLO de train (mismo procedimiento que floors.py de E0)
    arrs = {f: np.load(os.path.join(a.out, f + ".npy"), mmap_mode="r") for f in C.ALL_FIELDS}
    voc = frozen_vocab if frozen_vocab is not None else FL.build_vocab(arrs, games)
    E.dump_json(os.path.join(a.out, "vocab.json"), voc)
    if independent_seal:
        IT.write_cache_integrity(a.out, a.independent_test_seal, a.cache_integrity_out)
    summ = dict(n_games=len(games), per_split={sp: sum(g["split"] == sp for g in games) for sp in wanted}, n_rows=N,
                n_actions=len(voc["actions"]), seconds=round(time.time() - t0, 1),
                peak_rss_mb=round(E.peak_rss_mb(), 1))
    print(json.dumps(summ))
    return summ


if __name__ == "__main__":
    main()
