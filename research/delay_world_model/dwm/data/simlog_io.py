"""Compressed, bounded SIM fragments. Validate manifest and raw controls on read."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from dwm.registry.records import canonical, publication
from . import simlog_schema as schema
from .raw_control import PhysicalCodec, decode_raw

try:
    import zstandard as _zstd
except ImportError:
    try:
        from compression import zstd as _zstd
    except ImportError:
        _zstd = None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _name(game, index, compression):
    stem = f"lane{game['lane']}-g{game['generation']}-{index:06d}.npz"
    return stem + (".zst" if compression == "zstd" else "")


def write_fragment(root, game, arrays):
    """Serialize portable JSON as uint8, never as NumPy pickle objects."""
    for key in ("match_config", "metadata"):
        arrays[key] = np.frombuffer(canonical(game[key]), np.uint8)
    compression = "zstd" if _zstd is not None else "npz"
    buf = io.BytesIO()
    if compression == "zstd":
        np.savez(buf, **arrays)
        payload = _zstd.compress(buf.getvalue())
    else:
        np.savez_compressed(buf, **arrays)
        payload = buf.getvalue()
    name = _name(game, len(game["fragments"]), compression)
    publication(root / name, payload)
    game["fragments"].append(dict(
        file=name, sha256=_sha(payload), first=int(arrays["frame_age"][0]),
        frames=len(arrays["frame_age"]), compression=compression,
        bytes=len(payload), uncompressed_bytes=sum(x.nbytes for x in arrays.values()),
        regenerable=False))


def publish(root, manifest):
    raw = canonical(manifest)
    publication(root / "manifest.json", raw)
    publication(root / "manifest.sha256", (_sha(raw) + "\n").encode("ascii"))


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"linked or missing SIM artifact {path.name}")
    return path.read_bytes()


def _manifest(root):
    raw = _read(root / "manifest.json")
    if _sha(raw) != _read(root / "manifest.sha256").decode("ascii").strip():
        raise ValueError("SIM manifest SHA mismatch")
    manifest = json.loads(raw)
    if (canonical(manifest) != raw or manifest["schema"] != schema.SCHEMA
            or manifest["regenerable"] is not False):
        raise ValueError("invalid SIM manifest")
    lanes = schema.integer(manifest["lanes"], 1)
    chunk = schema.integer(manifest["chunk_frames"], 1, schema.MAX_CHUNK)
    spec, sha = manifest["rival_spec"], manifest["rival_sha"]
    remote = schema.rival_identity(spec, sha)
    generations = {}
    for game in manifest["games"]:
        lane = schema.integer(game["lane"], 0, lanes-1)
        generation = schema.integer(game["generation"], 1)
        if generation != generations.get(lane, 0) + 1:
            raise ValueError("unexpected SIM generation")
        generations[lane] = generation
        schema.validate_game(game["match_config"], game["metadata"], game["delay"], game["kinds"],
                             spec, sha, remote)
        schema.digest(game["traj_hash"])
        count = 0
        for i, part in enumerate(game["fragments"]):
            codec = part["compression"]
            if (codec not in ("npz", "zstd") or part["file"] != _name(game, i, codec)
                    or part["regenerable"] is not False or schema.integer(part["first"]) != count):
                raise ValueError("misplaced SIM fragment")
            schema.digest(part["sha256"])
            schema.integer(part["bytes"], 1)
            schema.integer(part["uncompressed_bytes"], 1)
            count += schema.integer(part["frames"], 1, chunk)
        if count != schema.integer(game["frames"], 2):
            raise ValueError("incomplete SIM game")
    if len(generations) != lanes:
        raise ValueError("incomplete SIM lanes")
    return manifest


def read_manifest(root):
    """Verify provenance, authorized phase, identities and the declared inventory."""
    try:
        return _manifest(schema.directory(root))
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed SIM manifest") from exc


def _unpack(root, game, part):
    payload = _read(root / part["file"])
    if len(payload) != part["bytes"] or _sha(payload) != part["sha256"]:
        raise ValueError("SIM fragment SHA mismatch")
    if part["compression"] == "zstd":
        if _zstd is None:
            raise RuntimeError("zstd support required to read this recording")
        payload = _zstd.decompress(payload)
        method = zipfile.ZIP_STORED
    else:
        method = zipfile.ZIP_DEFLATED
    stream = io.BytesIO(payload)
    with zipfile.ZipFile(stream) as archive:
        contents = archive.infolist()
        if (len(contents) != len(set(archive.namelist()))
                or any(x.compress_type != method for x in contents)
                or sum(x.file_size for x in contents) > part["uncompressed_bytes"] + 65536):
            raise ValueError("unexpected SIM compression or fragment layout")
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as src:
        data = {field: src[field] for field in src.files}
    if sum(x.nbytes for x in data.values()) != part["uncompressed_bytes"]:
        raise ValueError("incorrect uncompressed size")
    for key in ("match_config", "metadata"):
        encoded = data.pop(key)
        if (encoded.ndim != 1 or encoded.dtype != np.uint8 or encoded.tobytes() != canonical(game[key])):
            raise ValueError("SIM fragment belongs to a different match")
    dtype = data["sent_raw"].dtype
    schema.check_dtype(dtype)
    expected = schema.frame_arrays(part["frames"], dtype)
    if data.keys() != expected.keys():
        raise ValueError("incorrect SIM fields")
    for key, x in data.items():
        if (x.shape != expected[key].shape or x.dtype != expected[key].dtype
                or x.dtype.kind == "f" and not np.isfinite(x).all()):
            raise ValueError(f"malformed SIM field {key}")
    return data


def _equal(a, b, field):
    if not np.array_equal(a, b):
        raise ValueError(f"inconsistent SIM {field}")


def _indices(data, game, first):
    last = game["frames"] - 1
    t = np.arange(first, first + len(data["frame_age"]))
    _equal(data["frame_age"], t, "ages")
    _equal(data["active"], t < last, "active")
    _equal(data["reset"], t == 0, "reset")
    _equal(data["done"], t == last, "terminal")
    for p, (kind, d) in enumerate(zip(game["kinds"], game["delay"])):
        _equal(data["delay"][:, p], np.full_like(t, d), "delay")
        chosen = (t + (d if kind == "present" else 0) < last) & (kind in schema.LOCAL)
        observed = chosen & (t + d + 1 <= last)
        mask = data["available_mask"][:, p]
        for key in ("chosen13", "chosen14", "decision_id"):
            _equal(mask[key], chosen, key)
        _equal(mask["sent_raw"], t < last, "emission mask")
        _equal(mask["applied_raw"], t > 0, "application mask")
        _equal(mask["applied14"], t > 0, "decoded application mask")
        _equal(mask["application_frame"], observed, "observed application mask")
        _equal(data["decision_id"][:, p], np.where(chosen, t, -1), "logical ID")
        due = data["application_frame"][:, p]
        _equal(due[:, 0], np.where(chosen, t+d+1, -1), "predicted application")
        _equal(due[:, 1], np.where(observed, t+d+1, -1), "observed application")
        if any(np.any(data[k][~chosen, p]) for k in ("chosen13", "chosen14")):
            raise ValueError("unavailable SIM choice has stored labels")


def _checked_parts(root, game):
    """Keep the unresolved physical commands, including across chunk boundaries."""
    queues = [deque(), deque()]
    codecs = [PhysicalCodec(p+1) if k in schema.LOCAL else None for p, k in enumerate(game["kinds"])]
    previous = frame_id = None
    trajectory = hashlib.sha256()
    for part in game["fragments"]:
        a = _unpack(root, game, part)
        _indices(a, game, part["first"])
        for i, age in enumerate(a["frame_age"]):
            if frame_id is not None and frame_id + 1 != a["frame_id"][i]:
                raise ValueError("skipped SIM frame")
            frame_id = int(a["frame_id"][i])
            if previous is not None:
                if previous.dtype != a["applied_raw"].dtype:
                    raise ValueError("changed native input dtype")
                _equal(previous, a["applied_raw"][i], "raw application")
                for p in (0, 1):
                    _equal(decode_raw(previous[p]), a["applied14"][i, p], "applied codec")
            if a["done"][i]:
                continue
            previous = a["sent_raw"][i].copy()
            trajectory.update(previous.tobytes())
            for p, codec in enumerate(codecs):
                if codec is None:
                    continue
                if a["available_mask"]["chosen13"][i, p]:
                    raw = codec.raw(a["chosen13"][i, p])
                    _equal(decode_raw(raw), a["chosen14"][i, p], "chosen codec")
                    queues[p].append(raw)
                if age < game["delay"][p]:
                    if any(previous[p][k] != 0 for k in schema.RAW_KEYS):
                        raise ValueError("nonneutral SIM warm-up")
                else:
                    expected = queues[p].popleft()
                    if any(previous[p][k] != expected[k] for k in schema.RAW_KEYS):
                        raise ValueError("emission does not match pending decision")
        yield a
    if trajectory.hexdigest() != game["traj_hash"]:
        raise ValueError("SIM trajectory hash mismatch")


def verify(root):
    """Check all sealed fragments in bounded memory, returning the manifest."""
    manifest = read_manifest(root)
    for game in manifest["games"]:
        for _ in _checked_parts(Path(root), game):
            pass
    return manifest


def read_game(root, lane=0, generation=1):
    """Read one verified game in physical time, never an entire campaign."""
    manifest = read_manifest(root)
    key = (schema.integer(lane), schema.integer(generation, 1))
    for game in manifest["games"]:
        if (game["lane"], game["generation"]) == key:
            parts = list(_checked_parts(Path(root), game))
            arrays = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
            return dict(arrays, **{k: game[k] for k in ("lane", "generation", "match_config",
                                                        "metadata", "kinds", "traj_hash")})
    raise ValueError("SIM game not in manifest")


def budget(root, total_games=432):
    """Project from 24 completed matches, checking both Windows and WSL volumes.

    Estimate remaining disk at the larger of measured average duration and
    23,694 frames per match. Return the measurement before any new launch.
    """
    doc = verify(root)
    first = doc["games"][:24]
    if len(first) != 24 or len({g["match_config"]["seed"] for g in first}) != 24:
        raise ValueError("24 distinct completed SIM games required for projection")
    total_games = schema.integer(total_games, 24)
    fragments = [part for game in first for part in game["fragments"]]
    frames = sum(part["frames"] for part in fragments)
    raw = sum(part["uncompressed_bytes"] for part in fragments)
    size = sum(part["bytes"] for part in fragments)
    size += sum((Path(root) / k).stat().st_size for k in ("manifest.json", "manifest.sha256"))
    per_game = max(frames/24, 23694) * size / frames
    remaining = int(np.ceil(per_game * (total_games - 24)))
    free = shutil.disk_usage(root).free
    if Path("/mnt/c").is_dir():
        free = min(free, shutil.disk_usage("/mnt/c").free)
    return dict(observed_games=24, frames=frames, bytes_per_frame=size/frames,
                raw_bytes_per_frame=raw/frames, compression_ratio=raw/size,
                projected_bytes=int(np.ceil(per_game * total_games)), remaining_bytes=remaining,
                free_bytes=free, projected_free_bytes=free-remaining, proceed=free-remaining >= 20*2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "budget"))
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=432)
    args = parser.parse_args()
    if args.command == "budget":
        info = budget(args.dir, args.games)
        print(json.dumps(info, sort_keys=True))
        if not info["proceed"]:
            raise SystemExit("insufficient free disk after SIM projection")
    else:
        manifest = verify(args.dir)
        print(json.dumps(dict(games=len(manifest["games"]), sha256=_sha(canonical(manifest)))))
