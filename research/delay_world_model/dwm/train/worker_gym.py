"""F1-4 worker. Independent readouts from train anchors and frozen encoder tensors."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
import numpy as np
import torch

from dwm.eval import batched_probes, field_heads
from dwm.eval.probes import weight_digest
from dwm.models.encoders import FrameEncoder
from dwm.registry.records import canonical, file_sha, sha


def compressed(data):
    """A bounded lossless envelope. The enclosed torch archive is never unpickled unrestricted."""
    import io, zlib
    raw = io.BytesIO()
    torch.save(data, raw)
    content = raw.getbuffer()
    if not 0 < len(content) <= 700*2**20:
        raise ValueError("unexpected uncompressed job size")
    return dict(schema="dwm-gym-tensors/1", size=len(content), sha256=hashlib.sha256(content).hexdigest(),
                archive=torch.frombuffer(bytearray(zlib.compress(content, 2)), dtype=torch.uint8))


def unpack(path):
    import io, zlib
    if path.is_symlink() or not 0 < path.stat().st_size <= 300*2**20:
        raise ValueError("invalid input volume")
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if (doc["schema"] != "dwm-gym-tensors/1" or not 0 < doc["size"] <= 700*2**20
            or doc["archive"].dtype != torch.uint8 or doc["archive"].ndim != 1):
        raise ValueError("invalid tensor envelope")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(doc["archive"].numpy(), doc["size"]+1)
    if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or len(raw) != doc["size"]
            or hashlib.sha256(raw).hexdigest() != doc["sha256"]):
        raise ValueError("invalid decompression or digest")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def check(payload):
    x, s = payload["windows"], payload["stage"]
    if (payload["schema"] != "dwm-f1-gym-training/1" or x.shape != (16384, 16, 2, 61)
            or x.dtype != torch.float32 or s.shape != (16384,) or s.dtype != torch.long
            or not torch.isfinite(x).all() or bool(((s < 0) | (s >= 6)).any())):
        raise ValueError("invalid training cohort")
    if len(payload["truth"]) != 30 or any(t.shape != (len(x),) for t in payload["truth"].values()):
        raise ValueError("invalid training target")
    cfg = payload["design"]
    if (cfg["device"] != "cuda" or cfg["steps"] != 1500 or cfg["seed"] != 0
            or cfg["batch"] != 256 or cfg["encoder_batch"] != 128
            or cfg["heads"] != ["linear", "mlp"] or cfg["representations"] != ["h_pre", "z_post"]):
        raise ValueError("unsupported probe design")


def load_encoder(payload, key):
    from dwm.models.encoders import e1_module
    item = payload["models"][key]
    vocab = e1_module("data").Vocab(payload["vocab"])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        enc = FrameEncoder(item["config"], vocab, payload["stats"])
    enc.load_state_dict(item["weights"], strict=True)
    enc.eval().requires_grad_(False)
    if weight_digest(enc) != key:
        raise ValueError("encoder identity mismatch")
    return enc


@torch.no_grad()
def features(payload, key, device, n):
    enc = load_encoder(payload, key).to(device)
    h, z = [], []
    for x, stage in zip(payload["windows"][:n].split(128), payload["stage"][:n].split(128), strict=True):
        first, second = enc.encode_endpoint(x.to(device), stage.to(device))
        h.append(first.cpu())
        z.append(second.cpu())
    return torch.cat(h), torch.cat(z)


def output_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        x = tensor.contiguous()
        h.update(canonical([list(x.shape), str(x.dtype)]))
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def parity(payload):
    """CPU forward for every exported model and short fits for each width."""
    torch.set_num_threads(1)
    check(payload)
    results, examples = {}, {}
    for key in sorted(payload["models"]):
        pair = features(payload, key, "cpu", 32)
        results[key] = output_hash(pair)
        for rep, x in zip(payload["design"]["representations"], pair):
            examples.setdefault(int(x.shape[-1]), {})[key, rep] = x
    truth = {k: v[:32] for k, v in payload["truth"].items()}
    cfg = dict(payload["design"], steps=2, batch=16, device="cpu")
    fits = {}
    for width, arrays in examples.items():
        subset = dict(list(arrays.items())[:2])
        for head in cfg["heads"]:
            fitted = batched_probes.fit_many(subset, truth, payload["classes"], head, cfg)
            preds = []
            for key, x in subset.items():
                values = field_heads.predict(fitted[key], x)
                if set(values) != set(truth):
                    raise ValueError("unexpected label set")
                preds.extend(torch.from_numpy(values[k]) for k in sorted(values))
            fits[f"{head}_{width}"] = output_hash(preds)
    return dict(forwards=results, fits=fits)


def run(folder, workspace, doc):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    payload_path = workspace / "data/gym_train.pt"
    if (doc["stage"] != "T-F1-06" or file_sha(payload_path) != doc["data_sha256"]
            or not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 4090"):
        raise ValueError("unapproved training environment")
    payload = unpack(payload_path)
    check(payload)
    if sorted(payload["models"]) != sorted(doc["parity"]["forwards"]):
        raise ValueError("training package does not match local reference")
    cfg = payload["design"]
    results = workspace / "out"
    index, elapsed = {}, 0.
    models = sorted(payload["models"], key=lambda k: (payload["models"][k]["config"]["encoder"]["latent_dim"], k))
    for j in range(0, len(models), 4):
        keys = models[j:j+4]
        start = time.monotonic()
        vectors = {k: features(payload, k, "cuda", 16384) for k in keys}
        samples = {k: [a[:32].clone() for a in v] for k, v in vectors.items()}
        saved = {}
        for i, rep in enumerate(cfg["representations"]):
            for width in sorted({v[i].shape[1] for v in vectors.values()}):
                xs = {(k, rep): v[i] for k, v in vectors.items() if v[i].shape[1] == width}
                for head in cfg["heads"]:
                    fitted = batched_probes.fit_many(xs, payload["truth"], payload["classes"], head, cfg)
                    for key, state in fitted.items():
                        if set(field_heads.predict(state, xs[key][:32])) != set(payload["truth"]):
                            raise ValueError("invalid training output")
                        saved[key[0], rep, head] = state
        torch.cuda.synchronize()
        seconds = time.monotonic()-start
        elapsed += seconds
        name = f"fit_{j:03}.pt"
        result = dict(keys=keys, states=saved, sample=samples, elapsed=seconds)
        with (results/name).open("xb") as f:
            torch.save(result, f)
        index[name] = dict(keys=keys, seconds=seconds, sha256=file_sha(results/name))
        print("readout", j+len(keys), len(models), round(seconds, 3), flush=True)
    info = dict(schema="dwm-gym-receipt/1", worker=sha(doc), files=index, gpu_h=elapsed/3600.,
                vram=torch.cuda.max_memory_allocated(), torch=str(torch.__version__), numpy=np.__version__,
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    with (results/"gym.json").open("xb") as f:
        f.write(canonical(info))


if __name__ == "__main__":
    import sys
    body = unpack(Path(sys.argv[1]))
    print(sha(parity(body)), flush=True)
