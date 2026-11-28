"""T-01 §3: latencia de un paso de Faynt sin ISO, con el estado sintético de `model.example_inputs` (dos Fox
neutros en Final Destination, el mismo fixture que usa train/tests/test_farm.py). Uso offline, nunca netplay.

Ejecutar en el venv de Faynt, con cwd = melee-llm/train y PYTHONPATH=. (para importar farm.faynt):
    ../vendor/Faynt-Tournament/.venv/bin/python /ruta/bench_faynt.py --out resultados.json

Mide, por dispositivo y tamaño de lote:
- `upstream`: model.step tal cual (atención en caché con bucle Python por fila);
- `farm_eager`: el mismo paso con el parche batched_cache de farm/faynt.py (una escritura indexada);
- `farm_graph`: farm.faynt.GraphStep (grafo CUDA), solo en CUDA.
Además comprueba si step muta la caché que recibe, su tamaño, y el coste de bifurcar una fila a K filas.
"""
import argparse
import dataclasses
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch


def perturbed(model, batch, n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = model.example_inputs(batch, None, device=device)
    out = []
    for _ in range(n):
        state = base["game_state_t"]
        p0 = dataclasses.replace(state.p0, x=(torch.rand(batch, generator=g) * 120 - 60).to(device),
                                 action=torch.randint(0, 340, (batch,), generator=g).to(device))
        out.append(dataclasses.replace(state, p0=p0))
    return out


def timeit(fn, n, warm, device):
    for _ in range(warm):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"n": n, "median_ms": round(statistics.median(ts), 4), "p10_ms": round(ts[int(0.1 * n)], 4),
            "p90_ms": round(ts[int(0.9 * n)], 4), "p99_ms": round(ts[min(n - 1, int(0.99 * n))], 4),
            "mean_ms": round(statistics.fmean(ts), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / "projects/ai/melee-llm/vendor/Faynt-Tournament/weights/Faynt-10M-Arena"))
    ap.add_argument("--batches", default="1,64")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-cpu", type=int, default=60)
    ap.add_argument("--cpu-threads", default="8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModel
    import farm.faynt as farm

    res = {"python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "cuda_available": torch.cuda.is_available(), "platform": platform.platform(),
           "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "weights": a.weights, "fixture": "model.example_inputs(batch, None) con p0.x y p0.action aleatorios",
           "results": []}
    batches = [int(b) for b in a.batches.split(",")]

    # --- semántica de la caché (CPU, upstream, sin parche) ---
    model = AutoModel.from_pretrained(a.weights, trust_remote_code=True).eval()
    attn_cls = type(model.policy.backbone.layers[0].attention)
    upstream_fc = attn_cls.forward_cached
    kv_cls = type(model.init_cache(1, device="cpu"))
    upstream_reset = kv_cls.reset_slots
    res["params"] = sum(p.numel() for p in model.parameters())
    with torch.inference_mode():
        cache = model.init_cache(2, device="cpu")
        res["cache_shape_keys"] = list(cache.keys.shape)
        res["cache_dtype"] = str(cache.keys.dtype)
        res["cache_storage_report_B2"] = cache.storage_report()
        ex = model.example_inputs(2, None, device="cpu")
        before = cache.keys.clone(), cache.valid_length.clone(), cache.write_position.clone(), cache.next_position.clone()
        out = model.step(game_state_t=ex["game_state_t"], controller_t=ex["controller_t"], cache=cache,
                         reset_mask=torch.tensor([True, True]), sample=False)
        res["step_returns_same_cache_object"] = out.cache is cache
        res["step_mutates_keys_in_place"] = not torch.equal(before[0], cache.keys)
        res["valid_length_before_after"] = [before[1].tolist(), cache.valid_length.tolist()]
        res["write_position_before_after"] = [before[2].tolist(), cache.write_position.tolist()]
        res["next_position_before_after"] = [before[3].tolist(), cache.next_position.tolist()]
        res["logit_shapes"] = {k: list(v.shape) for k, v in out.logits.items()}
        # Independencia entre filas: dos filas con la misma historia dan los mismos logits que una sola
        c1 = model.init_cache(1, device="cpu")
        ex1 = model.example_inputs(1, None, device="cpu")
        o1 = model.step(game_state_t=ex1["game_state_t"], controller_t=ex1["controller_t"], cache=c1,
                        reset_mask=torch.tensor([True]), sample=False)
        res["batch_row_equals_single_row_maxabs"] = float((o1.logits["buttons"][0] - out.logits["buttons"][0]).abs().max())

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for device in devices:
        threads_list = [int(t) for t in a.cpu_threads.split(",")] if device == "cpu" else [None]
        for threads in threads_list:
            if threads:
                torch.set_num_threads(threads)
            model = AutoModel.from_pretrained(a.weights, trust_remote_code=True).eval().to(device)
            assert type(model.policy.backbone.layers[0].attention) is attn_cls  # el parche se restaura en la misma clase
            n = a.n if device == "cuda" else a.n_cpu
            for batch in batches:
                frames = perturbed(model, batch, 64, device)
                ctrl = model.example_inputs(batch, None, device=device)["controller_t"]
                for variant in ("upstream", "farm_eager"):
                    if variant == "upstream":
                        attn_cls.forward_cached, attn_cls._batched = upstream_fc, False
                    else:
                        attn_cls.forward_cached, attn_cls._batched = upstream_fc, False
                        farm.batched_cache(model)
                    cache = model.init_cache(batch, device=device)
                    reset = torch.zeros(batch, dtype=torch.bool, device=device)
                    gen = torch.Generator(device=device).manual_seed(0)
                    it = {"i": 0}

                    def step():
                        s = frames[it["i"] % len(frames)]
                        it["i"] += 1
                        with torch.inference_mode():
                            o = model.step(game_state_t=s, controller_t=ctrl, cache=cache, reset_mask=reset,
                                           temperature=1.0, generator=gen)
                            o.controller.as_packed_tensor().cpu()

                    r = timeit(step, n, 10 if device == "cpu" else 30, device)
                    r.update(device=device, batch=batch, variant=variant, cpu_threads=threads)
                    res["results"].append(r)
                    print(json.dumps(r), flush=True)
                attn_cls.forward_cached, attn_cls._batched = upstream_fc, False
                if device == "cuda":
                    try:
                        g = farm.GraphStep(model, batch, temperature=1.0, seed=0)
                        it = {"i": 0}

                        def gstep():
                            s = frames[it["i"] % len(frames)]
                            it["i"] += 1
                            for (_, dst), (_, src) in zip(g.inputs, farm._leaves(s)):
                                dst.copy_(src)
                            g.step([False] * batch).float().cpu()

                        r = timeit(gstep, n, 30, device)
                        r.update(device=device, batch=batch, variant="farm_graph", cpu_threads=None)
                    except Exception as e:  # noqa: BLE001
                        r = {"device": device, "batch": batch, "variant": "farm_graph", "error": repr(e)}
                    attn_cls.forward_cached, attn_cls._batched = upstream_fc, False
                    kv_cls.reset_slots, kv_cls._masked_reset = upstream_reset, False
                    res["results"].append(r)
                    print(json.dumps(r), flush=True)
            # bifurcar la caché de una fila a K filas (lo que exigiría evaluar K hipótesis con historias propias)
            for K in (8, 64):
                cache = model.init_cache(1, device=device)

                def fork():
                    idx = torch.zeros(K, dtype=torch.long, device=device)
                    return (cache.keys.index_select(1, idx), cache.values.index_select(1, idx),
                            cache.valid_length.index_select(0, idx), cache.write_position.index_select(0, idx),
                            cache.next_position.index_select(0, idx))

                r = timeit(fork, 200, 10, device)
                r.update(device=device, batch=K, variant="cache_fork_1_to_K", cpu_threads=threads)
                res["results"].append(r)
                print(json.dumps(r), flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
