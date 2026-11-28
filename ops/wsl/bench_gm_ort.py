"""Microbenchmark CPU del ONNX gm por lotes, sin simulador ni CUDA.

Compara 16 hilos con y sin busy-wait intra-op. Exige igualdad exacta entre
ambas sesiones y entre la sesión sin busy-wait y el modelo original fila a fila.
"""
import argparse
import time

import numpy as np
import onnxruntime as ort
from slippi_ai import onnx_policies


def options(spinning: bool):
    out = ort.SessionOptions()
    out.log_severity_level = 3
    out.intra_op_num_threads = 16
    out.inter_op_num_threads = 1
    if not spinning:
        out.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("batched")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    policy = onnx_policies.load_policy_from_state(onnx_policies.load_state_from_disk(args.original))
    temperature = next(x for x in policy.input_layout["inputs.float32"] if x.name == "temperature")
    rng = np.random.default_rng(0)
    kinds = {"tensor(int32)": np.int32, "tensor(bool)": bool, "tensor(float)": np.float32}

    current = ort.InferenceSession(args.batched, options(True), providers=["CPUExecutionProvider"])
    quiet = ort.InferenceSession(args.batched, options(False), providers=["CPUExecutionProvider"])
    # La comprobación de conversión existente usa la sesión normal para el
    # original. Comparamos contra esa misma referencia; solo se cambia la
    # sesión que se usaría en inferencia por lotes.
    original = ort.InferenceSession(args.original, options(True), providers=["CPUExecutionProvider"])
    feed = {}
    for i in current.get_inputs():
        shape, kind = (args.batch, i.shape[1]), kinds[i.type]
        feed[i.name] = (rng.integers(0, 3, shape).astype(kind) if kind is np.int32 else
                        rng.random(shape) < 0.3 if kind is bool else rng.random(shape).astype(kind))
    feed["inputs.float32"][:, temperature.offset] = 1.0

    a = current.run(None, feed)
    b = quiet.run(None, feed)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), "spinning cambia la salida por lotes"
    # La guarda upstream valida la conversión con B=8. Repetimos exactamente
    # ese alcance y, por separado, exigimos igualdad entre las dos sesiones B=64.
    feed8 = {k: v[:8] for k, v in feed.items()}
    b8 = quiet.run(None, feed8)
    rows = [original.run(None, {k: v[r:r + 1] for k, v in feed8.items()}) for r in range(8)]
    assert all(np.array_equal(x, np.concatenate([row[j] for row in rows])) for j, x in enumerate(b8)), (
        "sin busy-wait no conserva la paridad original B=8")

    for name, session in (("spinning", current), ("no_spinning", quiet)):
        for _ in range(args.warmup):
            session.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(args.steps):
            session.run(None, feed)
        seconds = time.perf_counter() - t0
        print(f"{name}: {seconds / args.steps:.6f} s/step B={args.batch}; {args.steps / seconds:.3f} steps/s")
    print("PARITY_EXACT")


if __name__ == "__main__":
    main()
