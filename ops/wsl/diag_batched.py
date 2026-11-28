"""Diagnóstico (no cambia nada): repite farm.phillip.check_batched y, en vez de exigir igualdad exacta, mide cuánto
difiere cada salida de la copia por lotes respecto al original fila a fila. También prueba con 1 hilo intra-op,
por si la diferencia viene del reparto de hilos de onnxruntime.
Uso (venv de slippi-ai, cwd melee-llm/train, PYTHONPATH=.:LIVE:SIM): python diag_batched.py ORIG.onnx BATCHED.onnx
"""
import sys

import numpy as np
import onnxruntime as ort
from slippi_ai import onnx_policies

original, batched = sys.argv[1], sys.argv[2]
policy = onnx_policies.load_policy_from_state(onnx_policies.load_state_from_disk(original))
temperature = next(leaf for leaf in policy.input_layout["inputs.float32"] if leaf.name == "temperature")
print("onnxruntime", ort.__version__)
for threads in [int(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "0,1").split(",")]:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    one = ort.InferenceSession(original, options, providers=["CPUExecutionProvider"])
    many = ort.InferenceSession(batched, options, providers=["CPUExecutionProvider"])
    outs = [o.name for o in one.get_outputs()]
    rng = np.random.default_rng(0)
    kinds = {"tensor(int32)": np.int32, "tensor(bool)": bool, "tensor(float)": np.float32}
    worst = {}
    for trial in range(4):
        feed = {}
        for i in one.get_inputs():
            shape, kind = (8, i.shape[1]), kinds[i.type]
            feed[i.name] = (rng.integers(0, 3, shape).astype(kind) if kind is np.int32 else
                            rng.random(shape) < 0.3 if kind is bool else rng.random(shape).astype(kind))
        feed["inputs.float32"][:, temperature.offset] = 1.0
        together = many.run(None, feed)
        alone = [one.run(None, {k: v[r:r + 1] for k, v in feed.items()}) for r in range(8)]
        for j, out in enumerate(together):
            ref = np.concatenate([a[j] for a in alone])
            if out.dtype.kind == "f":
                d = float(np.max(np.abs(out.astype(np.float64) - ref)))
                rel = d / max(1e-30, float(np.max(np.abs(ref))))
                neq = float(np.mean(out != ref))
            else:
                d, rel, neq = float(np.sum(out != ref)), 0.0, float(np.mean(out != ref))
            w = worst.setdefault(outs[j], [0.0, 0.0, 0.0, str(out.dtype), list(out.shape)])
            w[0], w[1], w[2] = max(w[0], d), max(w[1], rel), max(w[2], neq)
    print(f"intra_op_threads={threads or 'defecto'}")
    for name, (d, rel, neq, dt, shape) in worst.items():
        print(f"  {name} {dt} {shape}: max|dif|={d:.3e} rel={rel:.3e} frac_distintos={neq:.3f}")
