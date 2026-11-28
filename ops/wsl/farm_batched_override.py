"""Desvío local, sin tocar melee-llm: si FARM_PHILLIP_BATCHED está definida, `farm.phillip.BATCHED` (fijada en el
código a /mnt/data/melee/phillip-batched, train/farm/phillip.py:20) pasa a ser esa ruta en cuanto se importa el módulo.
Si FARM_PHILLIP_THREADS está definida, sustituye además el valor por defecto de `threads` de `PhillipBrain`.
FARM_PHILLIP_NO_SPINNING=1 conserva esos hilos pero desactiva el busy-wait intra-op de ONNX Runtime.

Motivo: /mnt es de root en WSL y no hay sudo sin contraseña, así que /mnt/data no se puede crear. Solo cambia dónde
se guardan las copias por lotes de los ONNX de Phillip; su conversión y su comprobación fila a fila
(farm/phillip.py:23-68) siguen siendo las del autor. Se instala con un .pth en el venv de slippi-ai
(ops/wsl/11_install_override.sh) y se retira borrando ese .pth. Con
`sudo mkdir -p /mnt/data/melee && sudo chown -R "$USER" /mnt/data` deja de hacer falta.
"""
import importlib.abc
import os
import sys
from pathlib import Path

_TARGET = "farm.phillip"


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET or "FARM_PHILLIP_BATCHED" not in os.environ:
            return None
        sys.meta_path.remove(self)
        try:
            import importlib.util
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            module.BATCHED = Path(os.environ["FARM_PHILLIP_BATCHED"])
            print(f"[farm_batched_override] farm.phillip.BATCHED = {module.BATCHED}", file=sys.stderr)
            if "FARM_PHILLIP_THREADS" in os.environ:
                defaults = module.PhillipBrain.__init__.__defaults__
                module.PhillipBrain.__init__.__defaults__ = (*defaults[:-1], int(os.environ["FARM_PHILLIP_THREADS"]))
                print(
                    f"[farm_batched_override] PhillipBrain threads = {os.environ['FARM_PHILLIP_THREADS']}",
                    file=sys.stderr,
                )
            if os.environ.get("FARM_PHILLIP_NO_SPINNING") == "1":
                import melee_llm.bots.bot_phillip as bot_phillip
                import onnxruntime as ort

                base = ort.SessionOptions

                def pin_without_spinning(n):
                    def options():
                        out = base()
                        out.intra_op_num_threads = n
                        out.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        return out

                    ort.SessionOptions = options

                bot_phillip._pin_onnx_threads = pin_without_spinning
                print("[farm_batched_override] ORT intra-op spinning = 0", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


if "FARM_PHILLIP_BATCHED" in os.environ and not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
