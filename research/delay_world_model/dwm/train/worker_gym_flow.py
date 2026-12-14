"""Install the two preverified wheels offline before reading any training tensor."""
from pathlib import Path
import sys
import os
import importlib.util
import subprocess


def main():
    if "ANTHROPIC_API_KEY" in os.environ or importlib.util.find_spec("anthropic") is not None:
        raise RuntimeError("unexpected provider in image")
    folder = Path(__file__).resolve().parent
    workspace = folder.parent
    if workspace != Path("/workspace/f1") or Path.cwd() != folder or sys.version_info[:2] != (3, 12):
        raise ValueError("unexpected working environment")
    wheels = sorted((workspace/"wheels").glob("*.whl"))
    packages = workspace/"packages"
    if len(wheels) != 2 or packages.exists():
        raise ValueError("invalid dependencies")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--no-index",
                    "--no-deps", "--no-cache-dir", "--disable-pip-version-check", "--target",
                    str(packages), *map(str, wheels)], check=True)
    sys.path.insert(0, str(packages))
    import numpy as np
    import zstandard
    if (np.__version__, zstandard.__version__) != ("2.5.5", "0.25.0"):
        raise ValueError("unexpected wheels")
    from dwm.train.worker_bindings import proof, capacity
    from dwm.train.worker_gym import run
    capacity()
    run(folder, workspace, proof())


if __name__ == "__main__":
    main()
