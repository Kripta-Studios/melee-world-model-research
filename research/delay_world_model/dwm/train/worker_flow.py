"""Fixed single-GPU F1 job. Invoked only after every input digest is validated."""
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys


def main():
    if "ANTHROPIC_API_KEY" in os.environ or importlib.util.find_spec("anthropic") is not None:
        raise RuntimeError("unexpected provider in image")
    if (platform.system(),platform.machine(),sys.version_info[:2])!=("Linux","x86_64",(3,12)):
        raise RuntimeError("expected Linux x86_64 with Python 3.12")
    folder=Path(__file__).resolve().parent
    workspace=folder.parent
    if workspace!=Path("/workspace/f1") or Path.cwd()!=folder:
        raise ValueError("unexpected working directory")
    wheels=sorted((workspace/"wheels").glob("*.whl"))
    packages=workspace/"packages"
    if len(wheels)!=2 or packages.exists():
        raise ValueError("unexpected wheelhouse")
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                    "--no-input","--no-index","--no-deps","--no-cache-dir","--target",str(packages),
                    *map(str,wheels)],check=True)
    os.environ["PYTHONPATH"]=str(folder)+":"+str(packages)
    sys.path.insert(0,str(packages))
    import numpy as np
    import zstandard
    if (np.__version__,zstandard.__version__)!=("2.5.5","0.25.0"):
        raise ValueError("incorrect dependencies")
    from dwm.train import recipes
    from dwm.train.worker_bindings import capacity,proof
    contract=proof()
    if contract["stage"]!="T-F1-03":
        raise ValueError("unknown experiment stage")
    capacity()
    subprocess.run([sys.executable,"-m","dwm.train.worker_bindings","--verify"],check=True)
    for name in recipes.VARIANTS:
        capacity()
        subprocess.run([sys.executable,"-m","dwm.train.train_encoder","--config",
                        f"configs/enc_{name}.json","--seed","0","--max-steps","50",
                        "--games-train","16","--games-val","8","--out",f"/tmp/dwm_smoke_enc_{name}"],
                       check=True)
    capacity()
    subprocess.run([sys.executable,"-m","dwm.train.pilot","--matrix","configs/matrix_F1.json",
                    "--steps","200","--out",str(workspace/"out/measurements.json")],check=True)
    print("All smoke and pilot measurements complete.",flush=True)


if __name__=="__main__":
    main()
