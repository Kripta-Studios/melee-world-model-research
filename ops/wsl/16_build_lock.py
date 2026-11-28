"""Construye ops/route_lock.json (esquema de ruta_sota/09 §5.1) a partir de lo registrado en WSL.
Uso (en WSL): python3 -I 16_build_lock.py ~/projects/ai/route_meta versions.txt extract.txt salida.json
- route_meta: weights_sha256.txt, *.tree.json, *.revision.json y freeze_*.txt
- versions.txt: salida de 08_versions.sh
- extract.txt: salida de 09_extract_iso.sh
"""
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

meta, versions_txt, extract_txt, out = (Path(p).expanduser() for p in sys.argv[1:5])
HOME = Path.home()
LIVE = HOME / "projects/ai/melee-llm"
BRUTE = HOME / "projects/ai/melee-brute"


def kv(path):
    d = {}
    for line in path.read_text().splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            d.setdefault(k.strip(), v.strip())
    return d


V, X = kv(versions_txt), kv(extract_txt)


def git(d):
    sha = subprocess.check_output(["git", "-C", str(d), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(d), "status", "--porcelain", "--untracked-files=no"], text=True)
    untracked = subprocess.check_output(["git", "-C", str(d), "status", "--porcelain"], text=True)
    return {"sha": sha, "tracked_changes": len(dirty.splitlines()),
            "untracked": [l[3:] for l in untracked.splitlines() if l.startswith("??")]}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


weights = {}
for line in (meta / "weights_sha256.txt").read_text().splitlines():
    repo_rev, digest, name = line.split()
    repo, rev = repo_rev.split("@")
    w = weights.setdefault(repo, {"revision": rev, "files": {}})
    w["files"][name] = {"sha256": digest, "downloaded": True}
for repo, w in weights.items():
    tree = json.loads((meta / f"{repo.replace('/', '_')}.tree.json").read_text())
    for e in tree:
        if e["type"] == "file" and e["path"] not in w["files"] and repo.startswith("frisson"):
            w["files"][e["path"]] = {"sha256": (e.get("lfs") or {}).get("oid", "PENDIENTE: sin LFS, no descargado"),
                                     "downloaded": False, "note": "no descargado (no hace falta para cargar el modelo)"}
index = {m["name"]: m for m in json.loads((HOME / "projects/ai/weights/phillip/index-v1.json").read_text())["models"]}
phillip_models = {n: {"file": f"{n}.onnx", "sha256": weights["vladfi/phillip-models"]["files"][f"{n}.onnx"]["sha256"],
                      "delay": index[n]["delay"], "agent_type": index[n]["agent_type"],
                      "index_v1_sha256_match": index[n]["sha256"] == weights["vladfi/phillip-models"]["files"][f"{n}.onnx"]["sha256"]}
                  for n in ("fox_d18_ditto_v4", "fox_d18_imitation_v3", "fox_d18_vs_yoshi_v3", "gm", "plat")}

freeze = {}
for f in sorted(meta.glob("freeze_*.txt")):
    lines = f.read_text().splitlines()
    pick = {}
    for l in lines:
        m = re.match(r"^([A-Za-z0-9_.-]+)==(.+)$", l)
        if m and m.group(1).lower() in {"torch", "transformers", "numpy", "melee", "onnxruntime-gpu", "onnxruntime",
                                         "safetensors", "nvidia-cudnn-cu12", "nvidia-cuda-runtime-cu12", "pytest"}:
            pick[m.group(1)] = m.group(2)
        elif " @ " in l or l.startswith("-e "):
            pick[l.split(" @ ")[0].replace("-e ", "")] = l
    freeze[f.stem.replace("freeze_", "")] = {"packages": len(lines), "key": pick, "sha256_freeze": sha256(f)}

so = BRUTE / "build/melee_core/python-release/libmelee_core.so"
override = LIVE / "vendor/slippi-ai/.venv/lib/python3.12/site-packages/farm_batched_override.py"
lock = {
    "schema": "route_lock.v1 (ruta_sota/09 §5.1; RES-8)",
    "written": date.today().isoformat(),
    "written_by": "T-01/T-02/T-04, ruta_sota/anexos/T01_plataforma_wsl2.md",
    "code": {
        "melee_llm": {**git(LIVE), "remote": "https://github.com/mateo19182/melee-llm", "path": "~/projects/ai/melee-llm",
                      "why": "HEAD de main el 2026-11-22 (git ls-remote) = ef8ff4ac, el fijado por RES-8; no ha avanzado"},
        "melee_brute": {**git(BRUTE), "remote": "https://github.com/mateo19182/melee-brute", "path": "~/projects/ai/melee-brute",
                        "role": "checkout MELEE_SIM (train/farm/common.py:24) y el mismo SHA que fija tool.uv.sources en melee-llm/pyproject.toml",
                        "libmelee_core_so_sha256": sha256(so) if so.is_file() else "PENDIENTE",
                        "libmelee_core_so_path": "build/melee_core/python-release/libmelee_core.so (make python-release)"},
        "melee_brute_in_main_venv": "git+https://github.com/mateo19182/melee-brute@090e54b048b7d51e82f9f6b551046c2ca8b130c7 (uv.lock); la granja antepone MELEE_SIM en sys.path, así que usa el checkout anterior",
        "slippi_ai": {**git(LIVE / "vendor/slippi-ai"), "remote": "https://github.com/vladfi1/slippi-ai", "source": "docs/bots.md:45 (5ada33e)"},
        "faynt_tournament": {**git(LIVE / "vendor/Faynt-Tournament"), "remote": "https://github.com/Na00s/Faynt-Tournament", "source": "docs/bots.md:45 (d209617)",
                             "role": "solo aloja el venv de la granja y weights/; su código no se ejecuta"},
        "melee_sim_light": {"sha": "no usado: la ruta usa melee-brute, que lo incluye (fork)", "upstream_ref": "eea7b5fbcd0243baf4c1956d52f3e1d0f536edc4"},
        "local_override": {"file": "ops/wsl/farm_batched_override.py", "installed": str(override),
                           "sha256": sha256(override) if override.is_file() else "no instalado",
                           "effect": "FARM_PHILLIP_BATCHED selecciona la ruta local de ONNX por lotes. Para gm se fijan 16 hilos con FARM_PHILLIP_THREADS y se desactiva la espera activa con FARM_PHILLIP_NO_SPINNING."},
        "own_repo": {"base_sha": subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip(),
                     "scope": "Base versionada del árbol de trabajo local. Los scripts experimentales tienen cambios locales."},
    },
    "weights": {
        "faynt": {r: weights[r] for r in weights if r.startswith("frisson")},
        "phillip": {"repo": "vladfi/phillip-models", "revision": weights["vladfi/phillip-models"]["revision"],
                    "index_v1_sha256": weights["vladfi/phillip-models"]["files"]["index-v1.json"]["sha256"],
                    "models": phillip_models},
        "mimic": "PENDIENTE: no descargado (fuera de la granja)",
        "verification": "sha256 local = oid LFS de la API de HF en la revisión fijada; .py y json = sha1 de blob git (ops/wsl/10_verify_weights.py): 35/35 OK",
        "remote_code_review": "modeling_faynt.py, configuration_faynt.py, faynt_native.py, controller_codec.py y tensor_batch.py solo importan torch, transformers y la biblioteca estándar; sin red, subprocess, eval/exec, pickle ni torch.load. Idénticos (sha256) en Arena y Expert",
    },
    "iso": {
        "md5": X.get("iso_md5", "PENDIENTE"), "sha1": X.get("iso_sha1", "PENDIENTE"),
        "md5_expected": "0e63d4223b01d9aba596259dc155a174", "size": int(X["iso_size"]) if "iso_size" in X else "PENDIENTE",
        "header": "GALE01 revisión 2 (comprobado por tools/data/extract.py:216)", "published": False,
        "location": "fuera del repositorio git (en .gitignore); nunca se copia ni se sube",
    },
    "sim_data": {
        "extractor": "melee-brute `make extract` (tools/data/extract.py) en 090e54b",
        "path": "~/melee-data/msl-data (raw/ dentro); MSL_DATA_DIR", "manifest_sha256": X.get("manifest_sha256", "PENDIENTE"),
        "manifest": X.get("manifest_magic", ""), "disc_in_manifest": X.get("disc", ""), "files": X.get("files", ""),
        "published": False,
    },
    "environment": {k: V.get(k) for k in ("os", "kernel", "wsl", "nvidia", "nvidia_smi_cuda", "python_system", "gcc", "make",
                                         "ld", "cmake", "git", "uv", "nproc", "mem")},
    "venvs": {
        "faynt": {k.split(" ", 1)[1] if " " in k else k: v for k, v in V.items() if k.startswith("faynt_venv")},
        "phillip": V.get("phillip_venv python"), "main": V.get("main_venv python"), "freeze": freeze,
    },
    "dolphin": "no usado (granja en simulador)",
    "bench": "no consultado en T-01",
}
out.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
print("escrito", out)
