#!/usr/bin/env bash
# Versiones de la plataforma para ops/route_lock.json. Solo lee.
export PATH="$HOME/.local/bin:$PATH"
LIVE="$HOME/projects/ai/melee-llm"
echo "os: $(. /etc/os-release; echo "$PRETTY_NAME")"
echo "kernel: $(uname -r)"
echo "wsl: $(cat /proc/sys/kernel/osrelease)"
echo "nvidia: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
echo "nvidia_smi_cuda: $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*')"
echo "python_system: $(python3 -V 2>&1)"
echo "gcc: $(gcc --version | head -1)"
echo "make: $(make --version | head -1)"
echo "ld: $(ld --version | head -1)"
echo "cmake: $(cmake --version | head -1)"
echo "git: $(git --version)"
echo "uv: $(uv --version)"
echo "nproc: $(nproc)"
echo "mem: $(free -g | awk '/Mem/{print $2" GiB"}')"
for d in "$LIVE" "$HOME/projects/ai/melee-brute" "$LIVE/vendor/slippi-ai" "$LIVE/vendor/Faynt-Tournament"; do
  echo "git $(basename "$d"): $(git -C "$d" rev-parse HEAD) dirty=$(git -C "$d" status --porcelain --untracked-files=no | wc -l)"
done
F="$LIVE/vendor/Faynt-Tournament/.venv/bin/python"
[ -x "$F" ] && "$F" - <<'EOF'
import torch, transformers, numpy, melee, sys
print("faynt_venv python:", sys.version.split()[0])
print("faynt_venv torch:", torch.__version__, "cuda:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
print("faynt_venv cuda_available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if torch.cuda.is_available():
    print("faynt_venv capability:", torch.cuda.get_device_capability(0), "arch_list:", torch.cuda.get_arch_list())
print("faynt_venv transformers:", transformers.__version__, "numpy:", numpy.__version__, "melee:", melee.__version__ if hasattr(melee, "__version__") else "?")
EOF
P="$LIVE/vendor/slippi-ai/.venv/bin/python"
[ -x "$P" ] && "$P" -c 'import onnxruntime as o, sys; print("phillip_venv python:", sys.version.split()[0], "onnxruntime:", o.__version__, o.get_available_providers())'
M="$LIVE/.venv/bin/python"
[ -x "$M" ] && "$M" -c 'import sys; print("main_venv python:", sys.version.split()[0])'
S="$HOME/projects/ai/melee-brute/build/melee_core/python-release/libmelee_core.so"
[ -f "$S" ] && echo "libmelee_core.so sha256: $(sha256sum "$S" | cut -d' ' -f1)"
