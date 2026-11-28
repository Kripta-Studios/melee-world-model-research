#!/usr/bin/env bash
# Descarga anónima de pesos con SHA de revisión fijado (D-03). Comprueba el sha256 LFS publicado por la API.
# Faynt: todo salvo checkpoint.pt (pickle, no hace falta: se carga model.safetensors) y las imágenes de la ficha.
set -euo pipefail
LIVE="$HOME/projects/ai/melee-llm"
FAYNT_DIR="$HOME/projects/ai/weights/faynt"   # enlazado luego desde vendor/Faynt-Tournament/weights
PHILLIP_DIR="$HOME/projects/ai/weights/phillip"   # enlazado luego desde vendor/slippi-ai/models
MANIFEST="$HOME/projects/ai/route_meta/weights_sha256.txt"
mkdir -p "$FAYNT_DIR" "$PHILLIP_DIR"
: > "$MANIFEST"

get () { # repo sha file destdir
  local url="https://huggingface.co/$1/resolve/$2/$3"
  if [ ! -s "$4/$3" ]; then
    curl -sSfL --retry 3 -o "$4/$3.part" "$url"
    mv "$4/$3.part" "$4/$3"
  fi
  (cd "$4" && sha256sum "$3" | sed "s|^|$1@$2 |") | tee -a "$MANIFEST"
}

FAYNT_FILES="config.json configuration_faynt.py controller_codec.py faynt_native.py modeling_faynt.py tensor_batch.py
model.safetensors LICENSE README.md THIRD_PARTY_NOTICES.md provenance.json runtime_provenance.json requirements.txt card-evaluation.json"
for pair in "Faynt-10M-Arena 96929127f522c3fe3fc4721bb6fd6f0236e06888" "Faynt-10M-Expert 2314a8c675503f8325653b6dc407b8d4ef6d62c4"; do
  set -- $pair
  mkdir -p "$FAYNT_DIR/$1"
  for f in $FAYNT_FILES; do get "frisson-labs/$1" "$2" "$f" "$FAYNT_DIR/$1"; done
  echo "$2" > "$FAYNT_DIR/$1/.revision"
done

PSHA=a5045c5347ec6788a0d6f0801cb8483b3e8d47ce
for f in index-v1.json README.md fox_d18_ditto_v4.onnx fox_d18_imitation_v3.onnx fox_d18_vs_yoshi_v3.onnx gm.onnx plat.onnx; do
  get vladfi/phillip-models "$PSHA" "$f" "$PHILLIP_DIR"
done
echo "$PSHA" > "$PHILLIP_DIR/.revision"
