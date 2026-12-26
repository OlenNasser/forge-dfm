#!/bin/bash
# Turn a checkpoint downloaded from Adaption into a model for Ollama, compressed like the ordinary one.
# Usage: scripts/install_trained_model.sh CHECKPOINT.tgz MODEL_NAME WORK_FOLDER
#
# WORK_FOLDER needs about 30 GB of free space and must hold:
#   base/       the original weights:  hf download Qwen/Qwen3.5-4B --local-dir base
#   llama.cpp/  https://github.com/ggml-org/llama.cpp, with llama-quantize on the PATH
#   conv/       a Python environment with torch, safetensors, transformers and llama.cpp/gguf-py
set -euo pipefail
checkpoint=$(realpath "$1"); name=$2; cd "$3"
rm -rf adapter merged; mkdir adapter merged
tar --zstd -xf "$checkpoint" -C adapter

# Ollama no longer loads adapters, so add the training to the full weights
conv/bin/python - <<'PY'
import glob, json, os, shutil
from safetensors import safe_open
from safetensors.torch import save_file

config = json.load(open("adapter/adapter_config.json"))
scale = config["lora_alpha"] / config["r"]
adapter = safe_open("adapter/adapter_model.safetensors", "pt")
prefix, a_end, b_end = "base_model.model.", ".lora_A.weight", ".lora_B.weight"
trained = {k[len(prefix):-len(a_end)] for k in adapter.keys() if k.endswith(a_end)}
used = set()
for path in glob.glob("base/*.safetensors"):
    out = {}
    with safe_open(path, "pt") as source:
        for key in source.keys():
            tensor, layer = source.get_tensor(key), key.removesuffix(".weight")
            if layer in trained:
                a = adapter.get_tensor(prefix + layer + a_end).float()
                b = adapter.get_tensor(prefix + layer + b_end).float()
                tensor = (tensor.float() + scale * (b @ a)).to(tensor.dtype)
                used.add(layer)
            out[key] = tensor.contiguous()
    save_file(out, "merged/" + os.path.basename(path), metadata={"format": "pt"})
for path in glob.glob("base/*"):
    if os.path.isfile(path) and not path.endswith(".safetensors"):
        shutil.copy(path, "merged/")
assert used == trained, "some trained layers are not in the base model"
PY
conv/bin/python llama.cpp/convert_hf_to_gguf.py merged --outtype f16 --outfile merged.gguf
llama-quantize merged.gguf "$name.gguf" Q4_K_M
cat > Modelfile <<MF
FROM ./$name.gguf
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER num_ctx 16384
PARAMETER temperature 1
PARAMETER top_k 20
PARAMETER top_p 0.95
PARAMETER presence_penalty 1.5
MF
ollama create "$name" -f Modelfile
rm -rf adapter merged merged.gguf
