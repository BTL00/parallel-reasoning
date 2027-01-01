#!/usr/bin/env bash
# Intent: train the fork-join LoRA for a model on a Colab card, then the control on the same traces as one chain, and convert both for llama.cpp.
# Usage: run7.sh <hf model id> <short name> <minutes per training> [max length]   Constraints: results only in /content/res; needs job/ and train.parquet in /content.
# Boundary conditions: a finished adapter is not trained again; a failed preparation step stops the script; the exit code of every step is printed.
set -uo pipefail; cd /content; mkdir -p res; M=$1; N=$2; T=$3; L=${4:-8192}
say() { echo "$(date +%T) $*"; }
pip install -q -U peft bitsandbytes 'transformers>=4.56' accelerate gguf 2>&1 | tail -2
python3 -c "import torch,transformers,peft,bitsandbytes as b; print(torch.__version__,transformers.__version__,peft.__version__,b.__version__,torch.cuda.get_device_name(0))" || { say FAILED imports; exit 1; }
[ -s train.parquet ] || curl -sL -o train.parquet https://huggingface.co/datasets/parallel-reasoner/parason/resolve/main/sft-1x/train.parquet
[ -d lcpp ] || git clone -q --depth 1 --branch b13680 https://github.com/ggml-org/llama.cpp lcpp || { say FAILED clone; exit 1; }
python3 -c "from huggingface_hub import snapshot_download as d; print(d('$M', local_dir='/content/base-$N'))" || { say FAILED download; exit 1; }
for mode in fork flat; do
  [ -s res/$N-$mode.gguf ] && continue
  say "train $mode"; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 job/train_fork.py --model base-$N --data train.parquet --out res/$N-$mode --minutes $T --max-len $L $([ $mode = flat ] && echo --flat) > res/$N-$mode.log 2>&1; say "$mode rc=$?"; tail -2 res/$N-$mode.log
  python3 lcpp/convert_lora_to_gguf.py --base base-$N --outtype f16 --outfile res/$N-$mode.gguf res/$N-$mode > res/$N-$mode-convert.log 2>&1; say "convert rc=$?"; tail -1 res/$N-$mode-convert.log
done
say RUN_DONE
