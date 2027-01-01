"""Intent: compare the logits of fj_check.exe with a HF float32 forward pass, with negative controls and a noise floor.
Constraints: CPU only; HF runs eager attention with an explicit 4D mask. Boundary conditions: stops when a run of fj_check fails; re-runs overwrite out/.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import subprocess
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trees import make_trees, mask_and_pos, reference

RUNS = {  # name: gguf, kv type, flash attention
    "F32": ("gguf/Qwen3-0.6B-F32.gguf", "f32", "0"),
    "BF16": ("gguf/Qwen3-0.6B-BF16.gguf", "f16", "1"),
}


def hf_logits(model, ids, vis, pos):
    """Intent: one full forward pass. Constraints: vis is boolean [n, n]. Boundary conditions: blocked entries get the float32 minimum."""
    m = torch.zeros(vis.shape).masked_fill(~vis, torch.finfo(torch.float32).min)[None, None]
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), attention_mask=m, position_ids=pos[None], use_cache=False).logits[0]


def llama_logits(run, tree_file, mode, chunk, n):
    """Intent: run fj_check. Constraints: DLL folder is added to PATH, CUDA is hidden. Boundary conditions: non-zero exit raises."""
    gguf, kv, flash = RUNS[run]
    env = dict(os.environ, PATH=os.path.abspath(os.environ.get("LLAMA_CPP_DIR", "../llama.cpp") + "/build/bin") + os.pathsep + os.environ["PATH"])
    out = "out/logits.bin"
    r = subprocess.run([os.path.abspath("fj_check.exe"), gguf, tree_file, out, mode, str(chunk), kv, flash], env=env, capture_output=True, text=True)
    with open("out/fj_check.log", "a", encoding="utf8") as f:
        f.write(f"## {run} {tree_file} {mode} chunk={chunk}\n{r.stdout}{r.stderr}\n")
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    print("   ", run, mode, f"chunk={chunk}:", r.stdout.strip().replace("\n", " | "), flush=True)
    return torch.from_numpy(np.fromfile(out, dtype=np.float32).reshape(n, -1).copy())


def stats(ref, x, rows):
    """Intent: max/mean abs difference, top-1 agreement, mean and max KL(ref || x). Constraints: same vocabulary. Boundary conditions: rows must not be empty."""
    a, b = ref[rows].double(), x[rows].double()
    d = (a - b).abs()
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    kl = (la.exp() * (la - lb)).sum(-1)
    top = (a.argmax(-1) == b.argmax(-1)).sum().item()
    return f"max|d|={d.max():9.2e} mean|d|={d.mean():8.1e} top1={top:3d}/{len(rows):<3d} KLmean={kl.mean():8.1e} KLmax={kl.max():8.1e}"


def show(name, ref, x, cont, last):
    """Intent: print one comparison for both row sets. Constraints: none, only prints. Boundary conditions: see stats."""
    print(f"  {name:44s} CONT {stats(ref, x, cont)}")
    print(f"  {'':44s} LAST {stats(ref, x, last)}", flush=True)


def main():
    """Intent: run all trees. Constraints: mask and positions must equal the original NPR code first. Boundary conditions: assertion on a mismatch."""
    os.makedirs("out", exist_ok=True)
    open("out/fj_check.log", "w").close()
    tok = AutoTokenizer.from_pretrained("hf")
    model = AutoModelForCausalLM.from_pretrained("hf", dtype=torch.float32, attn_implementation="eager").eval()
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "dtype", model.dtype, model.config._attn_implementation)
    for k, (name, segs) in enumerate(make_trees(tok).items()):
        ids = [t for _, s in segs for t in s]
        n = len(ids)
        path = f"out/tree{k}.txt"
        with open(path, "w") as f:
            f.writelines(f"{kind} {len(s)} {' '.join(map(str, s))}\n" for kind, s in segs)
        vis, pos = mask_and_pos(segs)
        rvis, rpos = reference(tok, segs)
        assert torch.equal(vis, rvis) and torch.equal(pos, rpos)
        cont, last, at = [], [], 0
        for kind, s in segs:
            if kind == "M":
                cont += range(at, at + len(s))
            if kind == "B":
                last.append(at + len(s) - 1)
            at += len(s)
        lin, causal = torch.arange(n), torch.tril(torch.ones(n, n, dtype=torch.bool))
        off = pos + torch.tensor([1 if i in set(cont) else 0 for i in range(n)])
        good = hf_logits(model, ids, vis, pos)
        plain = hf_logits(model, ids, causal, lin)
        bad = {"NEG a: causal mask, linear pos": plain,
               "NEG b: fork mask, linear pos": hf_logits(model, ids, vis, lin),
               "NEG c: causal mask (leak), fork pos": hf_logits(model, ids, causal, pos),
               "NEG d: fork mask, continuation pos + 1": hf_logits(model, ids, vis, off)}
        print(f"\n=== {name}: {n} tokens, last pos {pos[-1].item()}, mask+pos identical to mv_utils.py")
        for run in RUNS:
            floor = llama_logits(run, path, "plain", 512, n)
            tree1 = llama_logits(run, path, "tree", 1, n)
            tree7 = llama_logits(run, path, "tree", 7, n)
            show(f"{run} noise floor: plain vs HF plain", plain, floor, cont, last)
            show(f"{run} CLAIM: tree vs HF fork-join, chunk 1", good, tree1, cont, last)
            show(f"{run} CLAIM: tree vs HF fork-join, chunk 7", good, tree7, cont, last)
            for b, x in bad.items():
                show(f"{run} {b}", x, tree1, cont, last)

    print("\n=== information only: the layout of the NPR inference engine and of fork-join.cpp (private newline before <step>) vs the training layout of mv_utils.py, HF only")
    for name, segs in make_trees(tok, newline=True).items():
        ids = [t for _, s in segs for t in s]
        vis, pos = mask_and_pos(segs)
        rvis, rpos = reference(tok, segs)
        cont, last, at = [], [], 0
        for kind, s in segs:
            cont += range(at, at + len(s)) if kind == "M" else []
            last += [at + len(s) - 1] if kind == "B" else []
            at += len(s)
        print(f"  mask entries different: {(vis != rvis).sum().item()}, positions different: {(pos != rpos).sum().item()} of {len(ids)}")
        show(name, hf_logits(model, ids, rvis, rpos), hf_logits(model, ids, vis, pos), cont, last)


if __name__ == "__main__":
    main()
