"""Teach a causal language model to fork its reasoning, with a LoRA adapter.

Intent: a small adapter that gives an ordinary reasoning model the <Parallel>/<Thread> format, trained with the visibility and positions of the llama.cpp fork-join engine.
Usage: train_fork.py --model ID --data train.parquet --out DIR [--flat] [--max-len 8192] [--minutes 180] [--rank 32] [--lr 2e-4] [--epochs 2] [--accum 4] [--tiny N]
Constraints: one GPU; 4-bit base weights, half precision, gradient checkpointing; the loss is only on text that the model writes itself; batch of one sequence.
Boundary conditions: --minutes ends the training early and the learning rate schedule follows the time; an interrupted run keeps the last saved adapter; --flat trains the control on the same traces as one chain;
a step with a non-finite gradient is skipped by the scaler; --tiny N uses N examples on the CPU without quantisation, as a smoke test.
"""
import argparse, json, math, pathlib, random, time
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from fork_data import build, visible


def options():
    """Intent: command line. Constraints: none. Boundary conditions: argparse reports wrong values."""
    a = argparse.ArgumentParser(); a.add_argument('--model', required=True); a.add_argument('--data', required=True); a.add_argument('--out', required=True); a.add_argument('--flat', action='store_true')
    a.add_argument('--max-len', type=int, default=8192); a.add_argument('--minutes', type=float, default=180); a.add_argument('--rank', type=int, default=32); a.add_argument('--lr', type=float, default=2e-4)
    a.add_argument('--epochs', type=int, default=2); a.add_argument('--accum', type=int, default=4); a.add_argument('--tiny', type=int, default=0); a.add_argument('--seed', type=int, default=1)
    return a.parse_args()


def examples(path, tok, max_len, flat):
    """Intent: training sequences. Constraints: the length limit is taken from the forked form in both modes, so the control sees the same traces.
    Boundary conditions: unusable and too long traces are dropped and counted. The chat text comes from the tokenizer of the model, so other model families work."""
    import pyarrow.parquet as q
    enc = lambda t: tok.encode(t, add_special_tokens=False); out, n = [], 0
    for r in q.read_table(path, columns=['question', 'response_reasoning', 'response_content']).to_pylist():
        n += 1
        chat = tok.apply_chat_template([{'role': 'user', 'content': r['question']}], tokenize=False, add_generation_prompt=True)
        think = '' if chat.rstrip().endswith('<think>') else '<think>\n'
        body = r['response_reasoning'].strip(); body = body.removeprefix('<think>').removesuffix('</think>').strip()
        answer = f"{think}{body}\n</think>\n\n{r['response_content'].strip()}{tok.eos_token}"
        s = build(chat, answer, enc)
        if s is None or len(s.ids) > max_len: continue
        out.append(build(chat, answer, enc, True) if flat else s)
    print(f'{len(out)} of {n} traces, {sum(len(s.ids) for s in out)} tokens, longest path {sum(max(s.pos) + 1 for s in out)}', flush=True)
    return out


def loss_of(model, s, device):
    """Intent: mean loss of one sequence. Constraints: a token is predicted from the last visible token before it: the previous token, or for the first token of a branch nothing (it is forced text).
    The first token of the main thread after a join is forced too. Logits are computed in pieces to save memory. Boundary conditions: nothing to learn returns None."""
    ids = torch.tensor(s.ids, device=device); mask = visible(s).to(device)[None, None]
    h = model.model(input_ids=ids[None], position_ids=torch.tensor(s.pos, device=device)[None], attention_mask={'full_attention': mask}, use_cache=False).last_hidden_state[0]
    at = torch.tensor([i for i in range(1, len(s.ids)) if s.learn[i]], device=device)
    if len(at) == 0: return None
    piece = lambda x, y: F.cross_entropy(model.lm_head(x).float(), y, reduction='sum')
    return sum(checkpoint(piece, h[a - 1], ids[a], use_reentrant=False) for a in at.split(1024)) / len(at)


def main():
    """Intent: train and save. Constraints: progress with percent every few steps. Boundary conditions: see the file header."""
    o = options(); from transformers import AutoModelForCausalLM, AutoTokenizer; from peft import LoraConfig, get_peft_model
    random.seed(o.seed); torch.manual_seed(o.seed); tok = AutoTokenizer.from_pretrained(o.model); data = examples(o.data, tok, o.max_len, o.flat)
    if o.tiny:
        data = data[:o.tiny]; device, half = 'cpu', torch.float32; model = AutoModelForCausalLM.from_pretrained(o.model, dtype=half, attn_implementation='sdpa')
    else:
        from transformers import BitsAndBytesConfig
        device = 'cuda'; half = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=half, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(o.model, dtype=half, quantization_config=q4, attn_implementation='sdpa', device_map={'': 0})
    model.config.use_cache = False; model.gradient_checkpointing_enable({'use_reentrant': False}); model.enable_input_require_grads()
    peft = get_peft_model(model, LoraConfig(r=o.rank, lora_alpha=o.rank, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], task_type='CAUSAL_LM'))
    core = peft.base_model.model; core.train(); params = [p for p in peft.parameters() if p.requires_grad]
    for p in params: p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=o.lr, weight_decay=0.0); scaler = torch.amp.GradScaler('cuda', enabled=half == torch.float16)
    order = [i for e in range(o.epochs) for i in random.Random(o.seed + e).sample(range(len(data)), len(data))]; steps = max(1, len(order) // o.accum)
    print(f'{steps} steps, {sum(p.numel() for p in params)} trained weights, {half}', flush=True); t0, seen, total, log = time.time(), 0, 0.0, []
    for step in range(steps):
        done = max(step / steps, (time.time() - t0) / 60 / o.minutes)
        if done >= 1: print('time is over', flush=True); break
        for g in opt.param_groups: g['lr'] = o.lr * min(1, (step + 1) / 8) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
        for i in order[step * o.accum:(step + 1) * o.accum]:
            with torch.autocast(device, dtype=half, enabled=half != torch.float32): loss = loss_of(core, data[i], device)
            if loss is not None: scaler.scale(loss / o.accum).backward(); total += float(loss.detach()); seen += len(data[i].ids)
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        log.append(total / o.accum); total = 0.0; dt = time.time() - t0
        print(f'step {step + 1}/{steps} {100 * done:.0f}% loss {log[-1]:.4f} mean8 {sum(log[-8:]) / len(log[-8:]):.4f} {seen / dt:.0f} tok/s {dt / 60:.1f} min', flush=True)
        if (step + 1) % 20 == 0: peft.save_pretrained(o.out)
    peft.save_pretrained(o.out); pathlib.Path(o.out, 'train-log.json').write_text(json.dumps({'loss': log, 'options': vars(o), 'tokens': seen})); print('TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()
