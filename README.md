# Parallel reasoning for llama.cpp

One user, one GPU, one hard question. A small model decodes one reasoning chain at 60 to 80 tokens per second, while the same GPU could decode eight chains at almost 350. This project tries to turn that idle batch capacity into a faster or a more reliable answer for a single request. It contains two working engines, a patch for `llama-server`, the measurements, and the ideas that did not work.

**Best result for a single user:** a 30B model answers 30 AIME problems **2.64x [2.24, 3.25] as fast** as plain `llama-server`, with the same number of correct answers (28 of 30). About 1.8x of this comes from a DFlash2 drafter, which llama.cpp already has, and about 1.46x from the method in this repository: the server asks the running chain for its answer and stops the thinking when the chain is sure.

**The same method on other models**, 30 AIME problems, one user, one 16 GB card, same number of correct answers as plain decoding or one more or less:

| Model | Engine | What was used | Speed against plain decoding |
|---|---|---|---|
| Muse Glimmer 1.5 30B | llama.cpp with the patch | drafter and sure stop | 2.64x [2.24, 3.25] |
| Mistral 5 Nano (NemoChonk 95B-A7B) | Strata, not changed | sure stop from outside (`proxy/sure_stop.py`) | 1.79x [1.49, 2.17] |
| Nemotron Cascade 3 30B-A3B | llama.cpp with the patch | drafter and sure stop | 1.57x [1.35, 1.86] |

| | What it does | Needs a trained model | Result so far |
|---|---|---|---|
| **Sure stop** (the same code with one chain) | One chain thinks, with a drafter if there is one. Short probes ask it for its current answer, and thinking stops when it is sure. This is not parallel reasoning, only the probes run in parallel. | no | live server, Glimmer 30B: 1.46x on top of a drafter, 2.64x together, same accuracy |
| **Quorum** (`src/parallel-reasoning.cpp`, `patches/`) | Several chains think about the same question. Short probes ask each running chain for its current answer. Thinking stops when enough chains agree. | no | replay: 1.3x to 1.8x faster and 3 to 6 points more accurate than one chain; live server: 1.24x faster, accuracy not worse |
| **Fork-join** (`src/fork-join.cpp`) | The model writes a plan with independent steps, the engine decodes the steps at the same time and joins them in the KV cache without decoding anything twice. | yes, for example NPR-4B | join is exact; 0.88x the speed of plain decoding, 1.13x with the elastic join, which probably costs some accuracy |

**Outside maths the stop has a price.** On multiple-choice questions (MMLU-Pro) the loose rule of the first live tests costs 2 to 4 points of accuracy. On maths the recommended strict rule gives Glimmer 2.86x [2.42, 3.48] with 27 of 30 correct with and without it (30 AIME problems, live). Outside maths it was measured live with a drafter on 52 questions: 3.14x [2.37, 4.74] for Glimmer and 1.65x [1.26, 2.28] for Nemotron Cascade 3. On 260 new recorded questions its change was -1.2 [-3.5, +1.2] and -0.4 [-2.3, +1.2] points.

We found no other implementation of these methods in llama.cpp, Strata or Basalt when we searched their issues and pull requests on 2026-12-30. The ideas themselves are published, see Related work.

## How it works

### Trickle probes: asking a running chain without slowing it down

A probe is a fork of a chain (`llama_memory_seq_cp`, metadata only on a unified KV cache) that closes the thinking block and asks for `\boxed{`. If its prompt is decoded in one go, it costs an extra decoding step for everybody. If it is fed one token per step, it rides in the batch that the chains need anyway:

| SmolSwarm-9B Q6_K, RTX 5060 Ti, 8 chains | tokens per second of the chains |
|---|---|
| no probes | 337.3 |
| a probe of every chain each 128 tokens | 336.5 |

### Quorum

A running chain votes when its last `stable` probes gave the same answer and the newest of them has a probability of at least `p_min`. A finished chain always votes. Thinking stops when `agree` chains hold the same answer.

`p_min` is not a detail. Chains that are asked early agree with each other on guesses. In the replay below, four chains with `agree` 2 and `stable` 2 are right in 41% of the MATH problems without a threshold, and in 92% with `p_min` 0.8.

The probability has to count all ways to close the box. After the answer, a model can write `}`, `}.`, `}$` and similar tokens. If only the most likely one counts, the probability is split between them: for Glimmer a right answer never got above 0.6. Now all tokens that start with `}` count as one choice, and right answers reach 0.999. The SmolSwarm results below were recorded before this fix.

### Zero-copy join

After a fork, every branch starts at the same position. After the join, the main sequence sees all branches at overlapping positions and continues after the longest one. In llama.cpp this needs only `llama_memory_seq_cp` and `llama_memory_seq_rm`; no token is decoded again. We compared it with a Hugging Face forward pass that uses the 4D mask and the position ids of the NPR training code (Qwen3-0.6B, float32, three trees):

| | largest logit difference | same top token |
|---|---|---|
| join against Hugging Face | 0.00009 to 0.0003 | 162 of 162 |
| noise floor (plain text, llama.cpp against Hugging Face) | 0.00008 to 0.0004 | 162 of 162 |
| control: continuation shifted by one position | 2.8 to 5.0 | 160 of 162 |

Hybrid and recurrent models have no per-token cells to share, so there the branches are decoded again at the join (`--fj-refeed`, chosen automatically).

Three text formats are known. `--fj-format npr` (default) follows Native Parallel Reasoner. `--fj-format threads` follows ThreadWeaver and Parason: the plan is a list of `<Outline>`, `<Subtask>` or `<Trial>` tags, each branch is a `<Thread>`, the join always decodes the branches again, and a branch that ends the whole answer ends the request. `threads-kv` has the same tags with the zero-copy join, for models trained with branches at shared positions.

Two more options: `--fj-race` ends the request with the first branch that ends the whole answer, and `--fj-nudge N` opens a plan at the end of a paragraph if the model has not forked for N tokens.

### Elastic join

Branches of one fork differ in length, and the longest one decides the waiting time. With `--fj-cut X`, once half of the plans are finished, a branch that is longer than X times the longest finished one is closed. Its partial text stays in the context of the join.

## Results

### Quorum: faster and more accurate than one chain

SmolSwarm-9B Q6_K, RTX 5060 Ti, replay of recorded chains (scripts/ci.py). A probe every 256 tokens, `stable` 2, `p_min` 0.8. These settings were fixed before the AIME run; the recommendation of two chains was made after seeing both tables. Brackets are 95% bootstrap intervals over problems.

**AIME 2025 and 2026, 30 problems, thinking limit 12000 tokens.** One sequential chain: 199 s, 61.1% correct.

| Rule | Time | Speed against sequential | Correct | Change in points |
|---|---|---|---|---|
| 1 chain, stops when its own probe is sure | 130 s | 1.53x [1.32, 1.83] | 55.3% | -5.8 [-9.9, -2.2] |
| **2 chains, both must agree** | 154 s | **1.30x [1.15, 1.52]** | 67.0% | **+5.9 [+2.3, +10.1]** |
| 4 chains, 2 must agree | 150 s | 1.33x [1.13, 1.63] | 66.4% | +5.3 [+1.8, +9.6] |
| 4 chains, 3 must agree | 165 s | 1.21x [1.05, 1.43] | 66.9% | +5.8 [+2.2, +10.3] |
| 4 chains, 2 must agree, no `p_min` | 18 s | 10.97x | 8.1% | -53.1 |

**MATH-500 level 5, 45 problems, thinking limit 8192 tokens.** One sequential chain: 130 s, 88.9% correct. Recorded on a rented RTX 3090 with the corrected probe (see "Outside maths" below); the times come from the speed curve of the RTX 5060 Ti, as in the table above. With the flawed probe the rule of two chains had 1.65x and +3.0 points.

| Rule | Time | Speed against sequential | Correct | Change in points |
|---|---|---|---|---|
| 1 chain, stops when its own probe is sure | 58 s | 2.22x [1.86, 2.73] | 86.9% | -2.0 [-4.4, +0.1] |
| **2 chains, both must agree** | 73 s | **1.77x [1.51, 2.15]** | 91.9% | **+3.0 [+0.9, +5.6]** |
| 4 chains, 2 must agree | 64 s | 2.03x [1.66, 2.54] | 91.6% | +2.7 [+0.5, +5.5] |
| 4 chains, 3 must agree | 76 s | 1.70x [1.44, 2.09] | 91.8% | +2.9 [+0.7, +5.6] |

**Control: is a smaller thinking limit just as good?** No. The recorded probes also tell what one chain would have answered with a smaller limit (scripts/budget.py). At equal time, the quorum of two chains is much better:

| Problems | 2 chains, both must agree | 1 chain with a limit that takes equally long | Difference in points |
|---|---|---|---|
| MATH | 73 s, 91.9% | limit 4352: 73 s, 81.7% | +10.3 [+4.7, +16.6] |
| AIME | 154 s, 67.0% | limit 8960: 152 s, 53.9% | +13.1 [+5.9, +21.4] |

How to read this:

- Most of the speed comes from stopping early, not from parallel work: one chain that may stop early is the fastest rule. The other chains are what makes stopping early safe.
- This model rarely stops by itself. 76% (MATH) and 85% (AIME) of the sequential chains ran into the thinking limit and were then forced to answer. A model that thinks briefly will gain less, and another limit changes the numbers.
- On MATH, the same model without thinking was as good as with it (15 of 17 correct, 70 s), so AIME is the more meaningful test.
- The price is energy: two chains that run to the end decode twice as many tokens as one; in the live test it was 1.5x on average.

### Quorum on the live server

The replay was checked with the patched `llama-server` over HTTP, one request at a time: 30 other AIME 2025 and 2026 problems, the same model, card, limit of 12000 thinking tokens and quorum settings (scripts/live.py, scripts/live_report.py).

| Mode | Mean time | Speed | Correct | Tokens decoded |
|---|---|---|---|---|
| one chain | 217.4 s | 1.00x | 20 of 30 | 12458 |
| **2 chains, both must agree** | 176.0 s | **1.24x [1.11, 1.41]** | 21 of 30 (1 gained, 0 lost) | 18667 |

- In 19 of the 30 problems the chains agreed before the thinking limit. There the quorum was 1.54x as fast, and all 19 answers were right; the single chain also solved these 19.
- In the other 11 problems nothing was saved and the second chain cost about 7% of extra time.
- The speedup agrees with the replay (1.30x [1.15, 1.52]). The gain in accuracy that the replay shows is neither confirmed nor refuted by 30 problems with one run each.

The measurement was changed once. The first run was stopped after 13 problems (1.31x, 9 of 13 correct in both modes), because every wrong answer in it was empty: after the forced end of thinking the model solved the problem again in the final text and hit the token limit. Now the final text has 1024 tokens, and if it is cut off before an answer, the voted answer counts for the quorum, and for the single chain the answer that the same probe text gives (not timed). This was needed for 23 single-chain and 11 quorum answers. Both runs are in `results/`.

### One chain that stops when it is sure, with a drafter

Muse Glimmer 1.5 30B (GSQ-RCO IQ3_XXS), RTX 5060 Ti 16 GB, patched `llama-server` over HTTP, one request at a time, 30 AIME 2025 and 2026 problems, thinking limit 12000 tokens (scripts/live-glim.sh). `p_min` 0.9, `stable` 2, a probe every 128 tokens. The rule was fixed after 7 recorded tuning problems, and none of the tuning problems is in this test.

| Mode | Mean time | Median time | Speed | Correct | Tokens decoded |
|---|---|---|---|---|---|
| one chain | 173.4 s | 128.6 s | 1.00x | 28 of 30 | |
| with DFlash2 drafter | 96.1 s | 78.1 s | 1.80x [1.70, 1.92] | 27 of 30 | |
| **with drafter, stops when it is sure** | 65.6 s | 33.3 s | **2.64x [2.24, 3.25]** | 28 of 30 | 4648 |
| with drafter, 2 chains must agree | 83.1 s | 51.2 s | 2.09x [1.84, 2.45] | 28 of 30 | 9761 |

- It was faster in all 30 problems, from 1.1x to 5.6x; the median problem was 3.65x as fast. The gain is large when the model knows the answer early and then only checks it, and small when it thinks to the limit.
- The flaw in the probability described above was found when the first 5 of these problems were run for the first time. Without them the result is 2.54x [2.15, 3.13], 23 of 25 correct in both modes.
- Against the drafter alone, the sure stop gives 1.46x [1.27, 1.76].
- No problem was lost against plain decoding, but 30 problems can hide a small loss. In the recorded tuning set (30 other problems, 4 chains each) the same rule changed the accuracy by -0.8 points [-2.5, 0.0] at 1.55x.
- **A second chain did not pay off here.** This model stops thinking by itself and is right most of the time, so the quorum only adds load: it was 0.79x as fast as one chain. For SmolSwarm above, which runs into the limit and is less accurate, one chain alone lost 5.8 points on AIME and the second chain was needed.

### Nemotron Cascade 3 30B-A3B: a hybrid model

G3 experts GGUF, fully on the card, same 30 problems, limit and rule as for Glimmer; nothing was tuned on this model except the number of drafted tokens, which was chosen on other problems (scripts/live-casc-draft.sh, scripts/casc_report.py).

| Mode | Mean time | Median time | Speed | Correct |
|---|---|---|---|---|
| one chain | 75.6 s | 90.8 s | 1.00x | 18 of 30 |
| stops when it is sure | 58.3 s | 41.3 s | 1.30x [1.13, 1.55] | 18 of 30 |
| 2 chains, the first sure one wins | 73.4 s | 69.8 s | 1.03x [0.88, 1.23] | 18 of 30 |
| with DFlash2 drafter | 52.4 s | 62.4 s | 1.44x [1.30, 1.59] | 19 of 30 |
| **with drafter, stops when it is sure** | 48.3 s | 57.9 s | **1.57x [1.35, 1.86]** | 18 of 30 |

- The gain of the sure stop is smaller than for Glimmer. In 13 of the 30 problems the model was never sure and ran to the limit of 12000 tokens, and there only the drafter helps. On top of the drafter the sure stop gives 1.08x [0.99, 1.22], which is not a proven gain.
- The length of the draft matters for this model. On tuning problems: no drafter 141 t/s, 2 tokens 200, **3 tokens 204**, 4 tokens 189, 5 tokens 180, 7 tokens (the value of the model card) 139.
- The mode with drafter and sure stop was started twice. The first run was stopped after 4 problems, because the server switched drafting off while probes ran. After the server was changed, this mode was run again on all 30 problems; the rows of the drafter alone from the first run were kept. The first run is in `results/live-aime-cascade-drafter-first-attempt.jsonl`.
- The plain mode was repeated on 6 problems after the last run and took 0.999 of the first time, so the runs can be compared.

**A bug in llama.cpp that this test found.** `llama_memory_seq_cp` of the recurrent memory does not copy a rollback that is still pending. If a sequence is copied right after a draft was partly rejected, the copy starts from a wrong state: with Nemotron Cascade 3 the logits of the copy are off by up to 8.0 (the source: 0.2 to 0.8), with LFM2.5-230M on the CPU by up to 9.4 (the source: 0.0). Models that replay tokens instead of keeping snapshots, such as Qwen3.5, are not affected. `patches/recurrent-seq-cp-rollback.patch` fixes it with one line, `tests/test-seq-cp-rollback.cpp` shows it. The server patch contains the fix; without it a probe of such a model must not run together with a drafter.

### Outside maths: a flaw in the probe, found and fixed

All live tests above use AIME, where every answer is a number. The first test outside maths failed: Nemotron Cascade 3, 39 MMLU-Pro questions (3 from each of the 13 subjects except maths, multiple choice, up to 10 options), one request at a time, rule `p_min` 0.9 and `stable` 2 (scripts/live_report.py on results/live-mmlu-cascade-old-probe.jsonl):

| Mode, probe with the flaw | Mean time | Speed | Correct |
|---|---|---|---|
| one chain | 23.1 s | 1.00x | 32 of 39 |
| stops when it is sure | 25.2 s | 0.92x [0.75, 1.10] | 32 of 39 |
| with DFlash2 drafter | 19.6 s | 1.18x [0.89, 1.49] | 34 of 39 |
| with drafter, stops when it is sure | 21.6 s | 1.07x [0.82, 1.32] | 33 of 39 |

**The reason.** The probe ended with `\boxed{`. In these vocabularies `{D` is one token, so after a lone `{` the model stands at a place that it never saw in training. After a finished chain that says "Result: D", Nemotron Cascade 3 gave the letter a probability of 0.1 to 0.5, or wrote something else. When the probe ends with `\boxed` and the model writes the brace itself, the same letter gets 0.98 to 1.0 (scripts/boundary.py). Numbers are not affected, because `{` and a digit are separate tokens, so the AIME results stand. Letters, fractions, negative numbers and expressions are affected. The MATH tables in this file were first recorded with the flaw (about a third of those answers do not start with a digit) and then recorded again with the corrected probe. The patch, the engine and the proxy now leave a `{` at the end of the probe text to the model.

**The rule had to change too.** A model is quickly sure of a letter. On 26 other MMLU-Pro questions, 4 recorded chains each, every chain compared with itself (scripts/exit_report.py, no drafter), `p_min` 0.95 and `stable` 3 was chosen for both models:

| Rule on the tuning questions | Nemotron Cascade 3 | Glimmer 30B |
|---|---|---|
| `p_min` 0.9, `stable` 2 (the AIME tests) | 2.55x [1.96, 3.59], -4.8 points [-13.5, +2.9] | 3.58x [2.54, 5.04], 0.0 points [-3.8, +3.8] |
| **`p_min` 0.95, `stable` 3** | 1.78x [1.50, 2.24], 0.0 points [-4.8, +3.8] | 2.87x [2.16, 3.69], 0.0 points [-3.8, +3.8] |

These numbers are optimistic, because the rule was chosen on the same questions. The AIME live tests were run with 0.9 and 2. On the recorded AIME tuning chains of Glimmer the new rule gives 1.51x instead of 1.56x at the same accuracy, so 0.95 and 3 was taken for the next live test. The live AIME tests were not repeated with it. A larger test below led to a stricter rule.

**The corrected probe, live.** 39 new MMLU-Pro questions (3 from each of 13 subjects, not used in any earlier step), one request at a time, RTX 5060 Ti, rule fixed before the start (scripts/mmlu-test.sh, results/live-mmlu-glimmer.jsonl and results/live-mmlu-cascade.jsonl):

| Mode | Glimmer 30B: time, speed, correct | Nemotron Cascade 3: time, speed, correct |
|---|---|---|
| one chain | 80.9 s, 1.00x, 36 of 39 | 41.2 s, 1.00x, 28 of 39 |
| with DFlash2 drafter | 42.7 s, 1.90x [1.57, 2.32], 33 of 39 | 34.8 s, 1.18x [0.98, 1.39], 30 of 39 |
| **with drafter, stops when it is sure** | 16.7 s, **4.84x [3.10, 7.56]**, 34 of 39 | 10.5 s, **3.91x [2.90, 5.45]**, 28 of 39 |

- On top of the drafter the sure stop alone gives 2.55x [1.72, 3.98] for Glimmer and 3.31x [2.52, 4.58] for Nemotron Cascade 3.
- Accuracy: 0 points [-12.8, +12.8] for Nemotron Cascade 3 and -5.1 points [-12.8, 0.0] for Glimmer. The drafter alone, which should not change the quality, is at -7.7 for Glimmer, so one sampled run per question is noisy. 39 questions cannot rule out a loss of a few points.
- The gain is larger than on AIME, because the models settle on a letter early and then keep checking it.

**What 39 questions did not show: outside maths the sure stop costs some accuracy.** 260 other MMLU-Pro questions (20 from each subject) and 134 MATH level 5 problems, one recorded chain per question, no drafter. Every chain is compared with itself, with the stop and without it, so the chance differences between two runs are gone (scripts/exit_report.py, results/bank-mmlu260-*.jsonl, results/bank-math134-glimmer.jsonl):

| Rule | Nemotron Cascade 3, 260 MMLU-Pro | Glimmer 30B, 260 MMLU-Pro | Glimmer 30B, 134 MATH |
|---|---|---|---|
| correct without the stop | 76.2% | 83.1% | 91.8% |
| `p_min` 0.9, `stable` 2 | 2.88x, -6.2 points [-10.4, -1.9] | 3.52x, -5.0 [-9.2, -1.5] | 1.39x, -0.7 [-2.2, 0.0] |
| `p_min` 0.95, `stable` 3 (the live test above) | 2.07x [1.85, 2.36], **-3.8 points [-6.9, -0.8]** | 2.71x [2.41, 3.05], **-2.7 [-5.8, +0.4]** | 1.33x [1.23, 1.46], 0.0 (no answer changed for the worse) |
| `p_min` 0.99, `stable` 3 | 1.59x [1.46, 1.76], -0.8 points [-3.1, +1.5] | 2.23x [2.02, 2.47], -1.9 [-4.6, +0.4] | 1.31x [1.22, 1.44], 0.0 |

So the live speedups of 4.84x and 3.91x have a price of about 3 points of accuracy that the small live test could not see. On maths no price was found.

**The stricter rule, confirmed on new questions.** `p_min` 0.99 was picked after looking at the 260 questions above, so it was tested again. The rule was written down before the recording (results/mmluconf260-rule-fixed-before.txt), then 260 new MMLU-Pro questions were recorded, 20 from each subject, one chain each, no drafter:

| Rule | Nemotron Cascade 3 (70.0% without the stop) | Glimmer 30B (82.7% without the stop) |
|---|---|---|
| **`p_min` 0.99, `stable` 3** | **1.70x [1.54, 1.91], -0.4 points [-2.3, +1.2]** | **2.18x [1.94, 2.47], -1.2 points [-3.5, +1.2]** |
| `p_min` 0.95, `stable` 3 | 2.23x [1.95, 2.60], -1.9 [-4.6, +0.8] | 3.08x [2.70, 3.49], -2.3 [-5.4, +1.2] |

**Recommended for one chain: `p_min` 0.99, `stable` 3, a probe every 128 tokens.** Both sets together exclude a large loss, not a loss of one or two points. For Glimmer on maths 0.95 is enough (no loss on 134 MATH problems); the other models were not tested on that. A drafter was not part of these replays.

**The recommended rule, live.** 52 of the 260 new questions (the first 4 of each subject), one request at a time, RTX 5060 Ti, questions and rule fixed before the start (results/live-mmlu52-rule-fixed-before.txt, scripts/mmlu-test.sh). The row with 0.95 was added after the Cascade result was known, to separate the effect of the rule from the effect of the questions:

| Mode | Glimmer 30B: time, speed, correct | Nemotron Cascade 3: time, speed, correct |
|---|---|---|
| one chain | 85.3 s, 1.00x, 42 of 52 | 33.8 s, 1.00x, 33 of 52 |
| with DFlash2 drafter | 59.8 s, 1.43x [1.21, 1.68], 41 of 52 | 30.7 s, 1.10x [0.91, 1.34], 33 of 52 |
| **with drafter, stops when it is sure, `p_min` 0.99** | 27.2 s, **3.14x [2.37, 4.74]**, 40 of 52 | 20.5 s, **1.65x [1.26, 2.28]**, 31 of 52 |
| with drafter, stops when it is sure, `p_min` 0.95 | 13.8 s, 6.18x [4.24, 9.34], 39 of 52 | 14.8 s, 2.29x [1.68, 3.41], 32 of 52 |

- On top of the drafter the recommended rule gives 2.20x [1.58, 3.49] for Glimmer and 1.50x [1.18, 2.02] for Nemotron Cascade 3.
- For Nemotron Cascade 3 the 3.91x of the 39 questions was not repeated: the same looser rule gives 2.29x here. The gain depends much on the questions.
- 52 questions cannot show the accuracy cost. For that the replays above are the better source. For Glimmer every change against the plain mode was a loss (2 with 0.99, 3 with 0.95, no gain), which fits a small cost.

**The recommended rule on maths, live, on today's llama.cpp.** The patch ported to b13876 (6ea86e8), the same 30 AIME problems and limit as in the earlier live tests, `p_min` 0.99, `stable` 3, one request at a time, RTX 5060 Ti (scripts/live-v8.sh, results/live-aime-b13876-*.jsonl). The plan was written down before the start. Nemotron Cascade 3 was run a second time with another sampling seed after the first result was seen (21, 16 and 15 correct), to find out if the drafter does harm; it does not (second seed: 15, 19 and 19). Both seeds are in the table:

| Mode | Glimmer 30B, 30 runs: time, speed, correct | Nemotron Cascade 3, 60 runs: time, speed, correct |
|---|---|---|
| one chain | 188.0 s, 1.00x, 27 of 30 | 73.6 s, 1.00x, 36 of 60 |
| with DFlash2 drafter | 98.7 s, 1.91x [1.76, 2.10], 28 of 30 | 51.4 s, 1.43x [1.34, 1.53], 35 of 60 |
| **with drafter, stops when it is sure** | 65.8 s, **2.86x [2.42, 3.48]**, 27 of 30 | 48.4 s, **1.52x [1.39, 1.69]**, 34 of 60 |

- On top of the drafter the sure stop gives 1.50x [1.31, 1.75] for Glimmer. For Nemotron Cascade 3 it gives 1.06x [0.97, 1.19], which is not a proven gain: in about 25 of its 60 runs the model was not sure before the limit of 12000 tokens, and these runs took about a tenth longer than with the drafter alone (74 s against 67 s). The other runs took 29 s against 40 s.
- The results agree with the earlier test with the looser rule (2.64x and 1.57x).
- Two runs of the same mode on the same 30 problems differ by up to 6 correct answers for Nemotron Cascade 3. A difference of a few answers in one live test says nothing.

**Is agreement a safe signal? Alone, no.** "Stable Answers, Unfinished Reasoning" ([arXiv 2609.09989](https://arxiv.org/abs/2609.09989)) replays 3,520 rules that stop when probes agree and none clears any of its three acceptance gates, which cover safety and saved tokens, while a control that uses the confidence at reasoning boundaries (DEER) clears all three; at a rule that saves 32%, one stop in nine is on an answer that the chain itself later abandons. We compared three kinds of rules on the same recordings (scripts/rules.py, all rules in results/rules-compared.md; 350 tokens of final text, so the speeds are a little lower than above). "Changed later" is the share of stops whose answer differs from the chain's own final answer.

| Rule | Cascade 3, 260 MMLU-Pro: speed, points, changed later | Glimmer, 260 MMLU-Pro | Glimmer, 134 MATH |
|---|---|---|---|
| agreement only, 8 probes | 2.82x, -6.5 [-10.8, -2.3], 25% | 2.30x, -1.5 [-5.0, +2.3], 24% | 1.58x, -9.7 [-14.9, -5.2], 24% |
| agreement only, 12 probes | 2.15x, -5.0 [-8.8, -1.5], 21% | 1.86x, +0.4 [-2.7, +3.5], 25% | 1.34x, -6.0 [-10.4, -2.2], 21% |
| agreement only, 24 probes | 1.41x, -2.7 [-5.0, -0.8], 14% | 1.33x, +0.8 [-1.2, +2.3], 22% | 1.10x, -0.7 [-2.2, 0.0], 6% |
| probability 0.95 and 3 probes | 1.96x, -3.8 [-6.9, -0.8], 12% | 2.39x, -2.7 [-5.8, +0.4], 10% | 1.29x, 0.0, 0% |
| probability 0.99 and 3 probes | 1.54x, -0.8 [-3.1, +1.2], 6% | 2.03x, -1.9 [-4.2, +0.4], 7% | 1.28x, 0.0, 0% |
| 5 equal sampled draws (proxy and Strata) | 2.17x, -3.4 [-6.8, -0.4], 16% | 2.20x, -1.5 [-4.5, +1.5], 16% | 1.25x, -1.5 [-2.9, -0.4], 3% |
| 10 equal sampled draws | 1.49x, -1.8 [-3.7, -0.2], 8% | 1.57x, +0.1 [-1.9, +2.0], 17% | 1.08x, -0.1 [-0.3, 0.0], 0.5% |

- On maths the probability is what makes the stop safe: at about 1.3x, agreement alone loses 6.0 points, 5 equal draws lose 1.5, and a probability of 0.95 loses nothing.
- On multiple choice no kind of rule is clearly better at equal speed. The intervals overlap, and every rule that saves half of the time costs some points or cannot exclude it.
- Equal sampled draws lie between the two. They measure the confidence only roughly, so an engine that reports probabilities should use the probability.

### Without a patch: sure stop from outside

`proxy/sure_stop.py` needs only a raw completion route that keeps the state of the last prompt. It does not use log probabilities, because Strata and others do not return them. Instead it **samples** the answer of the probe at temperature 1: a model that is not sure gives different answers. Thinking stops after 5 equal draws in a row, with at most 2 draws every 256 tokens. This rule was chosen by simulation on the recorded tuning sets (Glimmer 1.43x at -1.3 points, SmolSwarm 1.39x at -3.2 points). Greedy probes that only repeat the same answer do not work here, they lost between 8 and 75 points.

Mistral 5 Nano (NemoChonk 95B-A7B Compact) on Strata, one request at a time, thinking limit 12000 tokens (scripts/live_proxy.py):

| Mode | Mean time | Median time | Speed | Correct |
|---|---|---|---|---|
| one chain | 242.4 s | 257.4 s | 1.00x | 27 of 30 |
| **stops when it is sure** | 135.5 s | 101.3 s | **1.79x [1.49, 2.17]** | 28 of 30 |

- It was faster in 27 of 30 problems, the median problem 1.81x, the best one 4.6x. The probes take 4% of the time, because Strata resumes from the common prefix.
- Strata drafts with the MTP head of this model by default, and that was on in both modes. So the baseline already has speculative decoding, and 1.79x comes on top of it.
- 8 of the 30 plain answers ran to the thinking limit, but only 1 with the sure stop.
- The test was planned with 12 problems (1.76x [1.42, 2.12]) and then extended to all 30 with the same settings.

**The same client on a large card** (RTX PRO 6000, Strata 0.2.47), one request at a time:

| Model, questions | One chain | Stops when it is sure | Speed | Correct |
|---|---|---|---|---|
| Mistral 5 Nano, 39 MMLU-Pro | 157.6 s in total | 65.9 s | 2.39x [1.45, 3.62] | 34 and 34 of 39 |
| Qwen3.8-Flash-Next NVFP4, 39 MMLU-Pro | 253.6 s | 190.7 s | 1.33x [1.01, 1.60] | 34 and 36 of 39 |
| Qwen3.8-Flash-Next NVFP4, 30 AIME | 657 s | 958 s | **0.69x [0.59, 0.83], slower** | 24 and 22 of 30 |

Qwen3.8-Flash-Next has recurrent layers, and their state cannot step back over a probe. After every probe the engine reads the whole reasoning again. **Use the client only with models that can step back.**

### Built into Strata

`patches/strata-sure-stop.patch` puts the same rule into the server of Strata (opt-in, `reasoning_sure_stop`; not submitted, for main after 0.2.48). It keeps streaming, uses the real chat template of the model and sets checkpoints for recurrent models. RTX PRO 6000, Strata 0.2.47 with the patch, `/v1/chat/completions` (scripts/live_native.py, results/live-builtin-*.jsonl):

| Model, effort, questions | One chain | Stops when it is sure | Speed | Correct |
|---|---|---|---|---|
| Mistral 5 Nano, high, 30 AIME | 689.5 s in total | 370.3 s | **1.86x [1.51, 2.29]** | 28 and 27 of 30 |
| the same after the review fixes, RTX 5060 Ti 16 GB, 30 AIME | 7300.0 s | 4170.5 s | **1.75x [1.42, 2.23]** | 30 and 29 of 30 |
| Mistral 5 Nano, high, 39 MMLU-Pro | 158.6 s | 77.2 s | 2.05x [1.31, 2.94] | 33 and 34 of 39 |
| Qwen3.8-Flash-Next NVFP4, xhigh, 39 MMLU-Pro | 519.4 s | 229.7 s | 2.26x [1.41, 3.93] | 34 and 36 of 39 |
| the same with the engine option `--conversation-cache-rewind-keep 1024` | 521.5 s | 184.4 s | **2.83x [1.67, 4.42]** | 34 and 35 of 39 |

- With the same option, 30 AIME problems took 1224.0 s without the stop and 774.6 s with it: **1.58x [1.30, 1.96]**, 28 and 26 of 30 correct. 7 problems were slower, at worst 1.68x as long.
- The option matters for models with recurrent layers. Without it Strata copies the conversation to RAM after every probe, about 310 ms each time. The output rate was 207 tokens per second without the stop, 167 with the stop, and 189 with the stop and the option.

- On MMLU-Pro the time is saved on the few long questions. The median question takes as long as before (Mistral 1.3 s, Qwen 2.7 s and 2.4 s).
- The rule needs 5 equal samples in a row. A simulation of this rule on the 260 recorded questions above gives -3.4 points [-6.8, -0.4] for Nemotron Cascade 3 and -1.5 [-4.5, +1.5] for Glimmer, and -1.5 points [-2.9, -0.4] on the 134 MATH problems (scripts/rules.py). 10 equal samples: -1.8, +0.1 and -0.1 points, but only 1.49x, 1.57x and 1.08x. On the 260 new questions 5 samples give -2.7 points [-5.4, -0.3] and -0.7 [-3.4, +1.9], 10 samples -1.1 [-2.4, -0.2] and +0.2 [-2.2, +2.5] at 1.56x and 1.58x. Mistral and Qwen were not recorded, so their loss is not known.

### Fork-join: correct, but not a free speedup

NPR-4B Q8_0, 20 MATH problems, one request at a time, same card.

| Mode | Time | Correct | Tokens | Longest path |
|---|---|---|---|---|
| plain sequential decoding | 95.8 s | 19 of 20 | 7222 | 7222 |
| fork-join | 109.0 s | 18 of 20 | 14347 | 6834 |
| fork-join with elastic join (`--fj-cut 1.0`) | 85.0 s | 18 of 20 | 12770 | 5281 |

The model does not divide the work. Its first fork usually solves the whole problem two or three times, and the second fork checks the result. The longest path is therefore almost as long as the sequential text, and a step with three branches costs more than a step with one (15.9 ms against 13.3 ms). The elastic join turns the loss into a gain of 1.13x. With 20 problems, one answer more or less is noise.

Accuracy on more problems, second seed, run on a Colab T4 with three requests at a time (so these times say nothing about a single user and are left out):

| Mode | MATH, 45 problems | Against plain, same problems |
|---|---|---|
| plain sequential decoding | 37 of 45 (82.2%) | |
| fork-join | 41 of 45 (91.1%) | 5 gained, 1 lost |
| fork-join with elastic join | 37 of 45 (82.2%) | 3 gained, 3 lost |

Fork-join is at least not worse than plain decoding here; the difference of 4 problems is too small to call it better (sign test p = 0.22). The elastic join lost 4 problems that the full fork-join solved and gained none (p = 0.13), so its speed probably costs some of the accuracy. On AIME 2025 the lease ended early: 14 problems have both modes, plain and fork-join solved 7 each.

### Other models that were trained to think in parallel

**Parason 8B** (`parallel-reasoner/Qwen3-8B-sft-ours8x-rl-polaris-latency100-subtask050`, Q8_0) against the model it was made from, 15 MATH problems, one request at a time:

| Mode | Mean time | Against Qwen3-8B | Correct |
|---|---|---|---|
| Qwen3-8B, plain | 238.4 s | 1.00x | 15 of 15 |
| Parason, plain | 266.6 s | 0.89x | 14 of 15 |
| Parason, fork-join | 229.2 s | 1.04x [0.80, 1.39] | 15 of 15 |
| Parason, elastic join (`--fj-cut 1.0`) | 180.4 s | 1.32x [0.91, 1.87] | 15 of 15 |

The elastic join is faster than the same model without forks (1.48x [1.05, 1.99]), but a gain against ordinary Qwen3-8B is not proven. These runs used a repetition penalty of 1.02 in the branches, which the reference does not have.

**ThreadWeaver 8B** (`Qwen3-8B-sft-tw8x-rl-polaris`, Q8_0, `--fj-format threads`) against Qwen3-8B, 10 MATH problems, one request at a time, all answers correct in all modes:

| Mode | Mean time | Against Qwen3-8B |
|---|---|---|
| Qwen3-8B, plain | 231.4 s | 1.00x |
| ThreadWeaver, fork-join | 258.6 s | 0.89x [0.69, 1.21] |
| ThreadWeaver, first full answer wins (`--fj-race`) | 190.3 s | 1.22x [0.80, 1.81] |

Neither difference is proven. In several of the harder problems the model did not fork at all.

## Ideas that did not work

- **Splitting the work by prompt only.** SmolSwarm-9B follows the fork-join format without training, but the answers get worse: 50% against 88% on the same 16 problems for plain decoding without thinking. The steps repeat each other or depend on each other.
- **Chains that draft for each other.** Chains of the same problem repeat the same formulas, so their text could serve as n-gram drafts. Replay on 20 problems: 1.15x with drafts from all four chains, 1.13x when each chain drafts only from its own text, and slower than no drafting with eight chains.
- **Moving the skill by weight arithmetic.** We added the difference between Parason and Qwen3-8B to DeepSeek-R1-0528-Qwen3-8B. The result never opened a fork and copied the question wrongly.
- **A small LoRA adapter.** Qwen3-4B, rank 32, 58 steps on 200 public Parason traces (100 minutes on a T4), branches at shared positions. The adapter alone never forks. When the engine opens the plan (`--fj-nudge N`), the plans are good, but the branches solve everything again or do not end. The traces themselves have a longest path of 0.82 of all tokens, so even a perfect copy would give at most about 1.2x.
- **A learned stop.** A logistic regression reads the history of the probes (probability, run length, changes of the answer, tokens so far) and estimates the chance that the current answer is the one at the end of the chain. It was fitted on the first 260 MMLU-Pro recordings of both models, with the threshold set to the same speed as the hand-set rule there, and then judged on the 260 new questions (scripts/learned.py). Against `p_min` 0.99 with `stable` 3: Nemotron Cascade 3 1.59x at -0.4 points against 1.64x at -0.4, Glimmer 2.01x at -0.4 [-2.7, +1.9] against 2.00x at -1.2 [-3.5, +0.8]. On MATH it loses 1.5 points where the hand-set rule loses nothing. The history of the probes seems to hold little that the last probability does not already say.
- **Confidence-weighted voting.** On held-out halves it was not better than counting votes.

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp
cmake -B build -DLLAMA_CPP_DIR=$PWD/llama.cpp -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build        # logic tests, no model needed
python tests/test-engine.py <folder with the executables> <small model.gguf>   # end-to-end, CPU
```

Built and tested (CPU, `tests/`) with llama.cpp b13680, b13810 (2bbde6c) and 6ea86e8 (2026-12-31).

## Use

Input is a JSONL file with one `{"id", "prompt"}` per line, with the chat template already applied (`scripts/prepare*.py`). The question files are not included. `scripts/make-mmlu.sh` writes the MMLU-Pro sets of the measurements again from the public `test.parquet`, byte for byte; the reports expect them in `data/`.

```sh
# race: stop at the quorum
build/llama-parallel-reasoning -m model.gguf -ngl 99 -fa on -c 65536 -np 4 \
  --pr-in problems.jsonl --pr-out out.jsonl --pr-race --pr-chains 2 --pr-probes 2 --pr-every 256 --pr-limit 8192

# fork-join with a model that was trained for it
build/llama-fork-join -m NPR-4B.Q8_0.gguf -ngl 99 -fa on -c 48000 --temp 1.0 --top-p 0.7 --top-k 64 --min-p 0 \
  --fj-in npr.jsonl --fj-out out.jsonl --fj-branches 5 --fj-cut 1.0
```

`-np` counts sequences: chains plus probes. Use a small `--top-k`: with `--top-k 0`, sorting the whole vocabulary for every branch cost 14% of the speed here.

### llama-server

`patches/llama-server-quorum.patch` applies to llama.cpp 6ea86e8 (master on 2026-12-31) and adds one request field. The live tests of the recommended rule on AIME were run with this version, the other live tests with earlier versions of the patch on 2bbde6c:

```sh
llama-server -m model.gguf -ngl 99 -kvu -np 6 -c 65536
curl http://localhost:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "..."}],
  "parallel_reasoning": {"n": 2, "agree": 2, "stable": 2, "p_min": 0.8, "probe_interval": 256}
}'
```

One chain that stops when it is sure: `{"n": 1, "agree": 1, "stable": 3, "p_min": 0.99, "probe_interval": 128}` (for Glimmer on maths `p_min` 0.95 is enough; the live tests used 0.9 with 2 on AIME, 0.95 with 3 on MMLU-Pro, then 0.99 with 3 on both). Use it for a model that is accurate and stops thinking by itself, and add a drafter if the model has one. Use two chains for a model that often runs into its thinking limit.

The client gets one normal answer and a `parallel_reasoning` object with the votes and the agreed answer. Use its `answer` field when the text is cut off: this model often solves the problem again in the final text and runs into `max_tokens`. The group needs `n` + 1 slots. Limits: nothing is streamed before the decision; `usage` counts only the winner; no tools or grammars; on recurrent and hybrid models drafting is switched off for groups if the drafts can be longer than the rollback of the memory.

### Any other engine

```sh
python proxy/sure_stop.py --engine http://127.0.0.1:8080 --family chatml --port 9000    # chatml or mistral
```

It answers `/v1/chat/completions` without streaming and adds a `sure_stop` object with the reason and the agreed answer. The questions need one short final answer.

## Limits of the evidence

- Two GPUs (RTX 5060 Ti 16 GB, and RTX PRO 6000 for the Strata tests) and few problems: 30 to 52 in each live test, 134 to 260 in the replays of the sure stop. The intervals cover the choice of problems, but not the choice of model, prompt or thinking limit. For fork-join, 45 problems are too few to separate the modes by accuracy.
- The replay uses recorded chains and a measured cost per step. The live test of the quorum covers one of the rules on 30 problems.
- The task types are mathematics and multiple choice, both with short answers. Without a short answer there is nothing to vote on. On multiple choice the stop can cost a point or two of accuracy even with the strict rule.
- A thinking limit above 12000 tokens was not tested. It may help the sequential chain more than the quorum.
- The SmolSwarm and NPR baselines run without a draft model. With a drafter the gain of more chains gets smaller, because drafting uses the same spare batch capacity.

## Related work

"Stable Answers, Unfinished Reasoning: Why Self-Consensus Is Not a Safe Early-Exit Signal" (Mo, Zhao and Geng, [arXiv 2609.09989](https://arxiv.org/abs/2609.09989)) shows that agreement of probes alone is not a safe reason to stop, and that DEER, which uses the confidence of a trial answer at reasoning boundaries, loses as little as 0.3 points while saving 28% in the same test. Our own comparison is in "Outside maths". Parallel-Probe (arXiv 2602.03845), Dynasor, DEER and First Finish Search study early stopping and voting; MARS (arXiv 2606.12935) reports cases where stopping by consensus hurts. ThreadWeaver, Multiverse, ParaThinker and Native Parallel Reasoner (NPR) train models for fork-join reasoning. The tags and position rules of the fork-join engine follow NPR.

## AI disclosure

The code, the experiments and this text were produced by an AI agent (Claude Opus 5.6) in an unattended session. Check the code before you rely on it.

## License

Copyright 2026 Piotr Bomba. Apache License 2.0, see [LICENSE](LICENSE). If you distribute this code or a changed version, keep the copyright notices and the content of [NOTICE](NOTICE), and mark the files you changed.

The files in `patches/` are under the MIT License ([patches/LICENSE](patches/LICENSE)), the same as llama.cpp and Strata, so that both projects can take them. The AIME, MATH and MMLU-Pro questions quoted in `results/` belong to their authors.

To cite this work, use [CITATION.cff](CITATION.cff).
