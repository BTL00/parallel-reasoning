# Results

Raw records, one JSON object per line. Every number in the main README comes from these files.

| Files | What they hold | Read with |
|---|---|---|
| `bank-*.jsonl` | Recorded chains: the probes of each chain (tokens so far, answer, probability) and its end. `smol` is SmolSwarm-9B, `mmlu-tune` and `glimmer-aime` are tuning sets, `mmlu260` and `mmluconf260` are the two sets of 260 MMLU-Pro questions, `math134` is MATH level 5. `old-probe` was recorded with the flawed probe text. | `exit_report.py`, `rules.py`, `learned.py`, `replay.py`, `ci.py` |
| `live-aime-*.jsonl` | 30 AIME problems over HTTP, one request at a time. `b13876` is the recommended rule on llama.cpp 6ea86e8, `pilot` and `glimmer`, `cascade`, `mistral` without a suffix are the first tests, `drift` repeats the plain mode, `qwen-strata` uses the client from outside. | `pair_report.py <file> <mode> <mode>` |
| `live-mmlu-*.jsonl`, `live-mmlu52-*.jsonl` | MMLU-Pro over HTTP, 39 and 52 questions. `-strata` uses the client from outside, `old-probe` has the flawed probe text. | `pair_report.py` |
| `live-builtin-*-strata*.jsonl` | The version built into Strata, modes `plain` and `sure`. `rewind-keep` was started with `--conversation-cache-rewind-keep 1024`. `final-5060ti` is the version after the review fixes on an RTX 5060 Ti, the others ran on an RTX PRO 6000. | `pair_report.py <file> plain sure` |
| `accuracy-*.jsonl`, `time-*.jsonl` | NPR-4B, fork-join: plain decoding, parallel steps, elastic join (`cut`). | `fj_report.py` |
| `parason-*.jsonl`, `threadweaver-*.jsonl` | The public Parason and ThreadWeaver models in the fork-join engine. | `parason_report.py` |
| `problems-*.jsonl` | The AIME and MATH problems with the chat template. The MMLU-Pro sets are written by `scripts/make-mmlu.sh`. | |
| `*-rule-fixed-before.txt` | Rule and questions of a test, written down before it started, with later additions marked as such. | |
| `rules-compared.md` | Output of `rules.py` for all recordings. | |

Modes in the live files: `seq` or `plain` is ordinary decoding, `draft` adds the DFlash2 drafter, `draft+exit` (0.99 or the rule named in the README) and `draft+exit95` add the sure stop, `sure` is the sure stop of Strata.
