# StoryRAM-10M — Phase 1 + Phase 2 (Windows, 8 GB RAM)

[![GitHub](https://img.shields.io/badge/GitHub-Rambilas2003-181717?logo=github)](https://github.com/Rambilas2003)
[![Repo](https://img.shields.io/badge/Repo-MY--SLM-2563eb?logo=git)](https://github.com/Rambilas2003/MY-SLM)

A genuine **from-random-initialization** GPT-style Transformer with **8,546,816 parameters** (below the 10-million parameter limit). No pretrained model weights are used. Phase 2 trains this same architecture on real TinyStories text until it writes simple, coherent English.

**Author:** [Rambilas2003](https://github.com/Rambilas2003) — built and trained locally on an HP 14s laptop (CPU-only, 8 GB RAM).

## 1. What is built now
- **Phase 1** — complete 8-layer causal decoder, custom BPE tokenizer, smoke test (forward/backward/AdamW/checkpoint/generate), Windows setup scripts.
- **Phase 2 — COMPLETE** — licensed dataset pipeline, memory-mapped token files, train/validation split, token-budget training with cosine LR + warmup, gradient accumulation, validation loss, in-training samples, CSV logs, resumable checkpoints, and EOS-aware generation. The model completed one full pass over the 16M-token corpus.
- **Phase 3 — COMPLETE (quick demo)** — SFT from the Phase 2 checkpoint on official TinyStoriesInstruct instruction→story pairs, with loss on response tokens only, plus an interactive `chat.py`.
- **Phase 4 — COMPLETE** — 30-minute SFT extension plus a 24-prompt held-out evaluation script with before/after reports.
- **Phase 5 — COMPLETE** — instruction data expanded 4× (113,535 examples), 9M-token SFT run, data verification utilities, and comparative evaluation reports.
- **Phase 6 — COMPLETE** — DPO preference tuning from the SFT checkpoint, best word-adherence result so far (50% partial hit rate, 2/24 full passes).
- **Phase 7 — COMPLETE** — broad prompt-driven story training (Alpaca creative-writing subset mixed with TinyStories), with `story_chat.py` for free-form prompts; general-story pass rate 35% → 55%.
- **Phase 8 — COMPLETE** — clean-data rebuild (no trailing `Summary:` metadata), whole-word scoring, and retrained SFT, general-story, and DPO checkpoints. See section 14.
- **Phase 9 — COMPLETE** — expanded story data (1,004 Alpaca prompts, 40 repeats) and a 6M-token general-story run; pass rate 64% → **69%** on the 39-prompt eval. See section 15.

**Honest limit:** this is a tiny story-writing language model, not a chatbot with general knowledge.

## 2. Windows prerequisites
1. Install 64-bit **Python 3.12** (3.11 also works) with **Add Python to PATH**. Your default `python` is 3.15, which has no PyTorch wheel — the setup script uses `py -3.12` automatically.
2. Keep this folder as-is (for example `D:\AIRDC\Model`).
3. Double-click `setup_windows.bat` (internet required for packages).
4. For the Phase 1 demo, double-click `run_phase1.bat`.
5. For Phase 2 commands, use section 7 or section 6.9; for the SFT chat, use section 9.5.

The CPU-only PyTorch wheel is selected in `requirements.txt`, so no multi-gigabyte CUDA packages are downloaded. `tokenizer.json` is used by Phase 1; `tokenizer_real.json` is the Phase 2 model tokenizer — they are deliberately separate.

## 3. Manual installation (Command Prompt)
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_environment.py
```

## 4. Architecture (parameter count exactly verified)
- Vocabulary capacity: 8192 IDs (Phase 2 tokenizer uses all 8192)
- Sequence length / context window: 512 (Phase 2 training uses 128-token windows)
- Decoder blocks: 8
- Embedding size: 256
- Attention heads: 4
- Feed-forward hidden size: 1024
- Learned token and position embeddings
- Pre-LayerNorm causal self-attention and GELU feed-forward layers
- Tied input embedding and output LM head
- **Total: 8,546,816 distinct trainable parameters**

## 5. Phase 1 overview — what was verified
| Item | Result |
| --- | --- |
| Python / PyTorch | 3.12.2 / 2.15.0+cpu (`.venv`) |
| Architecture check | PASS — exactly 8,546,816 parameters, under 10M |
| Sample tokenizer | Trained on `data/sample.txt`; 406 / 8192 entries; round trip OK |
| Smoke training | 5 steps, batch 2, seq 32; loss 9.0951 → 8.3742 |
| Checkpoint | `checkpoints/smoke.pt` saved and reloaded |
| `run_phase1.bat` | Completes end to end; output is intentionally nonsense |

---

## 6. Phase 2 overview — the real trained model

### 6.1 Source and data cleaning
| Item | Value |
| --- | --- |
| Dataset | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) |
| License | **CDLA-Sharing-1.0** (recorded in `data/DATASET.md`) |
| Training source | First **64 MiB** (67,108,864 bytes) of the 1,924,281,556-byte train file, fetched via HTTP Range |
| Validation source | Complete official `TinyStories-valid.txt` (19,447,282 bytes) |
| Cleaning | Removed the `<|endoftext|>` story marker and the truncated final story; stories joined by a blank line |
| Clean output | `data/train.txt` — 74,394 stories, 66,093,638 bytes; `data/valid.txt` — 21,988 stories, 19,146,790 bytes |
| Split integrity | Official disjoint train/validation sets; no validation text was trained on |

### 6.2 Tokenizer and token files
| Item | Value |
| --- | --- |
| Tokenizer | `tokenizer_real.json` — byte-level BPE, **8,192 / 8,192** entries |
| Special tokens | `[PAD]`=0, `[BOS]`=1, `[EOS]`=2, `[UNK]`=3 |
| Story encoding | `[BOS]` + story tokens + `[EOS]` for every story |
| Train tokens | `data/train.bin` — **16,023,160** tokens (uint16, 32,046,320 bytes) |
| Valid tokens | `data/valid.bin` — **4,632,580** tokens (uint16, 9,265,160 bytes) |
| Loading | `numpy.memmap`, so the 8 GB machine never holds the corpus in RAM |

### 6.3 Training configuration
| Setting | Value |
| --- | --- |
| Architecture | `Config()` — 8 layers, 256 dim, 4 heads, 512 context, 8,546,816 parameters |
| Device / threads | CPU (`--device cpu`), 12 threads |
| Optimizer | AdamW, lr 3e-4, weight decay 0.01, gradient clip 1.0 |
| Schedule | 50-step linear warmup, then cosine decay to 10% of base lr |
| Batching | batch 32 × seq 128 × grad-accum 1 = **4,096 tokens/step** |
| Seeds | torch 1337, batch generator 1338, eval generator 1339 |
| Throughput (benchmark) | ~2,038 tokens/s (best config); sustained ~1,500–1,850 tokens/s |
| Stop conditions | token budget 16,000,000 and wall-clock caps; checkpoints saved at every cap |

### 6.4 Training run — resumable sessions
| Stage | Steps | Tokens processed | Validation loss |
| --- | --- | --- | --- |
| Initial 13-minute run | 1 → 318 | 1,302,528 | 3.8853 |
| 15-minute extension | 319 → 711 | 2,912,256 | 3.5763 |
| Long pass 1 (~55 min) | 712 → 1,363 | 5,582,848 | 3.0125 |
| Long pass 2 (~50 min) | 1,364 → 2,556 | 10,469,376 | 2.6677 |
| Long pass 3 (~50 min) | 2,557 → 3,660 | 14,991,360 | 2.5541 |
| Final pass (~11 min) | 3,661 → 3,907 | **16,003,072** | **2.5471** |
| **Total** | **3,907 steps** | **one full corpus pass** | **6.4293 → 2.5471** |

> Extension runs kept `--token-budget 16000000` unchanged so the cosine schedule stayed continuous. The small validation bumps at steps 800 and 3,700 came from schedule/lr restarts when earlier budgets changed; the overall trend is strongly downward.

### 6.5 Validation-loss milestones (`logs/train.csv`, 24 logged rows)
| Step | Tokens | Train loss | Val loss |
| --- | --- | --- | --- |
| 50 | 204,800 | 6.4435 | **6.4293** |
| 100 | 409,600 | 4.9926 | 4.9874 |
| 200 | 819,200 | 4.2545 | 4.1590 |
| 400 | 1,638,400 | 3.9444 | 3.8544 |
| 800 | 3,276,800 | 3.4068 | 3.5500 |
| 1,000 | 4,096,000 | 3.3426 | 3.2915 |
| 1,600 | 6,553,600 | 2.9127 | 3.0584 |
| 2,000 | 8,192,000 | 2.8532 | 2.8455 |
| 2,800 | 11,468,800 | 2.4753 | 2.7509 |
| 3,200 | 13,107,200 | 2.5631 | 2.6263 |
| 3,907 | 16,003,072 | 2.4477 | **2.5471** |

### 6.6 Final artifacts
| File | Purpose | Size |
| --- | --- | --- |
| `checkpoints/lm.pt` | Trained, resumable model (weights + optimizer + RNG + history) | 102,661,546 bytes |
| `tokenizer.json` | Phase 1 sample tokenizer (406 entries) | 14,827 bytes |
| `tokenizer_real.json` | Phase 2 model tokenizer (8,192 entries) | 554,175 bytes |
| `data/{train,valid}.txt` | Cleaned, disjoint story corpora | 66.1 MB / 19.1 MB |
| `data/{train,valid}.bin` | Memory-mapped uint16 token files | 32.0 MB / 9.3 MB |
| `data/tokens.json` | Token-file metadata (counts, dtype, BOS/EOS) | 295 bytes |
| `data/DATASET.md` | Download URLs, license, cleaning notes | 686 bytes |
| `logs/train.csv` | One header + 24 loss rows | 1,027 bytes |

### 6.7 Sample generations from the final checkpoint
Prompt: `Once upon a time, there was a little girl named Lily.` (`--seed 7`):

> She loved to eat pasta for dinner. One day, she found a big, big apple. She went near her house and was so happy and started to eat it!
> When she got back home, she saw a big, green rock. She was so excited that she wouldn't get scared. She ran and jumped up, and down, while she ran back inside. The little boy couldn't

Prompt: `One day, a little boy named Tim found a red ball` (`--seed 3`):

> . He liked to play with his ball.
> "Can I play soccer with us?" Tim asked.
> "No, you can't. It's a good dog. It might break it," Tim said.
> Tim tried to be nice, but he couldn't. He was sad.

> **Note:** `generate.py` now removes the echoed prompt before decoding; the text above is only newly generated content.

### 6.8 Honest quality assessment
- **Works:** simple short-story structure, recurring character names, dialogue, cause-and-effect flow, keyword-level grammar.
- **Imperfect:** occasional repeated words, odd noun choices, and no long-range plot coherence.
- **Not capable of:** factual question answering, chat/instruction following, or general knowledge. Those need a much larger corpus and SFT (Phase 3).

### 6.9 Reproduce or extend Phase 2
```bat
.venv\Scripts\activate.bat

REM A) Generate from the finished model
python generate.py --prompt "Once upon a time, there was a little girl named Lily." --new-tokens 80 --seed 7

REM B) Second pass over the same corpus (16M more tokens, ~2.5 hours)
python train_lm.py --resume --token-budget 32000000 --max-seconds 3000 --eval-every 400 --save-every 400

REM C) More data first, then TRAIN FROM SCRATCH (tokenizer changed => weights must be retrained)
python prepare_data.py --train-bytes 134217728
python build_tokens.py
python train_lm.py --token-budget 32000000 --max-seconds 3000

REM D) Measure CPU throughput before choosing a budget
python train_lm.py --benchmark-steps 10
```
Within one pass, keep `--token-budget` identical across resume chunks so the cosine schedule stays continuous. Raising it for a new pass (command B) intentionally restarts the schedule at a higher learning rate, which is appropriate for a second epoch. `--max-seconds` always stops cleanly and saves a checkpoint.

---

## 7. Phase 2 workflow from scratch (reference)
```bat
python prepare_data.py --train-bytes 67108864
python build_tokens.py
python train_lm.py --token-budget 16000000 --max-seconds 3000 --eval-every 400 --save-every 200
python train_lm.py --resume --token-budget 16000000 --max-seconds 3000
python generate.py --prompt "Once upon a time..." --new-tokens 80
```
Useful flags: `--batch-size`, `--seq-len`, `--grad-accum`, `--lr`, `--warmup`, `--eval-every`, `--save-every`, `--max-seconds`, `--device auto` (if you later get an NVIDIA GPU). `--token-budget` and `--steps` can be combined; training stops at whichever comes first.

## 8. Files
**Phase 1:** `model.py`, `tokenizer_utils.py`, `train.py`, `check_environment.py`, `run_phase1.bat`, `setup_windows.bat`, `data/sample.txt`, `checkpoints/smoke.pt`, `tokenizer.json`.

**Phase 2:** `prepare_data.py`, `build_tokens.py`, `train_lm.py`, `generate.py` (shared, upgraded), `tokenizer_real.json`, `data/{train,valid}.txt`, `data/{train,valid}.bin`, `data/tokens.json`, `data/DATASET.md`, `checkpoints/lm.pt`, `logs/train.csv`, `data/raw/` (downloaded source files).

**Phases 3–5:** `prepare_sft_data.py`, `sft_utils.py`, `build_sft_tokens.py`, `train_sft.py`, `chat.py`, `eval_sft.py`, `verify_sft_data.py`, `compare_evals.py`, `data/sft_*.jsonl/bin`, `data/sft_tokens.json`, `data/SFT_DATASET.md`, `checkpoints/sft.pt`, `checkpoints/sft_phase4_backup.pt`, `logs/sft.csv`, `logs/sft_eval_*.json`.

**Phase 6:** `build_dpo_data.py`, `verify_dpo_data.py`, `train_dpo.py`, `data/dpo_*.jsonl/bin/json`, `data/dpo_tokens.json`, `checkpoints/dpo.pt`, `logs/dpo.csv`.

**Phase 7:** `prepare_general_story_data.py`, `build_general_story_tokens.py`, `story_chat.py`, `eval_story.py`, `data/general_story.jsonl`, `data/GENERAL_STORY_DATA.md`, `data/general/`, `checkpoints/general_story.pt`, `logs/general_story.csv`, `logs/general_story_eval_*.json`.

**Phase 8:** `word_match.py`, `data/clean/`, `data/general_clean/`, `data/dpo_clean/`, `checkpoints/{sft_clean,general_clean,dpo_clean}.pt`, `logs/{sft_clean,general_clean,dpo_clean}.csv`, `logs/general_clean_eval40.json`, `logs/general_story_eval40.json`, `logs/sft_eval_clean.json`, `logs/sft_eval_dpo_clean.json`.

**Phase 9:** `data/v2/general_story.jsonl`, `data/general_v2/`, `checkpoints/general_v2.pt`, `logs/general_v2.csv`, `logs/general_v2_eval40.json`, `phone/models/general_v2.pt`.

**Web app:** `app/main.py`, `app/static/index.html`, `app/static/style.css`, `app/static/app.js`, `run_app.bat`, `DEPLOYMENT.md`, `AUTH_SETUP.md`, `app/storyram.db` (created at first run).

## 9. Phase 3 overview — SFT (quick demo)

### 9.1 Instruction dataset
| Item | Value |
| --- | --- |
| Dataset | [roneneldan/TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct), license **CDLA-Sharing-1.0** |
| Training source | First **32 MiB** (33,554,432 bytes) of the 2.66 GB train file, fetched via HTTP Range |
| Validation source | Complete official file (26,900,027 bytes) |
| Parsing | Split on `<|endoftext|>`; extracted `Summary`, `Words`, `Features` as instruction fields and `Story` as the response |
| Examples | `data/sft_train.jsonl` — 28,462; `data/sft_valid.jsonl` — 23,005 |
| Provenance | `data/SFT_DATASET.md` |

### 9.2 Prompt template and labels
`### Instruction:` → instruction line, `Summary:`, `Words to include:`, `Features:` → `### Response:` (see `sft_utils.py`, shared by training and chat).

| Item | Value |
| --- | --- |
| Window | 256 tokens per example; short examples padded with `[PAD]` |
| Loss masking | Prompt and padding labels are `-100`; response tokens and `[EOS]` are supervised |
| Label alignment | Shifted by one token — logits at position *j* predict token *j+1* |
| Supervised tokens | 4,209,228 train / 3,397,581 validation response tokens |
| Token files | `data/sft_{train,valid}.bin` (uint16) + `data/sft_{train,valid}_labels.bin` (int16) |

### 9.3 Training configuration and result
| Setting | Value |
| --- | --- |
| Initial weights | `checkpoints/lm.pt` (Phase 2, NOT random) |
| Optimizer / LR | AdamW, lr 8e-5, warmup 20 steps, cosine decay to 10%, wd 0.01, clip 1.0 |
| Batching / device | batch 16 × seq 256, 12 CPU threads, ~1,250–1,800 tok/s |
| Time cap | 600 seconds (~10 minutes, as requested) |
| Steps / tokens | **201 steps**, 823,296 window tokens |
| Validation loss | 3.2146 (step 50) → **2.8388** (final); train 4.1387 → 2.8865 |
| Checkpoint | `checkpoints/sft.pt` (resumable), log `logs/sft.csv` |

### 9.4 Before → after (same instruction, same seed)
Instruction: write a story about Sara and Ben, words `quit, oak, gloomy`, feature `Dialogue`.

- **Before (Phase 2 model):** "The two of them had a lot of fun together. One of their own journey, the other people were so happy to see the tall and happy again..."
- **After (SFT model):** "The sun was shining brightly in the sky. Anna was feeling very happy and wanted to play. She went outside and saw a big, soft and she was scared for her friend. She wanted to play, but her friends were too heavy too. They decided to the forest and saw a big tree..."

The SFT model now reliably answers in **story form with characters and events** instead of continuing with generic filler. Ten minutes is a demo: it does not reliably use every requested word yet.

### 9.5 Commands
```bat
.venv\Scripts\activate.bat

REM Single instruction
python chat.py --prompt "Write a story about a brave cat" --new-tokens 100

REM Structured instruction with the exact training template
python chat.py --summary "A girl finds a lost puppy" --words "park, happy, run" --features Dialogue --seed 7

REM Interactive mode (just run without --prompt)
python chat.py

REM Continue SFT with a larger budget
python train_sft.py --resume --max-seconds 1800 --token-budget 4000000 --eval-every 100
```

### 9.6 Files added
`prepare_sft_data.py`, `sft_utils.py`, `build_sft_tokens.py`, `train_sft.py`, `chat.py`, `data/sft_train.jsonl`, `data/sft_valid.jsonl`, `data/sft_{train,valid}.bin`, `data/sft_{train,valid}_labels.bin`, `data/sft_tokens.json`, `data/SFT_DATASET.md`, `checkpoints/sft.pt`, `logs/sft.csv`.

### 9.7 Fixes made along the way
- SFT labels were initially **not shifted** — the model learned to copy the current token (fake 99% accuracy, degenerate output). Rebuilt with shifted labels and retrained.
- `generate.py` and `chat.py` were decoding the echoed prompt as part of the output; both now strip the prompt before decoding.

## 10. Phase 4 overview — stronger SFT and evaluation

### 10.1 What was done
- Resumed `checkpoints/sft.pt` for another **30 minutes** (`--max-seconds 1800`, `--token-budget 4000000`) on the same 28,462 instruction examples.
- Added `eval_sft.py`: **24 hand-written held-out prompts** (disjoint from training) with checks for non-empty output, no prompt echo, no repeated n-grams, EOS termination, and presence of requested words.
- Saved before/after reports: `logs/sft_eval_before.json`, `logs/sft_eval_after.json`.

### 10.2 Training result
| Metric | Before Phase 4 | After Phase 4 |
| --- | --- | --- |
| Step | 201 | **666** |
| Total tokens seen | 823,296 | **2,727,936** |
| Validation loss | 2.8388 | **2.6448** |
| Logged rows | 5 | 10 (`logs/sft.csv`) |

### 10.3 Evaluation result (24 held-out prompts, 200-token generation window)
| Check | Before | After |
| --- | --- | --- |
| Non-empty output | 24/24 | 24/24 |
| No prompt echo | 24/24 | 24/24 |
| No repetition | 18/24 | **21/24** |
| EOS termination | 20/24 | 20/24 |
| Requested words present | 0/24 | **1/24** |
| **All checks pass** | **0/24** | **1/24 (4%)** |

### 10.4 Honest conclusion
The longer run clearly improved the model: validation loss fell, outputs are less repetitive, and one previously failing instruction now passes every check. But **word-level instruction adherence remains weak** — at 8.5M parameters and ~2.7M SFT tokens, the model writes good story-shaped English but does not reliably include arbitrary requested words. This is a capacity/data limit, not a pipeline bug (labels, EOS, and prompt template were all verified).

### 10.5 Commands
```bat
REM Baseline report (already saved as logs/sft_eval_before.json)
python eval_sft.py --out logs\sft_eval_before.json

REM Longer SFT
python train_sft.py --resume --max-seconds 1800 --token-budget 4000000 --eval-every 100 --save-every 200

REM Re-evaluate
python eval_sft.py --out logs\sft_eval_after.json
```

## 11. Phase 5 overview — more instruction data

### 11.1 What was done
- Backed up the Phase 4 model to `checkpoints/sft_phase4_backup.pt` before training.
- Expanded the TinyStoriesInstruct training slice from 32 MiB to **128 MiB**: **113,535** instruction examples (up from 28,462). Validation stayed at 23,005 examples.
- Rebuilt `data/sft_{train,valid}.bin` and label files with the **same tokenizer** (`tokenizer_real.json`), so pretraining weights remained valid.
- Added `verify_sft_data.py` and checked 206 random examples: all labels correctly shifted by one token, EOS supervised, file sizes exact.
- Resumed SFT for two ~50-minute chunks to the full **9,003,008-token** target, keeping `--token-budget 9000000` fixed so the cosine schedule stayed continuous.
- Added `compare_evals.py` and saved `logs/sft_eval_phase5.json` plus an alternate-decoding report `logs/sft_eval_phase5_t06.json`.

### 11.2 Training result
| Metric | Phase 4 end | Phase 5 end |
| --- | --- | --- |
| Step | 666 | **2,198** |
| Tokens seen | 2,727,936 | **9,003,008** |
| Validation loss | 2.6448 | **2.4867** (best logged 2.4413 at step 2,000) |
| SFT examples available | 28,462 | **113,535** |
| Supervised response tokens | 4,209,228 | **16,919,129** |
| `logs/sft.csv` rows | 10 | 19 |

### 11.3 Evaluation (24 held-out prompts, 200-token window, temp 0.8 / top-k 40)
| Check | Phase 3 | Phase 4 | Phase 5 |
| --- | --- | --- | --- |
| Non-empty / no echo | 24/24 | 24/24 | 24/24 |
| No repetition | 18/24 | 21/24 | 20/24 |
| EOS termination | 20/24 | 20/24 | 19/24 |
| All 3 requested words present | 0/24 | 1/24 | **3/24** |
| All checks pass | 0/24 | 1/24 | 0/24 |
| Partial word hit rate | 40% | 40% | 36% |

Lower-temperature decoding (`--temperature 0.6 --top-k 20`) raised EOS termination to 22/24 but lowered repetition to 17/24 and words to 1/24 — no overall win.

### 11.4 Honest conclusion
More data and 3.3× more SFT tokens clearly lowered validation loss and made *fully-satisfied* word instructions more common (0 → 1 → 3 cases), but the overall pass rate did not improve because a few word-success cases failed EOS/repetition checks. Partial word adherence stayed around 36–40%. At 8.5M parameters, reliable arbitrary-word insertion is beyond this model's capacity; this is a model-size/data limit, not a pipeline defect — alignment, EOS supervision, and tokenizer were verified.

### 11.5 Commands
```bat
python prepare_sft_data.py --train-bytes 134217728
python build_sft_tokens.py --seq-len 256
python verify_sft_data.py
python train_sft.py --resume --token-budget 9000000 --max-seconds 3000 --eval-every 200 --save-every 300
python eval_sft.py --out logs\sft_eval_phase5.json
python compare_evals.py logs\sft_eval_before.json logs\sft_eval_after.json logs\sft_eval_phase5.json
```

## 12. Phase 6 overview — DPO preference tuning

### 12.1 What was done
- Built **20,000 train / 2,000 validation** preference pairs from TinyStoriesInstruct:
  - **chosen** = the real story, verified to contain **all** requested `Words` inside the 256-token window;
  - **rejected** = a story from a different prompt containing **none** of those words;
  - both share the identical instruction prompt.
- Added `build_dpo_data.py` and `verify_dpo_data.py`; verification caught and fixed a data bug (the raw `Words:` field often wasn't literally present in the story, so 6,137 initial pairs were invalid). Final check: **0 invalid pairs**, all labels correctly shifted and EOS-supervised.
- Added `train_dpo.py`: trainable policy initialised from `checkpoints/sft.pt`, a **frozen reference copy**, DPO loss `-logsigmoid(beta * (policy_margin - reference_margin))` plus a 0.1× SFT NLL term, beta=0.1, lr 5e-6, cosine schedule, resumable checkpoints.
- Trained **293 steps / 1,200,128 pair tokens** in ~19 minutes CPU.
- Re-ran the held-out 24-prompt evaluation on `checkpoints/dpo.pt`, plus a lower-temperature variant.

### 12.2 DPO training metrics
| Metric | Start | End |
| --- | --- | --- |
| Validation preference accuracy | 0.906 | **0.906** (peak **0.969** at steps 170–200) |
| Validation reward margin | 0.997 | **3.177** |
| Validation chosen NLL | 2.594 | 2.601 |
| Steps / pair tokens | 0 | **293 / 1,200,128** |

### 12.3 Held-out evaluation comparison
| Check | Phase 4 (SFT) | Phase 5 (more SFT) | Phase 6 (DPO) |
| --- | --- | --- | --- |
| Non-empty / no echo | 24/24 | 24/24 | 24/24 |
| No repetition | 21/24 | 20/24 | 16/24 |
| EOS termination | 20/24 | 19/24 | 14/24 |
| All requested words present | 1/24 | 3/24 | 2/24 |
| **All checks pass** | 1/24 | 0/24 | **2/24 (8%)** |
| **Partial word hit rate** | 40% | 36% | **50%** |
| Lower-temp variant (0.6 / top-k 20) | — | 0/24 overall | 0/24 overall |

**Best structured-prompt model at the time of Phase 6: `checkpoints/dpo.pt`** — use `chat.py --checkpoint checkpoints/dpo.pt`. Recommended decoding remains temperature 0.8 / top-k 40. See section 14 for the clean-data rebuild and current recommendations.

### 12.4 Honest conclusion
DPO achieved the goal of this phase: **partial word adherence rose from 36–40% to 50%**, and full-pass rate improved to 2/24, the best result in the project. It did **not** make the model perfect — repetition and EOS termination regressed, and 22 of 24 prompts still fail at least one check. At 8.5M parameters and ~9M SFT + 1.2M DPO tokens, this is close to the practical limit. Further gains would need a larger model, much more data, or constrained decoding.

### 12.5 Commands
```bat
python build_dpo_data.py
python verify_dpo_data.py
python train_dpo.py --max-seconds 1800 --token-budget 1200000 --eval-every 25 --save-every 50
python eval_sft.py --checkpoint checkpoints\dpo.pt --out logs\sft_eval_dpo.json
python compare_evals.py logs\sft_eval_before.json logs\sft_eval_after.json logs\sft_eval_phase5.json logs\sft_eval_dpo.json
python chat.py --checkpoint checkpoints\dpo.pt --prompt "Write a story about a magic key" --new-tokens 80
```

## 13. Phase 7 overview — prompt-driven story writing

### 13.1 Problem
Phases 3–6 used TinyStoriesInstruct, whose vocabulary is limited to children's stories. Prompts like *"a boy who slapped his boss"* fell outside that distribution. Phase 7 broadens the instruction data so arbitrary story prompts produce relevant stories.

### 13.2 Data
| Item | Value |
| --- | --- |
| Source | Stanford Alpaca (22.8 MB JSON), license **CC BY-NC 4.0 — non-commercial use only** |
| Filter | Story/tale/narrative/fiction instructions; no input-dependent prompts; no appended `Summary:`/`Moral:` blocks; unique instructions |
| Kept examples | **961** diverse creative-writing prompts |
| Mixed data | 861 train general prompts (100 held out) × 20 repeats + 60,000 structured TinyStories examples = **77,220 windows** |
| Validation | 100 held-out general story prompts |
| Checks | `verify_sft_data.py --data-dir data/general` → 0 misaligned labels |

### 13.3 Training
| Setting | Value |
| --- | --- |
| Initial weights | `checkpoints/sft.pt` (Phase 5) — DPO model was deliberately not used as base |
| New checkpoint | `checkpoints/general_story.pt` |
| Steps / tokens | **733 steps / 3,002,368 tokens** (two resumable chunks) |
| Validation loss | 4.5379 → **4.3576** (best 4.2690) |
| Log | `logs/general_story.csv` |

### 13.4 Evaluation (20 diverse unseen story prompts, 350-token window)
| Check | Before (SFT) | After (general story) |
| --- | --- | --- |
| Non-empty / no echo | 20/20 | 20/20 |
| No repetition | 17/20 | 17/20 |
| EOS termination | 20/20 | 20/20 |
| Topic keywords present | 9/20 | **13/20** |
| **All checks pass** | 7/20 (35%) | **11/20 (55%)** |

Reports: `logs/general_story_eval_before350.json`, `logs/general_story_eval_final.json`.

### 13.5 How to use
```bat
python story_chat.py --prompt "Write a story about a boy who slapped his boss" --new-tokens 350
python story_chat.py   :: interactive
```
**Important:** use `--new-tokens 350` — the 200-token default cuts off many Alpaca-style stories before EOS and lowers pass rate from 55% to ~35%.

### 13.6 Honest limitation
General-story relevance improved substantially (35% → 55%), but the specific *"boss"* prompt still produces a generic story — that concept is rare in the training data. Reliable handling of every real-world topic would need many more diverse examples or a larger model.

### 13.7 Files added
`prepare_general_story_data.py`, `build_general_story_tokens.py`, `story_chat.py`, `eval_story.py`, `data/general_story.jsonl`, `data/GENERAL_STORY_DATA.md`, `data/general/`, `checkpoints/general_story.pt`, `logs/general_story.csv`, `logs/general_story_eval_*.json`.

## 14. Phase 8 overview — clean data and whole-word scoring

### 14.1 What was done
- **Data fix:** `prepare_sft_data.py` now strips trailing `Summary:`, `Moral:`, `Features:`, `Words:`, and `Random sentence:` lines from stories. The old SFT training data contained these metadata lines in **28,582** examples; the clean data has **zero**. Rebuilt into `data/clean/` with the same **113,535 train / 23,005 valid** examples, and verified token/label alignment.
- **Scoring fix:** added `word_match.py`. Required-word, topic, and DPO word checks now match whole words instead of substrings, so `man` no longer matches `many` and `be` no longer matches `because`. Updated `eval_sft.py`, `compare_evals.py`, `eval_story.py`, `build_dpo_data.py`, and `verify_dpo_data.py` (which now accepts `--data-dir`).
- **Retrained SFT** from `checkpoints/lm.pt` on the clean data → `checkpoints/sft_clean.pt`.
- **Retrained the general-story model** from `sft_clean.pt` on a clean Phase 7 mixture (`data/general_clean/`) → `checkpoints/general_clean.pt`.
- **Rebuilt DPO pairs** from the clean data (`data/dpo_clean/`) and **retrained DPO** from `sft_clean.pt` → `checkpoints/dpo_clean.pt`.
- **Expanded the story eval** from 20 to **39 prompts** (the original 20 plus 19 new ones), keeping the original prompts so old reports stay comparable.

### 14.2 Training results
| Model | Steps / tokens | Validation | Previous model |
| --- | --- | --- | --- |
| `sft_clean.pt` | 2,198 / 9,003,008 tokens | loss **2.3692** | `sft.pt` loss 2.4867 |
| `general_clean.pt` | 733 / 3,002,368 tokens | loss **4.1785** | `general_story.pt` loss 4.3576 |
| `dpo_clean.pt` | 293 / 1,200,128 pair tokens | preference acc **0.953**, margin **4.3877**, chosen NLL **2.5375** | `dpo.pt` acc 0.906, margin 3.1769, NLL 2.6014 |

### 14.3 Evaluation with whole-word scoring
**Free-form story eval** (39 prompts, 350 tokens, temperature 0.8 / top-k 40):

| Model | All checks pass | Topic hits | `Summary:` in outputs |
| --- | --- | --- | --- |
| `general_clean.pt` | **25/39 (64%)** | 28/39 | **0/39** |
| `general_story.pt` | 24/39 (62%) | 26/39 | 4/39 |

The one-prompt difference is within noise. The reliable wins are lower validation loss and the removal of `Summary:` leakage.

**Structured SFT eval** (24 prompts, 200 tokens):

| Model | Fully-satisfied word cases | Partial word hits | All checks pass |
| --- | --- | --- | --- |
| `dpo_clean.pt` | 1/24 | 32/72 (44%) | 0/24 |
| `dpo.pt` (old) | 2/24 | 33/72 (46%) | 2/24 |
| `sft_clean.pt` | 2/24 | 30/72 (42%) | 1/24 |

`dpo_clean.pt` also regressed on EOS stopping (8/24) and repetition (13/24 no-repetition), despite better preference accuracy during training. Its outputs contain no `Summary:` lines.

### 14.4 Honest conclusion
The clean-data rebuild fixed a real data bug and lowered validation loss, but it did **not** improve word-level instruction adherence, and the clean DPO model is not better than the old DPO model on generation. For free-form story prompts at the end of Phase 8, `checkpoints/general_clean.pt` was the best model (superseded by `checkpoints/general_v2.pt` in section 15). For structured word prompts, the old `checkpoints/dpo.pt` remains marginally ahead, but the differences are small and noisy. Reliable arbitrary-word insertion is still beyond this 8.5M-parameter model.

### 14.5 Commands
```bat
python prepare_sft_data.py --skip-download --train-bytes 134217728 --raw-dir data\raw_sft --out-dir data\clean
python build_sft_tokens.py --train-jsonl data\clean\sft_train.jsonl --valid-jsonl data\clean\sft_valid.jsonl --out-dir data\clean --seq-len 256
python verify_sft_data.py --data-dir data\clean
python train_sft.py --init checkpoints\lm.pt --out checkpoints\sft_clean.pt --data-dir data\clean --token-budget 9000000 --max-seconds 0 --log-file logs\sft_clean.csv
python build_general_story_tokens.py --structured data\clean\sft_train.jsonl --out-dir data\general_clean
python train_sft.py --init checkpoints\sft_clean.pt --out checkpoints\general_clean.pt --data-dir data\general_clean --token-budget 3000000 --max-seconds 0 --log-file logs\general_clean.csv
python build_dpo_data.py --train-jsonl data\clean\sft_train.jsonl --valid-jsonl data\clean\sft_valid.jsonl --out-dir data\dpo_clean
python verify_dpo_data.py --data-dir data\dpo_clean
python train_dpo.py --init checkpoints\sft_clean.pt --out checkpoints\dpo_clean.pt --data-dir data\dpo_clean --token-budget 1200000 --max-seconds 0 --log-file logs\dpo_clean.csv
python eval_story.py --checkpoint checkpoints\general_clean.pt --new-tokens 350 --out logs\general_clean_eval40.json
python eval_sft.py --checkpoint checkpoints\dpo_clean.pt --out logs\sft_eval_dpo_clean.json
python compare_evals.py logs\sft_eval_dpo_clean.json logs\sft_eval_dpo.json logs\sft_eval_clean.json
```

## 15. Phase 9 overview — expanded story data

### 15.1 Problem
Phase 8's general-story model still produced generic stories for uncommon topics, and the Alpaca story subset was thought to be exhausted. A filter study showed a careful loosening only adds ~43 examples, so **more unique prompts are not the lever** — more training exposure on the full set is.

### 15.2 What was done
- Updated `prepare_general_story_data.py`: added fantasy/sci-fi/fairy/fable/myth/legend/adventure keywords, raised the response limit to 3,000 characters, and dedupes near-identical response prefixes. Kept **1,004** examples (up from 961) → `data/v2/general_story.jsonl`, with its own `GENERAL_STORY_DATA.md`.
- Rebuilt the mixture: 854 train general prompts × **40 repeats** (up from 20×) + 60,000 clean structured examples = **94,160 windows**, with a 150-prompt validation split (`data/general_v2/`, seed 910). Verified with `verify_sft_data.py --data-dir data\general_v2`.
- Trained `checkpoints/general_v2.pt` from `sft_clean.pt`: **1,465 steps / 6,000,640 tokens**, ~65 minutes CPU. Log: `logs/general_v2.csv`.

### 15.3 Validation and evaluation
| Metric | `general_clean.pt` (Phase 8) | `general_v2.pt` (Phase 9) |
| --- | --- | --- |
| Validation loss | 4.1785 | **4.1335** (best logged 4.0822) |
| 39-prompt eval: all checks pass | 25/39 (64%) | **27/39 (69%)** |
| Topic hits | 28/39 | **29/39** |
| No repetition | 36/39 | **37/39** |
| EOS stop | 39/39 | 39/39 |
| `Summary:` in outputs | 0/39 | **0/39** |

`general_v2.pt` wins on every metric, though the pass-rate margin is still small. It is now the default for free-form story prompts: `story_chat.py`, the phone server, and `phone/models/general_v2.pt` all use it.

### 15.4 Commands
```bat
python prepare_general_story_data.py --out data\v2\general_story.jsonl
python build_general_story_tokens.py --general data\v2\general_story.jsonl --structured data\clean\sft_train.jsonl --out-dir data\general_v2 --general-repeat 40 --valid-count 150 --seed 910
python verify_sft_data.py --data-dir data\general_v2
python train_sft.py --init checkpoints\sft_clean.pt --out checkpoints\general_v2.pt --data-dir data\general_v2 --token-budget 6000000 --max-seconds 0 --log-file logs\general_v2.csv
python eval_story.py --checkpoint checkpoints\general_v2.pt --new-tokens 350 --out logs\general_v2_eval40.json
```

## 16. Web app (localhost, Vercel-ready structure)
`run_app.bat` starts a browser app on `http://localhost:8000`. It is a proper HTML/CSS/JS + Python split: the FastAPI backend (`app/main.py`) loads `checkpoints/general_v2.pt` and serves `POST /api/generate` and `GET /api/health`; the frontend is `app/static/index.html` with separate `style.css` and `app.js` (ChatGPT-style chat UI: bubbles, sidebar history in localStorage, typing indicator, settings sliders). **Google sign-in is supported for generation** (accounts from a verified Google ID token) **plus a traditional email/password flow**: create an account with name, email, password + confirm, then log in with email and password. Accounts live in `app/storyram.db` (SQLite) with 30-day sessions; passwords are stored as salted PBKDF2 hashes, never in plaintext. See `AUTH_SETUP.md` for the one-time OAuth Client ID setup (save it in `app/google_client_id.txt`, then restart the server) — the email/password flow works without any setup. CORS is enabled for common localhost ports. Requires `fastapi`, `uvicorn`, and `pyjwt[crypto]` (installed into the project `.venv`). `DEPLOYMENT.md` explains what can and cannot run on Vercel and the three realistic hosting paths.

## 18. Mobile access (Android phone)
Everything needed to use the model from an Android browser is in the **`phone/`** folder:
- `phone/start_phone_server.bat` — starts the local server on the PC
- `phone/find_ip.bat` — shows the PC's Wi‑Fi IP address
- `phone/mobile_server.py` — server + mobile web page (no extra packages)
- `phone/models/general_clean.pt` + `phone/tokenizer_real.json` — model and tokenizer
- `phone/README.md` — full step-by-step instructions

Open `http://<PC-IP>:8000` on the phone (same Wi‑Fi). See `phone/README.md` for firewall, IP lookup, and troubleshooting.

## 19. Final state
Phases 1–9 are complete and verified. Current best model for **free-form story prompts** is `checkpoints/general_v2.pt` via `story_chat.py --new-tokens 350` (the phone server uses the same model). For structured word prompts, `checkpoints/dpo.pt` is still marginally ahead of the clean DPO rebuild. The clean-data work removed the `Summary:` artifact and lowered validation loss, and the Phase 9 expanded-data run improved the held-out pass rate from 64% to 69%. Optional future work: a genuinely more diverse story corpus (Alpaca's subset is exhausted), a larger architecture, or constrained decoding — only with additional compute.

## 20. Author
Built and trained by **[Rambilas2003](https://github.com/Rambilas2003)** on an HP 14s laptop (CPU-only, 8 GB RAM). Source: [github.com/Rambilas2003/MY-SLM](https://github.com/Rambilas2003/MY-SLM). Model checkpoints and large data files are not committed (see `.gitignore`); every artifact can be regenerated with the scripts in this README.

## Troubleshooting
- **`python` is not recognized:** use `py -3.12` or reinstall Python with Add Python to PATH.
- **Out of memory / too slow:** reduce `--batch-size` to 16 and `--seq-len` to 64; `--max-seconds` always saves a checkpoint.
- **Loss stops improving:** add more tokens via `--resume` with a larger `--token-budget`; do not retrain the tokenizer without rebuilding the token files and weights.
- **`Python 3.15 has no torch`:** always use the `.venv` created by `setup_windows.bat`.

## Security note
Only load checkpoint files you created yourself or trust; loading arbitrary serialized model files can be unsafe.
