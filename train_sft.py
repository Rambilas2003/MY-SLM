"""Supervised fine-tuning: instruction -> story, loss on response tokens only.

Starts from the Phase 2 pretrained checkpoint. Prompts and padding are ignored
by the loss (label -100); [EOS] is supervised so the model learns to stop.
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import Config, MiniGPT, parameter_count
from sft_utils import build_free_prompt, build_prompt
from tokenizer_utils import load_tokenizer

IGNORE = -100


def ramp_lr(step: int, warmup: int, total_steps: int, base_lr: float, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_data(prefix: str, info: dict, expected_examples: int) -> tuple[np.memmap, np.memmap]:
    tokens = np.memmap(f'{prefix}.bin', dtype=np.uint16, mode='r')
    labels = np.memmap(f'{prefix}_labels.bin', dtype=np.int16, mode='r')
    expected = expected_examples * info['seq_len']
    if len(tokens) != len(labels) or len(tokens) != expected:
        raise RuntimeError(f'Inconsistent SFT data files for {prefix}')
    return tokens, labels


def make_batch(tokens, labels, seq_len: int, batch_size: int, n_examples: int,
               generator: torch.Generator, device: str):
    starts = torch.randint(0, n_examples, (batch_size,), generator=generator)
    xs, ys = [], []
    for i in starts.tolist():
        lo, hi = i * seq_len, (i + 1) * seq_len
        xs.append(torch.from_numpy(tokens[lo:hi].astype(np.int64)))
        ys.append(torch.from_numpy(labels[lo:hi].astype(np.int64)))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def loss_for(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE)


@torch.no_grad()
def validate(model, tokens, labels, info: dict, args, generator: torch.Generator) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = make_batch(tokens, labels, info['seq_len'], min(args.batch_size, 8),
                          info['valid']['examples'], generator, args.device)
        total += loss_for(model, x, y).item()
    if was_training:
        model.train()
    return total / args.eval_batches


def show_samples(model, tokenizer, examples: list[dict], device: str, eos: int) -> None:
    was_training = model.training
    model.eval()
    for row in examples[:2]:
        if 'instruction' in row:
            prompt = build_free_prompt(row['instruction'])
        else:
            prompt = build_prompt(summary=row.get('summary', ''), words=row.get('words', ''),
                                  features=row.get('features', ''))
        ids = [tokenizer.token_to_id('[BOS]')] + tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=90, temperature=0.8, top_k=40)[0].tolist()
        out = out[len(ids):]  # keep only the response tokens
        if eos in out:
            out = out[:out.index(eos)]
        print('  PROMPT :', prompt.replace('\n', ' | ')[:150], flush=True)
        print('  OUTPUT :', repr(tokenizer.decode(out, skip_special_tokens=True)[:200]), flush=True)
    if was_training:
        model.train()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='checkpoints/lm.pt', help='Phase 2 checkpoint to fine-tune')
    p.add_argument('--out', default='checkpoints/sft.pt')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--token-budget', type=int, default=1_000_000)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seq-len', type=int, default=256)
    p.add_argument('--lr', type=float, default=8e-5)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--min-lr-ratio', type=float, default=0.1)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--eval-batches', type=int, default=8)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--log-file', default='logs/sft.csv')
    p.add_argument('--max-seconds', type=float, default=600)
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--num-threads', type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    args = p.parse_args()

    if args.batch_size < 1 or not 2 <= args.seq_len <= 512 or args.lr <= 0:
        raise ValueError('Invalid batch size, sequence length or learning rate')
    if args.eval_every < 1 or args.eval_batches < 1 or args.log_every < 1:
        raise ValueError('Intervals must be >= 1')

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was selected but no CUDA device is available')
    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)

    info = json.loads((Path(args.data_dir) / 'sft_tokens.json').read_text(encoding='utf-8'))
    if info['seq_len'] != args.seq_len:
        raise ValueError(f'Token files use seq-len {info["seq_len"]}; pass --seq-len {info["seq_len"]}')
    train_tokens, train_labels = load_data(str(Path(args.data_dir) / 'sft_train'), info,
                                          info['train']['examples'])
    valid_tokens, valid_labels = load_data(str(Path(args.data_dir) / 'sft_valid'), info,
                                          info['valid']['examples'])
    tokenizer = load_tokenizer(args.tokenizer)
    eos = tokenizer.token_to_id('[EOS]')

    source_path = args.out if args.resume else args.init
    source = torch.load(source_path, map_location=device, weights_only=True)
    model = MiniGPT(Config(**source['config'])).to(device)
    model.load_state_dict(source['model'])
    n_params = parameter_count(model)
    assert n_params <= 10_000_000
    print(f'Loaded {source_path} | Parameters: {n_params:,} | Device: {device}')
    print(f'SFT examples: {info["train"]["examples"]:,} train / '
          f'{info["valid"]["examples"]:,} valid | supervised tokens: '
          f'{info["train"]["response_tokens"]:,}')

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_step, tokens_seen, history = 0, 0, []
    if args.resume:
        optim.load_state_dict(source['optimizer'])
        torch.set_rng_state(source['rng_state'].cpu())
        start_step = source['step']
        tokens_seen = source.get('tokens_seen', 0)
        history = source.get('history', [])
        print(f'Resumed SFT from step {start_step} ({tokens_seen:,} tokens)')

    tokens_per_step = args.batch_size * args.seq_len
    total_steps = args.steps if args.steps > 0 else math.ceil(args.token_budget / tokens_per_step)
    total_steps = max(total_steps, start_step + 1)
    print(f'Target: {total_steps:,} steps | ~{total_steps * tokens_per_step:,} window tokens')

    batch_gen = torch.Generator().manual_seed(args.seed + 1)
    eval_gen = torch.Generator().manual_seed(args.seed + 2)
    log_path = Path(args.log_file)
    need_header = not log_path.exists() or start_step == 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open('a', encoding='utf-8', newline='')
    writer = csv.writer(log_file)
    if need_header:
        writer.writerow(['step', 'tokens_seen', 'lr', 'train_loss', 'val_loss'])
        log_file.flush()

    valid_examples = [json.loads(line) for line in
                      (Path(args.data_dir) / 'sft_valid.jsonl').read_text(encoding='utf-8').splitlines()[:2]]

    model.train()
    started = time.time()
    run_start_tokens = tokens_seen
    last_loss, last_val = float('nan'), float('nan')
    for step in range(start_step + 1, total_steps + 1):
        lr = ramp_lr(step - 1, args.warmup, total_steps, args.lr, args.min_lr_ratio)
        for group in optim.param_groups:
            group['lr'] = lr
        optim.zero_grad(set_to_none=True)
        x, y = make_batch(train_tokens, train_labels, args.seq_len, args.batch_size,
                          info['train']['examples'], batch_gen, device)
        loss = loss_for(model, x, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        last_loss = loss.item()
        tokens_seen += tokens_per_step

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - started
            tps = (tokens_seen - run_start_tokens) / max(elapsed, 1e-6) if step > start_step + 1 else 0
            print(f'step {step}/{total_steps} | tokens {tokens_seen:,} | lr {lr:.2e} | '
                  f'train {last_loss:.4f} | val {last_val:.4f} | {elapsed:.1f}s | {tps:,.0f} tok/s',
                  flush=True)

        if step % args.eval_every == 0:
            last_val = validate(model, valid_tokens, valid_labels, info, args, eval_gen)
            writer.writerow([step, tokens_seen, f'{lr:.8f}', f'{last_loss:.6f}', f'{last_val:.6f}'])
            log_file.flush()
            print(f'  validation loss = {last_val:.4f}', flush=True)
            show_samples(model, tokenizer, valid_examples, device, eos)
            history.append({'step': step, 'val_loss': last_val, 'tokens': tokens_seen})
            save_checkpoint(args.out, model, optim, source['config'], step, tokens_seen,
                            last_val, history, n_params)

        if args.token_budget > 0 and tokens_seen >= args.token_budget:
            break
        if args.max_seconds > 0 and time.time() - started >= args.max_seconds:
            print('Time budget reached; stopping after checkpoint save.', flush=True)
            break

    last_val = validate(model, valid_tokens, valid_labels, info, args, eval_gen)
    writer.writerow([step, tokens_seen, f'{lr:.8f}', f'{last_loss:.6f}', f'{last_val:.6f}'])
    log_file.flush()
    log_file.close()
    save_checkpoint(args.out, model, optim, source['config'], step, tokens_seen, last_val, history, n_params)
    print(f'Final validation loss = {last_val:.4f}')
    print(f'Saved: {args.out} | steps={step} | tokens={tokens_seen:,}')


def save_checkpoint(path, model, optim, config, step, tokens_seen, val_loss, history, n_params) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'version': 3,
        'model': model.state_dict(),
        'config': config,
        'optimizer': optim.state_dict(),
        'rng_state': torch.get_rng_state(),
        'step': step,
        'tokens_seen': tokens_seen,
        'val_loss': val_loss,
        'history': history,
        'parameters': n_params,
    }, target)
    print(f'  checkpoint -> {target}', flush=True)


if __name__ == '__main__':
    main()
