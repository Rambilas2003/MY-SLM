"""Real next-token training for StoryRAM-10M on memory-mapped TinyStories tokens.

Features: gradient accumulation, cosine LR with warmup, periodic validation loss
and samples, CSV logging, time/token budgets, and resumable checkpoints.
The Phase 1 smoke test (train.py) is left untouched.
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

from model import Config, MiniGPT, parameter_count
from tokenizer_utils import load_tokenizer

SAMPLE_PROMPTS = [
    'Once upon a time, there was a little girl named Lily.',
    'One day, a little boy named Tim found a' ,
    'The little cat sat by the window and',
]


def ramp_lr(step: int, warmup: int, total_steps: int, base_lr: float, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def load_tokens(path: str) -> np.memmap:
    data = np.memmap(path, dtype=np.uint16, mode='r')
    if data.size < 1024:
        raise RuntimeError(f'Token file is too small: {path}')
    return data


def make_batch(data: np.memmap, seq_len: int, batch_size: int, generator: torch.Generator,
               device: str) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, data.size - seq_len - 1, (batch_size,), generator=generator)
    xs, ys = [], []
    for start in starts.tolist():
        xs.append(torch.from_numpy(data[start:start + seq_len].astype(np.int64)))
        ys.append(torch.from_numpy(data[start + 1:start + seq_len + 1].astype(np.int64)))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


@torch.no_grad()
def validate(model, val_data: np.memmap, args, generator: torch.Generator) -> float:
    was_training = model.training
    model.eval()
    eval_batch = min(args.batch_size, 8)
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = make_batch(val_data, args.seq_len, eval_batch, generator, args.device)
        _, loss = model(x, y)
        total += loss.item()
    if was_training:
        model.train()
    return total / args.eval_batches


def show_samples(model, tokenizer, device: str, max_new_tokens: int = 60) -> None:
    was_training = model.training
    model.eval()
    eos = tokenizer.token_to_id('[EOS]')
    for prompt in SAMPLE_PROMPTS[:1]:
        ids = tokenizer.encode(prompt).ids or [tokenizer.token_to_id('[BOS]')]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)[0].tolist()
        if eos is not None and eos in out:
            out = out[:out.index(eos)]
        print('  sample:', repr(tokenizer.decode(out, skip_special_tokens=True)[:240]), flush=True)
    if was_training:
        model.train()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-bin', default='data/train.bin')
    p.add_argument('--val-bin', default='data/valid.bin')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--out', default='checkpoints/lm.pt')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--steps', type=int, default=0, help='Max optimizer steps; 0 means use --token-budget')
    p.add_argument('--token-budget', type=int, default=5_000_000, help='Stop after this many processed tokens; 0 disables')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seq-len', type=int, default=128)
    p.add_argument('--grad-accum', type=int, default=1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--min-lr-ratio', type=float, default=0.1)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--eval-batches', type=int, default=10)
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--log-file', default='logs/train.csv')
    p.add_argument('--max-seconds', type=float, default=0, help='Stop after this wall-clock time; 0 disables')
    p.add_argument('--benchmark-steps', type=int, default=0, help='Run N steps, report throughput, then exit')
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--num-threads', type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    args = p.parse_args()

    if args.batch_size < 1 or args.seq_len < 2 or args.seq_len > 512 or args.grad_accum < 1:
        raise ValueError('Require batch-size >= 1, seq-len 2..512, grad-accum >= 1')
    if args.lr <= 0 or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError('Invalid learning-rate settings')
    if args.eval_every < 1 or args.log_every < 1 or args.eval_batches < 1:
        raise ValueError('eval-every, log-every and eval-batches must be >= 1')
    if args.save_every < 0:
        raise ValueError('save-every must be >= 0 (0 disables periodic saves)')

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was selected but no CUDA device is available')
    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)

    train_data = load_tokens(args.train_bin)
    val_data = load_tokens(args.val_bin)
    tokenizer = load_tokenizer(args.tokenizer)
    info = json.loads(Path(args.train_bin).with_name('tokens.json').read_text(encoding='utf-8'))
    if tokenizer.get_vocab_size() > info['model_vocab_size']:
        raise RuntimeError('Tokenizer vocab exceeds model capacity; retrain model weights')

    config = Config()
    model = MiniGPT(config).to(device)
    n_params = parameter_count(model)
    assert n_params <= 10_000_000
    print(f'Device: {device} | Threads: {args.num_threads} | Parameters: {n_params:,}')
    print(f'Train tokens: {train_data.size:,} | Valid tokens: {val_data.size:,}')

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_step, tokens_seen, history = 0, 0, []
    if args.resume:
        checkpoint = torch.load(args.out, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optim.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['rng_state'].cpu())
        start_step = checkpoint['step']
        tokens_seen = checkpoint.get('tokens_seen', 0)
        history = checkpoint.get('history', [])
        print(f'Resumed from step {start_step} ({tokens_seen:,} tokens)')

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    if args.steps > 0:
        total_steps = args.steps
    elif args.token_budget > 0:
        total_steps = math.ceil(args.token_budget / tokens_per_step)
    else:
        raise ValueError('Set --steps > 0 or --token-budget > 0')
    total_steps = max(total_steps, start_step + 1)
    print(f'Target: {total_steps:,} steps | ~{total_steps * tokens_per_step:,} tokens | '
          f'batch {args.batch_size} x seq {args.seq_len} x accum {args.grad_accum}')

    batch_generator = torch.Generator().manual_seed(args.seed + 1)
    eval_generator = torch.Generator().manual_seed(args.seed + 2)
    log_path = Path(args.log_file)
    need_header = not args.benchmark_steps and (not log_path.exists() or start_step == 0)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open('a', encoding='utf-8', newline='')
    writer = csv.writer(log_file)
    if need_header:
        writer.writerow(['step', 'tokens_seen', 'lr', 'train_loss', 'val_loss'])
        log_file.flush()

    model.train()
    started = time.time()
    run_start_tokens = tokens_seen
    last_loss, last_val = float('nan'), float('nan')
    steps_done = 0
    for step in range(start_step + 1, total_steps + 1):
        lr = ramp_lr(step - 1, args.warmup, total_steps, args.lr, args.min_lr_ratio)
        for group in optim.param_groups:
            group['lr'] = lr
        optim.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = make_batch(train_data, args.seq_len, args.batch_size, batch_generator, device)
            _, loss = model(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            accum_loss += loss.item()
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        last_loss = accum_loss / args.grad_accum
        tokens_seen += tokens_per_step
        steps_done += 1

        if args.benchmark_steps:
            if steps_done >= args.benchmark_steps:
                break
            continue

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - started
            tps = (tokens_seen - run_start_tokens) / max(elapsed, 1e-6) if steps_done > 1 else 0
            print(f'step {step}/{total_steps} | tokens {tokens_seen:,} | lr {lr:.2e} | '
                  f'train {last_loss:.4f} | val {last_val:.4f} | {elapsed:.1f}s | {tps:,.0f} tok/s',
                  flush=True)

        if step % args.eval_every == 0:
            last_val = validate(model, val_data, args, eval_generator)
            writer.writerow([step, tokens_seen, f'{lr:.8f}', f'{last_loss:.6f}', f'{last_val:.6f}'])
            log_file.flush()
            print(f'  validation loss = {last_val:.4f}', flush=True)
            show_samples(model, tokenizer, device)
            history.append({'step': step, 'val_loss': last_val, 'tokens': tokens_seen})

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.out, model, optim, config, step, tokens_seen, last_val, history, n_params)
        if args.token_budget > 0 and tokens_seen >= args.token_budget:
            break
        if args.max_seconds > 0 and time.time() - started >= args.max_seconds:
            print('Time budget reached; stopping after checkpoint save.', flush=True)
            break

    if args.benchmark_steps:
        log_file.close()
        elapsed = time.time() - started
        print(f'BENCHMARK: {steps_done} steps in {elapsed:.1f}s = '
              f'{elapsed / steps_done:.3f}s/step, '
              f'{steps_done * tokens_per_step / elapsed:,.0f} tokens/s')
        return

    last_val = validate(model, val_data, args, eval_generator)
    writer.writerow([step, tokens_seen, f'{lr:.8f}', '', f'{last_val:.6f}'])
    log_file.flush()
    log_file.close()
    save_checkpoint(args.out, model, optim, config, step, tokens_seen, last_val, history, n_params)
    print(f'Final validation loss = {last_val:.4f}')
    print(f'Saved: {args.out} | steps={step} | tokens={tokens_seen:,}')
    print('To continue: python train_lm.py --resume --token-budget <larger than current>')


def save_checkpoint(path, model, optim, config, step, tokens_seen, val_loss, history, n_params) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'version': 2,
        'model': model.state_dict(),
        'config': vars(config),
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
