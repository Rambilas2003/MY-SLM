"""DPO preference tuning for StoryRAM-10M.

Policy starts from the SFT checkpoint; a frozen copy is the reference.
chosen = story satisfying the requested words, rejected = story from another
prompt containing none of them. Loss = -logsigmoid(beta * (policy margin -
reference margin)) + sft_weight * NLL(chosen).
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
from tokenizer_utils import load_tokenizer


def ramp_lr(step: int, warmup: int, total_steps: int, base_lr: float, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_side(prefix: str, info: dict, n_pairs: int):
    tokens = np.memmap(f'{prefix}.bin', dtype=np.uint16, mode='r')
    labels = np.memmap(f'{prefix}_labels.bin', dtype=np.int16, mode='r')
    seq = info['seq_len']
    if tokens.size != labels.size or tokens.size != n_pairs * seq:
        raise RuntimeError(f'Inconsistent DPO files for {prefix}')
    return tokens, labels


def batch_side(tokens, labels, indices, seq_len: int, device: str):
    xs, ys = [], []
    for i in indices.tolist():
        lo, hi = i * seq_len, (i + 1) * seq_len
        xs.append(torch.from_numpy(tokens[lo:hi].astype(np.int64)))
        ys.append(torch.from_numpy(labels[lo:hi].astype(np.int64)))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def sequence_logps(model, x, y):
    logits, _ = model(x)
    mask = y != -100
    gathered = torch.gather(logits, 2, y.clamp(min=0).unsqueeze(2)).squeeze(2)
    logsum = torch.logsumexp(logits, dim=2)
    token_logp = (gathered - logsum) * mask
    sum_logp = token_logp.sum(dim=-1)
    nll = -token_logp.sum() / mask.sum().clamp(min=1)
    return sum_logp, nll


@torch.no_grad()
def validate(policy, reference, data, info: dict, args, generator: torch.Generator):
    was_training = policy.training
    policy.eval()
    seq = info['seq_len']
    margins, accs, nlls = [], [], []
    for _ in range(args.eval_batches):
        idx = torch.randint(0, info['valid']['pairs'], (min(args.batch_size, 8),), generator=generator)
        cx, cy = batch_side(data['valid']['chosen'][0], data['valid']['chosen'][1], idx, seq, args.device)
        rx, ry = batch_side(data['valid']['rejected'][0], data['valid']['rejected'][1], idx, seq, args.device)
        pc, _ = sequence_logps(policy, cx, cy)
        pr, _ = sequence_logps(policy, rx, ry)
        rc, rc_nll = sequence_logps(reference, cx, cy)
        rr, _ = sequence_logps(reference, rx, ry)
        margin = args.beta * ((pc - pr) - (rc - rr))
        margins.append(margin.mean().item())
        accs.append((margin > 0).float().mean().item())
        nlls.append(rc_nll.item())
    if was_training:
        policy.train()
    return sum(margins) / len(margins), sum(accs) / len(accs), sum(nlls) / len(nlls)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='checkpoints/sft.pt')
    p.add_argument('--out', default='checkpoints/dpo.pt')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--sft-weight', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seq-len', type=int, default=256)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--min-lr-ratio', type=float, default=0.1)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--token-budget', type=int, default=1000000)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--eval-batches', type=int, default=8)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--log-file', default='logs/dpo.csv')
    p.add_argument('--max-seconds', type=float, default=1800)
    p.add_argument('--seed', type=int, default=555)
    p.add_argument('--num-threads', type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()

    if args.beta <= 0 or args.lr <= 0 or args.batch_size < 1 or args.sft_weight < 0:
        raise ValueError('Invalid beta, lr, batch size or sft-weight')
    if args.eval_every < 1 or args.eval_batches < 1 or args.log_every < 1:
        raise ValueError('Intervals must be >= 1')

    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)
    info = json.loads((Path(args.data_dir) / 'dpo_tokens.json').read_text(encoding='utf-8'))
    if info['seq_len'] != args.seq_len:
        raise ValueError(f'DPO data uses seq-len {info["seq_len"]}')

    data = {}
    for split in ('train', 'valid'):
        data[split] = {}
        for side in ('chosen', 'rejected'):
            prefix = str(Path(args.data_dir) / f'dpo_{split}_{side}')
            data[split][side] = load_side(prefix, info, info[split]['pairs'])

    source = torch.load(args.init, map_location=args.device, weights_only=True)
    config = Config(**source['config'])
    policy = MiniGPT(config).to(args.device)
    policy.load_state_dict(source['model'])
    reference = MiniGPT(config).to(args.device)
    reference.load_state_dict(source['model'])
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    n_params = parameter_count(policy)
    assert n_params <= 10_000_000
    print(f'Loaded {args.init} | Parameters: {n_params:,} | Device: {args.device}')
    print(f'Pairs: {info["train"]["pairs"]:,} train / {info["valid"]["pairs"]:,} valid | '
          f'beta={args.beta} sft_weight={args.sft_weight}')

    optim = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    start_step, tokens_seen, history = 0, 0, []
    if args.resume:
        checkpoint = torch.load(args.out, map_location=args.device, weights_only=True)
        policy.load_state_dict(checkpoint['model'])
        optim.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['rng_state'].cpu())
        start_step = checkpoint['step']
        tokens_seen = checkpoint.get('tokens_seen', 0)
        history = checkpoint.get('history', [])
        print(f'Resumed DPO from step {start_step} ({tokens_seen:,} tokens)')

    tokens_per_step = args.batch_size * args.seq_len * 2
    total_steps = args.steps if args.steps > 0 else math.ceil(args.token_budget / tokens_per_step)
    total_steps = max(total_steps, start_step + 1)
    print(f'Target: {total_steps:,} steps | ~{total_steps * tokens_per_step:,} pair tokens')

    batch_gen = torch.Generator().manual_seed(args.seed + 1)
    eval_gen = torch.Generator().manual_seed(args.seed + 2)
    log_path = Path(args.log_file)
    need_header = not log_path.exists() or start_step == 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open('a', encoding='utf-8', newline='')
    writer = csv.writer(log_file)
    if need_header:
        writer.writerow(['step', 'tokens_seen', 'lr', 'dpo_loss', 'val_margin', 'val_acc', 'val_nll'])
        log_file.flush()

    policy.train()
    started = time.time()
    run_start = tokens_seen
    last_loss, margin, accuracy, nll = float('nan'), float('nan'), float('nan'), float('nan')
    for step in range(start_step + 1, total_steps + 1):
        lr = ramp_lr(step - 1, args.warmup, total_steps, args.lr, args.min_lr_ratio)
        for group in optim.param_groups:
            group['lr'] = lr
        idx = torch.randint(0, info['train']['pairs'], (args.batch_size,), generator=batch_gen)
        cx, cy = batch_side(data['train']['chosen'][0], data['train']['chosen'][1], idx, args.seq_len, args.device)
        rx, ry = batch_side(data['train']['rejected'][0], data['train']['rejected'][1], idx, args.seq_len, args.device)

        optim.zero_grad(set_to_none=True)
        pc, chosen_nll = sequence_logps(policy, cx, cy)
        pr, _ = sequence_logps(policy, rx, ry)
        with torch.no_grad():
            rc, _ = sequence_logps(reference, cx, cy)
            rr, _ = sequence_logps(reference, rx, ry)
        pref_logits = args.beta * ((pc - pr) - (rc - rr))
        dpo_loss = -F.logsigmoid(pref_logits).mean() + args.sft_weight * chosen_nll
        if not torch.isfinite(dpo_loss):
            raise RuntimeError(f'Non-finite DPO loss at step {step}')
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optim.step()
        last_loss = dpo_loss.item()
        tokens_seen += tokens_per_step

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - started
            tps = (tokens_seen - run_start) / max(elapsed, 1e-6) if step > start_step + 1 else 0
            print(f'step {step}/{total_steps} | tokens {tokens_seen:,} | lr {lr:.2e} | '
                  f'dpo {last_loss:.4f} | val_acc {accuracy:.3f} | {elapsed:.1f}s | {tps:,.0f} tok/s',
                  flush=True)

        if step % args.eval_every == 0:
            margin, accuracy, nll = validate(policy, reference, data, info, args, eval_gen)
            writer.writerow([step, tokens_seen, f'{lr:.8f}', f'{last_loss:.6f}',
                             f'{margin:.6f}', f'{accuracy:.6f}', f'{nll:.6f}'])
            log_file.flush()
            print(f'  validation: margin={margin:.4f} acc={accuracy:.3f} chosen_nll={nll:.4f}', flush=True)
            history.append({'step': step, 'val_acc': accuracy, 'val_margin': margin,
                            'val_nll': nll, 'tokens': tokens_seen})
            save_checkpoint(args.out, policy, optim, vars(config), step, tokens_seen,
                            {'margin': margin, 'acc': accuracy, 'nll': nll}, history, n_params)

        if args.token_budget > 0 and tokens_seen >= args.token_budget:
            break
        if args.max_seconds > 0 and time.time() - started >= args.max_seconds:
            print('Time budget reached; stopping after checkpoint save.', flush=True)
            break

    margin, accuracy, nll = validate(policy, reference, data, info, args, eval_gen)
    writer.writerow([step, tokens_seen, f'{lr:.8f}', f'{last_loss:.6f}',
                     f'{margin:.6f}', f'{accuracy:.6f}', f'{nll:.6f}'])
    log_file.flush()
    log_file.close()
    save_checkpoint(args.out, policy, optim, vars(config), step, tokens_seen,
                    {'margin': margin, 'acc': accuracy, 'nll': nll}, history, n_params)
    print(f'Final validation: margin={margin:.4f} acc={accuracy:.3f} chosen_nll={nll:.4f}')
    print(f'Saved: {args.out} | steps={step} | tokens={tokens_seen:,}')


def save_checkpoint(path, policy, optim, config, step, tokens_seen, metrics, history, n_params) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'version': 4,
        'model': policy.state_dict(),
        'config': config,
        'optimizer': optim.state_dict(),
        'rng_state': torch.get_rng_state(),
        'step': step,
        'tokens_seen': tokens_seen,
        'val_metrics': metrics,
        'val_loss': metrics.get('nll', float('nan')),
        'history': history,
        'parameters': n_params,
    }, target)
    print(f'  checkpoint -> {target}', flush=True)


if __name__ == '__main__':
    main()
