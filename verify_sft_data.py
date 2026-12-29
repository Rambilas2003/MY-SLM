"""Verify SFT token/label alignment and file sizes before training."""
import argparse
import json
import random

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--data-dir', default='data')
args = p.parse_args()
root = args.data_dir.rstrip('/\\')

info = json.load(open(f'{root}/sft_tokens.json', encoding='utf-8'))
seq = info['seq_len']
random.seed(0)

for split in ('train', 'valid'):
    n = info[split]['examples']
    tokens = np.memmap(f'{root}/sft_{split}.bin', dtype=np.uint16, mode='r')
    labels = np.memmap(f'{root}/sft_{split}_labels.bin', dtype=np.int16, mode='r')
    assert tokens.size == labels.size == n * seq, f'{split}: wrong file sizes'
    picks = random.sample(range(n), min(100, n)) + [0, 1, n - 1]
    bad = []
    for i in picks:
        ids = tokens[i * seq:(i + 1) * seq].tolist()
        labs = labels[i * seq:(i + 1) * seq].tolist()
        supervised = [j for j, x in enumerate(labs) if x != -100]
        if not supervised:
            bad.append(i)
            continue
        k, m = supervised[0], supervised[-1]
        if labs[k] != ids[k + 1] or labs[m] != 2:
            bad.append(i)
            continue
        if any(labs[j] != ids[j + 1] for j in supervised):
            bad.append(i)
    print(f'{split}: {n:,} examples, {tokens.size:,} tokens, '
          f'checked {len(picks)}, bad={len(bad)}')
    if bad:
        raise SystemExit(f'FAIL: {split} has misaligned labels at {bad[:5]}')

print('PASS: token/label files are correctly shifted and EOS-supervised.')
