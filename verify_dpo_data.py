"""Verify DPO pair construction and token/label alignment."""
import argparse
import json
import random

import numpy as np

from word_match import contains_word

p = argparse.ArgumentParser()
p.add_argument('--data-dir', default='data')
args = p.parse_args()
root = args.data_dir.rstrip('/\\')

info = json.load(open(f'{root}/dpo_tokens.json', encoding='utf-8'))
seq = info['seq_len']
random.seed(123)

for split in ('train', 'valid'):
    pairs = json.load(open(f'{root}/dpo_{split}_pairs.json', encoding='utf-8'))
    chosen_rows = [json.loads(l) for l in open(f'{root}/dpo_{split}_chosen.jsonl', encoding='utf-8')]
    rejected_rows = [json.loads(l) for l in open(f'{root}/dpo_{split}_rejected.jsonl', encoding='utf-8')]
    if not (len(pairs) == len(chosen_rows) == len(rejected_rows)):
        raise SystemExit(f'{split}: pair/row counts differ')

    chosen_wrong = rejected_wrong = 0
    for pair, chosen, rejected in zip(pairs, chosen_rows, rejected_rows):
        words = [w.lower() for w in pair['required_words']]
        if not all(contains_word(chosen['story'], w) for w in words):
            chosen_wrong += 1
        if any(contains_word(rejected['story'], w) for w in words):
            rejected_wrong += 1

    n = info[split]['chosen']['examples']
    for side in ('chosen', 'rejected'):
        tokens = np.memmap(f'{root}/dpo_{split}_{side}.bin', dtype=np.uint16, mode='r')
        labels = np.memmap(f'{root}/dpo_{split}_{side}_labels.bin', dtype=np.int16, mode='r')
        if tokens.size != labels.size or tokens.size != n * seq:
            raise SystemExit(f'{split}/{side}: wrong file sizes')
        bad = 0
        for i in random.sample(range(n), min(50, n)):
            ids = tokens[i * seq:(i + 1) * seq].tolist()
            labs = labels[i * seq:(i + 1) * seq].tolist()
            sup = [j for j, x in enumerate(labs) if x != -100]
            if not sup or labs[sup[0]] != ids[sup[0] + 1] or labs[sup[-1]] != 2:
                bad += 1
        if bad:
            raise SystemExit(f'{split}/{side}: {bad} misaligned samples')

    print(f'{split}: {n:,} pairs | chosen_wrong={chosen_wrong} rejected_wrong={rejected_wrong} | alignment OK')
    if chosen_wrong or rejected_wrong:
        raise SystemExit(f'FAIL: {split} has invalid preference pairs')

print('PASS: DPO pairs and tokens verified.')
