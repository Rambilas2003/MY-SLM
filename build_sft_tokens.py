"""Encode instruction/response JSONL into fixed-window token + label files.

Every example occupies exactly one seq_len window: prompt tokens are labelled
-100 (ignored by the loss), response tokens (including [EOS]) are supervised.
"""
import argparse
import json
from array import array
from pathlib import Path

from tokenizer_utils import load_tokenizer
from sft_utils import build_prompt

IGNORE = -100


def encode_file(jsonl_path: Path, token_path: Path, label_path: Path, tokenizer,
                seq_len: int, bos: int, eos: int, pad: int) -> dict:
    tokens, labels = array('H'), array('h')
    prompt_tokens = response_tokens = skipped = 0
    with jsonl_path.open('r', encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = build_prompt(summary=row.get('summary', ''), words=row.get('words', ''),
                                  features=row.get('features', ''))
            prompt_ids = [bos] + tokenizer.encode(prompt).ids
            response_ids = tokenizer.encode(row['story']).ids + [eos]
            if len(prompt_ids) >= seq_len - 16:
                skipped += 1
                continue
            if len(prompt_ids) + len(response_ids) > seq_len:
                response_ids = response_ids[:seq_len - len(prompt_ids)]
                response_ids[-1] = eos
            padding = seq_len - len(prompt_ids) - len(response_ids)
            tokens.extend(prompt_ids + response_ids + [pad] * padding)
            # Causal LM: logits at position j predict token j+1. The last prompt
            # token predicts the first response token; the last response token
            # predicts [EOS]. Everything else is ignored.
            labels.extend([IGNORE] * (len(prompt_ids) - 1) + response_ids
                          + [IGNORE] * (padding + 1))
            prompt_tokens += len(prompt_ids)
            response_tokens += len(response_ids)

    token_path.write_bytes(tokens.tobytes())
    label_path.write_bytes(labels.tobytes())
    examples = len(tokens) // seq_len
    if len(labels) != len(tokens):
        raise RuntimeError('Token and label files have different lengths')
    return {
        'examples': examples,
        'seq_len': seq_len,
        'prompt_tokens': prompt_tokens,
        'response_tokens': response_tokens,
        'skipped_long_prompts': skipped,
        'token_bytes': token_path.stat().st_size,
        'label_bytes': label_path.stat().st_size,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-jsonl', default='data/sft_train.jsonl')
    p.add_argument('--valid-jsonl', default='data/sft_valid.jsonl')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--out-dir', default='data')
    p.add_argument('--seq-len', type=int, default=256)
    args = p.parse_args()
    if not 2 <= args.seq_len <= 512:
        raise ValueError('seq-len must be 2..512')

    tokenizer = load_tokenizer(args.tokenizer)
    bos, eos, pad = (tokenizer.token_to_id('[BOS]'), tokenizer.token_to_id('[EOS]'),
                     tokenizer.token_to_id('[PAD]'))
    if None in (bos, eos, pad):
        raise RuntimeError('Tokenizer is missing BOS/EOS/PAD')
    if tokenizer.get_vocab_size() > 8192:
        raise RuntimeError('Tokenizer vocab exceeds model capacity')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'seq_len': args.seq_len,
        'ignore_index': IGNORE,
        'tokenizer': args.tokenizer,
        'bos_id': bos,
        'eos_id': eos,
        'pad_id': pad,
        'vocab_size': tokenizer.get_vocab_size(),
    }
    for name, jsonl in (('train', args.train_jsonl), ('valid', args.valid_jsonl)):
        stats = encode_file(Path(jsonl), out_dir / f'sft_{name}.bin',
                            out_dir / f'sft_{name}_labels.bin', tokenizer,
                            args.seq_len, bos, eos, pad)
        summary[name] = stats
        print(f'{name}: {stats["examples"]:,} examples, '
              f'{stats["response_tokens"]:,} supervised response tokens '
              f'({stats["response_tokens"] / max(1, stats["examples"]):.0f}/example), '
              f'skipped {stats["skipped_long_prompts"]}')

    (out_dir / 'sft_tokens.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {out_dir / "sft_tokens.json"}')


if __name__ == '__main__':
    main()
