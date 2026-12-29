"""Build mixed prompt-driven story data: Alpaca free-form + TinyStories structured."""
import argparse
import json
import random
from array import array
from pathlib import Path

from sft_utils import build_free_prompt, build_prompt
from tokenizer_utils import load_tokenizer

IGNORE = -100


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def encode_examples(examples: list[tuple[str, str]], tokenizer, seq_len: int,
                    bos: int, eos: int, pad: int) -> tuple[array, array, int]:
    tokens, labels = array('H'), array('h')
    supervised = 0
    for prompt, response in examples:
        prompt_ids = [bos] + tokenizer.encode(prompt).ids
        response_ids = tokenizer.encode(response).ids + [eos]
        if len(prompt_ids) >= seq_len - 16:
            continue
        if len(prompt_ids) + len(response_ids) > seq_len:
            response_ids = response_ids[:seq_len - len(prompt_ids)]
            response_ids[-1] = eos
        padding = seq_len - len(prompt_ids) - len(response_ids)
        tokens.extend(prompt_ids + response_ids + [pad] * padding)
        labels.extend([IGNORE] * (len(prompt_ids) - 1) + response_ids
                      + [IGNORE] * (padding + 1))
        supervised += len(response_ids)
    return tokens, labels, supervised


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--general', default='data/general_story.jsonl')
    p.add_argument('--structured', default='data/sft_train.jsonl')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--out-dir', default='data/general')
    p.add_argument('--seq-len', type=int, default=256)
    p.add_argument('--general-repeat', type=int, default=20)
    p.add_argument('--structured-count', type=int, default=60000)
    p.add_argument('--valid-count', type=int, default=100)
    p.add_argument('--seed', type=int, default=909)
    args = p.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    bos, eos, pad = (tokenizer.token_to_id('[BOS]'), tokenizer.token_to_id('[EOS]'),
                     tokenizer.token_to_id('[PAD]'))
    if None in (bos, eos, pad):
        raise RuntimeError('Tokenizer is missing BOS/EOS/PAD')
    if tokenizer.get_vocab_size() > 8192:
        raise RuntimeError('Tokenizer vocab exceeds model capacity')

    rng = random.Random(args.seed)
    general = read_jsonl(Path(args.general))
    rng.shuffle(general)
    if len(general) <= args.valid_count:
        raise RuntimeError('Not enough general story examples for a validation split')
    valid_rows = general[:args.valid_count]
    train_general = general[args.valid_count:]

    structured = read_jsonl(Path(args.structured))
    rng.shuffle(structured)
    structured = structured[:args.structured_count]

    train_examples = []
    for _ in range(args.general_repeat):
        for row in train_general:
            train_examples.append((build_free_prompt(row['instruction']), row['response']))
    for row in structured:
        prompt = build_prompt(summary=row.get('summary', ''), words=row.get('words', ''),
                              features=row.get('features', ''))
        train_examples.append((prompt, row['story']))
    rng.shuffle(train_examples)

    valid_examples = [(build_free_prompt(row['instruction']), row['response'])
                      for row in valid_rows]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'seq_len': args.seq_len,
        'ignore_index': IGNORE,
        'tokenizer': args.tokenizer,
        'bos_id': bos, 'eos_id': eos, 'pad_id': pad,
        'vocab_size': tokenizer.get_vocab_size(),
        'mixture': {
            'general_unique': len(train_general),
            'general_repeat': args.general_repeat,
            'structured_examples': len(structured),
        },
    }
    for name, examples in (('train', train_examples), ('valid', valid_examples)):
        tokens, labels, supervised = encode_examples(examples, tokenizer, args.seq_len, bos, eos, pad)
        token_path = out_dir / f'sft_{name}.bin'
        label_path = out_dir / f'sft_{name}_labels.bin'
        token_path.write_bytes(tokens.tobytes())
        label_path.write_bytes(labels.tobytes())
        count = len(tokens) // args.seq_len
        if len(labels) != len(tokens):
            raise RuntimeError('Token/label length mismatch')
        summary[name] = {'examples': count, 'response_tokens': supervised,
                         'token_bytes': token_path.stat().st_size,
                         'label_bytes': label_path.stat().st_size}
        print(f'{name}: {count:,} windows, {supervised:,} supervised response tokens')

    (out_dir / 'sft_valid.jsonl').write_text(
        '\n'.join(json.dumps({'instruction': row['instruction'], 'response': row['response']},
                             ensure_ascii=False) for row in valid_rows) + '\n',
        encoding='utf-8')
    (out_dir / 'sft_tokens.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {out_dir / "sft_tokens.json"} and {out_dir / "sft_valid.jsonl"}')


if __name__ == '__main__':
    main()
