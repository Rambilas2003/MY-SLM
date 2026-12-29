"""Build DPO preference pairs from TinyStoriesInstruct instruction examples.

chosen   = the real story, which satisfies the requested Words field
rejected = a story from a different prompt containing NONE of those words
Both responses share the identical prompt (same instruction fields).
"""
import argparse
import json
import random
from pathlib import Path

from build_sft_tokens import encode_file
from sft_utils import build_prompt
from tokenizer_utils import load_tokenizer
from word_match import contains_word


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def visible_story(row: dict, tokenizer, seq_len: int, bos: int) -> str:
    """Story text that actually fits in the 256-token window after the prompt."""
    prompt = build_prompt(summary=row.get('summary', ''), words=row.get('words', ''),
                          features=row.get('features', ''))
    prompt_len = len([bos] + tokenizer.encode(prompt).ids)
    room = seq_len - prompt_len
    if room < 16:
        return ''
    ids = tokenizer.encode(row['story']).ids[:room]
    return tokenizer.decode(ids, skip_special_tokens=True).lower()


def make_pairs(rows: list[dict], n_pairs: int, seed: int, tokenizer, seq_len: int, bos: int) -> list[dict]:
    rng = random.Random(seed)
    n = len(rows)
    order = list(range(n))
    rng.shuffle(order)
    pairs = []
    for index in order:
        if len(pairs) >= n_pairs:
            break
        row = rows[index]
        words = [w.strip().lower() for w in row.get('words', '').split(',') if w.strip()]
        if not words:
            continue
        story_text = visible_story(row, tokenizer, seq_len, bos)
        if not all(contains_word(story_text, w) for w in words):
            continue
        start = rng.randrange(n)
        rejected = None
        for offset in range(n):
            j = (start + offset) % n
            if j == index:
                continue
            candidate = rows[j]
            if not any(contains_word(candidate['story'], w) for w in words):
                rejected = candidate
                break
        if rejected is None:
            continue
        pairs.append({
            'summary': row.get('summary', ''),
            'words': row.get('words', ''),
            'features': row.get('features', ''),
            'chosen': row['story'],
            'rejected': rejected['story'],
            'required_words': words,
        })
    return pairs


def write_jsonl(pairs: list[dict], path: Path, response_key: str) -> None:
    with path.open('w', encoding='utf-8', newline='\n') as out:
        for pair in pairs:
            row = {k: pair[k] for k in ('summary', 'words', 'features')}
            row['story'] = pair[response_key]
            out.write(json.dumps(row, ensure_ascii=False) + '\n')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-jsonl', default='data/sft_train.jsonl')
    p.add_argument('--valid-jsonl', default='data/sft_valid.jsonl')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--out-dir', default='data')
    p.add_argument('--train-pairs', type=int, default=20000)
    p.add_argument('--valid-pairs', type=int, default=2000)
    p.add_argument('--seq-len', type=int, default=256)
    p.add_argument('--seed', type=int, default=777)
    args = p.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    bos, eos, pad = (tokenizer.token_to_id('[BOS]'), tokenizer.token_to_id('[EOS]'),
                     tokenizer.token_to_id('[PAD]'))
    if None in (bos, eos, pad):
        raise RuntimeError('Tokenizer is missing BOS/EOS/PAD')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'seq_len': args.seq_len,
        'tokenizer': args.tokenizer,
        'bos_id': bos, 'eos_id': eos, 'pad_id': pad,
        'vocab_size': tokenizer.get_vocab_size(),
        'pair_rule': 'chosen satisfies all Words; rejected contains none of them; identical prompt',
    }

    for name, jsonl, count in (('train', args.train_jsonl, args.train_pairs),
                               ('valid', args.valid_jsonl, args.valid_pairs)):
        rows = load_rows(Path(jsonl))
        pairs = make_pairs(rows, count, args.seed + (0 if name == 'train' else 1),
                           tokenizer, args.seq_len, bos)
        if len(pairs) < 100:
            raise RuntimeError(f'Not enough DPO pairs for {name}')
        chosen_jsonl = out_dir / f'dpo_{name}_chosen.jsonl'
        rejected_jsonl = out_dir / f'dpo_{name}_rejected.jsonl'
        write_jsonl(pairs, chosen_jsonl, 'chosen')
        write_jsonl(pairs, rejected_jsonl, 'rejected')
        stats = {}
        for side in ('chosen', 'rejected'):
            stats[side] = encode_file(out_dir / f'dpo_{name}_{side}.jsonl',
                                      out_dir / f'dpo_{name}_{side}.bin',
                                      out_dir / f'dpo_{name}_{side}_labels.bin',
                                      tokenizer, args.seq_len, bos, eos, pad)
        if stats['chosen']['examples'] != stats['rejected']['examples']:
            raise RuntimeError('Chosen/rejected pair counts differ')
        (out_dir / f'dpo_{name}_pairs.json').write_text(
            json.dumps([{'required_words': pair['required_words']} for pair in pairs], indent=1) + '\n',
            encoding='utf-8')
        summary[name] = {'pairs': len(pairs), 'chosen': stats['chosen'], 'rejected': stats['rejected']}
        print(f'{name}: {len(pairs):,} pairs | '
              f'{stats["chosen"]["response_tokens"]:,} chosen + '
              f'{stats["rejected"]["response_tokens"]:,} rejected supervised tokens')

    (out_dir / 'dpo_tokens.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {out_dir / "dpo_tokens.json"}')


if __name__ == '__main__':
    main()
