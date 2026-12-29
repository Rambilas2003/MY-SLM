"""Retrain the BPE tokenizer on real text and encode it to memory-mappable token files."""
import argparse
import json
from array import array
from pathlib import Path

from tokenizer_utils import load_tokenizer, train_tokenizer

DTYPE = 'H'  # unsigned 16-bit: token IDs below 65536


def encode_corpus(text_path: Path, bin_path: Path, tokenizer, bos: int, eos: int,
                  flush_every: int = 1000) -> tuple[int, int]:
    stories = [s for s in text_path.read_text(encoding='utf-8').split('\n\n') if s.strip()]
    if not stories:
        raise RuntimeError(f'No stories found in {text_path}')

    buffer = array(DTYPE)
    token_count = 0
    with bin_path.open('wb') as out:
        for index, story in enumerate(stories, 1):
            ids = tokenizer.encode(story).ids
            if not ids:
                continue
            if max(ids) >= 65536:
                raise RuntimeError('Token ID exceeds uint16 range')
            buffer.append(bos)
            buffer.extend(ids)
            buffer.append(eos)
            token_count += len(ids) + 2
            if index % flush_every == 0:
                buffer.tofile(out)
                buffer = array(DTYPE)
        if buffer:
            buffer.tofile(out)
    return token_count, len(stories)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-text', default='data/train.txt')
    p.add_argument('--valid-text', default='data/valid.txt')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--out-dir', default='data')
    p.add_argument('--vocab-size', type=int, default=8192, help='Must match Config.vocab_size (8192)')
    args = p.parse_args()

    if args.vocab_size != 8192:
        raise ValueError('Config.vocab_size is 8192; use --vocab-size 8192 to stay compatible')

    print('Training BPE tokenizer on real stories...')
    tokenizer = train_tokenizer(args.train_text, args.tokenizer, args.vocab_size)
    actual = tokenizer.get_vocab_size()
    if actual > 8192:
        raise RuntimeError(f'Tokenizer vocab {actual} exceeds model capacity 8192')
    bos = tokenizer.token_to_id('[BOS]')
    eos = tokenizer.token_to_id('[EOS]')
    if bos is None or eos is None:
        raise RuntimeError('Special tokens [BOS]/[EOS] are missing from the tokenizer')
    print(f'Tokenizer: {actual:,} / 8192 entries | [BOS]={bos} [EOS]={eos}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'dtype': 'uint16',
        'vocab_size': actual,
        'model_vocab_size': 8192,
        'tokenizer': args.tokenizer,
        'bos_id': bos,
        'eos_id': eos,
        'stories_joined_by': '\\n\\n',
    }

    for name, text_file in (('train', args.train_text), ('valid', args.valid_text)):
        bin_path = out_dir / f'{name}.bin'
        count, stories = encode_corpus(Path(text_file), bin_path, tokenizer, bos, eos)
        expected_bytes = bin_path.stat().st_size
        if expected_bytes != count * 2:
            raise RuntimeError(f'{bin_path} has {expected_bytes} bytes, expected {count * 2}')
        summary[f'{name}_tokens'] = count
        summary[f'{name}_stories'] = stories
        print(f'{name}: {stories:,} stories, {count:,} tokens -> {bin_path}')

    (out_dir / 'tokens.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {out_dir / "tokens.json"}')

    # Round-trip check on the first validation story without special tokens.
    first = Path(args.valid_text).read_text(encoding='utf-8').split('\n\n')[0]
    ids = tokenizer.encode(first).ids
    back = tokenizer.decode(ids, skip_special_tokens=True)
    print('Round-trip sample (first 100 chars):', repr(back[:100]))
    if back.strip() != first.strip():
        print('WARNING: round-trip differs from source (ByteLevel normalization is expected in some cases)')


if __name__ == '__main__':
    main()
