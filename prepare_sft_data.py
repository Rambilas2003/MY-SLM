"""Fetch a CPU-sized slice of the official TinyStoriesInstruct dataset.

Raw examples are: metadata lines (Summary/Words/Features), a `Story:` line,
then the story, with `<|endoftext|>` between examples. We convert them to
JSONL instruction/response records with the same license as Phase 2 data.
"""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

from prepare_data import full_download, range_download

BASE_URL = 'https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/'
TRAIN_URL = BASE_URL + 'TinyStories-Instruct-train.txt'
VALID_URL = BASE_URL + 'TinyStories-Instruct-valid.txt'
MARKER = '<|endoftext|>'
METADATA_RE = re.compile(r'\n\s*(?:Summary|Moral|The moral|Features|Words|Random sentence)\s*:', re.I)


def strip_trailing_metadata(story: str) -> str:
    return METADATA_RE.split(story, maxsplit=1)[0].strip()


def parse_examples(raw: str, min_story_chars: int = 80) -> list[dict]:
    examples = []
    for chunk in raw.split(MARKER)[:-1]:  # drop the truncated final example
        lines = chunk.strip().split('\n')
        meta, story_start = {}, None
        for index, line in enumerate(lines):
            if line.startswith('Story:'):
                story_start = index + 1
                break
            if ':' in line:
                key, value = line.split(':', 1)
                meta[key.strip()] = value.strip()
        if story_start is None:
            continue
        story = strip_trailing_metadata('\n'.join(lines[story_start:]).strip())
        if len(story) < min_story_chars:
            continue
        if not any(meta.get(k) for k in ('Summary', 'Words', 'Features')):
            continue
        examples.append({
            'summary': meta.get('Summary', ''),
            'words': meta.get('Words', ''),
            'features': meta.get('Features', ''),
            'story': story,
        })
    return examples


def write_jsonl(examples: list[dict], path: Path) -> int:
    with path.open('w', encoding='utf-8', newline='\n') as out:
        for example in examples:
            out.write(json.dumps(example, ensure_ascii=False) + '\n')
    return path.stat().st_size


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-bytes', type=int, default=32 * 1024 * 1024)
    p.add_argument('--raw-dir', default='data/raw_sft')
    p.add_argument('--out-dir', default='data')
    p.add_argument('--skip-download', action='store_true',
                   help='Rebuild from raw files already in --raw-dir instead of downloading')
    args = p.parse_args()
    if args.train_bytes < 1024 * 1024:
        raise ValueError('--train-bytes must be at least 1 MiB')

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_train = raw_dir / 'instruct_train_slice.txt'
    raw_valid = raw_dir / 'instruct_valid.txt'

    if args.skip_download:
        print(f'Using existing raw files in {raw_dir}')
    else:
        print('Fetching TinyStoriesInstruct training slice...')
        range_download(TRAIN_URL, raw_train, args.train_bytes)

        print('Fetching TinyStoriesInstruct validation set (complete file)...')
        valid_bytes = full_download(VALID_URL, raw_valid)
        print(f'  downloaded {valid_bytes:,} bytes')

    train_examples = parse_examples(raw_train.read_text(encoding='utf-8', errors='ignore'))
    valid_examples = parse_examples(raw_valid.read_text(encoding='utf-8', errors='ignore'))
    if len(train_examples) < 100 or len(valid_examples) < 100:
        raise RuntimeError('Unexpectedly few SFT examples; check the downloaded files')

    train_path = out_dir / 'sft_train.jsonl'
    valid_path = out_dir / 'sft_valid.jsonl'
    train_size = write_jsonl(train_examples, train_path)
    valid_size = write_jsonl(valid_examples, valid_path)

    (out_dir / 'SFT_DATASET.md').write_text(
        '# SFT data provenance\n\n'
        f'- Generated: {dt.datetime.now().isoformat(timespec="seconds")}\n'
        f'- Source: {TRAIN_URL}\n'
        f'- Source: {VALID_URL}\n'
        '- Dataset license: CDLA-Sharing-1.0 (roneneldan/TinyStoriesInstruct)\n'
        f'- Training slice: first {args.train_bytes:,} bytes (HTTP Range)\n'
        '- Cleaning: split on <|endoftext|>, dropped the truncated final example, '
        'parsed Summary/Words/Features into instruction fields and Story into the response.\n'
        f'- Train: {len(train_examples):,} examples, {train_size:,} bytes -> {train_path}\n'
        f'- Valid: {len(valid_examples):,} examples, {valid_size:,} bytes -> {valid_path}\n',
        encoding='utf-8',
    )
    print(f'Train: {len(train_examples):,} instruction examples -> {train_path}')
    print(f'Valid: {len(valid_examples):,} instruction examples -> {valid_path}')
    print(f'Example instruction fields: {train_examples[0]}')


if __name__ == '__main__':
    main()
