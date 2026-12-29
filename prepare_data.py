"""Download a CPU-sized slice of TinyStories and write clean train/validation text.

Provenance: roneneldan/TinyStories (license: CDLA-Sharing-1.0), stories separated
by the literal <|endoftext|> marker in the raw files. This script removes that
marker so the BPE tokenizer never learns it as a token.
"""
import argparse
import datetime as dt
import shutil
import urllib.request
from pathlib import Path

BASE_URL = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/'
TRAIN_URL = BASE_URL + 'TinyStories-train.txt'
VALID_URL = BASE_URL + 'TinyStories-valid.txt'
MARKER = '<|endoftext|>'
CHUNK = 1024 * 1024


def range_download(url: str, path: Path, total_bytes: int) -> None:
    """Fetch only the first total_bytes of a large remote file using HTTP Range."""
    with path.open('wb') as out:
        start = 0
        while start < total_bytes:
            end = min(start + CHUNK, total_bytes) - 1
            req = urllib.request.Request(
                url,
                headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'MiniLLM-10M-Phase2'},
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError(f'Server ignored Range request for {url} (status {response.status})')
                block = response.read()
            if not block:
                raise RuntimeError(f'Empty response at byte {start} from {url}')
            out.write(block)
            start += len(block)
            print(f'  downloaded {start:,} / {total_bytes:,} bytes', flush=True)


def full_download(url: str, path: Path) -> int:
    req = urllib.request.Request(url, headers={'User-Agent': 'MiniLLM-10M-Phase2'})
    with urllib.request.urlopen(req, timeout=60) as response, path.open('wb') as out:
        shutil.copyfileobj(response, out, length=CHUNK)
    return path.stat().st_size


def clean_stories(raw: str, min_chars: int = 80, max_chars: int = 20000) -> list[str]:
    parts = raw.split(MARKER)
    stories = []
    for part in parts[:-1]:  # the final part is a truncated story from the byte slice
        story = part.strip()
        if min_chars <= len(story) <= max_chars:
            stories.append(story)
    return stories


def write_stories(stories: list[str], path: Path) -> int:
    with path.open('w', encoding='utf-8', newline='\n') as out:
        out.write('\n\n'.join(stories))
        out.write('\n')
    return path.stat().st_size


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train-bytes', type=int, default=64 * 1024 * 1024,
                   help='Bytes to fetch from the front of TinyStories-train.txt (default: 64 MiB)')
    p.add_argument('--raw-dir', default='data/raw')
    p.add_argument('--out-dir', default='data')
    args = p.parse_args()
    if args.train_bytes < 1024 * 1024:
        raise ValueError('--train-bytes must be at least 1 MiB')

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Fetching TinyStories training slice...')
    raw_train = raw_dir / 'tiny_stories_train_slice.txt'
    range_download(TRAIN_URL, raw_train, args.train_bytes)

    print('Fetching TinyStories validation set (complete file)...')
    raw_valid = raw_dir / 'tiny_stories_valid.txt'
    valid_bytes = full_download(VALID_URL, raw_valid)
    print(f'  downloaded {valid_bytes:,} bytes')

    train_stories = clean_stories(raw_train.read_text(encoding='utf-8', errors='ignore'))
    valid_stories = clean_stories(raw_valid.read_text(encoding='utf-8', errors='ignore'))
    if len(train_stories) < 100 or len(valid_stories) < 100:
        raise RuntimeError('Unexpectedly few stories; check the downloaded files')

    train_text = out_dir / 'train.txt'
    valid_text = out_dir / 'valid.txt'
    train_size = write_stories(train_stories, train_text)
    valid_size = write_stories(valid_stories, valid_text)

    provenance = out_dir / 'DATASET.md'
    provenance.write_text(
        '# Training data provenance\n\n'
        f'- Generated: {dt.datetime.now().isoformat(timespec="seconds")}\n'
        f'- Source: {TRAIN_URL}\n'
        f'- Source: {VALID_URL}\n'
        '- Dataset license: CDLA-Sharing-1.0 (roneneldan/TinyStories)\n'
        f'- Training slice: first {args.train_bytes:,} bytes of the training file (HTTP Range)\n'
        '- Cleaning: dropped the <|endoftext|> story marker and the truncated final story; '
        'stories are joined by a blank line and are disjoint between train and valid.\n'
        f'- Train: {len(train_stories):,} stories, {train_size:,} bytes -> {train_text}\n'
        f'- Valid: {len(valid_stories):,} stories, {valid_size:,} bytes -> {valid_text}\n',
        encoding='utf-8',
    )
    print(f'Train: {len(train_stories):,} stories, {train_size:,} bytes -> {train_text}')
    print(f'Valid: {len(valid_stories):,} stories, {valid_size:,} bytes -> {valid_text}')
    print(f'Provenance: {provenance}')


if __name__ == '__main__':
    main()
