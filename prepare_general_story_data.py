"""Extract diverse story-writing instructions from Stanford Alpaca.

License: CC BY-NC 4.0 (non-commercial use only). Provenance is recorded in
data/GENERAL_STORY_DATA.md. Only creative-story instructions are kept.
"""
import argparse
import datetime as dt
import json
import re
import urllib.request
from pathlib import Path

URL = 'https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json'
KEYWORD_RE = re.compile(r'\b(story|stories|tale|narrative|fiction|fantasy|sci-fi|science fiction|fairy|fable|myth|legend|adventure)\b|once upon a time', re.I)
BAD_RE = re.compile(r'\b(summarize|summarise|translate|classify|extract|timeline|history of|grammar|poem|essay|letter)\b|(?:two|three|multi|one)-story', re.I)


def is_story(instruction: str, output: str, min_chars: int = 120, max_chars: int = 3000) -> bool:
    if not KEYWORD_RE.search(instruction):
        return False
    if BAD_RE.search(instruction):
        return False
    return min_chars <= len(output.strip()) <= max_chars


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--raw-file', default='data/raw/alpaca_data.json')
    p.add_argument('--out', default='data/general_story.jsonl')
    p.add_argument('--min-chars', type=int, default=120)
    p.add_argument('--max-chars', type=int, default=3000)
    args = p.parse_args()

    raw = Path(args.raw_file)
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        print('Downloading Alpaca dataset...')
        req = urllib.request.Request(URL, headers={'User-Agent': 'MiniLLM-10M-Phase7'})
        with urllib.request.urlopen(req, timeout=120) as response, raw.open('wb') as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        print(f'Downloaded {raw.stat().st_size:,} bytes')

    rows = json.loads(raw.read_text(encoding='utf-8'))
    examples = []
    seen = set()
    seen_responses = set()
    for row in rows:
        instruction = row.get('instruction', '').strip()
        output = row.get('output', '').strip()
        # Skip instructions that depend on an input field we do not provide at inference.
        if row.get('input', '').strip():
            continue
        # Alpaca story answers sometimes append a Summary/Moral block; remove it.
        output = re.split(r'\n\s*(?:Summary|Moral|The moral)\s*:', output, maxsplit=1)[0].strip()
        if not is_story(instruction, output, args.min_chars, args.max_chars):
            continue
        key = re.sub(r'\W+', ' ', instruction.lower()).strip()
        if key in seen:
            continue
        # Dedupe near-identical responses so repeated targets don't dominate training.
        response_key = re.sub(r'\W+', ' ', output.lower())[:120]
        if response_key in seen_responses:
            continue
        seen_responses.add(response_key)
        seen.add(key)
        examples.append({'instruction': instruction, 'response': output})

    if len(examples) < 200:
        raise RuntimeError(f'Only {len(examples)} story examples found')

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8', newline='\n') as out:
        for example in examples:
            out.write(json.dumps(example, ensure_ascii=False) + '\n')

    (out_path.parent / 'GENERAL_STORY_DATA.md').write_text(
        '# General story data provenance\n\n'
        f'- Generated: {dt.datetime.now().isoformat(timespec="seconds")}\n'
        f'- Source: {URL}\n'
        '- Dataset: Stanford Alpaca, license **CC BY-NC 4.0** (non-commercial use only)\n'
        '- Filter: instruction mentions story/tale/narrative/fiction/fantasy/sci-fi/fairy/fable/'
        'myth/legend/adventure/once-upon-a-time, no summarise/translate/classify tasks, '
        f'response {args.min_chars}–{args.max_chars} characters, unique instructions, '
        'unique response prefixes\n'
        f'- Kept: {len(examples):,} examples -> {out_path}\n'
        '- Use: mixed with TinyStoriesInstruct data for broad prompt-driven story writing.\n',
        encoding='utf-8')
    print(f'Kept {len(examples):,} story instructions -> {out_path}')
    for example in examples[:5]:
        print('  ', example['instruction'][:110])


if __name__ == '__main__':
    main()
