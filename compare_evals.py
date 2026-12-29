"""Compare saved SFT evaluation reports, including partial word adherence."""
import json
import sys

from eval_sft import CASES
from word_match import contains_word


def hits(path: str) -> tuple[int, int, int]:
    data = json.load(open(path, encoding='utf-8'))
    total = found = full = 0
    for case, row in zip(CASES, data['cases']):
        words = [w.strip().lower() for w in case.get('words', '').split(',') if w.strip()]
        total += len(words)
        found += sum(contains_word(row['output'], w) for w in words)
        full += int(bool(words) and all(contains_word(row['output'], w) for w in words))
    return found, total, full


if __name__ == '__main__':
    for path in sys.argv[1:]:
        found, total, full = hits(path)
        print(f'{path}: words {found}/{total} ({found / total:.0%}), '
              f'fully-satisfied cases {full}/{len(CASES)}')
