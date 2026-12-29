"""Held-out instruction-following evaluation for the SFT checkpoint.

Uses prompts NOT present in the training slice. Reports per-case pass/fail for
output quality, prompt echo, repetition, EOS termination and required words.
"""
import argparse
import json
from pathlib import Path

import torch

from model import Config, MiniGPT
from sft_utils import build_prompt
from tokenizer_utils import load_tokenizer
from word_match import contains_word

# Hand-written prompts, disjoint from the TinyStoriesInstruct training slice.
CASES = [
    {'instruction': 'Write a short story about a dog who finds a bone.',
     'words': 'bone, dog, park', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a girl who plants a seed.',
     'words': 'seed, sun, happy', 'features': ''},
    {'instruction': 'Tell me a story about a boy lost in the woods.',
     'words': 'woods, dark, brave', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a cat on a rainy day.',
     'words': 'rain, window, sleepy', 'features': ''},
    {'instruction': 'Write a short story about two friends sharing lunch.',
     'words': 'lunch, bread, smile', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a bird learning to fly.',
     'words': 'sky, wing, high', 'features': ''},
    {'instruction': 'Write a story about a little robot saying hello.',
     'words': 'robot, hello, beep', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a snowman who comes alive.',
     'words': 'snow, cold, laugh', 'features': ''},
    {'instruction': 'Write a story about a magic key and a small door.',
     'words': 'key, door, secret', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a picnic in the garden.',
     'words': 'picnic, flower, basket', 'features': ''},
    {'instruction': 'Write a story about a fish who wants to explore.',
     'words': 'ocean, fish, curious', 'features': ''},
    {'instruction': 'Write a story about a birthday surprise.',
     'words': 'cake, party, surprise', 'features': 'Dialogue'},
    {'instruction': 'Write a short story about a helpful ant.',
     'words': 'ant, leaf, help', 'features': ''},
    {'instruction': 'Write a story about a train going to the sea.',
     'words': 'train, sea, ticket', 'features': ''},
    {'instruction': 'Write a story about a girl and her telescope.',
     'words': 'star, night, dream', 'features': ''},
    {'instruction': 'Write a story about a lost teddy bear.',
     'words': 'teddy, bed, found', 'features': 'Dialogue'},
    {'instruction': 'Write a short story about a baker in the morning.',
     'words': 'bread, oven, morning', 'features': ''},
    {'instruction': 'Write a story about a frog at the pond.',
     'words': 'pond, green, jump', 'features': ''},
    {'instruction': 'Write a story about a kite in the wind.',
     'words': 'kite, wind, string', 'features': ''},
    {'instruction': 'Write a story about a library at night.',
     'words': 'book, quiet, lamp', 'features': ''},
    {'instruction': 'Write a story about a family trip to the beach.',
     'summary': 'A family goes to the beach and builds a sandcastle together.',
     'words': 'sand, wave, family', 'features': ''},
    {'instruction': 'Write a story about a shy dragon.',
     'summary': 'A little dragon is afraid of other animals but makes one friend.',
     'words': 'dragon, shy, friend', 'features': 'Dialogue'},
    {'instruction': 'Write a story about a flower growing in a pot.',
     'summary': 'A seed in a pot grows slowly until it blooms in the sun.',
     'words': 'pot, grow, bloom', 'features': ''},
    {'instruction': 'Write a story about a midnight snack.',
     'summary': 'A boy wakes up hungry and finds a friendly cat in the kitchen.',
     'words': 'midnight, cat, kitchen', 'features': 'Dialogue'},
]


def repeated_ngram(ids: list[int], n: int = 3) -> int:
    counts = {}
    for i in range(len(ids) - n + 1):
        key = tuple(ids[i:i + n])
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) if counts else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/sft.pt')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--new-tokens', type=int, default=200)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--out', default='logs/sft_eval.json')
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = MiniGPT(Config(**checkpoint['config'])).to(args.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    tokenizer = load_tokenizer(args.tokenizer)
    eos = tokenizer.token_to_id('[EOS]')
    bos = tokenizer.token_to_id('[BOS]')

    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(1000 + index)
        prompt = build_prompt(instruction=case['instruction'], summary=case.get('summary', ''),
                              words=case.get('words', ''), features=case.get('features', ''))
        ids = [bos] + tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=args.device)
        out = model.generate(x, max_new_tokens=args.new_tokens,
                             temperature=args.temperature, top_k=args.top_k)[0].tolist()
        new_ids = out[len(ids):]
        stopped = eos in new_ids
        if stopped:
            new_ids = new_ids[:new_ids.index(eos)]
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        required = [w.strip().lower() for w in case.get('words', '').split(',') if w.strip()]
        checks = {
            'nonempty': len(text) >= 20,
            'no_echo': '### Instruction' not in text and '### Response' not in text,
            'no_repetition': repeated_ngram(new_ids) <= 4,
            'eos_stop': stopped,
            'words': all(contains_word(text, w) for w in required) if required else True,
        }
        ok = all(checks.values())
        results.append({'case': index + 1, 'instruction': case['instruction'],
                        'checks': checks, 'pass': ok, 'output': text})

    print(f"Checkpoint: {args.checkpoint} | step {checkpoint.get('step')} | "
          f"val_loss={checkpoint.get('val_loss', float('nan')):.4f}")
    print(f"{'#':>2}  {'pass':>5}  {'len':>4}  {'eos':>4}  {'words':>5}  instruction")
    for row in results:
        c = row['checks']
        print(f"{row['case']:>2}  {str(row['pass']):>5}  {len(row['output']):>4}  "
              f"{str(c['eos_stop']):>4}  {str(c['words']):>5}  {row['instruction'][:52]}")

    for name in ('nonempty', 'no_echo', 'no_repetition', 'eos_stop', 'words'):
        count = sum(r['checks'][name] for r in results)
        print(f'{name:>14}: {count}/{len(results)}')
    overall = sum(r['pass'] for r in results)
    print(f'{"OVERALL":>14}: {overall}/{len(results)} = {overall / len(results):.0%}')

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        'checkpoint': args.checkpoint,
        'step': checkpoint.get('step'),
        'val_loss': checkpoint.get('val_loss'),
        'summary': {name: sum(r['checks'][name] for r in results) for name in
                    ('nonempty', 'no_echo', 'no_repetition', 'eos_stop', 'words')},
        'overall': overall,
        'total': len(results),
        'cases': results,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Report: {out_path}')


if __name__ == '__main__':
    main()
