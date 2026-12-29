"""Evaluate prompt-driven story writing on diverse, unseen story requests."""
import argparse
import json
from pathlib import Path

import torch

from model import Config, MiniGPT
from sft_utils import build_free_prompt
from tokenizer_utils import load_tokenizer
from word_match import contains_word

CASES = [
    ('Write a story about a boy who slapped his boss.', ['boy', 'boss', 'mad']),
    ('Write a story about a brave cat in a big city.', ['cat', 'city', 'big']),
    ('Write a story about a girl who found a magic map.', ['girl', 'map', 'magic']),
    ('Write a story about a robot who wants to be a doctor.', ['robot', 'doctor']),
    ('Write a story about a detective and a missing dog.', ['dog', 'look']),
    ('Write a story about a king who was afraid of the dark.', ['king', 'dark']),
    ('Write a story about a boy at a new school.', ['boy', 'school']),
    ('Write a story about a woman who built a spaceship.', ['woman', 'ship']),
    ('Write a story about a pirate and a hidden treasure.', ['pirate', 'box']),
    ('Write a story about a farmer and a rainy day.', ['rain', 'day']),
    ('Write a story about a birthday party with too much cake.', ['cake', 'party']),
    ('Write a story about a lost letter and a kind man.', ['letter', 'man']),
    ('Write a story about a dragon who liked to read books.', ['dragon', 'book']),
    ('Write a story about a boy who was scared of the dark.', ['boy', 'dark']),
    ('Write a story about a team winning a big game.', ['game', 'ball']),
    ('Write a story about a girl who saved a bird.', ['girl', 'bird']),
    ('Write a story about a midnight snack in the kitchen.', ['kitchen', 'cat']),
    ('Write a story about a flower that talked to the sun.', ['flower', 'sun']),
    ('Write a story about a boy and his father fixing a bike.', ['boy', 'bike']),
    ('Write a story about a queen who lost her crown.', ['queen', 'hat']),
    ('Write a story about a sleepy bear who wants honey.', ['bear', 'honey']),
    ('Write a story about a girl who learns to swim in a lake.', ['girl', 'lake']),
    ('Write a story about an old man who repairs clocks.', ['man', 'clock']),
    ('Write a story about a friendly giant who lives in the hills.', ['giant', 'hills']),
    ('Write a story about a family who moves to a new city.', ['family', 'city']),
    ('Write a story about a puppy who loses its ball.', ['puppy', 'ball']),
    ('Write a story about a girl who wants to become a pilot.', ['girl', 'plane']),
    ('Write a story about a shark who is afraid of the sea.', ['shark', 'sea']),
    ('Write a story about a teacher who tells a surprising lesson.', ['teacher', 'lesson']),
    ('Write a story about two brothers who build a treehouse.', ['brother', 'tree']),
    ('Write a story about a mouse who finds a cheese castle.', ['mouse', 'castle']),
    ('Write a story about a farmer who finds a golden egg.', ['farmer', 'egg']),
    ('Write a story about a boy who builds a rocket.', ['boy', 'rocket']),
    ('Write a story about a snail who wants to win a race.', ['snail', 'race']),
    ('Write a story about a princess who runs away from the palace.', ['princess', 'palace']),
    ('Write a story about a lonely robot in a factory.', ['robot', 'factory']),
    ('Write a story about a cookie that wants to fly.', ['cookie', 'fly']),
    ('Write a story about a doctor who helps a sick bird.', ['doctor', 'bird']),
    ('Write a story about a girl who sings at the school show.', ['girl', 'school']),
]


def repeated_ngram(ids, n=3):
    counts = {}
    for i in range(len(ids) - n + 1):
        key = tuple(ids[i:i + n])
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) if counts else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/general_story.pt')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--new-tokens', type=int, default=200)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--out', default='logs/general_story_eval.json')
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = MiniGPT(Config(**checkpoint['config'])).to(args.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    tokenizer = load_tokenizer(args.tokenizer)
    eos, bos = tokenizer.token_to_id('[EOS]'), tokenizer.token_to_id('[BOS]')

    results = []
    for index, (instruction, keywords) in enumerate(CASES):
        torch.manual_seed(2000 + index)
        prompt = build_free_prompt(instruction)
        ids = [bos] + tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=args.device)
        out = model.generate(x, max_new_tokens=args.new_tokens,
                             temperature=args.temperature, top_k=args.top_k)[0].tolist()
        new_ids = out[len(ids):]
        stopped = eos in new_ids
        if stopped:
            new_ids = new_ids[:new_ids.index(eos)]
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        hits = sum(contains_word(text, w) for w in keywords)
        checks = {
            'nonempty': len(text) >= 20,
            'no_echo': '### Instruction' not in text and '### Response' not in text,
            'no_repetition': repeated_ngram(new_ids) <= 4,
            'eos_stop': stopped,
            'topic': hits / len(keywords) >= 0.5,
        }
        results.append({'case': index + 1, 'instruction': instruction, 'keywords': keywords,
                        'hits': hits, 'checks': checks, 'pass': all(checks.values()),
                        'output': text})

    print(f'Checkpoint: {args.checkpoint} | step {checkpoint.get("step", 0)} | '
          f'val_loss={checkpoint.get("val_loss", float("nan")):.4f}')
    for row in results:
        c = row['checks']
        print(f"{row['case']:>2} pass={str(row['pass']):>5} topic={row['hits']}/{len(row['keywords'])} "
              f"eos={str(c['eos_stop']):>5} rep={str(c['no_repetition']):>5}  {row['instruction'][:50]}")
    for name in ('nonempty', 'no_echo', 'no_repetition', 'eos_stop', 'topic'):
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
                    ('nonempty', 'no_echo', 'no_repetition', 'eos_stop', 'topic')},
        'overall': overall, 'total': len(results), 'cases': results,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Report: {out_path}')


if __name__ == '__main__':
    main()
