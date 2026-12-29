"""Prompt-driven story chat using the general story model (free-form template)."""
import argparse

import torch

from model import Config, MiniGPT
from sft_utils import build_free_prompt
from tokenizer_utils import load_tokenizer


def respond(model, tokenizer, device, instruction, new_tokens, temperature, top_k, eos_id):
    prompt = build_free_prompt(instruction)
    ids = [tokenizer.token_to_id('[BOS]')] + tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=new_tokens, temperature=temperature, top_k=top_k)[0].tolist()
    out = out[len(ids):]
    if eos_id is not None and eos_id in out:
        out = out[:out.index(eos_id)]
    return tokenizer.decode(out, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/general_v2.pt')
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--prompt', default='', help='Single story request; omit for interactive mode')
    p.add_argument('--new-tokens', type=int, default=120)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = MiniGPT(Config(**checkpoint['config'])).to(args.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer(args.tokenizer)
    eos_id = tokenizer.token_to_id('[EOS]')
    print(f'[story model: step {checkpoint.get("step", 0)}, '
          f'{checkpoint.get("tokens_seen", 0):,} tokens, '
          f'val_loss={checkpoint.get("val_loss", float("nan")):.4f}]')

    if args.prompt:
        print(respond(model, tokenizer, args.device, args.prompt, args.new_tokens,
                      args.temperature, args.top_k, eos_id))
        return

    print('Interactive story chat. Type "quit" to exit.')
    while True:
        try:
            instruction = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if instruction.lower() in ('quit', 'exit'):
            break
        if instruction:
            print(respond(model, tokenizer, args.device, instruction, args.new_tokens,
                          args.temperature, args.top_k, eos_id))


if __name__ == '__main__':
    main()
