"""Generate text from a saved checkpoint (Phase 1 smoke or Phase 2 trained model)."""
import argparse
import torch

from model import MiniGPT, Config
from tokenizer_utils import load_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/lm.pt')
    p.add_argument('--prompt', default='Once upon a time, there was a little girl named Lily.')
    p.add_argument('--new-tokens', type=int, default=60)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--tokenizer', default='tokenizer_real.json')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-eos-stop', action='store_true')
    args = p.parse_args()
    if not 1 <= args.new_tokens <= 512:
        raise ValueError('new-tokens must be between 1 and 512')
    if args.temperature <= 0:
        raise ValueError('temperature must be positive')
    if args.top_k < 1:
        raise ValueError('top-k must be >= 1')

    # Checkpoints here are produced by this project; never load untrusted .pt files.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MiniGPT(Config(**checkpoint['config']))
    model.load_state_dict(checkpoint['model'])
    model.eval()
    torch.manual_seed(args.seed)

    tokenizer = load_tokenizer(args.tokenizer)
    ids = tokenizer.encode(args.prompt).ids
    bos = tokenizer.token_to_id('[BOS]')
    if not ids:
        ids = [bos if bos is not None else tokenizer.token_to_id('[UNK]')]
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        x,
        max_new_tokens=args.new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )[0].tolist()
    out = out[len(ids):]  # return only newly generated tokens, not the echoed prompt

    eos = tokenizer.token_to_id('[EOS]')
    if eos is not None and not args.no_eos_stop and eos in out:
        out = out[:out.index(eos)]

    if 'step' in checkpoint:
        print(f"[checkpoint: step {checkpoint['step']}, "
              f"{checkpoint.get('tokens_seen', 0):,} tokens, "
              f"val_loss={checkpoint.get('val_loss', float('nan')):.4f}]")
    print(tokenizer.decode(out, skip_special_tokens=True))


if __name__ == '__main__':
    main()
