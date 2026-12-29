"""CPU-friendly smoke train on tiny sample text. Not meaningful full pretraining."""
import argparse
from pathlib import Path
import torch
from model import MiniGPT, Config, parameter_count
from tokenizer_utils import load_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--seq-len', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--text-file', default='data/sample.txt')
    p.add_argument('--out', default='checkpoints/smoke.pt')
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was selected but no CUDA-compatible PyTorch device is detected.')
    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 2 or args.seq_len > 512:
        raise ValueError('Use steps >= 1, batch-size >= 1, and seq-len 2..512')
    tok = load_tokenizer()
    text = Path(args.text_file).read_text(encoding='utf-8')
    token_ids = tok.encode(text).ids
    if len(token_ids) < args.seq_len + 2:
        raise ValueError('Not enough training tokens. Use a shorter seq-len or larger dataset.')
    data = torch.tensor(token_ids, dtype=torch.long)
    config = Config()
    model = MiniGPT(config).to(device)
    n = parameter_count(model)
    assert n <= 10_000_000
    print(f'Device: {device} | Parameters: {n:,} | Available dataset tokens: {len(data):,}')
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    for step in range(1, args.steps + 1):
        start = torch.randint(0, len(data) - args.seq_len - 1, (args.batch_size,))
        x = torch.stack([data[i:i + args.seq_len] for i in start]).to(device)
        y = torch.stack([data[i + 1:i + args.seq_len + 1] for i in start]).to(device)
        optim.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss encountered')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        print(f'Step {step}/{args.steps} | loss = {loss.item():.4f}', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'config': vars(config), 'steps': args.steps}, args.out)
    print(f'Saved: {args.out}')
    print('SUCCESS: forward pass, backward pass, optimizer update and checkpoint all worked.')
    print('NOTE: This is only a smoke test, not a trained conversational model.')

if __name__ == '__main__':
    main()
