"""A GPT-style language model written from scratch with PyTorch modules.
The default full model contains exactly 8,546,816 parameters.
"""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 4
    n_embd: int = 256
    mlp_hidden: int = 1024
    dropout: float = 0.0

class CausalSelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        if c.n_embd % c.n_head != 0:
            raise ValueError('Embedding dimension must be divisible by number of heads')
        self.n_head = c.n_head
        self.head_dim = c.n_embd // c.n_head
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=True)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=True)
        self.dropout = c.dropout

    def forward(self, x):
        b, t, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=-1)
        def split_heads(z):
            return z.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        q, k, v = map(split_heads, (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=(self.dropout if self.training else 0.0)
        )
        y = y.transpose(1, 2).contiguous().view(b, t, dim)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, c.mlp_hidden, bias=True),
            nn.GELU(),
            nn.Linear(c.mlp_hidden, c.n_embd, bias=True),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class MiniGPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.token_embedding = nn.Embedding(c.vocab_size, c.n_embd)
        self.position_embedding = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        # Weight tying: input embedding and output projection share same parameters.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        if idx.dtype != torch.long:
            raise TypeError('Token IDs must be torch.long')
        b, t = idx.shape
        if t < 1 or t > self.config.block_size:
            raise ValueError(f'Sequence length must be 1..{self.config.block_size}')
        positions = torch.arange(t, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=40, temperature=1.0, top_k=20):
        self.eval()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        for _ in range(max_new_tokens):
            context = idx[:, -self.config.block_size:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                top_values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits = logits.masked_fill(logits < top_values[:, [-1]], float('-inf'))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

if __name__ == '__main__':
    model = MiniGPT(Config())
    count = parameter_count(model)
    print('Model parameters:', format(count, ','))
    assert count == 8_546_816
    assert count <= 10_000_000
    print('PASS: exact full-size architecture is below 10 million parameters.')
