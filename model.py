
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        padding = (kernel_size - 1) * dilation
        super().__init__(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.left_padding = padding
    def forward(self, x):
        out = super().forward(x)
        if self.left_padding > 0:
            out = out[..., :-self.left_padding]
        return out

class GatedActivation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv1d(channels, 2 * channels, 1)
    def forward(self, x):
        a, b = self.proj(x).chunk(2, dim=1)
        return torch.tanh(a) * torch.sigmoid(b)

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.conv = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.gate = GatedActivation(channels)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Conv1d(channels, channels, 1)
    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = x.transpose(1,2)
        x = self.conv(x)
        x = self.gate(x)
        x = self.dropout(x)
        x = self.proj(x)
        x = x.transpose(1,2)
        return x + residual

class TCNLanguageModel(nn.Module):
    def __init__(self, vocab_size=258, dim=512, layers=8, kernel_size=3, dropout=0.1, max_seq_len=2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        blocks = []
        for i in range(layers):
            dilation = 2 ** (i % 8)
            blocks.append(ResidualBlock(dim, kernel_size, dilation, dropout))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.kaiming_uniform_(m.weight, a=0.5)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
    def forward(self, idx):
        B, T = idx.shape
        x = self.embed(idx) + self.pos[:, :T, :]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            if idx.size(1) > self.pos.size(1):
                idx = idx[:, -self.pos.size(1):]
            logits = self.forward(idx)[:, -1, :] / max(1e-6, temperature)
            if top_k is not None:
                v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
