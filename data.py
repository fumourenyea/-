
import torch
from torch.utils.data import Dataset
from pathlib import Path
BOS = 256
EOS = 257
VOCAB_SIZE = 258
def encode_bytes(b: bytes):
    return list(b)
def decode_bytes(ids):
    return bytes([x if x < 256 else 10 for x in ids])
class ByteDataset(Dataset):
    def __init__(self, path, seq_len=512):
        data = Path(path).read_bytes()
        self.tokens = torch.tensor(encode_bytes(data) + [EOS], dtype=torch.long)
        self.seq_len = seq_len
    def __len__(self):
        return max(1, len(self.tokens) - self.seq_len)
    def __getitem__(self, idx):
        x = self.tokens[idx:idx+self.seq_len]
        y = self.tokens[idx+1:idx+self.seq_len+1]
        return x, y
