import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
import os
import json

from model import TCNLanguageModel as ConvLLM  # 你的模型

# ========== 1. 流式数据集 ==============
class JSONLIterableDataset(IterableDataset):
    def __init__(self, jsonl_path, char2idx, seq_len=64):
        self.jsonl_path = jsonl_path
        self.seq_len = seq_len
        self.char2idx = char2idx
        self.vocab_size = len(char2idx)

    def __iter__(self):
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "text" not in obj: 
                        continue
                    text = obj["text"]
                    if len(text) <= self.seq_len: 
                        continue
                    idxs = [self.char2idx[ch] for ch in text if ch in self.char2idx]
                    for i in range(len(idxs) - self.seq_len):
                        x = torch.tensor(idxs[i:i+self.seq_len], dtype=torch.long)
                        y = torch.tensor(idxs[i+1:i+self.seq_len+1], dtype=torch.long)
                        yield x, y
                except:
                    continue

# ========== 2. 字符表生成 ==============
def build_char2idx(jsonl_path, char_path="chars.json"):
    chars = set()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Building char set"):
            try:
                obj = json.loads(line)
                if "text" in obj:
                    chars.update(obj["text"])
            except:
                continue
    chars = sorted(list(chars))
    char2idx = {ch: i for i, ch in enumerate(chars)}
    with open(char_path, "w", encoding="utf-8") as f:
        json.dump(char2idx, f, ensure_ascii=False)
    print(f"字符表已保存 → {char_path}")
    return char2idx

# ========== 3. 训练函数 ==============
def train_model(jsonl_path, epochs=5, seq_len=64, batch_size=32, save_path="convllm.pt", char_path="chars.json"):
    # 构建字符表
    char2idx = build_char2idx(jsonl_path, char_path)

    # 数据加载器
    dataset = JSONLIterableDataset(jsonl_path, char2idx, seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    # 模型、优化器、损失
    model = ConvLLM(vocab_size=len(char2idx))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 加载已有模型
    start_epoch = 1
    if os.path.exists(save_path):
        print(f"Loading checkpoint from {save_path} ...")
        checkpoint = torch.load(save_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1

    # 训练循环
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0
        batch_count = 0
        for x, y in tqdm(dataloader, desc=f"Epoch {epoch}", unit="batch"):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.view(-1, len(char2idx)), y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1

        avg_loss = total_loss / max(1, batch_count)
        print(f"Epoch {epoch}, Avg Loss: {avg_loss:.4f}")

        # 保存模型
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, save_path)
        print(f"Checkpoint saved at {save_path}")

# ========== 4. 主函数 ==============
if __name__ == "__main__":
    jsonl_path = r"C:\Users\ftcgg\Downloads\convllm_from_scratch_min\data\zhwiki_clean.jsonl"
    train_model(jsonl_path, epochs=1, seq_len=64, batch_size=32, save_path="convllm.pt", char_path="chars.json")
