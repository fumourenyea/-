import torch
import json
import numpy as np
from model import TCNLanguageModel as ConvLLM

# ----------------- 配置 -----------------
CHECKPOINT_PATH = "C:/Users/ftcgg/Downloads/convllm_from_scratch_min/data/convllm.pt"
CHAR_JSON = "C:/Users/ftcgg/Downloads/convllm_from_scratch_min/data/chars.json"
START_TEXT = "太阳系"      # 生成文本起始内容
GENERATE_LENGTH = 300       # 生成文本长度
TEMPERATURE = 0.8           # 随机性控制

# ----------------- 加载字符表 -----------------
with open(CHAR_JSON, "r", encoding="utf-8") as f:
    char2idx = json.load(f)
idx2char = {i: ch for ch, i in char2idx.items()}
vocab_size = len(char2idx)

# ----------------- 加载模型 -----------------
model = ConvLLM(vocab_size=vocab_size)
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
model.load_state_dict(checkpoint["model"])
model.eval()
print("模型加载完成！")

# ----------------- 文本生成函数 -----------------
def generate_text(model, idx2char, char2idx, start_text, length=200, temperature=1.0):
    model.eval()
    input_seq = [char2idx.get(ch, 0) for ch in start_text]
    generated = input_seq.copy()

    for _ in range(length):
        x = torch.tensor([input_seq], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)
        last_logits = logits[0, -1, :] / temperature
        probs = torch.softmax(last_logits, dim=0).cpu().numpy()
        next_idx = np.random.choice(len(probs), p=probs)
        generated.append(next_idx)
        input_seq = input_seq[1:] + [next_idx] if len(input_seq) > 1 else [next_idx]

    return "".join([idx2char[i] for i in generated])

# ----------------- 生成文本 -----------------
output = generate_text(
    model,
    idx2char,
    char2idx,
    start_text=START_TEXT,
    length=GENERATE_LENGTH,
    temperature=TEMPERATURE
)

print("\n----- 生成文本 -----\n")
print(output)
