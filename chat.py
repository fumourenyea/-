
import argparse, torch
from model import TCNLanguageModel
from data import VOCAB_SIZE, decode_bytes

TEMPLATE = "系统: {system}\n用户: {user}\n助手: "

def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = TCNLanguageModel(vocab_size=VOCAB_SIZE, dim=cfg["model_dim"], layers=cfg["layers"], kernel_size=cfg["kernel_size"], dropout=cfg["dropout"], max_seq_len=cfg["max_seq_len"])
    model.load_state_dict(ckpt["model"]); model.to(device).eval()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--system", default="你是一个友好、简洁且诚实的中文助手。")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--max_tokens", type=int, default=256)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    print("进入对话。Ctrl+C 退出。")
    history = ""
    while True:
        try:
            user = input("\n你: ")
        except KeyboardInterrupt:
            print("\n再见!"); break
        prompt = history + TEMPLATE.format(system=args.system, user=user)
        idx = torch.tensor([[b for b in prompt.encode("utf-8")]], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=(args.top_k if args.top_k>0 else None))[0].tolist()
        text = decode_bytes(out).decode("utf-8", errors="ignore")
        reply = text.split("助手: ", 1)[-1].split("\n用户:", 1)[0].strip()
        print("助手:", reply)
        history = text + "\n用户: "

if __name__ == "__main__":
    main()
