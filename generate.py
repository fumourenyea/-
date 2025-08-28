
import argparse, torch
from model import TCNLanguageModel
from data import VOCAB_SIZE, decode_bytes

def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = TCNLanguageModel(vocab_size=VOCAB_SIZE, dim=cfg["model_dim"], layers=cfg["layers"], kernel_size=cfg["kernel_size"], dropout=cfg["dropout"], max_seq_len=cfg["max_seq_len"])
    model.load_state_dict(ckpt["model"]); model.to(device).eval()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    idx = torch.tensor([[b for b in args.prompt.encode("utf-8")]], dtype=torch.long, device=device)
    top_k = args.top_k if args.top_k > 0 else None
    out = model.generate(idx, max_new_tokens=args.max_tokens, temperature=args.temperature, top_k=top_k)[0].tolist()
    text = decode_bytes(out).decode("utf-8", errors="ignore")
    print(text)

if __name__ == "__main__":
    main()
