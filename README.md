# Minimal Convolutional Language Model (TCN)

Quick steps:
- `pip install -r requirements.txt`
- Put your UTF-8 corpus in `data/train.txt`
- Train: `python train.py --data_path data/train.txt`
- Generate: `python generate.py --checkpoint checkpoints/latest.pt --prompt "你好"`
- Chat: `python chat.py --checkpoint checkpoints/latest.pt`

