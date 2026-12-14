"""Train the tiny GPT on Tiny Shakespeare (public domain) on CPU.

Run:  python train.py            (about 3 to 5 minutes on a laptop CPU)
      python train.py --iters 300 --out-dir quick  (30 s test, keeps the good weights)

Output:
  weights/model.pt    the trained weights + model settings
  weights/vocab.json  the list of characters the model knows
"""

import argparse
import json
import os
import time
import urllib.request

import torch

from gpt import TinyGPT

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "input.txt")
WEIGHTS_DIR = os.path.join(HERE, "weights")


def load_text():
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset to {DATA_PATH} ...")
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    with open(DATA_PATH, encoding="utf-8") as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--out-dir", default=WEIGHTS_DIR, help="where to save model.pt and vocab.json")
    args = parser.parse_args()

    torch.manual_seed(1337)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = "cpu"

    text = load_text()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"Dataset: {len(text):,} characters, vocabulary: {len(chars)} characters")

    config = dict(vocab_size=len(chars), block_size=args.block_size,
                  n_embd=128, n_head=4, n_layer=4, dropout=0.1)
    model = TinyGPT(**config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TinyGPT with {n_params/1e6:.2f} M parameters, device={device}")

    def get_batch(split_data):
        ix = torch.randint(len(split_data) - args.block_size, (args.batch_size,))
        x = torch.stack([split_data[i : i + args.block_size] for i in ix])
        y = torch.stack([split_data[i + 1 : i + args.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for name, d in (("train", train_data), ("val", val_data)):
            losses = torch.zeros(20)
            for k in range(20):
                x, y = get_batch(d)
                _, loss = model(x, y)
                losses[k] = loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)
    start = time.time()
    for step in range(args.iters + 1):
        if step % args.eval_every == 0 or step == args.iters:
            losses = estimate_loss()
            print(f"step {step:5d} | train loss {losses['train']:.3f} | "
                  f"val loss {losses['val']:.3f} | {time.time() - start:5.0f}s")
        if step == args.iters:
            break
        x, y = get_batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, os.path.join(out, "model.pt"))
    with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(chars, f)
    name = os.path.relpath(out, HERE)
    print(f"Saved {name}/model.pt and {name}/vocab.json in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
