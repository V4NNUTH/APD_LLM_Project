"""Load the trained weights and generate text from a prompt.

Run:  python inference.py "ROMEO:"
"""

import json
import os
import sys
import time

# A tiny model is faster with few CPU threads: using all cores costs more in
# coordination than it saves. Set TORCH_THREADS to tune it (must be set before torch loads).
THREADS = int(os.environ.get("TORCH_THREADS", "2"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import torch  # noqa: E402

from gpt import TinyGPT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", os.path.join(HERE, "weights"))


class Generator:
    def __init__(self, weights_dir=WEIGHTS_DIR):
        with open(os.path.join(weights_dir, "vocab.json"), encoding="utf-8") as f:
            self.chars = json.load(f)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        checkpoint = torch.load(os.path.join(weights_dir, "model.pt"), map_location="cpu")
        self.config = checkpoint["config"]
        self.model = TinyGPT(**self.config)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text):
        # The model only knows the characters it saw in training; drop the rest.
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def generate(self, prompt, max_new_tokens=200, temperature=0.8, top_k=40, seed=None):
        torch.set_num_threads(THREADS)  # per thread: the web server runs us in worker threads
        if seed is not None:
            torch.manual_seed(seed)
        ids = self.encode(prompt) or [self.stoi["\n"]]
        start = time.time()
        x = torch.tensor([ids], dtype=torch.long)
        out = self.model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        completion = self.decode(out[0, len(ids):].tolist())
        return {
            "prompt": prompt,
            "completion": completion,
            "tokens": max_new_tokens,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:"
    result = Generator().generate(prompt, seed=42)
    print(prompt + result["completion"])
    print(f"\n[{result['tokens']} characters in {result['latency_ms']} ms]")
