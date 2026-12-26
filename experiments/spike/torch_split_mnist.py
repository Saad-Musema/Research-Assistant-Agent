"""PyTorch backprop baseline: 784-256-2 MLP, task-incremental Split MNIST."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from split_mnist import batches, load_split, summarize  # noqa: E402


def run(mnist: Path, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tasks = load_split(mnist)
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 2))
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    T = len(tasks)
    R = np.zeros((T, T))
    t0 = time.perf_counter()
    for i, (x, y, _, _) in enumerate(tasks):
        for bx, by in batches(x, y, rng):
            opt.zero_grad()
            nn.functional.cross_entropy(
                net(torch.from_numpy(bx)), torch.from_numpy(by).long()
            ).backward()
            opt.step()
        with torch.no_grad():
            for j, (_, _, xt, yt) in enumerate(tasks):
                pred = net(torch.from_numpy(xt)).argmax(1).numpy()
                R[i][j] = float((pred == yt).mean())
    return {
        "backend": "torch-backprop",
        "seed": seed,
        "seconds": time.perf_counter() - t0,
        "params": n_params,
        **summarize(R),
        "R": R.round(4).tolist(),
        "versions": {"torch": version("torch"), "numpy": version("numpy")},
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1] if len(sys.argv) > 1 else "data/mnist.npz")), indent=1))
