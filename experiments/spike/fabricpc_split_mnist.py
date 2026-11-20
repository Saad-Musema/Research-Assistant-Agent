"""FabricPC feasibility spike: 784-256-2 PC graph, task-incremental Split MNIST."""

import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from fabricpc import evaluate, setup_jax, train  # noqa: E402
from fabricpc.core.activations import ReLUActivation, SoftmaxActivation  # noqa: E402
from fabricpc.core.energy import CrossEntropyEnergy  # noqa: E402
from fabricpc.core.inference import InferenceSGD  # noqa: E402
from fabricpc.core.topology import Edge  # noqa: E402
from fabricpc.graph_assembly import TaskMap, graph  # noqa: E402
from fabricpc.graph_initialization import initialize_params  # noqa: E402
from fabricpc.nodes import Linear  # noqa: E402
from split_mnist import load_split, batches, summarize  # noqa: E402

LR, INFER_STEPS, ETA = 1e-3, 20, 0.05


def run(mnist: Path, seed: int = 0) -> dict:
    setup_jax("cpu")
    tasks = load_split(mnist)
    inp = Linear(shape=(784,), name="input")
    hid = Linear(shape=(256,), name="hidden", activation=ReLUActivation())
    out = Linear(
        shape=(2,), name="output", activation=SoftmaxActivation(), energy=CrossEntropyEnergy()
    )
    structure = graph(
        nodes=[inp, hid, out],
        edges=[Edge(source=inp, target=hid.slot("in")), Edge(source=hid, target=out.slot("in"))],
        task_map=TaskMap(x=inp, y=out),
        inference=InferenceSGD(eta_infer=ETA, infer_steps=INFER_STEPS),
    )
    key = jax.random.PRNGKey(seed)
    params = initialize_params(structure, key)
    n_params = sum(
        int(a.size)
        for np_ in params.nodes.values()
        for d in (np_.weights, np_.biases)
        for a in d.values()
    )
    rng = np.random.default_rng(seed)
    opt = optax.adam(LR)
    T = len(tasks)
    R = np.zeros((T, T))
    t0 = time.perf_counter()
    for i, (x, y, _, _) in enumerate(tasks):
        loader = [{"x": bx, "y": by} for bx, by in batches(x, y, rng)]
        res = train(
            params, structure, loader, opt, {"num_epochs": 1}, jax.random.fold_in(key, i),
            verbose=False,
        )
        params = res.params
        for j, (_, _, xt, yt) in enumerate(tasks):
            test = [{"x": xt[k : k + 500], "y": yt[k : k + 500]} for k in range(0, len(xt), 500)]
            R[i][j] = evaluate(params, structure, test, {"num_epochs": 1}, key)["accuracy"]
    secs = time.perf_counter() - t0
    return {
        "backend": "fabricpc",
        "seed": seed,
        "seconds": secs,
        "params": n_params,
        **summarize(R),
        "R": R.round(4).tolist(),
        "versions": {p: version(p) for p in ("fabricpc", "jax", "jaxlib", "optax", "numpy")},
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1] if len(sys.argv) > 1 else "data/mnist.npz")), indent=1))
