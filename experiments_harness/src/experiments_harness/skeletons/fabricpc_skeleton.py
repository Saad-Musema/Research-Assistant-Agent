"""FabricPC (predictive coding, JAX) learner skeleton. Only the two AGENT regions may be changed.

The runner sets JAX_PLATFORMS=cpu; os and sys stay out of this module so regions cannot reach them."""

import math  # noqa: F401
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from fabricpc import setup_jax, train
from fabricpc.core.activations import ReLUActivation, SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD, run_inference
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes import Linear
from fabricpc.training.trainer import build_clamps

setup_jax("cpu")


# --- AGENT: model ---
def build_structure(condition: dict[str, Any], input_dim: int, n_classes: int) -> Any:
    p = condition.get("params", {})
    inp = Linear(shape=(input_dim,), name="input")
    hid = Linear(shape=(int(p.get("hidden", 256)),), name="hidden", activation=ReLUActivation())
    out = Linear(
        shape=(n_classes,), name="output", activation=SoftmaxActivation(), energy=CrossEntropyEnergy()
    )
    return graph(
        nodes=[inp, hid, out],
        edges=[Edge(source=inp, target=hid.slot("in")), Edge(source=hid, target=out.slot("in"))],
        task_map=TaskMap(x=inp, y=out),
        inference=InferenceSGD(
            eta_infer=float(p.get("eta_infer", 0.05)), infer_steps=int(p.get("infer_steps", 20))
        ),
    )


def build_optimizer(condition: dict[str, Any]) -> Any:
    return optax.adam(float(condition.get("params", {}).get("lr", 1e-3)))


# --- AGENT: model end ---


# --- AGENT: train_task ---
def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y). Extra state may be kept in learner.state."""
    bs = learner.batch_size
    loader = [{"x": x[i : i + bs], "y": y[i : i + bs]} for i in range(0, len(x), bs)]
    res = train(
        learner.params, learner.structure, loader, learner.optimizer, {"num_epochs": 1},
        learner.key, opt_state=learner.opt_state, start_epoch=learner.epoch, verbose=False,
    )
    learner.params, learner.opt_state = res.params, res.opt_state


# --- AGENT: train_task end ---


class FabricLearner:
    def __init__(self, condition: dict[str, Any], seed: int, input_dim: int, n_classes: int):
        self.condition = condition
        self.batch_size = int(condition.get("batch_size", 128))
        self.state: dict[str, Any] = {}
        self.epoch = 0
        self.key = jax.random.PRNGKey(seed)
        self.structure = build_structure(condition, input_dim, n_classes)
        self.params = initialize_params(self.structure, self.key)
        self.optimizer = build_optimizer(condition)
        self.opt_state = self.optimizer.init(self.params)
        self._out = self.structure.task_map["y"]

        def forward(params: Any, xb: jnp.ndarray) -> jnp.ndarray:
            batch = {"x": xb}
            clamps = build_clamps(batch, self.structure, clamp_target=False)
            state = initialize_graph_state(
                self.structure, xb.shape[0], self.key, clamps=clamps, params=params
            )
            state = run_inference(params, state, clamps, self.structure)
            return state.nodes[self._out].z_mu

        self._forward = jax.jit(forward)

    def num_params(self) -> int:
        return sum(
            int(a.size)
            for n in self.params.nodes.values()
            for d in (n.weights, n.biases)
            for a in d.values()
        )

    def train_task(self, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
        train_epoch(self, task_id, x, y)
        self.epoch += 1

    def predict(self, task_id: int, x: np.ndarray) -> np.ndarray:
        outs = [
            np.asarray(self._forward(self.params, jnp.asarray(x[i : i + 1000])))
            for i in range(0, len(x), 1000)
        ]
        # Output node is a softmax; log-probabilities serve as logits.
        return np.log(np.clip(np.concatenate(outs), 1e-12, None))


def build(condition: dict[str, Any], seed: int, input_dim: int, n_classes: int) -> FabricLearner:
    return FabricLearner(condition, seed, input_dim, n_classes)
