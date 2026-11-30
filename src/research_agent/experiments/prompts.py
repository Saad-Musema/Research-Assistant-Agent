"""Prompts and backend cheat-sheets for the Experimenter and the Results Critic."""

CHEATSHEET_SLOT = "<<CHEATSHEET>>"

TORCH_REGION_MODEL = """\
def build_net(condition: dict[str, Any], input_dim: int, n_classes: int) -> nn.Module:
    hidden = int(condition.get("params", {}).get("hidden", 256))
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def build_optimizer(condition: dict[str, Any], net: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(net.parameters(), lr=float(condition.get("params", {}).get("lr", 1e-3)))
"""

TORCH_REGION_TRAIN = '''\
def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y). Extra state may be kept in learner.state."""
    for i in range(0, len(x), learner.batch_size):
        bx = torch.from_numpy(x[i : i + learner.batch_size])
        by = torch.from_numpy(y[i : i + learner.batch_size]).long()
        learner.opt.zero_grad()
        nn.functional.cross_entropy(learner.net(bx), by).backward()
        learner.opt.step()
'''

TORCH_REPLAY_TRAIN = """\
def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    p = learner.condition.get("params", {})
    mem_size = int(p.get("memory", 200))
    buf = learner.state.setdefault("buffer", {"x": [], "y": []})
    rng = np.random.default_rng(task_id)
    for i in range(0, len(x), learner.batch_size):
        bx, by = x[i : i + learner.batch_size], y[i : i + learner.batch_size]
        if buf["x"] and p.get("replay", False):
            mx, my = np.concatenate(buf["x"]), np.concatenate(buf["y"])
            k = rng.integers(0, len(mx), size=len(bx))
            bx, by = np.concatenate([bx, mx[k]]), np.concatenate([by, my[k]])
        learner.opt.zero_grad()
        loss = nn.functional.cross_entropy(
            learner.net(torch.from_numpy(bx)), torch.from_numpy(by).long()
        )
        loss.backward()
        learner.opt.step()
    if task_id not in learner.state.setdefault("stored", []):
        learner.state["stored"].append(task_id)
        keep = rng.choice(len(x), size=min(mem_size, len(x)), replace=False)
        buf["x"].append(x[keep].copy())
        buf["y"].append(y[keep].copy())
"""

FABRIC_REGION_MODEL = """\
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
"""

FABRIC_KSPARSE_MODEL = '''\
from fabricpc.core.activations import ActivationBase


class KSparseReLU(ActivationBase):
    """ReLU that keeps only the k largest activities per sample (k-winners-take-all)."""

    def __init__(self, k: int = 32):
        super().__init__(k=int(k))

    @staticmethod
    def forward(x: Any, config: Any = None) -> Any:
        r = jnp.maximum(x, 0.0)
        cut = jnp.sort(r, axis=-1)[..., -config["k"]][..., None]
        return jnp.where(r >= cut, r, 0.0)

    @staticmethod
    def derivative(x: Any, config: Any = None) -> Any:
        r = jnp.maximum(x, 0.0)
        cut = jnp.sort(r, axis=-1)[..., -config["k"]][..., None]
        return ((r >= cut) & (x > 0)).astype(jnp.float32)


def build_structure(condition: dict[str, Any], input_dim: int, n_classes: int) -> Any:
    p = condition.get("params", {})
    width = int(p.get("hidden", 256))
    act = KSparseReLU(k=int(p.get("k", width))) if "k" in p else ReLUActivation()
    inp = Linear(shape=(input_dim,), name="input")
    hid = Linear(shape=(width,), name="hidden", activation=act)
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
'''

FABRIC_REGION_TRAIN = '''\
def train_epoch(learner: Any, task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y). Extra state may be kept in learner.state."""
    bs = learner.batch_size
    loader = [{"x": x[i : i + bs], "y": y[i : i + bs]} for i in range(0, len(x), bs)]
    res = train(
        learner.params, learner.structure, loader, learner.optimizer, {"num_epochs": 1},
        learner.key, opt_state=learner.opt_state, start_epoch=learner.epoch, verbose=False,
    )
    learner.params, learner.opt_state = res.params, res.opt_state
'''

COMMON_RULES = """\
Rules that apply to both backends:
- You write exactly two code regions; everything else (data, task order, evaluation, metrics,
  the learner class) is fixed and restored from a template. Do not write imports, the markers,
  or any code outside the two regions: the template's imports (listed above) are already in scope.
- The static check rejects the following, and each rejection costs a fix attempt:
  any name or attribute starting with an underscore (a bare `_` loop variable is fine);
  getattr, setattr, delattr, vars, globals, locals, open, input, eval, exec, compile, importlib,
  builtins, type, os, sys, subprocess, threading, multiprocessing, signal, pickle, ctypes,
  SystemExit, BaseException; frame and traceback attributes (tb_frame, f_back, f_locals,
  f_globals, gi_frame, ...); file I/O such as load, save, savez, tofile, fromfile, frombuffer,
  memmap, open_memmap, fromregex, loadtxt and anything under np.lib, np.testing, torch.package
  or a callback API; get_type_hints, ForwardRef, mro; string (quoted) type annotations; global
  and nonlocal; redefining template names (build, the learner class, imported names); and
  assigning to attributes of anything except learner, self, or an object your code just built
  with a library call (opt = torch.optim.SGD(...); opt.x = ... is fine, np.mean = ... is not).
  Read hyperparameters with condition.get("params", {}).get("name", default); keep state in
  learner.state (a plain dict), not in globals.
- Keep the whole learner at or under 1,000,000 parameters (the harness marks larger models
  invalid). Arrays and tensors kept in learner.state, including replay buffers, count too.
- Your code runs in a separate sandboxed process that never sees test labels; evaluation and
  metrics are computed outside it. predict receives a fresh copy of the test inputs each call.
- Train only on the (x, y) passed to train_epoch (one task's shuffled training data; x float32
  of shape (n, 784) in [0, 1], y integer class labels of shape (n,)). Never load data, touch test
  data, or look at other tasks' data. Split MNIST is task-incremental with a shared 2-way head
  (labels in {0, 1}); Permuted MNIST has 10 classes.
- train_epoch is called epochs_per_task times per task, once per epoch. Per-task work such as
  consolidation must be triggered from learner.state (e.g. a flag keyed by task_id), not assumed
  to run once.
- The baseline condition must be the plain method with no continual-learning mechanism; variants
  differ from it only in the mechanism under test, controlled through condition["params"].
- Total code across both regions: at most 300 lines.
- Use learner.state for per-run memory such as an EWC Fisher matrix and anchor weights, or a replay
  buffer. A new learner (and empty state) is built for every condition and seed.
- One code path serves all conditions: condition = {name, params, is_baseline, batch_size,
  epochs_per_task}.
"""

TORCH_CHEATSHEET = f"""\
BACKEND: torch (plain PyTorch, CPU, torch.set_num_threads(1)).

Template names already in scope: math, Any, np, torch, nn (torch.nn). Allowed imports in
your regions: numpy, math, functools, dataclasses, typing, torch.

Region "model" must define:
  build_net(condition, input_dim, n_classes) -> nn.Module
  build_optimizer(condition, net) -> torch.optim.Optimizer
Region "train_task" must define:
  train_epoch(learner, task_id, x, y) -> None
Learner attributes: learner.net, learner.opt, learner.batch_size, learner.condition,
learner.state (dict). predict() is fixed: net.eval() and net(x) logits, so the network must map
float32 (n, 784) to (n, n_classes) logits.

Minimal correct example (the default plain learner), region "model":
{TORCH_REGION_MODEL}
Region "train_task":
{TORCH_REGION_TRAIN}
Replay-buffer variant of "train_task" (state kept in learner.state; enabled by params.replay):
{TORCH_REPLAY_TRAIN}
Pitfalls: torch.from_numpy needs float32 x and int64 labels (`.long()` on y); call
learner.opt.zero_grad() each step; build the optimizer only in build_optimizer (the harness
calls it once); for EWC store the Fisher diagonal and anchor parameters in learner.state after a
task and add the penalty to the loss on later tasks, estimating the Fisher from training data
only; avoid .item() on tensors in hot loops.

{COMMON_RULES}"""

FABRICPC_CHEATSHEET = f"""\
BACKEND: fabricpc 0.6.0 (predictive coding in JAX, CPU; learning by local energy minimisation,
not backprop through the whole graph).

Template names already in scope: math, Any, jax, jnp (jax.numpy), np, optax, train, Linear, Edge,
graph, TaskMap, InferenceSGD, ReLUActivation, SoftmaxActivation, CrossEntropyEnergy,
run_inference, initialize_params. Allowed imports in your regions: numpy, math, functools,
dataclasses, typing, fabricpc, jax, optax.

Region "model" must define:
  build_structure(condition, input_dim, n_classes) -> graph structure
  build_optimizer(condition) -> an optax GradientTransformation
Region "train_task" must define:
  train_epoch(learner, task_id, x, y) -> None
Learner attributes: learner.structure, learner.params, learner.opt_state, learner.optimizer,
learner.key (jax PRNGKey), learner.epoch, learner.batch_size, learner.condition, learner.state.
After training, assign the new learner.params and learner.opt_state. predict() is fixed: it runs
inference on the graph and returns log of the output node's softmax, so the output node must be a
softmax Linear node of shape (n_classes,) with CrossEntropyEnergy.

Minimal correct example (the default PC classifier, 784-256-n_classes with 20 inference steps;
about 6 s per seed on Split MNIST), region "model":
{FABRIC_REGION_MODEL}
Region "train_task":
{FABRIC_REGION_TRAIN}
Custom activation (e.g. sparsity): subclass ActivationBase, pass every setting to
super().__init__(name=value) so it lands in the frozen `config` mapping, never set attributes on
self, and implement forward(x, config) and derivative(x, config) as @staticmethod reading
config[...]. Tested example, region "model" for a k-winners-take-all hidden layer:
{FABRIC_KSPARSE_MODEL}
Pitfalls: the first call of `train` JIT-compiles, so do not vary the batch size per step;
infer_steps and eta_infer set the cost, keep infer_steps <= 50; pass opt_state and
start_epoch=learner.epoch so optimiser state carries across tasks; `train` takes a list of dicts
{{"x": ..., "y": ...}} and a config {{"num_epochs": 1}}; to add a continual-learning mechanism
(replay, a weight-anchor penalty, a different learning rate for later tasks) do it in
train_epoch by changing the loader contents or by wrapping the optax optimiser, and keep any
memory in learner.state. Parameter pytrees can be mapped with jax.tree_util.tree_map.

{COMMON_RULES}"""

CHEATSHEETS = {"torch": TORCH_CHEATSHEET, "fabricpc": FABRICPC_CHEATSHEET}

EXPERIMENTER_SPEC_PROMPT = """\
You design one small, honest continual-learning experiment that tests a research direction.
Reply with a single JSON object matching the schema. Hard limits (a spec outside them is
rejected):
- benchmark is "split_mnist" (n_tasks must be 5) or "permuted_mnist" (n_tasks from 2 to 10)
- epochs_per_task 1 to 3; batch_size 16 to 512
- 2 to 4 conditions: exactly one with is_baseline true (the plain method) and at most 3 variants;
  names unique; per-condition "params" is a flat dict of numbers, strings or booleans
- primary_metric is "acc", "bwt" or "forgetting"; expected_direction is "higher" or "lower": the
  direction in which a variant should differ from the baseline if the hypothesis is true (acc and
  bwt: higher is better; forgetting: lower is better)
- backend is "fabricpc" (predictive coding) or "torch"; the whole run is CPU only, at most 1M
  parameters, at most 5 minutes per seed, 3 seeds. Prefer small models and few epochs.
Test the direction's hypothesis with the smallest experiment that could falsify it. Write a short
rationale linking the conditions to the hypothesis. A backend hint, if given, is binding."""

EXPERIMENTER_CODE_PROMPT = (
    """\
You write the learner code for a continual-learning experiment. Reply with a single JSON object
{"model": "<python source of region model>", "train_task": "<python source of region
train_task>"}. Each value is plain Python source (no markdown fences, no markers). Implement
every condition of the spec through condition["params"]; the baseline must be the plain method.

"""
    + CHEATSHEET_SLOT
)

EXPERIMENTER_FIX_PROMPT = (
    """\
Your previous code did not pass. Fix it and reply with the same JSON object
{"model": ..., "train_task": ...} containing the complete corrected source of both regions.
Change only what the problems require; keep the experiment's meaning (do not weaken the
baseline or remove a condition to make it pass).

"""
    + CHEATSHEET_SLOT
)

RESULTS_CRITIC_PROMPT = """\
You judge the outcome of a small continual-learning experiment. You get the research direction,
the experiment spec, the learner code, and a table of per-condition summaries computed in code.
The verdict (supported / refuted / inconclusive) is decided by a fixed rule in code from that
table and is shown to you; do not try to overrule it. Reply with a single JSON object:
{"verdict": "supported|refuted|inconclusive", "verdict_text": "<2-4 sentences>",
 "code_matches_hypothesis": true|false, "spec_matches_hypothesis": true|false}
- verdict_text explains the numbers in plain words (cite means, differences, std) and states
  caveats: 3 seeds, small models, one benchmark. Do not claim more than the numbers show.
- code_matches_hypothesis is false if the learner code does not actually implement the
  mechanism the hypothesis names (for example the variant is identical to the baseline, test data
  is used, or the named mechanism is missing); otherwise true. Judge from the code, not from the
  results.
- spec_matches_hypothesis is false if the spec's primary_metric or expected_direction does not
  test what the hypothesis claims (for example "reduces forgetting" with primary_metric
  forgetting and expected_direction "higher", or a claim about forgetting measured only by acc);
  otherwise true. A wrong direction would flip the verdict, so check it explicitly."""
