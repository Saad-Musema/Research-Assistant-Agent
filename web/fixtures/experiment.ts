import type {
  Condition,
  ExperimentDetail,
  ExperimentFinalStep,
  ExperimentListItem,
  LlmStep,
  Run,
  Step,
  ToolStep,
} from "../lib/types";

const MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free";
const PLAN_ID = "plan-20261119-091204-7c1e4a";

const usage = (i: number, o: number) => ({ input_tokens: i, output_tokens: o });

// Numbers follow the feasibility spike: task-incremental Split MNIST, 784-256-2 MLP, one epoch per task,
// plain fine-tuning ends near ACC 0.59 and BWT -0.49.
const MODEL_REGION = `def build_net(condition: dict[str, Any], input_dim: int, n_classes: int) -> nn.Module:
    hidden = int(condition["params"].get("hidden", 256))
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def build_optimizer(condition: dict[str, Any], net: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(net.parameters(), lr=float(condition["params"].get("lr", 1e-3)))
`;

const TRAIN_REGION = `def _importance(learner: "TorchLearner", x: np.ndarray, y: np.ndarray, kind: str) -> list[torch.Tensor]:
    """Per-weight importance of the task just learned, from squared output error or the Fisher diagonal."""
    net = learner.net
    scores = [torch.zeros_like(p) for p in net.parameters()]
    n = min(len(x), 512)
    for k in range(n):
        net.zero_grad()
        logits = net(torch.from_numpy(x[k : k + 1]))
        if kind == "fisher":
            target = torch.distributions.Categorical(logits=logits).sample()
            loss = nn.functional.cross_entropy(logits, target)
        else:
            onehot = nn.functional.one_hot(torch.from_numpy(y[k : k + 1]).long(), logits.shape[1]).float()
            loss = ((logits.softmax(-1) - onehot) ** 2).sum()
        loss.backward()
        for s, p in zip(scores, net.parameters()):
            s += p.grad.detach() ** 2 / n
    return scores


def train_epoch(learner: "TorchLearner", task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y), anchored to the weights and importance kept from earlier tasks."""
    params = learner.condition["params"]
    lam = float(params.get("penalty", 0.0))
    anchors = learner.state.get("anchors", [])
    for i in range(0, len(x), learner.batch_size):
        bx = torch.from_numpy(x[i : i + learner.batch_size])
        by = torch.from_numpy(y[i : i + learner.batch_size]).long()
        learner.opt.zero_grad()
        loss = nn.functional.cross_entropy(learner.net(bx), by)
        for p, ref, w in anchors:
            loss = loss + lam * (w * (p - ref) ** 2).sum()
        loss.backward()
        learner.opt.step()
    if lam > 0:
        imp = _importance(learner, x, y, str(params.get("importance", "error")))
        learner.state["anchors"] = [
            (p, p.detach().clone(), w) for p, w in zip(learner.net.parameters(), imp)
        ]
`;

const LOG_TAIL = `[smoke] finetune         seed=0  ACC=0.5612  task1_acc_after_task1=0.9995  0.3 s
[smoke] error_importance seed=0  ACC=0.7288  task1_acc_after_task1=0.9995  0.5 s
[smoke] fisher_ewc       seed=0  ACC=0.7034  task1_acc_after_task1=0.9995  0.5 s
[smoke] checks passed (3 conditions)
[full]  finetune         seed=0  ACC=0.5928  BWT=-0.4939  0.3 s
[full]  finetune         seed=1  ACC=0.6000  BWT=-0.4849  0.4 s
[full]  finetune         seed=2  ACC=0.5881  BWT=-0.4998  0.4 s
[full]  error_importance seed=0  ACC=0.7399  BWT=-0.3070  0.5 s
[full]  error_importance seed=1  ACC=0.7637  BWT=-0.2775  0.5 s
[full]  error_importance seed=2  ACC=0.7487  BWT=-0.2965  0.5 s
[full]  fisher_ewc       seed=0  ACC=0.6997  BWT=-0.3579  0.5 s
[full]  fisher_ewc       seed=1  ACC=0.7353  BWT=-0.3127  0.5 s
[full]  fisher_ewc       seed=2  ACC=0.7370  BWT=-0.3111  0.5 s
[full]  9/9 runs finished in 4.1 s, no check failures`;

const T0 = 1795169524.0;
let idx = 0;

function llm(agent: string, system: string, user: string, text: string, at: number, ms: number, u: [number, number]): LlmStep {
  return {
    idx: idx++,
    kind: "llm",
    agent,
    input: [
      { role: "system", content: system, tool_calls: [], tool_call_id: null },
      { role: "user", content: user, tool_calls: [], tool_call_id: null },
    ],
    output: { text, tool_calls: [], usage: usage(...u), model: MODEL, cached: false },
    started_at: T0 + at,
    latency_ms: ms,
    usage: usage(...u),
  };
}

function tool(name: string, output: string, at: number, ms: number): ToolStep {
  return {
    idx: idx++,
    kind: "tool",
    agent: "sandbox",
    input: { name, arguments: {} },
    output,
    started_at: T0 + at,
    latency_ms: ms,
    usage: null,
  };
}

const EXPERIMENTER = "You are the Experimenter of a research crew. Turn the direction into a small, runnable continual-learning experiment.";
const SUPPORTED_ID = "exp-20261120-101533-a3f9c1";
const SUPPORTED_RUN = "20261120-101533-e4a3f9";
const INVALID_ID = "exp-20261120-104210-b7d2e1";
const INVALID_RUN = "20261120-104210-e1b7d2";

const SUPPORTED_CONDITIONS: Condition[] = [
  { name: "finetune", params: { lr: 0.001, hidden: 256 }, is_baseline: true },
  { name: "error_importance", params: { lr: 0.001, hidden: 256, penalty: 400, importance: "error" }, is_baseline: false },
  { name: "fisher_ewc", params: { lr: 0.001, hidden: 256, penalty: 400, importance: "fisher" }, is_baseline: false },
];

const INVALID_CONDITIONS: Condition[] = [
  { name: "ungated", params: { lr: 0.001, hidden: 256 }, is_baseline: true },
  { name: "error_gated", params: { lr: 0.001, hidden: 256, gate_threshold: 0.2 }, is_baseline: false },
];

export const supportedExperiment = {
  experiment_id: SUPPORTED_ID,
  plan_id: PLAN_ID,
  direction_id: "d1",
  spec: {
    backend: "torch",
    benchmark: "split_mnist",
    n_tasks: 5,
    epochs_per_task: 1,
    batch_size: 128,
    conditions: SUPPORTED_CONDITIONS,
    primary_metric: "acc",
    expected_direction: "higher",
    rationale:
      "Task-incremental Split MNIST with a shared two-way head forgets heavily under plain fine-tuning, so a protecting penalty has room to show an effect. Both penalised conditions share one quadratic anchor and differ only in how weight importance is estimated.",
  },
  code_hash: "9c41e07b5d2a",
  lock_hash: "5e0f8a3d71b6",
  status: "done",
  reason: null,
  fix_attempts: 1,
  results: [
    {
      condition: "finetune",
      seed: 0,
      acc_matrix: [
        [0.9981, 0.4758, 0.5022, 0.5067, 0.5205],
        [0.749, 0.992, 0.5024, 0.5048, 0.5142],
        [0.5732, 0.8295, 0.9974, 0.4787, 0.51],
        [0.5368, 0.6117, 0.8768, 0.9977, 0.5226],
        [0.5392, 0.4896, 0.4607, 0.52, 0.9544],
      ],
      acc: 0.5928,
      bwt: -0.4939,
      forgetting: 0.4939,
      params: 201474,
      seconds: 0.3469,
      task1_acc_after_task1: 0.9981,
      check_failures: [],
    },
    {
      condition: "finetune",
      seed: 1,
      acc_matrix: [
        [0.9995, 0.4828, 0.4794, 0.5176, 0.4906],
        [0.7406, 0.9919, 0.4896, 0.5036, 0.5231],
        [0.5712, 0.8324, 0.9954, 0.4911, 0.5227],
        [0.5437, 0.6334, 0.8526, 0.9984, 0.4831],
        [0.5315, 0.5021, 0.4648, 0.5471, 0.9545],
      ],
      acc: 0.6,
      bwt: -0.4849,
      forgetting: 0.4849,
      params: 201474,
      seconds: 0.3585,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "finetune",
      seed: 2,
      acc_matrix: [
        [0.9995, 0.5131, 0.4971, 0.4853, 0.4978],
        [0.7937, 0.9921, 0.5186, 0.4946, 0.5213],
        [0.6294, 0.7814, 0.9966, 0.4925, 0.4929],
        [0.5635, 0.6437, 0.8141, 0.9969, 0.4952],
        [0.5249, 0.4968, 0.4743, 0.4897, 0.9547],
      ],
      acc: 0.5881,
      bwt: -0.4998,
      forgetting: 0.4999,
      params: 201474,
      seconds: 0.3648,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "error_importance",
      seed: 0,
      acc_matrix: [
        [0.9995, 0.4936, 0.5166, 0.5096, 0.5014],
        [0.9995, 0.9894, 0.521, 0.4942, 0.5142],
        [0.926, 0.9177, 0.9934, 0.5056, 0.4806],
        [0.8063, 0.8911, 0.9074, 0.9943, 0.514],
        [0.7377, 0.6752, 0.6216, 0.7139, 0.9511],
      ],
      acc: 0.7399,
      bwt: -0.307,
      forgetting: 0.307,
      params: 201474,
      seconds: 0.5357,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "error_importance",
      seed: 1,
      acc_matrix: [
        [0.9995, 0.5109, 0.4795, 0.5119, 0.5171],
        [0.9748, 0.9881, 0.5202, 0.495, 0.4853],
        [0.9143, 0.9757, 0.9945, 0.4752, 0.5079],
        [0.7618, 0.8482, 0.9087, 0.995, 0.5206],
        [0.7683, 0.6665, 0.6408, 0.7916, 0.9512],
      ],
      acc: 0.7637,
      bwt: -0.2775,
      forgetting: 0.2775,
      params: 201474,
      seconds: 0.5274,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "error_importance",
      seed: 2,
      acc_matrix: [
        [0.9995, 0.5051, 0.496, 0.4922, 0.5239],
        [0.9916, 0.9895, 0.4975, 0.499, 0.4995],
        [0.8899, 0.9384, 0.9943, 0.4941, 0.4808],
        [0.81, 0.8736, 0.9359, 0.9961, 0.482],
        [0.6656, 0.7023, 0.6689, 0.7566, 0.9499],
      ],
      acc: 0.7487,
      bwt: -0.2965,
      forgetting: 0.2965,
      params: 201474,
      seconds: 0.5384,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "fisher_ewc",
      seed: 0,
      acc_matrix: [
        [0.9995, 0.493, 0.5067, 0.4811, 0.4905],
        [0.9247, 0.9902, 0.4751, 0.4799, 0.5187],
        [0.8399, 0.9632, 0.9928, 0.4928, 0.5027],
        [0.7205, 0.797, 0.8917, 0.9968, 0.4861],
        [0.6016, 0.6197, 0.6309, 0.6956, 0.9505],
      ],
      acc: 0.6997,
      bwt: -0.3579,
      forgetting: 0.3579,
      params: 201474,
      seconds: 0.549,
      task1_acc_after_task1: 0.9995,
      check_failures: [],
    },
    {
      condition: "fisher_ewc",
      seed: 1,
      acc_matrix: [
        [0.9984, 0.4799, 0.5054, 0.4813, 0.4946],
        [0.9161, 0.9893, 0.5135, 0.4884, 0.5013],
        [0.8456, 0.923, 0.9947, 0.5122, 0.4814],
        [0.7719, 0.8592, 0.8875, 0.9952, 0.4943],
        [0.7041, 0.6918, 0.6099, 0.7209, 0.9497],
      ],
      acc: 0.7353,
      bwt: -0.3127,
      forgetting: 0.3127,
      params: 201474,
      seconds: 0.5288,
      task1_acc_after_task1: 0.9984,
      check_failures: [],
    },
    {
      condition: "fisher_ewc",
      seed: 2,
      acc_matrix: [
        [0.9986, 0.5107, 0.5117, 0.5178, 0.4906],
        [0.9436, 0.9897, 0.5234, 0.4825, 0.5017],
        [0.899, 0.948, 0.9934, 0.4912, 0.5093],
        [0.7511, 0.8467, 0.9216, 0.997, 0.5071],
        [0.6895, 0.6653, 0.6739, 0.7055, 0.951],
      ],
      acc: 0.737,
      bwt: -0.3111,
      forgetting: 0.3111,
      params: 201474,
      seconds: 0.5203,
      task1_acc_after_task1: 0.9986,
      check_failures: [],
    },
  ],
  summary: [
    { name: "finetune", mean: 0.5936, std: 0.006, n: 3, diff_vs_baseline: null, clear: null },
    { name: "error_importance", mean: 0.7508, std: 0.012, n: 3, diff_vs_baseline: 0.1571, clear: true },
    { name: "fisher_ewc", mean: 0.724, std: 0.0211, n: 3, diff_vs_baseline: 0.1304, clear: true },
  ],
  verdict: "supported",
  verdict_text:
    "error_importance lifts final accuracy from 0.594 to 0.751 (+0.157), well outside the seed-to-seed spread, and fisher_ewc reaches 0.724. Both penalties beat plain fine-tuning, so the data support an error-scaled anchor protecting earlier tasks; it does not yet beat the Fisher estimator by a clear margin. The code adds the anchor term in train_epoch as the hypothesis describes. 3 seeds, low statistical power.",
  code_matches_hypothesis: true,
  run_id: SUPPORTED_RUN,
  created_at: "2026-11-20T10:15:33",
  updated_at: "2026-11-20T10:17:02",
  code: { model: MODEL_REGION, train_task: TRAIN_REGION },
  log_tail: LOG_TAIL,
} satisfies ExperimentDetail;

export const invalidExperiment = {
  experiment_id: INVALID_ID,
  plan_id: PLAN_ID,
  direction_id: "d2",
  spec: {
    backend: "torch",
    benchmark: "permuted_mnist",
    n_tasks: 5,
    epochs_per_task: 1,
    batch_size: 128,
    conditions: INVALID_CONDITIONS,
    primary_metric: "forgetting",
    expected_direction: "lower",
    rationale:
      "Permuted MNIST keeps one output head, so forgetting is measured directly as the drop from each task's peak accuracy. The gated condition scales the learning rate of each layer by its mean output error.",
  },
  code_hash: "1ab7c93e60f4",
  lock_hash: "5e0f8a3d71b6",
  status: "invalid",
  reason:
    "Sanity check failed after 2 fix attempts: error_gated produced the same accuracy matrix as ungated on every seed, so the gate never changed an update.",
  fix_attempts: 2,
  results: [],
  summary: [],
  verdict: null,
  verdict_text: null,
  code_matches_hypothesis: null,
  run_id: INVALID_RUN,
  created_at: "2026-11-20T10:42:10",
  updated_at: "2026-11-20T10:43:25",
  code: {
    model: MODEL_REGION,
    train_task: `def train_epoch(learner: "TorchLearner", task_id: int, x: np.ndarray, y: np.ndarray) -> None:
    """One pass over shuffled (x, y) with each layer's step scaled by its last mean output error."""
    gate = float(learner.condition["params"].get("gate_threshold", 0.0))
    for i in range(0, len(x), learner.batch_size):
        bx = torch.from_numpy(x[i : i + learner.batch_size])
        by = torch.from_numpy(y[i : i + learner.batch_size]).long()
        learner.opt.zero_grad()
        nn.functional.cross_entropy(learner.net(bx), by).backward()
        for group in learner.opt.param_groups:
            group["lr"] = group["lr"] * (1.0 if gate == 0.0 else 1.0)
        learner.opt.step()
`,
  },
  log_tail: `[smoke] ungated      seed=0  forgetting=0.1711  0.3 s
[smoke] error_gated  seed=0  forgetting=0.1711  0.3 s
[check] FAIL error_gated: accuracy matrix identical to the baseline
[smoke] attempt 3 of 3 failed, giving up`,
} satisfies ExperimentDetail;

export const experiments: ExperimentDetail[] = [supportedExperiment, invalidExperiment];

export const experimentList = experiments.map((e) => ({
  experiment_id: e.experiment_id,
  plan_id: e.plan_id,
  direction_id: e.direction_id,
  status: e.status,
  verdict: e.verdict,
  created_at: e.created_at,
})) satisfies ExperimentListItem[];

function supportedSteps(): Step[] {
  idx = 0;
  const steps: Step[] = [
    llm(
      "experimenter",
      EXPERIMENTER,
      "Direction: Error-weighted consolidation of predictive coding weights\nSmallest experiment: a small MLP on Split-MNIST (5 tasks), average accuracy after the last task.",
      JSON.stringify({ benchmark: "split_mnist", n_tasks: 5, conditions: ["finetune", "error_importance", "fisher_ewc"], primary_metric: "acc" }),
      0,
      6400,
      [1850, 410],
    ),
    llm(
      "experimenter",
      EXPERIMENTER,
      "Write the model and train_task regions for each condition.",
      JSON.stringify({ model: "build_net, build_optimizer", train_task: "train_epoch with a quadratic anchor" }),
      7,
      14200,
      [3900, 1620],
    ),
    tool("splice", "spliced 2 regions into the torch skeleton", 22, 40),
    tool("static_check", "static check passed", 22.2, 60),
    tool("sandbox_smoke", "smoke failed: error_importance task1_acc_after_task1 0.50 is below 0.85", 23, 3800),
    llm(
      "experimenter",
      EXPERIMENTER,
      "The smoke test failed: the importance scores were NaN after the first task. Rewrite the regions.",
      JSON.stringify({ train_task: "importance averaged over samples, penalty applied from task 2" }),
      27,
      11800,
      [5200, 1480],
    ),
    tool("sandbox_smoke", "smoke ok: 3 conditions, all checks passed", 39.5, 2400),
    tool("sandbox_full", "full run ok: 9 runs (3 conditions x 3 seeds) in 4.1 s", 42.5, 4300),
    llm(
      "results_critic",
      "You are the Results Critic. Judge the numbers against the hypothesis and check the code tests it.",
      "Verdict decided by code: supported",
      JSON.stringify({ verdict: "supported", code_matches_hypothesis: true }),
      47.5,
      5200,
      [2400, 380],
    ),
  ];
  const final: ExperimentFinalStep = {
    idx: idx++,
    kind: "final",
    agent: "supervisor",
    input: supportedExperiment.experiment_id,
    output: supportedExperiment,
    started_at: T0 + 53,
    latency_ms: 0,
    usage: null,
  };
  return [...steps, final];
}

function invalidSteps(): Step[] {
  idx = 0;
  const fail = "smoke failed: error_gated accuracy matrix identical to the baseline";
  const steps: Step[] = [
    llm(
      "experimenter",
      EXPERIMENTER,
      "Direction: Layer-wise prediction-error gating of plasticity",
      JSON.stringify({ benchmark: "permuted_mnist", n_tasks: 5, primary_metric: "forgetting" }),
      0,
      5200,
      [1790, 380],
    ),
    llm("experimenter", EXPERIMENTER, "Write the model and train_task regions.", JSON.stringify({ train_task: "gated step" }), 6, 12400, [3800, 1500]),
    tool("splice", "spliced 2 regions into the torch skeleton", 19, 40),
    tool("static_check", "static check passed", 19.2, 60),
    tool("sandbox_smoke", fail, 20, 2900),
    llm("experimenter", EXPERIMENTER, `Fix the regions. ${fail}`, JSON.stringify({ train_task: "scale learning rate" }), 23.5, 9800, [4600, 1300]),
    tool("sandbox_smoke", fail, 34, 2700),
    llm("experimenter", EXPERIMENTER, `Fix the regions. ${fail}`, JSON.stringify({ train_task: "scale learning rate per group" }), 37.5, 9400, [4700, 1250]),
    tool("sandbox_smoke", fail, 47.5, 2700),
  ];
  const final: ExperimentFinalStep = {
    idx: idx++,
    kind: "final",
    agent: "supervisor",
    input: invalidExperiment.experiment_id,
    output: invalidExperiment,
    started_at: T0 + 51,
    latency_ms: 0,
    usage: null,
  };
  return [...steps, final];
}

function recordedRun(
  run_id: string,
  question: string,
  created_at: string,
  steps: Step[],
): Run {
  const llms = steps.filter((s) => s.kind === "llm");
  return {
    run_id,
    question,
    created_at,
    config: { kind: "experiment" },
    steps,
    totals: {
      llm_calls: llms.length,
      cached_calls: 0,
      tool_calls: steps.filter((s) => s.kind === "tool").length,
      input_tokens: llms.reduce((a, s) => a + (s.usage?.input_tokens ?? 0), 0),
      output_tokens: llms.reduce((a, s) => a + (s.usage?.output_tokens ?? 0), 0),
      latency_ms: Math.round((steps[steps.length - 1].started_at - steps[0].started_at) * 1000),
    },
  };
}

const DIRECTION_TITLES: Record<string, string> = {
  d1: "Error-weighted consolidation of predictive coding weights",
  d2: "Layer-wise prediction-error gating of plasticity",
};

/** Recorded experiment runs, newest first, each with the record its stream ends with. */
export const experimentRuns = [
  {
    run: recordedRun(INVALID_RUN, `Experiment: ${DIRECTION_TITLES.d2}`, invalidExperiment.created_at, invalidSteps()),
    record: invalidExperiment,
  },
  {
    run: recordedRun(SUPPORTED_RUN, `Experiment: ${DIRECTION_TITLES.d1}`, supportedExperiment.created_at, supportedSteps()),
    record: supportedExperiment,
  },
];
