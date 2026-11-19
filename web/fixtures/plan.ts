import type { Direction, Evidence, LlmStep, PlanFinalStep, PlanSummary, ResearchPlan, Step, ToolStep } from "../lib/types";

const MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free";
const SOURCE_RUN = "20261118-200358-b345b2";

const evidence = [
  {
    eid: "E1",
    chunk_id: "2407.17305:c0031",
    doc_id: "2407.17305",
    title: "Continual Learning with Hebbian Plasticity in Sparse and Predictive Coding Networks: A Survey and Perspective",
    page: 5,
    source: "library",
    text: "In Section 2.2 we provide an illustrative experiment clearly showing the usefulness of Sparse and Predictive Coding networks for Continual Learning. Hebbian plasticity is local, so each synapse updates from signals available at its own pre- and post-synaptic units, which limits interference between tasks.",
  },
  {
    eid: "E2",
    chunk_id: "1612.00796:c0012",
    doc_id: "1612.00796",
    title: "Overcoming catastrophic forgetting in neural networks",
    page: 3,
    source: "library",
    text: "Elastic weight consolidation slows down learning on certain weights based on how important they are to previously seen tasks. The importance of each parameter is estimated by the diagonal of the Fisher information matrix, and a quadratic penalty anchors the weights to their values after the earlier task.",
  },
  {
    eid: "E3",
    chunk_id: "1703.04200:c0009",
    doc_id: "1703.04200",
    title: "Continual Learning Through Synaptic Intelligence",
    page: 2,
    source: "library",
    text: "Synaptic Intelligence keeps an online estimate of each parameter's contribution to the change in loss along the training trajectory, and penalises changes to parameters with a large accumulated contribution when a new task arrives.",
  },
  {
    eid: "E4",
    chunk_id: "2006.04182:c0044",
    doc_id: "2006.04182",
    title: "Predictive Coding Approximates Backprop along Arbitrary Computation Graphs",
    page: 4,
    source: "library",
    text: "Each layer holds a value node and a prediction-error node. Inference relaxes the value nodes until the errors settle, after which a purely local Hebbian-style update of the weights approximates the backpropagation gradient on arbitrary computation graphs.",
  },
  {
    eid: "E5",
    chunk_id: "1904.07734:c0021",
    doc_id: "1904.07734",
    title: "Three scenarios for continual learning",
    page: 3,
    source: "library",
    text: "In the class-incremental scenario the model must infer the task identity itself. Regularisation-based methods such as EWC and SI fail in this scenario unless a replay mechanism supplies samples from the earlier classes.",
  },
  {
    eid: "E6",
    chunk_id: "1810.09391:c0017",
    doc_id: "1810.09391",
    title: "A neuro-inspired architecture for unsupervised continual learning based on online clustering and hierarchical predictive coding",
    page: 4,
    source: "library",
    text: "The architecture uses the reconstruction error of a hierarchical predictive coding network as a signal for when the input distribution changes, and spawns a new cluster when the error exceeds a running threshold.",
  },
  {
    eid: "E7",
    chunk_id: "2109.08063:c0026",
    doc_id: "2109.08063",
    title: "Associative Memories via Predictive Coding",
    page: 6,
    source: "library",
    text: "Predictive coding networks retrieve stored patterns from corrupted cues by running inference to minimise the total prediction error, and their recall holds up with more stored patterns than comparable auto-associative baselines.",
  },
  {
    eid: "E8",
    chunk_id: "1706.08840:c0033",
    doc_id: "1706.08840",
    title: "Gradient Episodic Memory for Continual Learning",
    page: 5,
    source: "library",
    text: "GEM stores a small episodic memory per task and projects the update so that the loss on stored examples from earlier tasks does not increase, which also permits positive backward transfer.",
  },
] satisfies Evidence[];

export const plan = {
  plan_id: "plan-20261119-091204-7c1e4a",
  goal: "Propose research directions that use predictive coding to reduce catastrophic forgetting in continual learning",
  source_run_ids: [SOURCE_RUN],
  run_id: "20261119-091204-pl7c1e",
  created_at: "2026-11-19T09:12:04",
  updated_at: "2026-11-19T09:13:41",
  degraded_reason: null,
  evidence,
  directions: [
    {
      id: "d1",
      title: "Error-weighted consolidation of predictive coding weights",
      summary:
        "Anchor each weight of a predictive coding network in proportion to the prediction error it absorbed on earlier tasks, so the anchor strength comes from the inference dynamics instead of a separate Fisher estimate.",
      hypothesis:
        "Weights whose layers carried large settled prediction errors on task A are the ones that matter for A, so a quadratic penalty scaled by accumulated error protects task A at least as well as a Fisher-based penalty, at lower cost.",
      falsifying_experiment:
        "Train on Split-MNIST and Split-CIFAR-10 in sequence with identical architectures. If the error-weighted penalty does not retain at least the average accuracy of the Fisher penalty (within one standard deviation over five seeds), the hypothesis is false.",
      smallest_experiment:
        "A 3-layer predictive coding MLP on Split-MNIST (5 tasks), one seed grid over the penalty strength, comparing average accuracy after the last task.",
      baselines: ["Fine-tuning", "EWC (diagonal Fisher)", "Synaptic Intelligence"],
      metrics: ["Average accuracy after last task", "Backward transfer", "Wall-clock per task"],
      ablations: ["Penalty from error magnitude only", "Penalty from error variance", "Per-layer vs global scaling"],
      confounds: ["Inference steps change the settled error", "Penalty strength tuned per method", "Task order"],
      eids: ["E2", "E3", "E4"],
      novelty: {
        verdict: "done_before",
        reason:
          "EWC already scales a quadratic anchor by a per-parameter importance estimate. Replacing the Fisher diagonal with an error-based importance changes the estimator, not the mechanism the direction relies on.",
        eids: ["E2"],
        scope: "library+arxiv",
      },
      prior_work: [
        {
          doc_id: "1612.00796",
          title: "Overcoming catastrophic forgetting in neural networks",
          eids: ["E2"],
          how_it_differs:
            "Uses the Fisher information diagonal as importance. The proposal swaps in an error-based importance, which is a different estimator for the same penalty.",
        },
        {
          doc_id: "1703.04200",
          title: "Continual Learning Through Synaptic Intelligence",
          eids: ["E3"],
          how_it_differs:
            "Accumulates importance online along the training path, which is also an alternative estimator for the same quadratic penalty.",
        },
      ],
      status: "draft",
      note: null,
    },
    {
      id: "d2",
      title: "Layer-wise prediction-error gating of plasticity",
      summary:
        "Let each layer's settled prediction error gate its own learning rate, freezing layers that already explain the incoming data well and spending plasticity only where the error is high.",
      hypothesis:
        "Gating the local update by the layer's settled error reduces interference, because layers that already predict the new inputs are left unchanged and only the layers that disagree adapt.",
      falsifying_experiment:
        "On Permuted-MNIST with 10 tasks, compare gated and ungated predictive coding networks at equal compute. If forgetting (average drop from peak accuracy) is not lower for the gated model across five seeds, the hypothesis is false.",
      smallest_experiment:
        "One gated vs one ungated predictive coding MLP on a 5-task Permuted-MNIST stream, three seeds, with the gate set by a fixed error threshold.",
      baselines: ["Ungated predictive coding", "Backprop MLP with the same width", "Hebbian-only layer freezing"],
      metrics: ["Forgetting (drop from peak)", "Average accuracy", "Fraction of layers updated per step"],
      ablations: ["Soft gate vs hard threshold", "Gate on error vs on activity", "Gate per layer vs per unit"],
      confounds: ["Effective learning rate shrinks with the gate", "Permuted-MNIST is easy", "Threshold tuned on the test stream"],
      eids: ["E1", "E4", "E6"],
      novelty: {
        verdict: "incremental",
        reason:
          "The survey covers error-driven plasticity control in sparse and predictive coding networks, but not gating per layer at inference time against a forgetting metric, so the contribution is a narrower variant.",
        eids: ["E1"],
        scope: "library+arxiv",
      },
      prior_work: [
        {
          doc_id: "2407.17305",
          title: "Continual Learning with Hebbian Plasticity in Sparse and Predictive Coding Networks: A Survey and Perspective",
          eids: ["E1"],
          how_it_differs:
            "Surveys Hebbian and predictive coding continual learners and the role of local plasticity. It does not evaluate a per-layer error gate against a forgetting metric.",
        },
      ],
      status: "draft",
      note: null,
    },
    {
      id: "d3",
      title: "Free-energy surprise as a task-boundary signal for replay-free class-incremental learning",
      summary:
        "Use the network's own settled free energy as a boundary-free detector for distribution shift, and trigger consolidation only when surprise stays high, so class-incremental learning needs no task labels and no replay buffer.",
      hypothesis:
        "A sustained rise in settled free energy separates new-class batches from old-class batches reliably enough to schedule consolidation, which recovers most of the accuracy that regularisation methods lose in the class-incremental scenario.",
      falsifying_experiment:
        "On Split-CIFAR-100 in the class-incremental scenario without task labels, run the surprise-triggered method and a fixed-schedule consolidation control. If the triggered method does not beat the control by at least 3 accuracy points over five seeds, the hypothesis is false.",
      smallest_experiment:
        "Free energy traces on Split-MNIST with a known boundary every 2,000 steps, checking that a threshold on the running mean detects each boundary within 100 steps.",
      baselines: ["EWC with oracle task boundaries", "Fixed-schedule consolidation", "Gradient Episodic Memory"],
      metrics: ["Boundary detection delay", "Class-incremental accuracy", "False trigger rate"],
      ablations: ["Surprise from free energy vs reconstruction error", "Running mean window", "Consolidation strength after a trigger"],
      confounds: ["Class imbalance inflates surprise", "Label-free detection depends on augmentation", "Running threshold drifts over a long stream"],
      eids: ["E5", "E6", "E7"],
      novelty: {
        verdict: "novel",
        reason:
          "The closest work uses reconstruction error to spawn clusters in an unsupervised setting. None of the retrieved papers uses a predictive coding network's free energy to schedule consolidation in the class-incremental scenario.",
        eids: ["E6"],
        scope: "library+arxiv",
      },
      prior_work: [
        {
          doc_id: "1810.09391",
          title:
            "A neuro-inspired architecture for unsupervised continual learning based on online clustering and hierarchical predictive coding",
          eids: ["E6"],
          how_it_differs:
            "Spawns clusters from reconstruction error without supervised classes or consolidation. The proposal triggers weight consolidation from free energy and is scored on class-incremental accuracy.",
        },
      ],
      status: "approved",
      note: "Start here. Needs a boundary-free Split-CIFAR run before committing to the full grid.",
    },
  ],
} satisfies ResearchPlan;

const directions: Direction[] = plan.directions;

export const planSummaries = [
  {
    plan_id: plan.plan_id,
    goal: plan.goal,
    created_at: plan.created_at,
    n_directions: plan.directions.length,
    approved: directions.filter((d) => d.status === "approved").length,
    rejected: directions.filter((d) => d.status === "rejected").length,
  },
] satisfies PlanSummary[];

// A plan run in recorded form: reuse the evidence of a finished brief, propose, then check novelty.
const T0 = 1795079524.0;
let idx = 0;
const usage = (i: number, o: number) => ({ input_tokens: i, output_tokens: o });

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

function tool(agent: string, name: string, args: Record<string, unknown>, output: string, at: number, ms: number): ToolStep {
  return {
    idx: idx++,
    kind: "tool",
    agent,
    input: { name, arguments: args },
    output,
    started_at: T0 + at,
    latency_ms: ms,
    usage: null,
  };
}

const STRATEGIST = "You are the Strategist of a research crew. Propose falsifiable research directions grounded in the cited evidence.";
const NOVELTY_QUERY = "Write short search queries that would find the closest prior work to this direction.";
const NOVELTY_JUDGE = "Judge whether the direction is done before, incremental, or novel against the retrieved evidence.";

function check(n: number, d: (typeof plan.directions)[number], queries: string[], at: number): Step[] {
  const out: Step[] = [];
  out.push(
    llm("novelty", NOVELTY_QUERY, d.title, JSON.stringify({ queries }), at, 1800, [420, 60]),
  );
  queries.forEach((q, i) => {
    out.push(
      tool("novelty", "search_library", { query: q, k: 6, max_per_doc: 2 }, `6 passages: E${n}, E${n + 1}`, at + 2 + i * 2, 380),
    );
    out.push(
      tool("novelty", "search_arxiv", { query: q, max_results: 3 }, "3 abstracts: E9, E10, E11", at + 2.4 + i * 2, 1100),
    );
  });
  out.push(
    llm(
      "novelty",
      NOVELTY_JUDGE,
      `Direction:\n${d.title}\n\nRetrieved evidence`,
      JSON.stringify({ verdict: d.novelty.verdict, reason: d.novelty.reason }),
      at + 7,
      3200,
      [2600, 240],
    ),
  );
  return out;
}

const [d1, d2, d3] = plan.directions;

const planFinal: PlanFinalStep = {
  idx: 0,
  kind: "final",
  agent: "supervisor",
  input: plan.goal,
  output: plan,
  started_at: T0 + 58,
  latency_ms: 5,
  usage: null,
};

export const planSteps: Step[] = [
  tool("librarian", "reuse_evidence", { run_ids: [SOURCE_RUN] }, "8 passages reused", 0, 40),
  llm(
    "strategist",
    STRATEGIST,
    `Goal: ${plan.goal}\n\n<evidence ...>`,
    JSON.stringify({ directions: plan.directions.map((d) => ({ id: d.id, title: d.title })) }),
    1,
    9400,
    [3100, 1840],
  ),
  ...check(1, d1, ["error-weighted consolidation predictive coding", "importance-weighted regularisation catastrophic forgetting"], 11),
  ...check(3, d2, ["prediction error gating plasticity continual learning", "layer-wise learning rate predictive coding forgetting"], 24),
  ...check(5, d3, ["free energy task boundary detection continual learning", "replay-free class-incremental predictive coding"], 38),
].map((s, i) => ({ ...s, idx: i })) as Step[];

planFinal.idx = planSteps.length;
planSteps.push(planFinal);

/** Recorded plan run for the fixture-mode live replay. */
export const planRun = { run_id: plan.run_id, plan_id: plan.plan_id, steps: planSteps };
