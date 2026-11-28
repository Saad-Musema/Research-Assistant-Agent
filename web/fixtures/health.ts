import type { Health } from "../lib/types";

const fixture = {
  provider: "openai_compat",
  model: "nvidia/nemotron-3-ultra-550b-a55b:free",
  docs: 12,
  chunks: 1486,
  replay: false,
  active_run_id: null,
  active_kind: null,
  active_plan_id: null,
  active_experiment_id: null,
  experiments_ready: true,
} satisfies Health;

export default fixture;
