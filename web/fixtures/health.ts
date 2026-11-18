import type { Health } from "../lib/types";

const fixture = {
  "provider": "example-provider",
  "model": "example-model-1",
  "docs": 5,
  "chunks": 212,
  "replay": false,
  "active_run_id": null
} satisfies Health;

export default fixture;
