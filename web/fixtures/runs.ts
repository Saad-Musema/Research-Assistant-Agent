import type { RunSummary } from "../lib/types";

const fixture = [
  {
    "run_id": "run-20261118-101403-a1b2c3",
    "question": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
    "created_at": "2026-11-18T10:14:03Z",
    "status": "partial",
    "totals": {
      "llm_calls": 9,
      "cached_calls": 1,
      "tool_calls": 3,
      "input_tokens": 14277,
      "output_tokens": 1795,
      "latency_ms": 36305
    }
  },
  {
    "run_id": "run-20261118-093211-d4e5f6",
    "question": "What forgetting metrics are used to evaluate continual learning methods?",
    "created_at": "2026-11-18T09:32:11Z",
    "status": "supported",
    "totals": {
      "llm_calls": 5,
      "cached_calls": 0,
      "tool_calls": 4,
      "input_tokens": 9120,
      "output_tokens": 1480,
      "latency_ms": 11340
    }
  },
  {
    "run_id": "run-20261117-163905-0a9b8c",
    "question": "Which paper first proposed a quantum-annealing optimiser for transformers?",
    "created_at": "2026-11-17T16:39:05Z",
    "status": "refused",
    "totals": {
      "llm_calls": 3,
      "cached_calls": 0,
      "tool_calls": 3,
      "input_tokens": 4210,
      "output_tokens": 530,
      "latency_ms": 6780
    }
  },
  {
    "run_id": "run-20261117-120044-77aa11",
    "question": "How does replay interact with weight regularisation?",
    "created_at": "2026-11-17T12:00:44Z",
    "status": null,
    "totals": {
      "llm_calls": 2,
      "cached_calls": 0,
      "tool_calls": 1,
      "input_tokens": 2300,
      "output_tokens": 240,
      "latency_ms": 3100
    }
  }
] satisfies RunSummary[];

export default fixture;
