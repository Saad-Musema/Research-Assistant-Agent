import type { EvalReport } from "../lib/types";

const fixture = {
  "config": {
    "provider": "example-provider",
    "model": "example-model-1",
    "arxiv_enabled": false
  },
  "repeats": 2,
  "n_items": 4,
  "per_item": [
    {
      "item_id": "q-pc-cl",
      "repeat": 0,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 0.75,
      "refusal_correct": null,
      "latency_ms": 14200,
      "input_tokens": 11800,
      "output_tokens": 1650,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-001",
      "error": null
    },
    {
      "item_id": "q-pc-cl",
      "repeat": 1,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 0.75,
      "refusal_correct": null,
      "latency_ms": 13100,
      "input_tokens": 11500,
      "output_tokens": 1590,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-002",
      "error": null
    },
    {
      "item_id": "q-metrics",
      "repeat": 0,
      "status": "supported",
      "doc_recall": 0.67,
      "citation_validity": 1.0,
      "citation_precision": 1.0,
      "refusal_correct": null,
      "latency_ms": 11300,
      "input_tokens": 9100,
      "output_tokens": 1480,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-003",
      "error": null
    },
    {
      "item_id": "q-metrics",
      "repeat": 1,
      "status": "partial",
      "doc_recall": 0.67,
      "citation_validity": 0.9,
      "citation_precision": 0.8,
      "refusal_correct": null,
      "latency_ms": 12050,
      "input_tokens": 9300,
      "output_tokens": 1510,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-004",
      "error": null
    },
    {
      "item_id": "q-replay-reg",
      "repeat": 0,
      "status": "partial",
      "doc_recall": 0.5,
      "citation_validity": 1.0,
      "citation_precision": 0.67,
      "refusal_correct": null,
      "latency_ms": 15800,
      "input_tokens": 12400,
      "output_tokens": 1720,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-005",
      "error": null
    },
    {
      "item_id": "q-replay-reg",
      "repeat": 1,
      "status": "supported",
      "doc_recall": 0.75,
      "citation_validity": 1.0,
      "citation_precision": 0.75,
      "refusal_correct": null,
      "latency_ms": 14900,
      "input_tokens": 12100,
      "output_tokens": 1700,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-006",
      "error": null
    },
    {
      "item_id": "q-unanswerable",
      "repeat": 0,
      "status": "refused",
      "doc_recall": null,
      "citation_validity": null,
      "citation_precision": null,
      "refusal_correct": 1.0,
      "latency_ms": 6800,
      "input_tokens": 4200,
      "output_tokens": 530,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-007",
      "error": null
    },
    {
      "item_id": "q-unanswerable",
      "repeat": 1,
      "status": "supported",
      "doc_recall": null,
      "citation_validity": 0.5,
      "citation_precision": null,
      "refusal_correct": 0.0,
      "latency_ms": 9900,
      "input_tokens": 6100,
      "output_tokens": 880,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "run-eval-008",
      "error": null
    }
  ],
  "summary": {
    "refusal_correct": {
      "mean": 0.5,
      "std": 0.71,
      "n": 2
    },
    "doc_recall": {
      "mean": 0.77,
      "std": 0.2,
      "n": 6
    },
    "citation_validity": {
      "mean": 0.9,
      "std": 0.22,
      "n": 7
    },
    "citation_precision": {
      "mean": 0.79,
      "std": 0.12,
      "n": 6
    },
    "latency_p50_ms": 13100,
    "latency_p95_ms": 15600,
    "mean_input_tokens": 5200,
    "mean_output_tokens": 840,
    "degraded": 0,
    "cached_fraction": 0,
    "errors": 0
  }
} satisfies EvalReport;

export default fixture;
