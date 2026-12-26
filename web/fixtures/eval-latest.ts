import type { EvalReport } from "../lib/types";

const fixture = {
  "config": {
    "provider": "openai_compat",
    "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "arxiv_enabled": false
  },
  "repeats": 2,
  "n_items": 4,
  "per_item": [
    {
      "item_id": "pc-cl-combined",
      "repeat": 0,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 0.8,
      "refusal_correct": null,
      "latency_ms": 71300,
      "input_tokens": 34803,
      "output_tokens": 2568,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": "20261118-200358-b345b2",
      "error": null
    },
    {
      "item_id": "pc-cl-combined",
      "repeat": 1,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 0.8,
      "refusal_correct": null,
      "latency_ms": 1900,
      "input_tokens": 34803,
      "output_tokens": 2568,
      "llm_calls": 9,
      "cached_calls": 9,
      "degraded": null,
      "run_id": "20261118-200649-ef57c2",
      "error": null
    },
    {
      "item_id": "ewc-vs-si",
      "repeat": 0,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 0.75,
      "refusal_correct": null,
      "latency_ms": 58200,
      "input_tokens": 41200,
      "output_tokens": 3100,
      "llm_calls": 12,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    },
    {
      "item_id": "ewc-vs-si",
      "repeat": 1,
      "status": "supported",
      "doc_recall": 0.5,
      "citation_validity": 1.0,
      "citation_precision": 0.67,
      "refusal_correct": null,
      "latency_ms": 61400,
      "input_tokens": 40100,
      "output_tokens": 3000,
      "llm_calls": 12,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    },
    {
      "item_id": "crag-actions",
      "repeat": 0,
      "status": "supported",
      "doc_recall": 1.0,
      "citation_validity": 1.0,
      "citation_precision": 1.0,
      "refusal_correct": null,
      "latency_ms": 39800,
      "input_tokens": 22900,
      "output_tokens": 1700,
      "llm_calls": 8,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    },
    {
      "item_id": "crag-actions",
      "repeat": 1,
      "status": "partial",
      "doc_recall": 1.0,
      "citation_validity": 0.83,
      "citation_precision": 0.71,
      "refusal_correct": null,
      "latency_ms": 44100,
      "input_tokens": 24300,
      "output_tokens": 1900,
      "llm_calls": 9,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    },
    {
      "item_id": "neg-mamba",
      "repeat": 0,
      "status": "refused",
      "doc_recall": null,
      "citation_validity": null,
      "citation_precision": null,
      "refusal_correct": 1.0,
      "latency_ms": 36200,
      "input_tokens": 19800,
      "output_tokens": 1100,
      "llm_calls": 7,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    },
    {
      "item_id": "neg-mamba",
      "repeat": 1,
      "status": "partial",
      "doc_recall": null,
      "citation_validity": 0.5,
      "citation_precision": null,
      "refusal_correct": 0.0,
      "latency_ms": 52900,
      "input_tokens": 28700,
      "output_tokens": 2400,
      "llm_calls": 10,
      "cached_calls": 0,
      "degraded": null,
      "run_id": null,
      "error": null
    }
  ],
  "summary": {
    "refusal_correct": {
      "mean": 0.5,
      "std": 0.5,
      "n": 2
    },
    "doc_recall": {
      "mean": 0.92,
      "std": 0.19,
      "n": 6
    },
    "citation_validity": {
      "mean": 0.9,
      "std": 0.18,
      "n": 7
    },
    "citation_precision": {
      "mean": 0.79,
      "std": 0.11,
      "n": 6
    },
    "latency_p50_ms": 52900,
    "latency_p95_ms": 71300,
    "mean_input_tokens": 30826,
    "mean_output_tokens": 2292,
    "degraded": 0,
    "cached_fraction": 0.12,
    "errors": 0
  }
} satisfies EvalReport;

export default fixture;
