import type { RunDetail } from "../lib/types";

const fixture = {
  "run": {
    "run_id": "run-20261118-101403-a1b2c3",
    "question": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
    "created_at": "2026-11-18T10:14:03Z",
    "config": {
      "provider": "example-provider",
      "model": "example-model-1",
      "arxiv_enabled": true,
      "max_steps": 12
    },
    "steps": [
      {
        "idx": 0,
        "kind": "llm",
        "agent": "planner",
        "input": [
          {
            "role": "system",
            "content": "Decompose the research question into 1-4 sub-questions and pick a route for each.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "{\"sub_questions\": [{\"id\": \"q1\", \"text\": \"Which works train predictive coding networks on sequential tasks?\", \"route\": \"library\"}, {\"id\": \"q2\", \"text\": \"Which benchmarks and forgetting metrics do they report?\", \"route\": \"library\"}, {\"id\": \"q3\", \"text\": \"Are there recent preprints on replay or regularisation with predictive coding?\", \"route\": \"arxiv\"}], \"needs_comparison\": true}",
          "tool_calls": [],
          "usage": {
            "input_tokens": 512,
            "output_tokens": 164
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000443.0,
        "latency_ms": 1850,
        "usage": {
          "input_tokens": 512,
          "output_tokens": 164
        }
      },
      {
        "idx": 1,
        "kind": "plan",
        "agent": "supervisor",
        "input": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
        "output": {
          "sub_questions": [
            {
              "id": "q1",
              "text": "Which works train predictive coding networks on sequential tasks?",
              "route": "library"
            },
            {
              "id": "q2",
              "text": "Which benchmarks and forgetting metrics do they report?",
              "route": "library"
            },
            {
              "id": "q3",
              "text": "Are there recent preprints on replay or regularisation with predictive coding?",
              "route": "arxiv"
            }
          ],
          "needs_comparison": true
        },
        "started_at": 1795000444.85,
        "latency_ms": 1900,
        "usage": null
      },
      {
        "idx": 2,
        "kind": "llm",
        "agent": "librarian",
        "input": [
          {
            "role": "system",
            "content": "You are the Librarian. Search the local library with your tools.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Find passages on predictive coding and forgetting in the local library.",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "",
          "tool_calls": [
            {
              "id": "call_1",
              "name": "search_library",
              "arguments": {
                "query": "predictive coding catastrophic forgetting continual learning",
                "k": 6
              }
            }
          ],
          "usage": {
            "input_tokens": 820,
            "output_tokens": 48
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000446.75,
        "latency_ms": 1100,
        "usage": {
          "input_tokens": 820,
          "output_tokens": 48
        }
      },
      {
        "idx": 3,
        "kind": "tool",
        "agent": "librarian",
        "input": {
          "name": "search_library",
          "arguments": {
            "query": "predictive coding catastrophic forgetting continual learning",
            "k": 6
          }
        },
        "output": "[E1] Example Paper A, p.4: On a split image benchmark, the predictive coding network forgot less ...\n[E4] Example Paper D, p.9: Across model sizes, the advantage of energy-based training ...",
        "started_at": 1795000447.85,
        "latency_ms": 85,
        "usage": null
      },
      {
        "idx": 4,
        "kind": "llm",
        "agent": "librarian",
        "input": [
          {
            "role": "system",
            "content": "You are the Librarian. Search the local library with your tools.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Find passages on predictive coding and forgetting in the local library.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "tool",
            "content": "[E1] ... [E4] ...",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "",
          "tool_calls": [
            {
              "id": "call_2",
              "name": "search_library",
              "arguments": {
                "query": "local learning rules task interference",
                "k": 6
              }
            }
          ],
          "usage": {
            "input_tokens": 1180,
            "output_tokens": 52
          },
          "model": "example-model-1",
          "cached": true
        },
        "started_at": 1795000447.935,
        "latency_ms": 0,
        "usage": {
          "input_tokens": 1180,
          "output_tokens": 52
        }
      },
      {
        "idx": 5,
        "kind": "tool",
        "agent": "librarian",
        "input": {
          "name": "search_library",
          "arguments": {
            "query": "local learning rules task interference",
            "k": 6
          }
        },
        "output": "[E2] Example Paper B, p.7: Because each layer updates from a locally computed prediction error ...",
        "started_at": 1795000447.935,
        "latency_ms": 70,
        "usage": null
      },
      {
        "idx": 6,
        "kind": "llm",
        "agent": "librarian",
        "input": [
          {
            "role": "system",
            "content": "You are the Librarian. Search the local library with your tools.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Find passages on predictive coding and forgetting in the local library.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "tool",
            "content": "[E2] ...",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "Found 3 relevant passages across 3 documents.",
          "tool_calls": [],
          "usage": {
            "input_tokens": 1480,
            "output_tokens": 96
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000448.005,
        "latency_ms": 1300,
        "usage": {
          "input_tokens": 1480,
          "output_tokens": 96
        }
      },
      {
        "idx": 7,
        "kind": "handoff",
        "agent": "librarian",
        "input": {
          "task_id": "t1",
          "agent": "librarian",
          "instruction": "Find passages on predictive coding and forgetting in the local library.",
          "sub_question_id": "q1"
        },
        "output": {
          "task_id": "t1",
          "agent": "librarian",
          "summary": "Found 3 relevant passages across 3 documents.",
          "evidence_ids": [
            "E1",
            "E2",
            "E4"
          ],
          "ok": true,
          "error": null
        },
        "started_at": 1795000449.305,
        "latency_ms": 4700,
        "usage": null
      },
      {
        "idx": 8,
        "kind": "llm",
        "agent": "scout",
        "input": [
          {
            "role": "system",
            "content": "You are the Scout. Search arXiv.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Search arXiv for replay or regularisation combined with predictive coding.",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "",
          "tool_calls": [
            {
              "id": "call_3",
              "name": "search_arxiv",
              "arguments": {
                "query": "predictive coding continual learning replay",
                "max_results": 5
              }
            }
          ],
          "usage": {
            "input_tokens": 700,
            "output_tokens": 44
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000454.005,
        "latency_ms": 950,
        "usage": {
          "input_tokens": 700,
          "output_tokens": 44
        }
      },
      {
        "idx": 9,
        "kind": "tool",
        "agent": "scout",
        "input": {
          "name": "search_arxiv",
          "arguments": {
            "query": "predictive coding continual learning replay",
            "max_results": 5
          }
        },
        "output": "5 results. Top: Example Paper C: Replay-Augmented Predictive Coding (placeholder entry).",
        "started_at": 1795000454.955,
        "latency_ms": 1200,
        "usage": null
      },
      {
        "idx": 10,
        "kind": "llm",
        "agent": "scout",
        "input": [
          {
            "role": "system",
            "content": "You are the Scout. Search arXiv.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Search arXiv for replay or regularisation combined with predictive coding.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "tool",
            "content": "5 results. ...",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "Found 1 relevant preprint.",
          "tool_calls": [],
          "usage": {
            "input_tokens": 1210,
            "output_tokens": 71
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000456.155,
        "latency_ms": 1000,
        "usage": {
          "input_tokens": 1210,
          "output_tokens": 71
        }
      },
      {
        "idx": 11,
        "kind": "handoff",
        "agent": "scout",
        "input": {
          "task_id": "t2",
          "agent": "scout",
          "instruction": "Search arXiv for replay or regularisation combined with predictive coding.",
          "sub_question_id": "q3"
        },
        "output": {
          "task_id": "t2",
          "agent": "scout",
          "summary": "Found 1 relevant preprint.",
          "evidence_ids": [
            "E3"
          ],
          "ok": true,
          "error": null
        },
        "started_at": 1795000457.155,
        "latency_ms": 3300,
        "usage": null
      },
      {
        "idx": 12,
        "kind": "llm",
        "agent": "analyst",
        "input": [
          {
            "role": "system",
            "content": "Extract method, data and result for each evidence item.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Compare method, data and result across E1-E4.",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "{\"rows\": [{\"paper\": \"Example Paper A\", \"method\": \"Predictive coding, sequential training\", \"data\": \"Split image benchmark, 5 tasks\", \"result\": \"Lower forgetting than matched backprop; gap narrows with more tasks\", \"eids\": [\"E1\"]}, {\"paper\": \"Example Paper B\", \"method\": \"Local error signals (analysis)\", \"data\": \"Small multilayer networks\", \"result\": \"Argues fewer off-task weight changes\", \"eids\": [\"E2\"]}, {\"paper\": \"Example Paper C\", \"method\": \"Predictive coding + replay buffer\", \"data\": \"Sequential benchmarks\", \"result\": \"Closes most of the remaining forgetting gap\", \"eids\": [\"E3\"]}, {\"paper\": \"Example Paper D\", \"method\": \"Energy-based training (benchmark)\", \"data\": \"Several model widths\", \"result\": \"Small advantage that shrinks at larger widths\", \"eids\": [\"E4\"]}]}",
          "tool_calls": [],
          "usage": {
            "input_tokens": 2380,
            "output_tokens": 410
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000460.455,
        "latency_ms": 3200,
        "usage": {
          "input_tokens": 2380,
          "output_tokens": 410
        }
      },
      {
        "idx": 13,
        "kind": "handoff",
        "agent": "analyst",
        "input": {
          "task_id": "t3",
          "agent": "analyst",
          "instruction": "Compare method, data and result across E1-E4.",
          "sub_question_id": "q2"
        },
        "output": {
          "task_id": "t3",
          "agent": "analyst",
          "summary": "Built a four-row comparison.",
          "evidence_ids": [
            "E1",
            "E2",
            "E3",
            "E4"
          ],
          "ok": true,
          "error": null
        },
        "started_at": 1795000463.655,
        "latency_ms": 3250,
        "usage": null
      },
      {
        "idx": 14,
        "kind": "llm",
        "agent": "writer",
        "input": [
          {
            "role": "system",
            "content": "Write a cited answer. Cite every claim as [E#].",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "{\"answer_markdown\": \"**Partly, at small scale.** Predictive coding networks trained on tasks in sequence show less forgetting than a matched backpropagation baseline on a split image benchmark [E1], and the use of local error signals is argued to reduce interference between tasks [E2]. Adding a small replay buffer to predictive coding is reported to close most of the remaining gap [E3]. A benchmarking study cautions that the advantage shrinks as models get wider [E4, E1].\\n\\n## What the sources say\\n\\n- **Evidence for reduced forgetting:** lower forgetting than a matched baseline in sequential split tasks [E1].\\n- **Proposed mechanism:** layer-local prediction errors perturb fewer weights outside the layers a task drives [E2].\\n- **Combination with replay:** a small buffer mixed into inference closes much of the residual gap [E3].\\n- **Caveat:** the benefit is small and may not hold at larger widths [E4].\\n\\nThe retrieved passages do not establish that predictive coding *eliminates* forgetting, and none of them covers class-incremental settings.\", \"claims\": [{\"text\": \"Predictive coding forgets less than a matched baseline.\", \"eids\": [\"E1\"]}, {\"text\": \"Predictive coding consistently outperforms backpropagation.\", \"eids\": [\"E4\", \"E1\"]}], \"gaps\": [\"No retrieved source evaluates predictive coding on class-incremental benchmarks beyond small image datasets.\", \"No compute-matched comparison against regularisation methods (e.g. EWC) was found.\"], \"refused\": false}",
          "tool_calls": [],
          "usage": {
            "input_tokens": 2890,
            "output_tokens": 622
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000466.905,
        "latency_ms": 4100,
        "usage": {
          "input_tokens": 2890,
          "output_tokens": 622
        }
      },
      {
        "idx": 15,
        "kind": "handoff",
        "agent": "writer",
        "input": {
          "task_id": "t4",
          "agent": "writer",
          "instruction": "Write a cited answer to the question using the evidence.",
          "sub_question_id": null
        },
        "output": {
          "task_id": "t4",
          "agent": "writer",
          "summary": "Drafted answer with 4 citations.",
          "evidence_ids": [
            "E1",
            "E2",
            "E3",
            "E4"
          ],
          "ok": true,
          "error": null
        },
        "started_at": 1795000471.005,
        "latency_ms": 4150,
        "usage": null
      },
      {
        "idx": 16,
        "kind": "llm",
        "agent": "critic",
        "input": [
          {
            "role": "system",
            "content": "Judge each claim against its cited evidence.",
            "tool_calls": [],
            "tool_call_id": null
          },
          {
            "role": "user",
            "content": "Claims: ...",
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "output": {
          "text": "{\"verdicts\": [{\"claim\": \"Predictive coding forgets less than a matched baseline.\", \"supported\": true, \"reason\": \"E1 reports lower forgetting on a split benchmark.\", \"follow_up_query\": null}, {\"claim\": \"Predictive coding consistently outperforms backpropagation.\", \"supported\": false, \"reason\": \"E4 reports a shrinking advantage at larger widths.\", \"follow_up_query\": \"predictive coding vs backpropagation larger models forgetting\"}], \"invalid_citations\": [], \"quote_mismatches\": []}",
          "tool_calls": [],
          "usage": {
            "input_tokens": 3105,
            "output_tokens": 288
          },
          "model": "example-model-1",
          "cached": false
        },
        "started_at": 1795000475.155,
        "latency_ms": 2050,
        "usage": {
          "input_tokens": 3105,
          "output_tokens": 288
        }
      },
      {
        "idx": 17,
        "kind": "critique",
        "agent": "critic",
        "input": {
          "answer_markdown": "**Partly, at small scale.** Predictive coding networks trained on tasks in sequence show less forgetting than a matched backpropagation baseline on a split image benchmark [E1], and the use of local error signals is argued to reduce interference between tasks [E2]. Adding a small replay buffer to predictive coding is reported to close most of the remaining gap [E3]. A benchmarking study cautions that the advantage shrinks as models get wider [E4, E1].\n\n## What the sources say\n\n- **Evidence for reduced forgetting:** lower forgetting than a matched baseline in sequential split tasks [E1].\n- **Proposed mechanism:** layer-local prediction errors perturb fewer weights outside the layers a task drives [E2].\n- **Combination with replay:** a small buffer mixed into inference closes much of the residual gap [E3].\n- **Caveat:** the benefit is small and may not hold at larger widths [E4].\n\nThe retrieved passages do not establish that predictive coding *eliminates* forgetting, and none of them covers class-incremental settings.",
          "claims": [
            {
              "text": "Predictive coding forgets less than a matched baseline.",
              "eids": [
                "E1"
              ]
            },
            {
              "text": "Predictive coding consistently outperforms backpropagation.",
              "eids": [
                "E4",
                "E1"
              ]
            }
          ],
          "gaps": [
            "No retrieved source evaluates predictive coding on class-incremental benchmarks beyond small image datasets.",
            "No compute-matched comparison against regularisation methods (e.g. EWC) was found."
          ],
          "refused": false
        },
        "output": {
          "verdicts": [
            {
              "claim": "Predictive coding forgets less than a matched baseline.",
              "supported": true,
              "reason": "E1 reports lower forgetting on a split benchmark.",
              "follow_up_query": null
            },
            {
              "claim": "Predictive coding consistently outperforms backpropagation.",
              "supported": false,
              "reason": "E4 reports a shrinking advantage at larger widths.",
              "follow_up_query": "predictive coding vs backpropagation larger models forgetting"
            }
          ],
          "invalid_citations": [],
          "quote_mismatches": []
        },
        "started_at": 1795000477.205,
        "latency_ms": 0,
        "usage": null
      },
      {
        "idx": 18,
        "kind": "handoff",
        "agent": "critic",
        "input": {
          "task_id": "t5",
          "agent": "critic",
          "instruction": "Check each claim against its cited evidence.",
          "sub_question_id": null
        },
        "output": {
          "task_id": "t5",
          "agent": "critic",
          "summary": "1 claim unsupported.",
          "evidence_ids": [
            "E1",
            "E2",
            "E3",
            "E4"
          ],
          "ok": true,
          "error": null
        },
        "started_at": 1795000477.205,
        "latency_ms": 2100,
        "usage": null
      },
      {
        "idx": 19,
        "kind": "final",
        "agent": "supervisor",
        "input": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
        "output": {
          "run_id": "run-20261118-101403-a1b2c3",
          "question": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
          "answer_markdown": "**Partly, at small scale.** Predictive coding networks trained on tasks in sequence show less forgetting than a matched backpropagation baseline on a split image benchmark [E1], and the use of local error signals is argued to reduce interference between tasks [E2]. Adding a small replay buffer to predictive coding is reported to close most of the remaining gap [E3]. A benchmarking study cautions that the advantage shrinks as models get wider [E4, E1].\n\n## What the sources say\n\n- **Evidence for reduced forgetting:** lower forgetting than a matched baseline in sequential split tasks [E1].\n- **Proposed mechanism:** layer-local prediction errors perturb fewer weights outside the layers a task drives [E2].\n- **Combination with replay:** a small buffer mixed into inference closes much of the residual gap [E3].\n- **Caveat:** the benefit is small and may not hold at larger widths [E4].\n\nThe retrieved passages do not establish that predictive coding *eliminates* forgetting, and none of them covers class-incremental settings.",
          "status": "partial",
          "citations": [
            {
              "eid": "E1",
              "chunk_id": "example-a:c012",
              "doc_id": "example-a",
              "title": "Example Paper A: Predictive Coding Networks Under Sequential Task Training",
              "page": 4,
              "source": "library",
              "text": "On a split image benchmark, the predictive coding network forgot less than a backpropagation baseline of matched size after training on five tasks in sequence. The gap narrowed as the number of tasks increased."
            },
            {
              "eid": "E2",
              "chunk_id": "example-b:c031",
              "doc_id": "example-b",
              "title": "Example Paper B: Local Error Signals and Synaptic Stability",
              "page": 7,
              "source": "library",
              "text": "Because each layer updates from a locally computed prediction error, a new task perturbs fewer weights outside the layers it actually drives. We argue this reduces interference between tasks relative to global error propagation."
            },
            {
              "eid": "E3",
              "chunk_id": "example-c:c005",
              "doc_id": "example-c",
              "title": "Example Paper C: Replay-Augmented Predictive Coding",
              "page": 2,
              "source": "arxiv",
              "text": "Mixing a small replay buffer into predictive coding inference closed most of the remaining forgetting gap on the sequential benchmarks we tested, at a modest memory cost."
            },
            {
              "eid": "E4",
              "chunk_id": "example-d:c044",
              "doc_id": "example-d",
              "title": "Example Paper D: Benchmarking Forgetting in Energy-Based Networks",
              "page": 9,
              "source": "library",
              "text": "Across model sizes, the advantage of energy-based training over standard training on sequential tasks was small and shrank at larger widths; we caution against generalising from small-scale results."
            }
          ],
          "comparison": [
            {
              "paper": "Example Paper A",
              "method": "Predictive coding, sequential training",
              "data": "Split image benchmark, 5 tasks",
              "result": "Lower forgetting than matched backprop; gap narrows with more tasks",
              "eids": [
                "E1"
              ]
            },
            {
              "paper": "Example Paper B",
              "method": "Local error signals (analysis)",
              "data": "Small multilayer networks",
              "result": "Argues fewer off-task weight changes",
              "eids": [
                "E2"
              ]
            },
            {
              "paper": "Example Paper C",
              "method": "Predictive coding + replay buffer",
              "data": "Sequential benchmarks",
              "result": "Closes most of the remaining forgetting gap",
              "eids": [
                "E3"
              ]
            },
            {
              "paper": "Example Paper D",
              "method": "Energy-based training (benchmark)",
              "data": "Several model widths",
              "result": "Small advantage that shrinks at larger widths",
              "eids": [
                "E4"
              ]
            }
          ],
          "gaps": [
            "No retrieved source evaluates predictive coding on class-incremental benchmarks beyond small image datasets.",
            "No compute-matched comparison against regularisation methods (e.g. EWC) was found."
          ],
          "unsupported_claims": [
            "The draft's phrase \"consistently outperforms\" is not backed by any passage; E4 reports a shrinking advantage."
          ],
          "cited_eids_raw": [
            "E1",
            "E2",
            "E3",
            "E4"
          ],
          "degraded_reason": null
        },
        "started_at": 1795000479.305,
        "latency_ms": 0,
        "usage": null
      }
    ],
    "totals": {
      "llm_calls": 9,
      "cached_calls": 1,
      "tool_calls": 3,
      "input_tokens": 14277,
      "output_tokens": 1795,
      "latency_ms": 36305
    }
  },
  "brief": {
    "run_id": "run-20261118-101403-a1b2c3",
    "question": "Has anyone combined predictive coding with continual learning to reduce catastrophic forgetting?",
    "answer_markdown": "**Partly, at small scale.** Predictive coding networks trained on tasks in sequence show less forgetting than a matched backpropagation baseline on a split image benchmark [E1], and the use of local error signals is argued to reduce interference between tasks [E2]. Adding a small replay buffer to predictive coding is reported to close most of the remaining gap [E3]. A benchmarking study cautions that the advantage shrinks as models get wider [E4, E1].\n\n## What the sources say\n\n- **Evidence for reduced forgetting:** lower forgetting than a matched baseline in sequential split tasks [E1].\n- **Proposed mechanism:** layer-local prediction errors perturb fewer weights outside the layers a task drives [E2].\n- **Combination with replay:** a small buffer mixed into inference closes much of the residual gap [E3].\n- **Caveat:** the benefit is small and may not hold at larger widths [E4].\n\nThe retrieved passages do not establish that predictive coding *eliminates* forgetting, and none of them covers class-incremental settings.",
    "status": "partial",
    "citations": [
      {
        "eid": "E1",
        "chunk_id": "example-a:c012",
        "doc_id": "example-a",
        "title": "Example Paper A: Predictive Coding Networks Under Sequential Task Training",
        "page": 4,
        "source": "library",
        "text": "On a split image benchmark, the predictive coding network forgot less than a backpropagation baseline of matched size after training on five tasks in sequence. The gap narrowed as the number of tasks increased."
      },
      {
        "eid": "E2",
        "chunk_id": "example-b:c031",
        "doc_id": "example-b",
        "title": "Example Paper B: Local Error Signals and Synaptic Stability",
        "page": 7,
        "source": "library",
        "text": "Because each layer updates from a locally computed prediction error, a new task perturbs fewer weights outside the layers it actually drives. We argue this reduces interference between tasks relative to global error propagation."
      },
      {
        "eid": "E3",
        "chunk_id": "example-c:c005",
        "doc_id": "example-c",
        "title": "Example Paper C: Replay-Augmented Predictive Coding",
        "page": 2,
        "source": "arxiv",
        "text": "Mixing a small replay buffer into predictive coding inference closed most of the remaining forgetting gap on the sequential benchmarks we tested, at a modest memory cost."
      },
      {
        "eid": "E4",
        "chunk_id": "example-d:c044",
        "doc_id": "example-d",
        "title": "Example Paper D: Benchmarking Forgetting in Energy-Based Networks",
        "page": 9,
        "source": "library",
        "text": "Across model sizes, the advantage of energy-based training over standard training on sequential tasks was small and shrank at larger widths; we caution against generalising from small-scale results."
      }
    ],
    "comparison": [
      {
        "paper": "Example Paper A",
        "method": "Predictive coding, sequential training",
        "data": "Split image benchmark, 5 tasks",
        "result": "Lower forgetting than matched backprop; gap narrows with more tasks",
        "eids": [
          "E1"
        ]
      },
      {
        "paper": "Example Paper B",
        "method": "Local error signals (analysis)",
        "data": "Small multilayer networks",
        "result": "Argues fewer off-task weight changes",
        "eids": [
          "E2"
        ]
      },
      {
        "paper": "Example Paper C",
        "method": "Predictive coding + replay buffer",
        "data": "Sequential benchmarks",
        "result": "Closes most of the remaining forgetting gap",
        "eids": [
          "E3"
        ]
      },
      {
        "paper": "Example Paper D",
        "method": "Energy-based training (benchmark)",
        "data": "Several model widths",
        "result": "Small advantage that shrinks at larger widths",
        "eids": [
          "E4"
        ]
      }
    ],
    "gaps": [
      "No retrieved source evaluates predictive coding on class-incremental benchmarks beyond small image datasets.",
      "No compute-matched comparison against regularisation methods (e.g. EWC) was found."
    ],
    "unsupported_claims": [
      "The draft's phrase \"consistently outperforms\" is not backed by any passage; E4 reports a shrinking advantage."
    ],
    "cited_eids_raw": [
      "E1",
      "E2",
      "E3",
      "E4"
    ],
    "degraded_reason": null
  },
  "running": false
} satisfies RunDetail;

export default fixture;
