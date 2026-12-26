# Research Crew

A multi-agent research assistant over your own paper library. Ask a question and a crew of six agents
plans the work, searches your papers (and arXiv), writes a cited brief, and has a Critic check every
claim against its source passage. Give it a research goal and it drafts **research directions**: each
with a falsifiable hypothesis, the smallest experiment that would settle it, and a novelty check against
the closest prior work it can find, which you approve or reject.

Everything is hand-written: no agent framework, no LangChain. Every run is traced step by step,
replayable offline from a cache, and exportable as Markdown, BibTeX, HTML or PDF.

## What it does

- **Cited briefs.** Answers cite passages as `[1, pp.5, 6]`; a Critic checks each claim and the brief is
  labelled `supported`, `partial` or `refused`. A brief can refuse when the library does not answer.
- **Research direction plans.** A Strategist proposes 2–4 directions grounded in evidence; a Novelty
  Critic searches for the closest prior work and returns *done before*, *incremental*, or
  *no closer prior work found in &lt;scope&gt;*. Checks that could not finish say **Not verified**.
- **Experiments.** An approved direction becomes a small, sandboxed continual-learning experiment
  (FabricPC predictive coding or PyTorch, Split/Permuted MNIST, 3 seeds) that the crew writes, runs
  and judges by itself. The verdict and numbers come back as a library document later briefs can cite.
- **Export.** Markdown, BibTeX (one entry per cited paper), JSON, a self-contained HTML snapshot (no
  scripts, no external links), and a print-ready page for PDF. Every export carries a methods appendix:
  model, calls, tokens, latency, claims supported.
- **Web app.** Watch the crew work live (stage tracker + one card per agent task), read the brief with
  citation hover cards, approve plan directions, browse the library and eval results. Raw traces live in
  a developer drawer.

## How a question is answered

```mermaid
flowchart LR
    Q[Question] --> S[Supervisor<br/>plans sub-questions]
    S -->|library| L[Librarian<br/>search_library, read_chunk]
    S -->|arxiv| SC[Scout<br/>search_arxiv, ingest_arxiv]
    SC --> L
    L --> E[(Evidence store<br/>E1..En)]
    SC --> E
    E --> A[Analyst<br/>comparison table]
    E --> W[Writer<br/>cited draft]
    A --> W
    W --> C[Critic<br/>citation checks + claim judge]
    C -->|unsupported claims, 1 round| L
    C --> B[Brief + status]
```

1. **Plan.** The Supervisor asks the model for 1–4 typed sub-questions, each routed to `library`,
   `arxiv` or `both`. Routing is code over that structured output. The model never picks the next
   agent freely, which keeps runs predictable enough to demo live.
2. **Gather.** The Librarian and Scout run tool-calling loops with step limits. Tool errors come back
   to the model as observations, not crashes. Evidence gets stable ids (`E1, E2, …`) and is passed to
   later prompts as clearly delimited, untrusted `<evidence>` blocks, so text inside a paper cannot pose
   as an instruction or a citation.
3. **Write.** The Writer answers only from the evidence block, cites every factual sentence, lists what
   is missing, and may refuse.
4. **Check.** The Critic first runs deterministic checks: cited ids exist, and quoted spans appear in
   the cited passage. It then asks an LLM judge about each claim, against only that claim's evidence.
   Unsupported claims trigger one targeted re-search and rewrite.
5. **Status.** The brief is labelled:
   - `supported`: every claim checked out, every quote matched, and at least one valid citation.
   - `refused`: the Writer declined, or the brief has no valid citation.
   - `partial`: anything else.

   The model reports no confidence number.

Budgets cap every run. The defaults are 40 LLM calls, 20 tool calls and 6 steps per agent task. If a
stage hits its budget or a model error, the run degrades rather than crashing, and the brief says what
was skipped.

## How a research plan is made

1. **Gather evidence.** Either reuse a recorded brief's citations, which takes zero model calls, or run
   the same gathering as above.
2. **Propose.** The Strategist proposes up to 3 directions, each with a hypothesis, a falsifying
   experiment, the smallest experiment, baselines, metrics, ablations and confounds. Directions without
   a valid citation are dropped.
3. **Check novelty.** For each direction, the Novelty Critic writes up to 2 search queries and runs them
   in code. A judge then compares the direction with only what those searches found. The scope label
   ("library" or "library + arXiv") is set by code, never by the model. If any step fails, the verdict
   is marked unverified rather than optimistic.
4. **Approve.** You approve or reject each direction, with an optional note, from the web app or the
   CLI.

A plan made from a recorded brief costs at most 8 model calls.

## How an experiment is run

An approved plan direction can be turned into a small experiment without anyone reviewing code:

1. **Spec.** The Experimenter maps the hypothesis to a typed spec: backend (FabricPC or PyTorch),
   benchmark (Split or Permuted MNIST), a baseline plus up to 3 variants, the primary metric and the
   direction that would support the hypothesis.
2. **Code.** It writes only two marked regions of a fixed skeleton: the model and the per-task
   training step. Everything else in the file is restored from the template.
3. **Static check.** An AST allowlist rejects file and network access, private and dunder access
   (except a class's own `__init__`/`__call__` and `super().__init__()`), and patching of imported
   modules.
4. **Smoke run, then up to 2 fixes.** One seed, one epoch, in the sandbox. Crashes and failed checks
   go back to the Experimenter with the traceback.
5. **Full run.** Every condition × 3 seeds, one sandboxed process each (5 min per run, 15 min total).
6. **Judge.** The Results Critic checks that the code and spec actually test the hypothesis. The
   verdict itself is computed in code: *supported* or *refuted* only if the difference is larger than
   twice the larger seed spread, in a consistent direction, and (for forgetting or backward transfer)
   the variant still learns about as well as the baseline. Otherwise *inconclusive*.
7. **Record.** Finished experiments are added to the library as a document; failed and invalid ones
   never are.

**How it stays honest.** The sandboxed process never sees test labels. A trusted parent process sends
it each task's training data only when it moves on, collects its test-image predictions over a pipe,
and computes the accuracy matrix and metrics itself: average accuracy, backward transfer (Lopez-Paz &
Ranzato, 2017) and forgetting. The macOS sandbox denies network, process spawning and writes outside
the run's work folder; output sizes and run times are capped. Every exploit found in review (stack
walking to the labels, rewriting predictions, planting modules, patching numpy) is a regression test.

Set it up once (creates the pinned experiment environment and asks before downloading MNIST):

```bash
.venv/bin/ra experiments-setup
```

```bash
.venv/bin/ra experiment <plan_id> <direction_id> --backend fabricpc
```

## Results so far

These are honest, small-sample numbers from a free-tier model. Nothing below is a benchmark.

**Retrieval only, no LLM.** Each of 20 answerable questions in `eval/datasets/demo.yaml` lists the
papers that should be found. The table shows doc-level recall over the 17-paper library, from a single
deterministic run:

| Search | Recall@3 | Recall@8 | Questions with every expected paper in the top 8 |
|---|---|---|---|
| Hybrid (BM25 + dense, Reciprocal Rank Fusion) | 0.925 | 0.925 | 17 / 20 |
| Dense only | 0.875 | 0.975 | 19 / 20 |
| Sparse only | 0.850 | 0.950 | 18 / 20 |
| **Hybrid, at most 2 chunks per paper** (default) | 0.950 | **0.975** | **19 / 20** |

Plain hybrid search underperformed because one long survey filled most of the slots. Capping chunks per
paper fixed it. *Caveat:* the cap was chosen on these same 20 questions.

**Live runs** used `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter, library only:

| Run | Result | LLM calls | Tokens in / out | Time |
|---|---|---|---|---|
| "Has anyone combined predictive coding with continual learning…?" | `supported`, 5 citations | 9 | 34.8k / 2.6k | ~2 min |
| "Is there any work on predictive coding in BERT models?" (with arXiv) | `partial`, says no such work found | 25 | 93.2k / 6.7k | ~3.5 min |
| Plan: "Reduce catastrophic forgetting with predictive coding" (from the first run) | 3 directions, all verified *incremental* with cited prior work | 7 | 13.4k / 8.0k | ~2 min |

**First autonomous experiment.** The plan's direction d1 hypothesised that an intermediate sparsity
level in a predictive-coding network minimises forgetting. The crew wrote a FabricPC network with a
k-winners-take-all hidden layer (200 units), ran it on 5-task Split MNIST with 2 epochs per task and
3 seeds, and judged it with no fix attempts, in 3 model calls and about 100 s:

| Condition | Forgetting (mean ± std, n = 3) | Diff vs dense |
|---|---|---|
| dense (baseline) | 0.4875 ± 0.0093 | — |
| k = 10 | 0.4854 ± 0.0096 | −0.002 |
| k = 50 | 0.4903 ± 0.0121 | +0.003 |
| k = 100 | 0.4858 ± 0.0051 | −0.002 |

Verdict: **inconclusive**. Forgetting is flat across sparsity levels, and every difference is far
inside the seed spread. That is a null result at this scale (one hidden layer, 3 seeds), not
evidence against the idea in general. The result is now a library document and is the top search
hit for "does sparsity reduce forgetting in predictive coding networks".

**Not yet measured:**
- **The full answer eval** (`ra eval`, 25 questions including 5 the library cannot answer, about 375
  calls) does not fit the free tier's 50 requests a day.
- **The novelty eval** (`ra eval-novelty`, 9 ideas with known answers, about 27 calls) has not been
  run live.

Both run offline in tests with a scripted model.

## Quickstart

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Node 20+.

```bash
uv sync --no-editable
cp .env.example .env
```

Set a model in `.env`. Any OpenAI-compatible endpoint works (OpenRouter, Groq, OpenAI, Ollama); an
Anthropic adapter is included too:

```
RA_PROVIDER=openai_compat
RA_BASE_URL=https://openrouter.ai/api/v1
RA_API_KEY=<your key>
RA_MODEL=<model id, e.g. a free OpenRouter model with tool calling>
```

Build the demo library (17 arXiv papers listed in `eval/corpus.txt`; downloads the PDFs and a ~90 MB
local embedding model):

```bash
.venv/bin/ra fetch-arxiv $(grep -v '^#' eval/corpus.txt | cut -d' ' -f1)
```

Ask, plan and export from the command line:

```bash
.venv/bin/ra ask "Has anyone combined predictive coding with continual learning?" --no-arxiv
```

```bash
.venv/bin/ra plan "Reduce catastrophic forgetting with predictive coding" --from-run <run_id> --no-arxiv
```

```bash
.venv/bin/ra export <run_id> --format bib --out refs.bib
```

Run the web app (two terminals; any free ports work, the API accepts any `localhost` origin):

```bash
.venv/bin/ra serve --port 8020
```

```bash
cd web && npm ci && NEXT_PUBLIC_API_URL=http://localhost:8020 npm run dev -- --port 3020
```

Open http://localhost:3020. To try the UI with no API at all, start the web app with
`NEXT_PUBLIC_USE_FIXTURES=1`; it replays recorded runs.

**Offline replay.** Every model response is cached on disk. `ra ask --replay` and `ra serve --replay`
serve only cached responses, so a rehearsed demo runs with the network off. Eval repeats get their own
cache keys, so they are real samples rather than replays.

## Commands

| Command | Purpose |
|---|---|
| `ingest PATH…` | Add PDF, TXT, MD or DOCX files or folders to the library |
| `fetch-arxiv ID…` | Download arXiv papers and add them to the library |
| `ask QUESTION` | Run the crew; `--no-arxiv`, `--replay`, `--json` |
| `plan GOAL` | Draft research directions; `--from-run ID`, `--no-arxiv`, `--json` |
| `plans`, `plan-show ID`, `plan-set ID DIR approved\|rejected` | Review plans; notes are kept unless changed |
| `export RUN_ID`, `export-plan ID` | Markdown, BibTeX, JSON or HTML |
| `experiments-setup`, `experiment PLAN DIR`, `experiments`, `experiment-show ID` | Set up, run and inspect sandboxed experiments |
| `eval DATASET`, `eval-novelty DATASET` | Answer quality and novelty-check accuracy |
| `trace RUN_ID` | Static HTML timeline of a run |
| `info`, `serve` | Library status; HTTP API for the web app |

## Design decisions

- **Hand-written orchestration rather than a framework.** Every routing rule, budget and retry is
  visible in under 400 lines (`crew/supervisor.py`), easy to test with a scripted model, and free of
  framework version breakage.
- **Typed handoffs.** Agents exchange pydantic `AgentTask` and `AgentResult` objects, not free-form
  chat. Structured outputs get one repair retry. For models without native tool calling, the agents
  switch to a JSON-action mode.
- **Hybrid retrieval.** BM25 catches exact terms and dense search catches paraphrases. They are fused
  with Reciprocal Rank Fusion (k = 60), then capped per paper (see Results).
- **Conservative labels.** "Supported" requires every check to pass. "Novel" is never shown on its own,
  only "no closer prior work found in &lt;scope&gt;". Failed checks say "not verified".
- **Everything is a trace.** Every model call, tool call and handoff is recorded with timings and token
  counts. That trace drives the live web timeline, replay, the methods appendix and the eval.

## Testing

```bash
uv run pytest -q
```

```bash
cd web && npm run lint && node --experimental-strip-types scripts/check-references.ts && npm run build
```

The suite runs 682 tests offline in about 30 s, using a scripted fake model, a hash embedder and a fake
arXiv client. It includes known-answer tests for RRF, the metrics and percentiles; regression tests for
concurrency, prompt-injected evidence, cache replay and BibTeX/HTML escaping; and one shared JSON
fixture for citation labelling that both the Python and TypeScript implementations must pass.

## Limitations

- **Small evaluation.** The question set is 25 hand-checked questions over 17 papers, and the
  retrieval cap was tuned on it.
- **The LLM judge is a heuristic.** The Critic and Novelty Critic can be wrong. Labels mean "passed
  these checks", not "true".
- **Novelty is only as good as the search.** "No closer prior work" holds only within the library (and
  arXiv, when enabled).
- **PDF text only.** There is no OCR for scanned PDFs, and tables and figures are not parsed.
- **Single-user local app.** There are no accounts, and one run executes at a time.
- **macOS note.** If `import research_agent` fails after `uv sync`, macOS has hidden the editable
  install's `.pth` file. Use `uv sync --no-editable`, and after code changes run
  `uv sync --no-editable --reinstall-package research-agent`.

## Related work

- Lewis et al., 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
  arXiv:2005.11401. This is the retrieve-then-generate pattern the crew builds on.
- Yao et al., 2022. *ReAct: Synergizing Reasoning and Acting in Language Models*. arXiv:2210.03629.
  Our agents use the same tool-calling loop inside fixed roles, with routing done in code.
- Yan et al., 2024. *Corrective Retrieval Augmented Generation*. arXiv:2401.15884. CRAG's corrective
  re-retrieval is similar to our Critic-triggered correction round.
- Asai et al., 2023. *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*.
  arXiv:2310.11511. Self-RAG learns its critique tokens; ours is an external checker.
- Cormack, Clarke & Büttcher, 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual rank
  learning methods*. SIGIR. This is the fusion rule used for hybrid search.

## Project layout

```
src/research_agent/
  crew/        supervisor, librarian, scout, analyst, writer, critic, strategist, novelty, plan_crew
  retrieval/   dense (FAISS), sparse (BM25), fusion (RRF), hybrid retriever
  ingest/      loaders, structure-aware chunking, SQLite chunk store
  llm/         OpenAI-compatible + Anthropic adapters, structured output, replay cache, fake model
  export/      references, markdown, bibtex, html, methods, plan export
  eval/        datasets, metrics, answer eval, novelty eval
  server/      FastAPI + server-sent events
  trace/       run recorder and HTML timeline
web/           Next.js app (Ask, Runs, Plans, Library, Eval)
eval/          paper list and eval datasets
tests/         offline test suite
```
