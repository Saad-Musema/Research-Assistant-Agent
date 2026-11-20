# FabricPC feasibility spike

Setup: task-incremental Split MNIST (5 binary tasks), shared 2-unit head, labels remapped to {0,1},
784-256-2 classifier, 1 epoch per task, batch 128, seed 0, CPU (`JAX_PLATFORMS=cpu`), Adam 1e-3.
FabricPC: ReLU hidden, softmax + cross-entropy output, `InferenceSGD(eta_infer=0.05, infer_steps=20)`.

| backend | seconds / seed | task-1 acc after task 1 | final ACC | BWT | params |
|---|---|---|---|---|---|
| fabricpc (PC) | 5.67 | 0.9995 | 0.6218 | -0.4595 | 201,474 |
| torch backprop | 0.34 | 0.9995 | 0.5906 | -0.4944 | 201,474 |

Versions: fabricpc 0.6.0, jax/jaxlib 0.12.1, optax 0.2.9, numpy 2.5.5, torch 2.15.0.
Single seed (0); no variance estimate. Seconds include JIT compilation and per-task evaluation.

## Decision

Rule: seed run <= 5 min, task-1 accuracy >= 0.85, <= 1M params.
FabricPC: 5.67 s, 0.9995, 201,474 params -> PASS. FabricPC is the PC backend; the PyTorch PC
fallback is not needed.

Notes: both learners forget heavily without any continual-learning mechanism (final ACC ~0.6),
which leaves room for variants to show an effect.
