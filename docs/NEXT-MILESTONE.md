# Next milestone (proposal): the compiler chooses a reduction, and matches the hand-written one

## Why this one

Summing a vector along a line of PEs is the step that every layer of the language models in [CSL-LLM-SDK](https://github.com/lingzhi227/CSL-LLM-SDK) repeats. Its best form depends on the numbers: a chain is best for long vectors on short lines, a two-level tree for long lines, and the segment length matters. The engines use one module, `framework/csl/lib/collectives.csl`, written and tuned by hand, with published simulator cycles and a cost formula ([collectives](https://github.com/lingzhi227/CSL-LLM-SDK/blob/main/models/qwen38/docs/collectives.md)). That gives a target that is ours, small, and used in complete models on a CS-3.

Today the HLS takes the algorithm from the pragma and the kernels from modules. This milestone adds the missing piece: **the compiler decides, and writes the program itself.**

## What is built

1. `spatial::reduce_sum` over a row or column, with the policy `algorithm=auto`. The compiler evaluates the cost formula for a chain and for every segment length, picks one, and reports the choice and the predicted cycles.
2. Routes, colors by parity, queues and tasks for that choice, generated from the plan instead of a module.
3. The protocol checker runs on the generated plan: no read before arrival, no overwrite before release, no deadlock for the given queue capacity.

## When it is done

| Check | Pass |
| --- | --- |
| Correct | Sums equal the reference exactly, for several calls in a row, in the simulator |
| Fast | Within 5% of the hand-written module, same simulator, same line length N and vector length n |
| Right choice | The compiler takes the faster form in every measured case, including N=32, n=256, where the chain wins |
| Honest | One record per case under `validation/`, also for cases that fail |

Published simulator cycles of the hand-written module, the numbers to match:

| Line | N | n (f32) | Chain | Two-level tree |
| --- | ---: | ---: | ---: | ---: |
| Row | 32 | 64 | 384 | **298** (segments of 7) |
| Row | 32 | 256 | **576** | 688 (segments of 6) |
| Row | 160 | 64 | 1,536 | **638** (15) |
| Column | 64 | 16 | 624 | **306** (11) |
| Column | 272 | 16 | 2,496 | **802** (20) |

Both programs are run again side by side, because the simulator setup must be the same.

## What follows

- One matrix-vector phase: multicast, local product, reduction, against the same phase of an engine (the simulator test of 10x14 PEs exists there).
- The same lines on a CS-3. The measurement takes minutes, and needs an allocation decision first.

## The alternative

Finish the simulator run of the 35-operator attention and feed-forward graph. It closes an open item and gives a larger number. It takes many hours of simulation per attempt, and it repeats what the 25-operator graph already shows, so it comes second.
