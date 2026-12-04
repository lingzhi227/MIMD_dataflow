# Where the project stands

*4 December 2026. Development paused on 10 September; since then the repository was cleaned and checked again ([what was done](../release/CHECKS-20261204.md)).*

## In one paragraph

You write a small tensor program in C++ and say, per operator, how its data is spread and moved. The compiler checks shapes, precision and value ranges, plans which processing element (PE) holds what, which routes and queues are used and when a buffer may be reused, and writes the CSL programs and the host side. It is a research compiler for a finite list of operator graphs on the Cerebras WSE-3. It is not a general compiler for C++, and nothing it produced has run on a physical wafer yet.

## Three ways through the compiler

| Path | What it accepts | What it generates | Recorded passes |
| --- | --- | --- | ---: |
| Graph | Any small graph of matrix products, maps, additions and restricted C++ kernels | One program per operation, written by the compiler; placement on a grid; the product can be split in up to four parts | 41 |
| Grid | Time-stepped stencils on a 3D field | One program for all PEs, with halo exchange | 5 |
| Spatial families | More than 30 operator graphs with a declared policy: matrix products, factorizations, sparse product and solvers, FFT, normalization, softmax, attention, feed-forward | Layout, parameters, phases and buffers from a plan; local kernels and communication from CSL modules | 95 |

The third path has the results people look at first, and it is the least automatic one. Of the 94 CSL modules it uses, 41 start from published kernels, mostly of WaferLLM and Cerebras' public examples, and were modified here ([origins](../THIRD_PARTY_NOTICES.md)). The compiler decides how they are sized, connected and sequenced. It does not invent them, and it does not choose between algorithms: the pragma does.

## What is shown

All of this is in the SDK 2.10.1 simulator, for one size, precision and number of PEs per profile, with supplied inputs.

- **141 profiles passed**: the C++ runs natively, the generated program runs several calls in a row, and outputs and many internal states are compared with independent calculations ([index](../validation/STATUS.md), [what a pass means](VALIDATION.md)).
- **The largest passed graph has 25 operators**: normalized Q/K/V projections, pair rotation, attention over a supplied cache, output projection and residual, on 8x8 PEs. No masks, no cache update, one head.
- **Close to the kernels it is based on.** With the same outputs as the modified source kernel, generated attention for 64 tokens x 128 features takes 26,938 cycles against 27,938, and the normalized feed-forward and output chains (64 and 128 tokens) take 0.6% to 1.1% more cycles than theirs.
- **Protocol model**: for a four-round SUMMA product, a checker explores all 131 states of the communication protocol and rejects two deliberately broken variants. It checks a model built next to the plan, not the CSL text ([research note](research/spatial-contracts.md)).
- **Today's check**: the cleaned compiler reproduces recorded CSL, and new simulator runs pass ([list](../validation/evidence/simulator-recheck-20261204.json)).

## What is not shown

- No run on a physical CS-3, so no hardware speed.
- No complete model. The 35-operator graph (attention and feed-forward) compiles; its simulator run was not finished.
- No automatic choice of algorithm, tile size or placement. The placer of the graph path fills a grid in topological order; the SDK's layout tool finds the routes between the PEs.
- No composition of arbitrary regions on one wafer, no streaming between them.
- The recorded passes belong to the compiler version of their date. Not all 141 were repeated with the current one.

## What it is good for now

- Trying a spatial algorithm on paper first: which PE owns what, which resources are needed, whether it fits in 48 KB.
- Getting a checked starting point for a kernel with its host code, reference and tests, before tuning it by hand.
- Studying correctness of communication: completion, buffer reuse, queue capacity, warm restarts.
- It is not the tool for the fastest kernel today. The complete language models on a CS-3 in [CSL-LLM-SDK](https://github.com/lingzhi227/CSL-LLM-SDK) are written directly in CSL.

## What would make it convincing next

Generate something that those hand-written engines really use, and compare cycle by cycle. Proposal: [next milestone](NEXT-MILESTONE.md).
