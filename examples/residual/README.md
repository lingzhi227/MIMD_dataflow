# Example: the residual of a linear system

[hls.cpp](hls.cpp) computes `r = b - A x` for a 4x4 matrix. It is the step that iterative solvers repeat: the four calls use four iterates of a Jacobi iteration, and the norm of `r` falls from 2.45 to 0.15.

With `--partitions 2` the compiler splits the product into two partial products that run at the same time, and adds them in a fixed order. That gives 13 actors, each on its own processing element (PE). For every actor the compiler writes one CSL program; [generated/](generated/) has all of them. Programs on the same wafer run independently: an actor starts when all its inputs have arrived, and may overwrite its buffer when its own send has completed.

| Step | Where to look |
| --- | --- |
| Program | [hls.cpp](hls.cpp), inputs in [inputs.json](inputs.json) |
| Typed graph, placement, routes, values on every PE | [record.json](record.json) |
| Generated programs | [generated/](generated/), shared transfer code in `comm_runtime.csl` |

**Result.** SDK 2.10.1 simulator, WSE-3 target, one run on 4 December 2026: the 16 output values and 341 values and counters inside the PEs equal the reference. This is a correctness example on a tiny matrix. It says nothing about speed, and nothing was run on a physical wafer.

[make_record.py](make_record.py) says how to repeat it.
