# Third-party sources

Pragma HLS contains original compiler, runtime and test code, and code of other
projects under their own licenses. Each profile's `PORT.json` names the source it
studies, and the files keep their original notices.

| Project | License | Where | Use |
| --- | --- | --- | --- |
| [Cerebras/csl-examples](https://github.com/Cerebras/csl-examples), commit `4866cf3` | Apache-2.0 | `third_party/sources/sdk_examples/`, `third_party/reference_host/` | Reference, and base of the modified GEMM, GEMV, Cholesky, sparse product, reduction and solver modules in `runtime/csl/` ([license](runtime/csl/csl-examples-LICENSE.txt)) |
| [MeshInfra/WaferLLM](https://github.com/MeshInfra/WaferLLM), commit `fd1c2da` | Apache-2.0 | `third_party/sources/waferllm/`, `third_party/references/waferllm-*` | Reference, and base of the modified communication, matmul, attention and FFN modules in `runtime/csl/` ([license](runtime/csl/waferllm-LICENSE.txt)) |
| [glukas/spada](https://github.com/glukas/spada) | BSD-3-Clause | `third_party/sources/spada/` | Reference |
| [xdslproject/wse-stencil](https://github.com/xdslproject/wse-stencil) | BSD-3-Clause | `third_party/sources/wse_stencil/` | Stencil expressions used as inputs |
| [hpc-science/mc_on_accelerators](https://github.com/hpc-science/mc_on_accelerators) | MIT (UChicago Argonne) | `third_party/sources/mc_transport/` | Reference |
| [fixstars/simulated-annealing-on-wse](https://github.com/fixstars/simulated-annealing-on-wse) | Apache-2.0 | `third_party/sources/annealing/` | Reference |

Files in `runtime/csl/` that start from one of these projects say so in their first
lines and are modified.

## Not included

- **Cerebras SDK.** The library source, documentation, images and tools of the SDK are
  not part of this repository. Generated programs import the SDK's libraries from your
  own installation. One file of ours modifies an SDK library file; it is assembled on
  your machine from your copy ([runtime/external](runtime/external/README.md)).
- **[apdelsm/Matrix-algorithms-in-cerebras](https://github.com/apdelsm/Matrix-algorithms-in-cerebras)**
  (commit `016156e`) and **[spcl/spatial-collectives](https://github.com/spcl/spatial-collectives)**
  (commit `082621a`) are public but have no license. Their files are not copied here.
  The Cannon, LU and QR profiles study the first one; our versions are assembled in the
  same way. `validation/evidence/source_inventory.json` keeps the hashes of the files
  that were studied.

`runtime/measured/` contains numerical results that we measured with the SDK
simulator, not SDK code.

This is an independent research project. No endorsement by any of these projects or
by Cerebras is claimed.
