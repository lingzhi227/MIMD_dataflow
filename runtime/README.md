# Runtime libraries

- [csl/](csl/): CSL modules that generated programs use: local math, collectives, routes, layouts and PE controllers.
- [external/](external/README.md): recipes for seven modules whose base text may not be redistributed.
- [measured/](measured/README.md): the SDK's half-precision square root and exponential, measured for every finite input.
- [native/](native/): C++ support that runs HLS programs on the host for reference checks.
- The Python bindings to the SDK are in [lib/Runtime/](../lib/Runtime/).

Resource ownership, buffer lifetime and completion callbacks are part of each library's contract. The Cerebras SDK itself is a separate installation.
