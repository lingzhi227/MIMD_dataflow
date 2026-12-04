# What this repository contains, and what it leaves out

**Contained:** the compiler, the public C++ headers, the CSL runtime modules, 148 algorithm profiles (`hls.cpp` and `PORT.json`), unit tests with the numerical fixtures they read, research scripts, the algorithm contracts, the status index with its qualification and failure reports, three examples of generated CSL, and source trees of other projects whose license allows it ([THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

**Left out:**

- The Cerebras SDK: images, tools, documentation and library source. Generated programs import the libraries from your installation.
- Sources of other projects without a license. Where our modules modify such a file, or a file of the SDK, [runtime/external](../runtime/external/README.md) has a recipe that assembles ours from your copy.
- Full build bundles, device artifacts, simulator traces, compiled binaries and the work log of the development period. They are in a private archive. Reports may name paths there; those paths describe the original run. No omitted artifact is regenerated and presented as original evidence.

Fixtures under `tests/fixtures/` are unchanged bytes of recorded runs; `HISTORICAL-WITNESSES.json` maps them to their original paths and hashes.

`python release/check_public.py` checks the tracked files before a push: no byte-identical copy of a file that may not be redistributed, no key-like strings, no local paths outside recorded evidence. With `--sdk-libs` it also compares long passages with your SDK installation.

Checks at each publication: [2026-12-04](CHECKS-20261204.md), [2026-09-08, refactor](CHECKS.md), [2026-09-08, snapshot](CHECKS-20260908-SNAPSHOT.md), [2026-09-07](CHECKS-20260907.md). The older pages describe the earlier layouts; commits they name are in the private archive.
