# Pragma HLS development

Directory responsibilities are in `docs/REPOSITORY-LAYOUT.md`; `hls-layout.json` maps logical compiler names to files. Public commands are under `tools/`, the compiler under `lib/`.

- **Public repository.** Never add source, documentation text, instruction encodings or disassembly of the Cerebras SDK, and no source of a project without a license. Read such files from the user's own installation (`tools/prepare_external.py`). Run `python release/check_public.py` before every push.
- **Evidence.** Generating or compiling CSL is not a pass. A result needs a record under `validation/` with its limits: shape, precision, inputs, simulator or hardware. Simulator results are called simulator results.
- Do not edit recorded runs in `tests/fixtures/` and `validation/evidence/`; add new ones.
- Keep mathematical references separate from code generation, and keep the numerical and resource contracts explicit.
- Changes to generation need native and semantic checks, a comparison of the generated CSL, and an SDK simulator run where behavior can change. Report unavailable execution honestly.
- Keep builds under `build/`. Do not commit caches, SDK images, binaries or bulk traces.
