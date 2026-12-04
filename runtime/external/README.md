# Runtime files that are assembled on your machine

Seven files in `runtime/csl/` are our modifications of sources that this repository
does not contain:

| File | Base text | Why it is not here |
| --- | --- | --- |
| `fft_driver.csl` | the FFT library of the Cerebras SDK 2.10.1 | The SDK license does not allow redistribution |
| `cannon_*.csl`, `mesh_lu_*.csl`, `mesh_qr_*.csl` | [Matrix-algorithms-in-cerebras](https://github.com/apdelsm/Matrix-algorithms-in-cerebras), commit `016156e` | The repository has no license |

[recipes.json](recipes.json) holds our edits, where the base text is, and the SHA-256
of the base text and of the result. The tool checks both, so an assembled file is
byte-for-byte the one that the recorded simulator runs used.

```sh
python tools/prepare_external.py --sdk-image "$PRAGMA_SDK_IMAGE" --fetch-matrix-algorithms
```

Git ignores the assembled files. Without them, everything else works: 132 of the 141
recorded profiles do not need any. Cannon, LU, QR, and the FFT with stage observation
or transposed output say which command to run.
