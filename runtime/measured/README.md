# Measured half-precision functions

`sqrt_f16.bin` and `exp_f16.bin` hold what `math.sqrt_f16` and `math.exp_f16` of the
Cerebras SDK 2.10.1 return in the WSE-3 simulator, as little-endian binary16 words.

| File | Inputs, in order | Words | SHA-256 |
| --- | --- | --- | --- |
| `sqrt_f16.bin` | all nonnegative finite values (encodings 0x0000-0x7BFF) | 31,744 | `27d3e7bebe43a680670c19b6ded954abddd776e0f0bf5bc69106b3a439ffc403` |
| `exp_f16.bin` | the same values, then their negatives (0x8000-0xFBFF) | 63,488 | `6e3e51aaec06aad3a52c18387dedf5169a13a29cd504b67842f02b8ba95599e1` |

The compiler uses them where it needs the exact target result: range proofs for
normalization and softmax, and bit-exact expected outputs
([sdk_math_reference.py](../../lib/Numerics/sdk_math_reference.py)). They are
observations of one SDK version. They are not the library's algorithm, and they do
not claim standard accuracy: 6,375 square roots differ from the correctly rounded
value, each by one unit in the last place.

Origin: simulator runs `rms-math-20260906T212318272243Z`,
`positive-exp-silu-20260906T232745391170Z` and `half-exp-20260906T215910831018Z`.
[tools/measure_sdk_math.py](../../tools/measure_sdk_math.py) repeats the measurement
with your own SDK and compares; the record of the run of 2026-12-04 is
[measure-math-20261204.json](../../validation/evidence/measure-math-20261204.json).
