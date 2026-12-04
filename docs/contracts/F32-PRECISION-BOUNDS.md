# Mixed precision range contracts (development)

These contracts bound storage range. They do not certify application accuracy,
ULP accuracy of arbitrary SDK functions, or hardware performance. The original
11-input mathematical oracle remains separate from the compiler interpreter.
The scoped mixed backend is connected to the compiler; catalog qualification remains separate.

## Native arithmetic

`float32_arithmetic.py` interprets the explicit public C++ operations. Full f32
contractions use fused multiply-add. A binary64 product of two binary32 inputs
is exact, but the subsequent binary64 addition can round onto a binary32
midpoint. Those lanes are resolved using platform `fmaf`; simply casting a
binary64 multiply/add is not an FMA model. Scalar, subnormal and double-rounding
witnesses are regression tested. Native `expf` and `sqrtf` are not substitutes
for the target SDK math implementation.

## SDK square root and exponential: an assumed accuracy, supported by samples

The plans assume a relative error of at most `2^-16` for `math.sqrt_f32` on positive
normal inputs, and a positive, normal result below 3 for `math.exp_f32` on [-80,0]
with the exact value 1 at zero. `lib/Analysis/precision_math_contracts.py` states
these assumptions.

Simulator samples on SDK 2.10.1 support them (`evidence/f32-math-20260907T143628432833Z`
in the external archive, driver `experiments/f32_math_probe.py`): 4,096 square roots
across mantissas and exponents and 4,096 exponentials in [-12,0]. The largest sampled
relative errors are 8.211e-8 for sqrt and 1.530e-6 for exp. These are samples, not
guarantees for every binary32 input.

The first probe over [-80,0] failed its predeclared 2e-6 relative-error threshold:
4.549e-6 at -79.70696. The failed gate is kept in
`evidence/f32-math-wide-domain-failure-continued.json`; no threshold was relaxed.
The kernel's derived shifted-logit magnitude is at most 10.000001908, and the scoped
backend rejects a derived domain exceeding [-12,0]. A separate probe in [-12,0] passes
the same 2e-6 threshold; the complete application also keeps its original eight
independent branch and final accuracy cases.

## RMS correlation and narrowing

Bounding a normalized output as `max_input/sqrt(epsilon)` loses the correlation
between the input and its squared norm. Instead retain the nonnegative square
sum through local reduction and the row collective. `half_output` uses a
conservative reduction depth, a positive epsilon floor, a lower rounding factor
for the squared norm, and the SDK square-root allowance above. Gamma is applied
before the inverse in f32, then the result narrows to half. The returned bound
rounds outward and refuses a potentially overflowing half result.

The finite square/sum range and precision of every communication path must be
checked separately. This helper cannot qualify a profile by itself. In
particular, a range derived for the old half arithmetic must not be silently
reused as proof for the new f32 graph, even when its numeric bound is larger.
