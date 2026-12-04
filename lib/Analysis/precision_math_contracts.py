"""Accuracy that the f32 plans assume of the SDK square root and exponential.

The values are contracts, supported by simulator samples on SDK 2.10.1: 4,096
square roots over exponents and mantissas (largest relative error 8.2e-8) and
4,096 exponentials in [-12, 0] (largest relative error 1.6e-6), recorded by
experiments/f32_math_probe.py. They are not a proof over every binary32 input.
"""


def sqrt_bounds():
    return dict(
        reserved_relative_error=2**-16,
        sampled_relative_error=8.211e-8,
        samples=4096,
    )


def exp_bounds():
    """On [-80, 0] the result is taken to be positive, normal and below 3."""
    return dict(
        input_interval=[-80, 0],
        result_upper=3,
        zero_image=1,
        validated_interval=[-12, 0],
        sampled_relative_error=1.530e-6,
        samples=4096,
    )
