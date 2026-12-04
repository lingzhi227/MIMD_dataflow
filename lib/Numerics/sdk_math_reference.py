"""Half-precision math results of the SDK 2.10.1 simulator, as measured.

`runtime/measured/` holds the result of `math.sqrt_f16` for every nonnegative
finite binary16 input and of `math.exp_f16` for every finite binary16 input,
observed in simulator runs (see runtime/measured/README.md). The functions here
look results up; they contain no library algorithm. The compiler needs the exact
results for range proofs and for bit-exact expected outputs. A measured result
does not imply standard accuracy: several thousand square roots and some
exponentials differ from the correctly rounded value by one unit in the last place.
"""

import math
import struct
from functools import lru_cache
from binary16 import bits, quantize
from frontend import check
from source_tree import source_path

FINITE = 0x7C00  # number of nonnegative finite binary16 encodings


@lru_cache(maxsize=None)
def _table(name, length):
    data = source_path("measured/" + name).read_bytes()
    check(len(data) == 2 * length, "complete measured table " + name)
    return struct.unpack("<%dH" % length, data)


def _value(word):
    return struct.unpack("<e", struct.pack("<H", word))[0]


def _half(value):
    value = float(value)
    check(
        math.isfinite(value) and value >= 0, "SDK half sqrt finite nonnegative domain"
    )
    rounded = quantize(value)
    check(rounded == value, "SDK half sqrt requires a binary16 operand")
    return rounded


def sqrt_f16(value):
    value = _half(value)
    if value == 0:
        return value
    return _value(_table("sqrt_f16.bin", FINITE)[bits(value)])


def sqrt_reciprocal_f16(value):
    root = sqrt_f16(value)
    if root == 0:
        return math.copysign(math.inf, root)
    return quantize(1.0 / root)


def rms_inverse_f16(square_sum, dimension, epsilon=1e-6):
    square_sum = _half(square_sum)
    check(
        type(dimension) is int and dimension > 0 and quantize(dimension) == dimension,
        "Exact positive half normalization dimension",
    )
    check(math.isfinite(epsilon) and epsilon > 0, "Positive finite RMS epsilon")
    mean = quantize(square_sum / dimension)
    argument = quantize(mean + quantize(epsilon))
    check(argument > 0 and math.isfinite(argument), "Finite positive RMS sqrt argument")
    return sqrt_reciprocal_f16(argument)


def _half_result(value):
    try:
        return quantize(value)
    except OverflowError:
        return math.copysign(math.inf, value)


def exp_f16(value):
    """Measured exponential over finite binary16; positive overflow is Inf."""
    value = float(value)
    check(
        math.isfinite(value) and quantize(value) == value,
        "SDK exp requires a finite binary16 operand",
    )
    word = bits(value)
    index = word if word < 0x8000 else FINITE + (word & 0x7FFF)
    return _value(_table("exp_f16.bin", 2 * FINITE)[index])


def exp_f16_nonpositive(value):
    """Keep the existing strict nonpositive API for stable softmax."""
    check(float(value) <= 0, "SDK exp requires finite nonpositive binary16 operand")
    return exp_f16(value)


def silu_f16(value):
    """The half expression x / (1 + exp(-x)), including signed zero and lost tails.

    Exact source arithmetic is not an all-domain standard-accuracy promise.
    """
    value = float(value)
    check(
        math.isfinite(value) and quantize(value) == value,
        "SDK SiLU finite half operand",
    )
    return _half_result(value / _half_result(1 + exp_f16(-value)))


def stable_silu_f16(value):
    """Stable-sign half formulation; finite range is not relative accuracy.

    Keeping the exponent nonpositive avoids positive-exp overflow. Half exp
    underflow can still remove negative tails, so applications need their own
    original-input accuracy gates.
    """
    value = float(value)
    check(math.isfinite(value) and quantize(value) == value, "stable SiLU half input")
    exponential = exp_f16(-abs(value))
    denominator = _half_result(1.0 + exponential)
    numerator = value if value >= 0 else _half_result(value * exponential)
    return _half_result(numerator / denominator)
