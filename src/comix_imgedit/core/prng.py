"""Deterministic pure-Python 64-bit SplitMix64 PRNG (Decision A6).

Pure Python only: independent of Python ``random`` and ``numpy.random`` version changes,
and must never import Qt.
"""

from __future__ import annotations

MASK64: int = (1 << 64) - 1
PRNG_ALGORITHM_VERSION: str = "splitmix64_v1"

_GOLDEN_GAMMA: int = 0x9E3779B97F4A7C15
_MIX_MULT_1: int = 0xBF58476D1CE4E5B9
_MIX_MULT_2: int = 0x94D049BB133111EB
_FLOAT53_SCALE: float = 1.0 / (1 << 53)
_TWO64: int = 1 << 64


def _require_int(value: object, name: str) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``) and convert to ``int``."""
    if isinstance(value, bool) or not isinstance(value, int):
        # Support numpy integer scalars without importing numpy if not needed, via __index__
        index_fn = getattr(value, "__index__", None)
        if isinstance(value, bool) or not callable(index_fn):
            raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
        return int(index_fn())
    return int(value)


class SplitMix64:
    """Deterministic 64-bit SplitMix64 pseudorandom number generator with explicit masking."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        seed_int = _require_int(seed, "seed")
        self._state: int = seed_int & MASK64

    @property
    def state(self) -> int:
        """Current internal 64-bit unsigned integer state."""
        return self._state

    def next_u64(self) -> int:
        """Advance state and return a uniformly distributed 64-bit unsigned integer."""
        self._state = (self._state + _GOLDEN_GAMMA) & MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * _MIX_MULT_1) & MASK64
        z = ((z ^ (z >> 27)) * _MIX_MULT_2) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        return z

    def next_float(self) -> float:
        """Return an IEEE-754 float64 uniformly distributed in ``[0.0, 1.0)`` (53-bit precision)."""
        return (self.next_u64() >> 11) * _FLOAT53_SCALE

    def randint(self, lo: int, hi: int) -> int:
        """Return an unbiased integer in inclusive ``[lo, hi]`` via rejection sampling."""
        lo_i = _require_int(lo, "lo")
        hi_i = _require_int(hi, "hi")
        if lo_i > hi_i:
            raise ValueError(f"randint requires lo <= hi, got lo={lo_i}, hi={hi_i}.")

        span = hi_i - lo_i + 1
        if span <= _TWO64:
            threshold = _TWO64 - (_TWO64 % span)
            while True:
                r = self.next_u64()
                if r < threshold:
                    return lo_i + (r % span)

        # Arbitrary-precision fallback for ranges wider than 2**64
        n_words = (span.bit_length() + 63) // 64
        total = 1 << (64 * n_words)
        threshold = total - (total % span)
        while True:
            r = 0
            for _ in range(n_words):
                r = (r << 64) | self.next_u64()
            if r < threshold:
                return lo_i + (r % span)
