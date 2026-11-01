"""
bitflip.py — what a charged particle does to memory, in software.

Radiation doesn't heat a chip or slow it down. A particle dumps charge into a
memory cell and one stored bit changes: a single-event upset. Nothing crashes and
no error is raised. The number in memory is simply a different number now.

Most commodity AI memory has limited protection, and the numbers it holds are
neural-network weights. So the question "what does radiation do to AI?" comes down
to: what happens to a network when random bits in its weights flip? That needs no
particle beam to study. It needs XOR.

Dose is measured as bit error ratio (BER): the fraction of stored bits flipped.
"""

from __future__ import annotations

import numpy as np


def flip_bits(data: np.ndarray, ber: float, rng: np.random.Generator, bits_per_item: int | None = None) -> int:
    """
    Flip each stored bit with probability ber, in place. Returns how many flipped.

    Works on the raw bytes, so a float32 is treated as 32 bits of memory, the way
    the hardware sees it. bits_per_item limits flips to the low bits of each
    element, for numbers stored narrower than their array type.
    """
    raw = data.reshape(-1).view(np.uint8)
    width = bits_per_item or 8
    total = raw.size * width
    count = int(rng.binomial(total, ber))
    if count == 0:
        return 0
    positions = rng.integers(0, total, count)
    np.bitwise_xor.at(raw, positions // width, np.left_shift(1, positions % width).astype(np.uint8))
    return count


def flip_one_bit(data: np.ndarray, element: int, bit: int) -> None:
    """Flip one chosen bit of one float32 element, in place. Bit 31 is the sign."""
    data.reshape(-1).view(np.uint32)[element] ^= 1 << bit


def majority(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Triple modular redundancy: each output bit takes the value at least two copies hold."""
    x, y, z = (arr.reshape(-1).view(np.uint8) for arr in (a, b, c))
    voted = (x & y) | (x & z) | (y & z)
    return voted.view(a.dtype).reshape(a.shape).copy()
