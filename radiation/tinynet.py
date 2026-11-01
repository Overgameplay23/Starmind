"""
tinynet.py — a small real neural network, written out by hand.

Fault injection needs thousands of trials, and needs to reach every stored number
directly: weights and the optimizer's memory. So this is plain numpy, with backprop
in view. It classifies real handwritten digits (scikit-learn's 8x8 dataset, which
ships with the package), reaching about 97 % on held-out data. It trains in seconds.

The Q4 LLM in llm_bitflip.py is the real thing; this is the microscope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def load_digits_split(seed: int = 0):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    x = (digits.data.astype(np.float32) / 16.0) * 2.0 - 1.0
    return train_test_split(x, digits.target, test_size=0.25, random_state=seed, stratify=digits.target)


@dataclass
class Net:
    layers: list[np.ndarray]  # W0, b0, W1, b1, W2, b2

    def logits(self, x: np.ndarray) -> np.ndarray:
        h = x
        for k in range(0, len(self.layers) - 2, 2):
            h = np.maximum(h @ self.layers[k] + self.layers[k + 1], 0.0)
        return h @ self.layers[-2] + self.layers[-1]

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            return float(np.mean(np.argmax(self.logits(x), axis=1) == y))

    def copy(self) -> "Net":
        return Net([w.copy() for w in self.layers])

    @property
    def size_bytes(self) -> int:
        return sum(w.nbytes for w in self.layers)


def fresh_net(rng: np.random.Generator, sizes=(64, 96, 64, 10)) -> Net:
    layers = []
    for n_in, n_out in zip(sizes, sizes[1:]):
        layers.append((rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)).astype(np.float32))
        layers.append(np.zeros(n_out, dtype=np.float32))
    return Net(layers)


def gradients(net: Net, x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Backpropagation for softmax cross-entropy."""
    activations, h = [x], x
    for k in range(0, len(net.layers) - 2, 2):
        h = np.maximum(h @ net.layers[k] + net.layers[k + 1], 0.0)
        activations.append(h)
    logits = h @ net.layers[-2] + net.layers[-1]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    delta = probs / len(y)  # d(loss)/d(logits)

    grads: list[np.ndarray] = [None] * len(net.layers)
    for k in range(len(net.layers) - 2, -1, -2):
        grads[k] = activations[k // 2].T @ delta
        grads[k + 1] = delta.sum(axis=0)
        if k > 0:
            delta = (delta @ net.layers[k].T) * (activations[k // 2] > 0)
    return grads


def train(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    epochs: int = 40,
    batch: int = 32,
    lr: float = 0.002,
    on_step: Callable[[list[np.ndarray]], None] | None = None,
) -> Net:
    """
    Adam. on_step(state) runs after every update, with every array training keeps
    in memory (weights, momentum, variance), so faults can land anywhere in it.
    """
    rng = np.random.default_rng(seed)
    net = fresh_net(rng)
    m = [np.zeros_like(w) for w in net.layers]
    v = [np.zeros_like(w) for w in net.layers]
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    with np.errstate(all="ignore"):
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                pick = order[start : start + batch]
                g = gradients(net, x[pick], y[pick])
                step += 1
                for w, gi, mi, vi in zip(net.layers, g, m, v):
                    mi[...] = b1 * mi + (1 - b1) * gi
                    vi[...] = b2 * vi + (1 - b2) * gi * gi
                    w -= lr * (mi / (1 - b1**step)) / (np.sqrt(vi / (1 - b2**step)) + eps)
                if on_step is not None:
                    on_step(net.layers + m + v)
    return net


class Quantized:
    """
    The weights stored as small integers, as a deployed model keeps them. bits=8 is
    int8. bits=4 keeps each number in the low 4 bits of a byte, so flips can only
    land in those 4 stored bits. A flip can only move a weight by a bounded amount,
    because there is no exponent to corrupt. The per-layer scales are kept out of
    harm's way here, which real model files don't do; see BlockQuantized.
    """

    def __init__(self, net: Net, bits: int):
        self.bits = bits
        self.top = 2 ** (bits - 1) - 1
        self.scales = [float(np.abs(w).max()) / self.top or 1.0 for w in net.layers]
        self.codes = [np.round(w / s).astype(np.int8) for w, s in zip(net.layers, self.scales)]
        if bits < 8:
            self.codes = [c.astype(np.uint8) & (2**bits - 1) for c in self.codes]

    def decode(self, codes: list[np.ndarray]) -> Net:
        layers = []
        for c, s in zip(codes, self.scales):
            values = c.astype(np.int32)
            if self.bits < 8:
                sign = 2 ** (self.bits - 1)
                values = ((values & (2**self.bits - 1)) ^ sign) - sign
            layers.append((values * s).astype(np.float32))
        return Net(layers)

    def net(self) -> Net:
        return self.decode(self.codes)


class BlockQuantized:
    """
    int8 codes with one 16-bit float scale per 32 weights, stored right beside them.
    This is how a real GGUF block lays out memory, scales included, so radiation
    can hit a scale. One bad scale damages 32 weights at once.
    """

    block = 32

    def __init__(self, net: Net):
        self.shapes = [w.shape for w in net.layers]
        self.codes, self.scales = [], []
        for w in net.layers:
            flat = w.reshape(-1)
            n_blocks = (flat.size + self.block - 1) // self.block
            top = np.array([np.abs(flat[k * self.block : (k + 1) * self.block]).max() for k in range(n_blocks)])
            scales = (np.maximum(top, 1e-3) / 127.0).astype(np.float16)  # the floor keeps all-zero blocks representable
            repeated = np.repeat(scales.astype(np.float32), self.block)[: flat.size]
            self.codes.append(np.clip(np.round(flat / repeated), -127, 127).astype(np.int8))
            self.scales.append(scales)

    def decode(self, codes: list[np.ndarray], scales: list[np.ndarray]) -> Net:
        layers = []
        for c, s, shape in zip(codes, scales, self.shapes):
            repeated = np.repeat(s.astype(np.float32), self.block)[: c.size]
            layers.append((c.astype(np.float32) * repeated).reshape(shape))
        return Net(layers)
