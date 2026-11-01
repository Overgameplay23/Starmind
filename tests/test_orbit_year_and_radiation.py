"""
Tests for the year-long orbit model and the radiation lab, pinned to hand
calculations and to the bit patterns the hardware actually uses.
"""

import struct

import numpy as np
import pytest

from radiation.bitflip import flip_bits, flip_one_bit, majority
from radiation.llm_bitflip import SCALE_BYTES, block_masks, corrupt_copy, gguf_tensor_data, score
from radiation.tinynet import BlockQuantized, Quantized, fresh_net, gradients, load_digits_split, train
from src.orbit_year import (
    SUN_DEG_PER_DAY,
    Orbit,
    beta_deg,
    dawn_dusk,
    eclipse_fraction,
    nodal_rate_deg_per_day,
    noon_midnight,
    sun_sync_inclination_deg,
)
from tools.scale import needs


# ---------- orbit plane drift ----------------------------------------------
def test_sun_sync_inclination_by_hand():
    # cos i = -0.9856 deg/day / (1.5 J2 (R/a)^2 n); at 550 km this is the textbook 97.6 deg
    assert sun_sync_inclination_deg(550.0) == pytest.approx(97.6, abs=0.1)


def test_sun_sync_node_keeps_up_with_the_sun():
    assert nodal_rate_deg_per_day(550.0, sun_sync_inclination_deg(550.0)) == pytest.approx(SUN_DEG_PER_DAY)


def test_prograde_orbits_drift_backward():
    # The ISS loses about 5 deg per day at 51.6 deg inclination and 420 km
    assert nodal_rate_deg_per_day(420.0, 51.6) == pytest.approx(-5.0, abs=0.1)


def test_polar_orbit_does_not_drift():
    assert nodal_rate_deg_per_day(550.0, 90.0) == pytest.approx(0.0, abs=1e-9)


def test_beta_of_an_equatorial_orbit_follows_the_sun():
    # i = 0: the orbit lies in the equator, so beta is the Sun's declination: 0 at the
    # equinox and 23.44 deg a quarter of a year later.
    orbit = Orbit("equatorial", 550.0, 0.0, 0.0)
    assert float(beta_deg(orbit, [0.0])[0]) == pytest.approx(0.0, abs=1e-6)
    assert abs(float(beta_deg(orbit, [365.2422 / 4])[0])) == pytest.approx(23.44, abs=0.01)


def test_dawn_dusk_stays_high_and_noon_midnight_stays_near_zero():
    # Dawn-dusk bottoms out near 90 - 23.4 (the Sun's tilt) - 7.6 (the orbit's tilt off polar) = 59 deg,
    # which is below the 67.5 deg needed to escape eclipse: that dip is the eclipse season.
    # A near-polar plane through the Sun's meridian holds the Sun at any declination, so noon-midnight stays low.
    days = np.arange(365)
    assert np.abs(beta_deg(dawn_dusk(), days)).min() == pytest.approx(59.0, abs=1.0)
    assert np.abs(beta_deg(noon_midnight(), days)).max() < 8


def test_dawn_dusk_escapes_most_eclipses():
    f = eclipse_fraction(dawn_dusk(), np.arange(365))
    assert (f == 0).mean() > 0.6
    assert f.mean() < 0.06


def test_scaling_is_linear_in_compute():
    small, big = needs(1000.0), needs(2000.0)
    assert big["radiator_two_sided_m2"] == pytest.approx(2 * small["radiator_two_sided_m2"])
    assert big["array_sso_m2"] == pytest.approx(2 * small["array_sso_m2"])


# ---------- bit flips ------------------------------------------------------
def test_flip_rate_matches_the_dose():
    data = np.zeros(1_000_000, dtype=np.uint8)
    flips = flip_bits(data, 0.01, np.random.default_rng(0))
    assert flips == pytest.approx(80_000, rel=0.02)
    assert np.unpackbits(data).sum() == pytest.approx(flips, rel=0.02)


def test_narrow_numbers_only_flip_their_stored_bits():
    data = np.zeros(10_000, dtype=np.uint8)
    flip_bits(data, 0.2, np.random.default_rng(1), bits_per_item=4)
    assert data.max() <= 0x0F and data.max() > 0


def test_zero_dose_changes_nothing():
    data = np.arange(100, dtype=np.float32)
    before = data.copy()
    assert flip_bits(data, 0.0, np.random.default_rng(0)) == 0
    assert np.array_equal(data, before)


def test_float_flips_hit_the_stored_bit_pattern():
    x = np.array([1.0], dtype=np.float32)  # 0x3F800000
    flip_one_bit(x, 0, 31)
    assert x[0] == -1.0


def test_top_exponent_bit_makes_a_small_weight_enormous():
    # 0.1 is 0x3DCCCCCD. Setting bit 30 gives 0x7DCCCCCD, about 3.4e37.
    x = np.array([0.1], dtype=np.float32)
    flip_one_bit(x, 0, 30)
    assert x[0] == pytest.approx(3.4e37, rel=0.01)


def test_low_mantissa_bit_barely_moves_a_weight():
    x = np.array([0.1], dtype=np.float32)
    flip_one_bit(x, 0, 0)
    assert x[0] == pytest.approx(0.1, rel=1e-6)


def test_majority_outvotes_one_bad_copy():
    clean = np.array([0.5, -2.0], dtype=np.float32)
    hit = clean.copy()
    flip_one_bit(hit, 0, 30)
    assert np.array_equal(majority(clean, hit, clean), clean)


def test_majority_loses_when_two_copies_share_a_flip():
    clean = np.array([0.5], dtype=np.float32)
    hit = clean.copy()
    flip_one_bit(hit, 0, 30)
    assert not np.array_equal(majority(clean, hit, hit), clean)


# ---------- the little network ---------------------------------------------
def test_gradients_match_numerical_differentiation():
    x_train, _, y_train, _ = load_digits_split()
    net = fresh_net(np.random.default_rng(0))
    x, y = x_train[:16], y_train[:16]

    def loss():
        logits = net.logits(x).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return -np.log(p[np.arange(len(y)), y]).mean()

    g = gradients(net, x, y)
    for layer, index in ((0, (3, 5)), (2, (7, 9)), (4, (2, 4))):
        original = net.layers[layer][index]
        net.layers[layer][index] = original + 1e-2
        up = loss()
        net.layers[layer][index] = original - 1e-2
        down = loss()
        net.layers[layer][index] = original
        assert g[layer][index] == pytest.approx((up - down) / 2e-2, rel=0.05, abs=1e-5)


def test_network_learns_real_digits():
    x_train, x_test, y_train, y_test = load_digits_split()
    assert train(x_train, y_train, seed=0, epochs=15).accuracy(x_test, y_test) > 0.94


def test_quantizing_keeps_accuracy():
    x_train, x_test, y_train, y_test = load_digits_split()
    net = train(x_train, y_train, seed=0, epochs=15)
    clean = net.accuracy(x_test, y_test)
    assert Quantized(net, 8).net().accuracy(x_test, y_test) == pytest.approx(clean, abs=0.02)
    b = BlockQuantized(net)
    assert b.decode(b.codes, b.scales).accuracy(x_test, y_test) == pytest.approx(clean, abs=0.02)


def test_quantized_codes_round_trip_negative_numbers():
    net = fresh_net(np.random.default_rng(0))
    q = Quantized(net, 4)
    assert all(c.max() <= 15 for c in q.codes)
    back = q.net()
    for w, b, s in zip(net.layers, back.layers, q.scales):
        assert np.abs(w - b).max() <= s / 2 + 1e-5


def test_exposed_scale_can_ruin_a_whole_block():
    net = fresh_net(np.random.default_rng(0))
    b = BlockQuantized(net)
    scales = [s.copy() for s in b.scales]
    scales[0][0] *= 1000
    damaged = b.decode(b.codes, scales)
    clean = b.decode(b.codes, b.scales)
    changed = int((damaged.layers[0] != clean.layers[0]).sum())
    assert 0 < changed <= BlockQuantized.block


# ---------- GGUF ------------------------------------------------------------
def fake_gguf(path):
    """Header, one Q5_0 tensor of 64 weights, one F32 tensor of 4."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 2, 1)
    key = b"general.name"
    out += struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", 4) + b"test"
    for name, count, kind, start in ((b"a", 64, 6, 0), (b"b", 4, 0, 64)):
        out += struct.pack("<Q", len(name)) + name + struct.pack("<I", 1) + struct.pack("<Q", count) + struct.pack("<I", kind) + struct.pack("<Q", start)
    padding = (-len(out)) % 32
    out += b"\0" * padding
    weights = bytes(range(44)) + b"\0" * 20 + np.ones(4, dtype=np.float32).tobytes()
    path.write_bytes(out + weights)
    return len(out)


def test_gguf_parser_finds_the_weights(tmp_path):
    path = tmp_path / "m.gguf"
    offset = fake_gguf(path)
    info = gguf_tensor_data(path)
    assert info["offset"] == offset and info["tensors"] == 2
    assert info["types"]["Q5_0"]["tensors"] == 1 and info["types"]["F32"]["tensors"] == 1


def test_block_masks_split_scales_from_codes(tmp_path):
    path = tmp_path / "m.gguf"
    fake_gguf(path)
    scales, codes = block_masks(gguf_tensor_data(path))
    assert scales.sum() == 2 * SCALE_BYTES  # two 22-byte blocks for 64 weights
    assert scales[0] and scales[22] and not scales[2]
    assert codes.sum() == 40
    assert not (scales & codes).any()


def test_corruption_never_touches_the_header(tmp_path):
    path, out = tmp_path / "m.gguf", tmp_path / "hit.gguf"
    offset = fake_gguf(path)
    corrupt_copy(path, out, offset, 0.5, np.random.default_rng(0))
    assert out.read_bytes()[:offset] == path.read_bytes()[:offset]
    assert out.read_bytes()[offset:] != path.read_bytes()[offset:]


def test_masked_corruption_stays_inside_the_mask(tmp_path):
    path, out = tmp_path / "m.gguf", tmp_path / "hit.gguf"
    offset = fake_gguf(path)
    scales, _ = block_masks(gguf_tensor_data(path))
    corrupt_copy(path, out, offset, 0.5, np.random.default_rng(0), scales)
    before = np.frombuffer(path.read_bytes()[offset:], np.uint8)
    after = np.frombuffer(out.read_bytes()[offset:], np.uint8)
    assert (before != after).any()
    assert np.array_equal(before[~scales], after[~scales])


def test_scoring_handles_a_model_that_would_not_run():
    assert score(None, ["x"])["crashed"] == 1.0
