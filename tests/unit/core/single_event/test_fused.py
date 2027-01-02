"""Small analytic and cross-path tests of the fused likelihood reduction."""

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event.fused import compile_native, fused, register_native


def inputs(n):
    """Two distinct responses and a nonuniform finite weight, with a masked sample."""
    rng = np.random.default_rng(23)
    wave = rng.normal(size=(5, n))
    wave[0] = np.arange(n) * 0.25 + 20
    wave[1] *= 1e-24
    wave[3] *= 1e-24
    data = rng.normal(size=(2, 3, n))
    data[:, :2] *= 1e-24
    data[:, 2] = abs(data[:, 2]) * 1e46
    if n > 1:
        data[0, 2, -1] = 0.0
    beam = np.array([[0.4, -0.7, 0.01], [-0.2, 0.9, -0.002]])
    return tuple(map(jnp.asarray, (wave, data, beam, np.array(1.3))))


def oracle(wave, data, beam, ratio):
    """Differentiate the complex inner product without using the kernel's expansion."""
    f, a, p, da, dp = wave

    def likelihood(x):
        scale = ratio / (ratio + x[2])
        h = (a + da * x[0]) * scale * jnp.exp(1j * (p + dp * x[0]))
        h = (
            h
            * (beam[:, 0] + 1j * beam[:, 1])[:, None]
            * jnp.exp(-2j * jnp.pi * f * (beam[:, 2, None] + x[1]))
        )
        d = data[:, 0] + 1j * data[:, 1]
        return jnp.sum(data[:, 2] * ((d.conj() * h).real - 0.5 * jnp.abs(h) ** 2))

    value, grad = jax.value_and_grad(likelihood)(jnp.zeros(3))
    return jnp.append(value, grad)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    """Build the CPU handler once outside the source tree."""
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    return register_native(compile_native(tmp_path_factory.mktemp("cpu"), "cpu"), "cpu")


@pytest.fixture
def on_cpu():
    """Run on the only platform for which the handler is registered."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.mark.usefixtures("on_cpu")
@pytest.mark.parametrize("size", [1, 255, 256, 257, 513])
def test_cpu_matches_complex_oracle(native, size):
    """Cover tails and exact block boundaries on both paths."""
    args = inputs(size)
    expected = oracle(*args)
    for kernel in (None, native):
        actual = jax.jit(lambda *xs, kernel=kernel: fused(*xs, kernel=kernel))(*args)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.usefixtures("on_cpu")
def test_transforms(native):
    """Batch distance ratios and differentiate through the optional handler."""
    args = inputs(17)

    def evaluate(ratio, kernel):
        return fused(*args[:3], ratio, kernel=kernel)

    ratios = jnp.array([1.0, 2.0])
    for transform in (jax.vmap, jax.jacfwd):
        x = ratios if transform is jax.vmap else ratios[0]
        np.testing.assert_allclose(
            transform(lambda r: evaluate(r, native))(x),
            transform(lambda r: evaluate(r, None))(x),
            rtol=1e-11,
            atol=1e-11,
        )


def test_invalid_inputs():
    """Reject malformed buffers before dispatch."""
    wave, data, beam, ratio = inputs(3)
    with pytest.raises(ValueError, match="dimensions"):
        fused(wave[:, :0], data[:, :, :0], beam, ratio)
    with pytest.raises(TypeError, match="fp64"):
        fused(wave.astype(jnp.float32), data, beam, ratio)
    with pytest.raises(ValueError, match="dimensions"):
        fused(wave, data, beam[:1], ratio)
