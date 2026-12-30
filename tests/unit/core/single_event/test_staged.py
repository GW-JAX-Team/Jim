"""Small controls for search, compiled sampling and exact refits."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event import fused
from jimgw.core.single_event.aligned import binning, likelihood, staged

pytest.importorskip(
    "ripplegw.waveforms.cbc.aligned",
    reason="Install ripple with aligned waveform support to run these tests.",
    exc_type=ModuleNotFoundError,
)


def band(tidal=False):
    f = np.arange(25.0, 33.0)
    noise = np.full_like(f, 1e-44)
    noise[0] = np.inf
    data = np.full_like(f, 1e-23 + 2e-24j, dtype=np.complex128)
    nodes = np.geomspace(20.0, 160.0, 4)
    cal = {
        "f": nodes,
        "mu_A": nodes * 0.0001,
        "mu_phi": nodes * 0.001,
        "sigma_A": nodes * 1e-7,
        "sigma_phi": nodes * 1e-7,
    }
    settings = {
        "detectors": ["L1"],
        "calibration": {"L1": cal},
        "gps": 1126259462.4,
        "start": 1126259461.9,
        "waveform": "IMRPhenomD_NRTidalv2" if tidal else "IMRPhenomD",
        "f_ref": 25.0,
        "phase_c": 0.0,
        "df": 1.0,
        "truth": {"ra": 1.0, "dec": 0.4},
        "lambda_max": 5000.0 if tidal else None,
        "bounds": {
            "M_c": [1.2, 1.2002] if tidal else [25.0, 25.3],
            "q_min": 0.5,
            "a_max": 0.8,
            "d_L": [100.0, 800.0],
            "t_c": [-0.1, 0.1],
        },
    }
    return settings, f, {"L1": data}, {"L1": noise}


@pytest.mark.parametrize("tidal", [False, True])
def test_run(tidal, tmp_path):
    # Small real waveform bands, search and compiled walks. No timing claims.
    plan = staged.Schedule(12, 2, 12)
    target = (
        None
        if tidal
        else fused.register_products(fused.compile_native(tmp_path, "cpu"), "cpu")
    )
    events = []
    result = staged.run(
        *band(tidal),
        seed=3,
        product_kernel=target,
        observer=lambda index, name, state: events.append((index, name)),
        mixed_search=tidal,
        pilot=plan,
        final=plan,
        chunk_size=2,
        dlogz=1.0,
        max_iter=150,
    )
    assert [r.seed for r in result.stages] == ([3, 1003] if tidal else [3, 1003, 2003])
    for record, next_record in zip(result.stages[:-1], result.stages[1:], strict=True):
        assert len(record.refit_scores) == 8
        ix = record.refit_indices[np.argmax(record.refit_scores)]
        assert next_record.fiducial.intrinsic["M_c"] == record.posterior.points[ix, 0]
        assert ("lambda_1" in next_record.fiducial.intrinsic) == tidal
        assert (
            record.wall_seconds
            >= record.compile_seconds + record.execute_seconds + record.refit_seconds
            > 0
        )
    assert [i for i, name in events if name == "walk"] == list(
        range(len(result.stages))
    )
    assert not result.stages[-1].refit_indices
    assert result.posterior.weights.sum() == pytest.approx(1)
    assert np.isfinite(result.posterior.log_evidence)


def test_refit():
    model = likelihood.from_band(*band())
    points = np.tile(model.bounds.mean(axis=1), (10, 1))
    points[:, 0] += np.arange(10) * 0.01
    posterior = SimpleNamespace(points=points, log_density=np.arange(10.0))

    def prior(x):
        return 2 * np.arange(len(x))

    fid, indices, values = staged._refit(
        model, posterior, lambda x: -abs(x[:, 0] - points[4, 0]), prior
    )
    assert indices == tuple(range(7, -1, -1))
    assert fid.intrinsic["M_c"] == points[4, 0] and max(values) == 0
    with pytest.raises(ValueError, match="Nonfinite"):
        staged._refit(model, posterior, lambda x: np.full(len(x), np.nan), prior)


def test_mask():
    s, f, d, psd = band()
    model = likelihood.from_band(s, f, d, psd)
    assert model.band.weights[0][0] == 0.0
    z, _, _ = binning.moments(
        np.ones_like(f),
        model.band.weights[0],
        d["L1"],
        np.ones((8, 1)),
        np.array([0, 1, 7]),
    )
    assert z[0, 0] == 0.0
    assert z[:, 0].sum() == pytest.approx(
        np.sum(model.band.weights[0] * d["L1"].conj()),
        rel=8 * np.finfo(float).eps,
        abs=0,
    )
    for noise in [np.full_like(f, np.inf), np.roll(psd["L1"], 2)]:
        with pytest.raises(ValueError, match="detector data"):
            likelihood.from_band(s, f, d, {"L1": noise})


def test_cpu(tmp_path):
    target = fused.register_products(fused.compile_native(tmp_path, "cpu"), "cpu")
    execute = staged._Execution(target)
    h = jnp.array([1.0 + 2j, 3.0 - 4j])
    d = jnp.array([1.0 - 1j, 3.0 + 4j])
    w = jnp.array([0.0, 2.0])
    fn = jax.jit(lambda h, d, w: fused.weighted_products(h, d, w, kernel=target))
    for _ in range(2):
        z, p = execute("initial", fn, h, d, w)
        np.testing.assert_array_equal(z, w * d.conj() * h)
        np.testing.assert_array_equal(p, w * (h.real**2 + h.imag**2))
    with pytest.raises(ValueError, match="dispatch"):
        staged._Execution(target)("initial", jax.jit(lambda x: x + 1), h)
    with pytest.raises(ValueError, match="dispatch"):
        staged._Execution(None)("walk", fn, h, d, w)


def test_cuda_registration(monkeypatch):
    calls = []
    monkeypatch.setattr(fused, "_LIBRARIES", {})
    monkeypatch.setattr(
        fused.ctypes,
        "CDLL",
        lambda _: SimpleNamespace(detector_products=42, graph_detector_products=43),
    )
    monkeypatch.setattr(jax.ffi, "pycapsule", lambda x: x)
    monkeypatch.setattr(
        jax.ffi,
        "register_ffi_target",
        lambda name, fn, platform: calls.append((name, fn, platform)),
    )
    target = fused.register_products("mock", "cuda")
    graph = fused.register_products("mock", "cuda", batched=True, graph=True)
    assert calls == [(target, 42, "CUDA"), (graph, 43, "CUDA")]
    with pytest.raises(ValueError, match="variant"):
        fused.register_products("mock", "cuda", batched=True, direct=True, graph=True)
    with pytest.raises(ValueError, match="CUDA"):
        fused.register_products("mock", "cpu", batched=True, graph=True)
    with pytest.raises(ValueError, match="dispatch"):
        staged._Execution(target)("walk", jax.jit(lambda x: x + 1), jnp.ones(2))


def _build(tmp_path, *, waveform=False, grouped=False):
    device = jax.devices()[0]
    backend = "cuda" if device.platform == "gpu" else "cpu"
    arch = (
        str(device.compute_capability).replace(".", "") if backend == "cuda" else None
    )
    return fused.compile_native(
        tmp_path,
        backend,
        architecture=arch,
        waveform=waveform,
        grouped=grouped and backend == "cuda",
    ), backend


def _bin_target(tmp_path, *, project=False):
    return fused.register_bins(*_build(tmp_path), project=project)


@pytest.mark.parametrize(
    "fault", ["mixed_parents", "tie", "cutoff", "child_equal", "child_below"]
)
def test_trace_order(fault):
    """Individually plausible traces can violate paired replacement."""
    from scipy.special import logsumexp

    initial, _ = jax.random.split(jax.random.key(42))
    _, key = jax.random.split(initial)
    p = np.asarray(jax.random.uniform(key, (24, 10), jnp.float32))
    scores = np.arange(24, dtype=np.float32) // 2
    stage = SimpleNamespace(
        seed=42,
        schedule=SimpleNamespace(live=6, delete=2),
        posterior=SimpleNamespace(support_hits=24, accepted=np.array([2])),
    )
    mass = -np.cumsum([1 / 6, 1 / 5])

    def check(deleted, parents, final, *, stationary=False):
        moves = np.array([[0 if stationary else 1, 1]])
        children = [parents[0] if stationary else 6, 7]
        stage.posterior.accepted = moves.sum(axis=1)
        levels = scores[final]
        dead = np.column_stack([p[deleted], scores[deleted]])
        logz = logsumexp(dead[:, 10] + np.log(-np.diff(np.exp(np.r_[0.0, mass]))))
        remaining = np.logaddexp(
            0.0, mass[-1] + logsumexp(levels.astype(float)) - np.log(6) - logz
        )
        state = SimpleNamespace(
            iteration=1,
            invalid=False,
            accepts=stage.posterior.accepted,
            trace=(p[parents][None], p[children][None], moves),
            history=dead[None],
            live=p[final],
            levels=levels,
            log_integral=logz,
            remaining=remaining,
        )
        _check_stage(stage, [("initial", scores), ("walk", state)], 10.0)

    check([0, 1], [2, 4], [2, 3, 4, 5, 6, 7])
    if fault in ("child_equal", "child_below"):
        # An unchanged survivor may tie the cutoff.
        scores[2] = 0
        check([0, 1], [2, 4], [2, 2, 3, 4, 5, 7], stationary=True)
        scores[2] = 1
    with pytest.raises(AssertionError):
        if fault in ("child_equal", "child_below"):
            # Keep the final population correctly sorted despite the invalid child.
            scores[6] = 0 if fault == "child_equal" else -1
            check([0, 1], [2, 4], [6, 2, 3, 4, 5, 7])
        elif fault == "mixed_parents":
            check([0, 1], [2, 5], [2, 3, 4, 5, 6, 7])
        elif fault == "tie":
            check([0, 1], [2, 4], [2, 3, 4, 5, 7, 6])
        else:
            check([0, 2], [1, 4], [1, 3, 4, 5, 6, 7])


def _check_stage(stage, events, tolerance):
    """Reconstruct evidence, stopping and the complete live set from a traced run."""
    from scipy.special import logsumexp

    n, k = stage.schedule.live, stage.schedule.delete
    name, state = events[-1]
    assert name == "walk" and not state.invalid
    count = int(state.iteration)
    initial, _ = jax.random.split(jax.random.key(stage.seed))
    pool = []
    for name, scores in events[:-1]:
        assert name == "initial"
        initial, draw = jax.random.split(initial)
        p = np.asarray(jax.random.uniform(draw, (4 * n, 10), jnp.float32))
        pool.extend(np.column_stack((p, scores))[np.isfinite(scores)])
    assert len(pool) == stage.posterior.support_hits
    np.testing.assert_array_equal(state.accepts[:count], stage.posterior.accepted)
    x, y, moves = (np.asarray(a[:count]) for a in state.trace)
    np.testing.assert_array_equal(moves.sum(axis=1), stage.posterior.accepted)
    np.testing.assert_array_equal(x[moves == 0], y[moves == 0])
    levels = np.asarray(state.levels)
    assert np.all(np.diff(levels) >= 0)
    dead = np.asarray(state.history[:count])
    assert np.all(np.diff(dead[:, :, 10], axis=1) >= 0)
    # Every child eventually appears among the dead or in the final set.
    # Recover its score there, then replay each stable sort in forward order.
    final = np.column_stack((state.live, levels))
    lookup = {}
    for row in np.vstack((dead.reshape(-1, 11), final)):
        assert lookup.setdefault(tuple(row[:10]), row[10]) == row[10]
    live = np.asarray(pool[:n])
    for i in range(count):
        ordered = live[np.argsort(live[:, 10], kind="stable")]
        np.testing.assert_array_equal(dead[i], ordered[:k])
        survivors = ordered[k:]
        assert dead[i, -1, 10] <= survivors[0, 10]
        # All parents in one batch come from the same side of each pair.
        parents = set(map(tuple, x[i]))
        assert any(
            parents.issubset(map(tuple, survivors[side::2, :10])) for side in (0, 1)
        )
        child_scores = np.asarray([lookup[tuple(child)] for child in y[i]])
        assert np.all(child_scores[moves[i] > 0] > dead[i, -1, 10])
        live = np.vstack((np.column_stack((y[i], child_scores)), survivors))
    np.testing.assert_array_equal(final, live[np.argsort(live[:, 10], kind="stable")])
    shrink = np.tile(1.0 / np.arange(n, n - k, -1), count)
    mass = -np.cumsum(shrink)
    logz = logsumexp(
        dead[:, :, 10].ravel() + mass + shrink + np.log(-np.expm1(-shrink))
    )
    remaining = np.logaddexp(
        0.0, mass[-1] + logsumexp(levels.astype(float)) - np.log(n) - logz
    )
    assert float(state.log_integral) == pytest.approx(logz, rel=1e-12)
    assert float(state.remaining) == pytest.approx(remaining, abs=1e-10)
    assert remaining <= tolerance


@pytest.mark.parametrize("tidal", [False, True])
@pytest.mark.parametrize(
    "native",
    [False, True, "project", "waveform", "transition", "density", "whole", "stage"],
)
def test_binned_reweight(
    tidal, native, tmp_path, *, local_control=False, banded=False, speculative=False
):
    """Exercise all stages with real compressed waveforms and a dense correction."""
    settings, _, _, _ = band(tidal)
    if local_control:
        cal = settings["calibration"]["L1"]
        settings["calibration"]["L1"] = {
            k: np.interp(np.geomspace(20, 160, 6), cal["f"], v) for k, v in cal.items()
        }
    settings["df"] = 0.125
    grid = np.arange(25.0, 33.0, settings["df"])
    data = {"L1": np.full(len(grid), 1e-23 + 2e-24j)}
    psd = {"L1": np.full(len(grid), 1e-44)}
    plan = staged.Schedule(32, 8, 28)
    events = []
    waveform_kernel = None
    transition_kernel = None
    density_kernels = None
    walk_kernel = None
    if native in ("waveform", "transition", "density", "whole", "stage"):
        from ripplegw.waveforms.cbc.native import register

        built = _build(tmp_path, waveform=True)
        target = fused.register_bins(*built, project=True)
        waveform_kernel = register(*built)
        if native in ("density", "whole", "stage"):
            from jimgw.core.single_event.aligned.native import (
                register as register_density,
            )

            density_kernels = register_density(*built)
            if native in ("whole", "stage"):
                from jimgw.core.single_event.aligned.native import register_walk

                walk_kernel = register_walk(*built, stage=native == "stage")
        if native in ("transition", "density"):
            transition_kernel = fused.register_transition(*built)
    else:
        target = _bin_target(tmp_path, project=native == "project") if native else None
    result = staged.run(
        settings,
        grid,
        data,
        psd,
        seed=3,
        pilot=plan,
        final=plan,
        dlogz=1.0,
        max_iter=150,
        chunk_size=4,
        binned_reweight=True,
        bin_kernel=target,
        waveform_kernel=waveform_kernel,
        transition_kernel=transition_kernel,
        density_kernels=density_kernels,
        walk_kernel=walk_kernel,
        banded=banded,
        speculative=speculative,
        final_phase_fit=native == "stage",
        trace_walkers=native == "stage",
        observer=(lambda i, name, state: events.append((i, name, state)))
        if native == "stage"
        else None,
        detector_frame=native in ("density", "whole", "stage") and not tidal,
    )
    if native == "stage":
        assert result.final_phase_fit and not result.linear_free
        for i, stage in enumerate(result.stages):
            _check_stage(
                stage,
                [(name, state) for index, name, state in events if i == index],
                1.0,
            )
    assert result.walk_kernel == walk_kernel
    assert result.density_kernels == density_kernels
    assert result.transition_kernel == transition_kernel
    assert result.waveform_kernel == waveform_kernel
    assert result.bin_kernel == target
    assert result.transformed and result.mixed_search
    assert len(result.stages) == (2 if tidal else 3)
    assert all(0 < r.bins < len(grid) - 1 for r in result.stages)
    assert all(len(r.refit_scores) == 8 for r in result.stages[:-1])
    c = result.correction
    assert c.count.sum() == 5000 and result.correction_seconds > 0
    np.testing.assert_array_equal(result.posterior.points[c.index], c.points)
    assert c.weights.sum() == pytest.approx(1)
    assert 0 < c.ess_fraction <= 1 + 1e-12
    assert c.log_evidence == pytest.approx(
        result.posterior.log_evidence + c.log_mean_weight
    )


@pytest.mark.parametrize("tidal", [False, True])
def test_phase_coordinates(tidal, monkeypatch):
    """Fit the ripple phase at every stage and keep the tidal sky fixed."""
    from jimgw.core.single_event.aligned import proposals

    settings, _, _, _ = band(tidal)
    settings["df"] = 0.125
    grid = np.arange(25.0, 33.0, settings["df"])
    data = {"L1": np.full(len(grid), 1e-23 + 2e-24j)}
    psd = {"L1": np.full(len(grid), 1e-44)}
    refs = []
    fit = proposals.linear_free_shift

    def capture(model, intrinsic):
        refs.append(intrinsic)
        return fit(model, intrinsic)

    monkeypatch.setattr(proposals, "linear_free_shift", capture)
    plan = staged.Schedule(32, 8, 28)
    result = staged.run(
        settings,
        grid,
        data,
        psd,
        seed=3,
        pilot=plan,
        final=plan,
        dlogz=1.0,
        max_iter=150,
        chunk_size=4,
        binned_reweight=True,
        detector_frame=not tidal,
        linear_free=True,
    )
    assert result.linear_free and result.detector_frame == (not tidal)
    assert refs == [stage.fiducial.intrinsic for stage in result.stages]
    for stage in result.stages:
        b = stage.sampling_bounds
        if tidal:
            np.testing.assert_array_equal(b[8:], [[0, 5000], [0, 5000]])
        else:
            np.testing.assert_array_equal(b[8:], [[0, np.pi], [0, 2 * np.pi]])
            assert b[7, 0] < -0.16 and b[7, 1] > 0.16
    assert result.correction.weights.sum() == pytest.approx(1)
    assert np.isfinite(result.correction.log_evidence)


def test_incompatible_coordinates():
    """Reject ambiguous option combinations before building the likelihood."""
    with pytest.raises(ValueError, match="fixed sky"):
        staged.run(*band(True), seed=1, detector_frame=True, binned_reweight=True)
    for key in ("linear_free", "detector_frame"):
        with pytest.raises(ValueError, match="transformed"):
            staged.run(*band(), seed=1, **{key: True})
        with pytest.raises(TypeError, match="boolean"):
            staged.run(*band(), seed=1, **{key: 1})


def test_detector_order():
    """The first vertex sets arrival and the ordered baseline sets zenith."""
    from jimgw.core.single_event.aligned import coordinates
    from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time

    settings = band()[0]
    settings["detectors"] = ["L1", "H1"]
    model = SimpleNamespace(settings=settings)
    box = np.tile([-1.0, 1.0], (10, 1))
    frame, bounds = coordinates.detector_chart(SimpleNamespace(model=model), box)
    first, second = likelihood.network(settings["detectors"])
    gmst = cached_greenwich_mean_sidereal_time(settings["gps"])
    x = jnp.array([0.0] * 8 + [0.6, 0.2])
    c = frame.geometry.forward(x)
    delay = first.delay_from_geocenter(x[8], x[9], gmst)
    np.testing.assert_allclose(c[7], delay, atol=1e-14, rtol=0)
    baseline = np.linalg.norm(first.vertex - second.vertex)
    dt = second.delay_from_geocenter(x[8], x[9], gmst) - delay
    np.testing.assert_allclose(
        jnp.cos(c[8]), dt * 299792458 / baseline, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        bounds[7],
        box[7] + np.array([-1, 1]) * np.linalg.norm(first.vertex) / 299792458,
        atol=1e-14,
        rtol=0,
    )
    for vertex in (first.vertex, np.zeros(2), np.full(3, np.nan)):
        with pytest.raises(ValueError, match="baseline|geometry"):
            coordinates.Geometry(first.vertex, vertex, gmst, "both")


@pytest.mark.parametrize("layout", ["batched", "direct"])
def test_batched_products(tmp_path, layout):
    """Cross a block boundary and exercise both shared and mapped inputs."""
    lib = fused.compile_native(tmp_path, "cpu")
    target = fused.register_products(
        lib, "cpu", batched=True, direct=layout == "direct"
    )
    h = jnp.arange(4 * 257, dtype=jnp.float64).reshape(4, 257) + 2j
    d = 3j - h
    w = jnp.real(h) % 4

    def products(a, b, c):
        return fused.weighted_products(a, b, c, kernel=target)

    for axes in [(0, None, None), (0, 0, 0), (None, 0, 0), (0, None, 0), (0, 0, None)]:
        args = tuple(
            x if axis == 0 else x[0] for x, axis in zip((h, d, w), axes, strict=True)
        )
        mapped = jax.jit(jax.vmap(products, in_axes=axes))
        hlo = mapped.lower(*args).compile().as_text()
        assert target in hlo
        assert "while(" not in hlo
        if layout == "direct":
            assert "concatenate(" not in hlo
            assert "c128[4,257]" in hlo
        (z, p), (dz, dp) = jax.jvp(mapped, args, tuple(jnp.ones_like(x) for x in args))
        a, b, c = args
        np.testing.assert_array_equal(z, c * b.conj() * a)
        np.testing.assert_array_equal(p, c * (a.real**2 + a.imag**2))
        np.testing.assert_array_equal(dz, b.conj() * a + c * (a + b.conj()))
        np.testing.assert_array_equal(dp, a.real**2 + a.imag**2 + 2 * c * a.real)


def test_reduced_products(tmp_path):
    """Check totals, calibration arrays and tangents across a partial block."""
    lib = fused.compile_native(tmp_path, "cpu")
    target = fused.register_products(lib, "cpu", batched=True, reduced=True)
    with pytest.raises(ValueError):
        fused.register_products(lib, "cpu", batched=True, reduced=True, direct=True)

    def products(a, b, c):
        return fused.weighted_products(a, b, c, kernel=target)

    def reference(a, b, c):
        z, p = c * b.conj() * a, c * (a.real**2 + a.imag**2)
        return z, p, z.sum(), p.sum()

    for n in (1, 256, 257, 513):
        h = jnp.arange(4 * n, dtype=jnp.float64).reshape(4, n) + 2j
        d, w = 3j - h, h.real % 5 + 1
        for axes in [(0, None, None), (None, 0, 0), (0, 0, 0)]:
            args = tuple(
                x if axis == 0 else x[0]
                for x, axis in zip((h, d, w), axes, strict=True)
            )
            tangents = tuple(jnp.ones_like(x) for x in args)
            actual = jax.jvp(jax.jit(jax.vmap(products, in_axes=axes)), args, tangents)
            expected = jax.jvp(jax.vmap(reference, in_axes=axes), args, tangents)
            for x, y in zip(
                jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
            ):
                np.testing.assert_array_equal(x, y)


def test_reduced_calibration(tmp_path):
    """Both the raw and mean-corrected paths consume the new outputs."""
    lib = fused.compile_native(tmp_path, "cpu")
    target = fused.register_products(lib, "cpu", batched=True, reduced=True)
    ref = likelihood.from_band(*band(True))
    native = likelihood.from_band(*band(True), product_kernel=target)
    x = jnp.array(ref.bounds.mean(axis=1))

    def evaluate(model):
        def fn(x):
            p = model.point(x)
            return model.log_likelihood(x), model.phase_only(p), *model.diagnostics(p)

        return jax.jit(fn)(x)

    for actual, expected in zip(evaluate(native), evaluate(ref), strict=True):
        assert jnp.isfinite(actual)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_native_bins(tmp_path):
    """Compare complex interpolation with a direct dense sum and test derivatives."""
    target = _bin_target(tmp_path)
    rng = np.random.default_rng(42)
    n = 513
    idx = np.r_[0, 1, np.arange(2, n, 2)]
    data = rng.normal(size=n) + 1j * rng.normal(size=n)
    basis = rng.normal(size=(n, 3))
    table = binning.moments(np.ones(n, complex), np.ones(n), data, basis, idx)
    r = jnp.asarray(
        rng.normal(size=(4, len(idx))) + 1j * rng.normal(size=(4, len(idx)))
    )

    def native(x):
        return binning.contract(table, x, kernel=target)

    fn = jax.jit(jax.vmap(native)).lower(r).compile()
    assert target in fn.as_text()
    actual = fn(r)
    for row, x in enumerate(r):
        h = np.interp(np.arange(n), idx, np.asarray(x))
        b = np.column_stack((np.ones(n), basis))
        z = (data.conj() * h) @ b
        g = (b.T * abs(h) ** 2) @ b
        for a, v in zip(
            actual, (z[0], g[0, 0], z[1:], g[0, 1:], g[1:, 1:]), strict=True
        ):
            np.testing.assert_allclose(a[row], v, atol=1e-10, rtol=1e-12)

    def score(t, x, kernel):
        return sum(
            jnp.sum(y.real + y.imag) for y in binning.contract(t, x, kernel=kernel)
        )

    grad = jax.grad(score, argnums=(0, 1))
    for a, v in zip(
        jax.tree.leaves(grad(table, r[0], target)),
        jax.tree.leaves(grad(table, r[0], None)),
        strict=True,
    ):
        np.testing.assert_allclose(a, v, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="dispatch"):
        staged._Execution(None)("walk", jax.jit(native), r[0])
    with pytest.raises(ValueError, match="binned"):
        staged.run({}, None, None, None, seed=1, bin_kernel=target)
    with pytest.raises(ValueError, match="registered"):
        binning.contract(table, r[0], kernel="detector_products_fake")
    with pytest.raises(TypeError, match="fp64"):
        native(r[0].astype(jnp.complex64))
    with pytest.raises(ValueError, match="nonempty"):
        native(r[0, :0])
    with pytest.raises(ValueError, match="Inconsistent"):
        native(r[0, 1:])


def test_projected_bins(tmp_path):
    """Check time sign, phase, shared references, zero tails and cross-tile edges."""
    target = _bin_target(tmp_path, project=True)
    rng = np.random.default_rng(16)
    for n in (2, 256, 257, 517):
        _check_projection(n, rng, target)


def _check_projection(n, rng, target):
    grid = jnp.linspace(20.0, 2048.0, n)
    ref = jnp.asarray(1e-23 * (rng.normal(size=n) + 1j * rng.normal(size=n)))
    if n > 2:
        ref = ref.at[-1].set(0)
    table = tuple(
        map(
            jnp.asarray,
            (
                rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)),
                rng.normal(size=(n, 6)),
                rng.normal(size=(n - 1, 6)),
            ),
        )
    )
    amp = jnp.asarray(1e-23 * rng.normal(size=(3, n)))
    phase = jnp.asarray(rng.normal(size=(3, n)))
    beam = jnp.array([[0.4, -0.7, 0.003], [-0.1, 0.2, -0.01], [0.3, 0.5, 0.0]])

    def evaluate(a, p, b):
        return binning.projected_contract(table, grid, ref, a, p, b, kernel=target)

    def control(a, p, b):
        h = (
            a
            * jnp.exp(1j * p)
            * (b[0] + 1j * b[1])
            * jnp.exp(-2j * jnp.pi * grid * b[2])
        )
        return binning.contract(table, binning._ratio(h, ref))

    args = amp, phase, beam
    compiled = jax.jit(jax.vmap(evaluate)).lower(*args).compile()
    assert target in compiled.as_text()
    for v, w in zip(compiled(*args), jax.vmap(control)(*args), strict=True):
        np.testing.assert_allclose(v, w, atol=1e-9, rtol=1e-10)
    if n == 257:

        def grad(fn):
            return jax.grad(
                lambda *x: sum(jnp.sum(y.real + y.imag) for y in fn(*x)),
                argnums=(0, 1, 2),
            )(*(a[0] for a in args))

        for v, w in zip(grad(evaluate), grad(control), strict=True):
            np.testing.assert_allclose(v, w, atol=0.0, rtol=1e-10)


@pytest.mark.parametrize("tidal", [False, True])
def test_mode_inputs(tidal, tmp_path):
    """Compare sparse candidate synthesis with the dense two-detector waveform."""
    settings, f, data, psd = band(tidal)
    settings["phase_c"] = 0.39
    settings["detectors"].append("H1")
    settings["calibration"]["H1"] = settings["calibration"]["L1"]
    data["H1"], psd["H1"] = data["L1"], psd["L1"]
    model = likelihood.from_band(settings, f, data, psd)
    x = jnp.asarray(model.bounds[:, 0] + 0.37 * np.diff(model.bounds)[:, 0])
    idx = jnp.array([0, 1, 2, 5, 7])

    def compare(x):
        point = model.point(x)
        grid = model.band.grid[idx]
        amp, phase, beams = model.mode_inputs(point, grid)
        projected = tuple(
            amp
            * jnp.exp(1j * phase)
            * (b[0] + 1j * b[1])
            * jnp.exp(-2j * jnp.pi * grid * b[2])
            for b in beams
        )
        return projected, model.band.project(point, model.band.grid)

    projected, expected = jax.jit(compare)(x)
    assert len(projected) == 2
    for v, w in zip(projected, expected, strict=True):
        assert np.all(np.abs(w[idx]) > 0)
        np.testing.assert_allclose(v, w[idx], atol=0.0, rtol=1e-9)

    # An edge at every frequency removes interpolation error. This leaves
    # a direct check of both detector sums and the calibrated scalar.
    target = _bin_target(tmp_path, project=True)
    ref = np.full((2, len(f)), 1e-23 + 2e-24j)
    score = binning._summarize(model, ref, np.arange(len(f)), bin_kernel=target)
    native = jax.jit(score).lower(x).compile()
    assert target in native.as_text()
    dense = jax.jit(model.log_likelihood)(x)
    assert np.isfinite(dense)
    np.testing.assert_allclose(native(x), dense, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("tidal", [False, True])
def test_native_waveform(tidal, tmp_path):
    """Cover sparse grids, both sides of joins and physical cutoffs, and a mapped batch."""
    from ripplegw.waveforms.cbc import aligned, native

    target = native.register(*_build(tmp_path, waveform=True))
    tides = [300.0, 700.0] if tidal else []
    params = jnp.array(
        [1.22 if tidal else 28.0, 0.242, 0.15, -0.08, *tides, 320.0, 0.002, 0.31]
    )
    df = 0.125
    ref = 25.0
    joins, cut, merger = native.boundaries(params, df)
    anchors = np.r_[np.asarray(joins[:4]), float(cut)]
    if tidal:
        anchors = np.r_[anchors, float(merger), float(merger) * 1.2]
    grid = jnp.asarray(
        np.unique(
            np.r_[
                np.linspace(20.0, 2048.0, 259),
                anchors,
                anchors - 0.001,
                anchors + 0.001,
            ]
        )
    )
    batch = jnp.stack([params, params.at[2].set(-0.12)])

    def evaluate(p):
        return native.aligned_parts(grid, p, ref, delta_f=df, kernel=target)

    def control(p):
        return aligned.aligned_parts(grid, p, ref, delta_f=df)

    compiled = jax.jit(jax.vmap(evaluate)).lower(batch).compile()
    assert target in compiled.as_text()
    assert native.coefficient_target(target) in compiled.as_text()
    # Exercise asymmetric masses and the low-deformability branch too.
    extra = params.at[1].set(0.20).at[2].set(-0.45)
    if tidal:
        extra = extra.at[4:6].set(jnp.array([0.0, 0.5]))
    probes = jnp.vstack((batch, extra))
    actual = jax.jit(jax.vmap(lambda p: native._coefficients(p, ref, df, target)))(
        probes
    )
    expected = jax.jit(jax.vmap(lambda p: native._pack(p, ref, df)))(probes)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)
    a, b = compiled(batch)
    c, d = jax.jit(jax.vmap(control))(batch)
    np.testing.assert_array_equal(a == 0, c == 0)
    np.testing.assert_allclose(a, c, rtol=1e-8, atol=0.0)
    np.testing.assert_allclose(b, d, rtol=0.0, atol=1e-8)
    assert np.any(a == 0) and np.any(a != 0)
    if not tidal:
        assert np.all(a[0, grid >= cut] == 0)
    else:
        assert np.all(a[0, grid >= 1.2 * merger] == 0)

    # At a single supported frequency, distance scales the amplitude as
    # 1/D and the time/phase offsets have known slopes.
    def single(p):
        return native.aligned_parts(grid[:1], p, ref, delta_f=df, kernel=target)

    direction = jnp.zeros_like(params).at[-3:].set(jnp.array([1.0, 1.0, 1.0]))
    (a0, _), (da, dp) = jax.jit(lambda p: jax.jvp(single, (p,), (direction,)))(params)
    np.testing.assert_allclose(da, -a0 / params[-3], atol=0.0, rtol=1e-10)
    np.testing.assert_allclose(dp, 2.0 - 2 * jnp.pi * grid[:1], atol=0.0, rtol=1e-12)
    with pytest.raises(ValueError, match="nonempty"):
        native.aligned_parts(grid[:0], params, ref, delta_f=df, kernel=target)
    with pytest.raises(ValueError, match="projected"):
        staged.run({}, None, None, None, seed=1, waveform_kernel=target)
    with pytest.raises(ValueError, match="waveform dispatch"):
        staged._Execution(None)("walk", jax.jit(single), params)


def test_native_transition(tmp_path):
    """Cover ties, open bounds, failed scores and rejection without moving."""
    target = fused.register_transition(*_build(tmp_path))
    points = jnp.full((7, 2), 0.5, dtype=jnp.float32)
    values = jnp.full((7,), 3.0, dtype=jnp.float32)
    trial = points + 0.25
    levels = jnp.array(
        [2.0, 1.0, -jnp.inf, jnp.nan, jnp.inf, 5.0, 4.0], dtype=jnp.float32
    )
    inside = jnp.array([True] * 5 + [False, True])
    shift = jnp.asarray(
        [[0.25, 0], [-0.5, 0], [0.125, -0.125], [0, 0], [0, 0], [0.5, 0], [-0.125, 0]],
        jnp.float32,
    )

    def step(*args):
        return fused.transition(*args, kernel=target)

    result = jax.jit(step)(
        points,
        values,
        trial,
        levels,
        inside,
        jnp.float32(1),
        shift,
        jnp.ones((7, 1), jnp.float32),
        jnp.zeros_like(shift),
        jnp.ones_like(shift, dtype=bool),
    )
    x, y, candidate, valid, take, bad = result
    np.testing.assert_array_equal(take, [True, False, False, False, False, False, True])
    np.testing.assert_array_equal(bad, [False, False, False, True, True, False, False])
    np.testing.assert_array_equal(valid, [False, False, True, True, True, False, True])
    np.testing.assert_array_equal(x, jnp.where(take[:, None], trial, points))
    np.testing.assert_array_equal(y, jnp.where(take, levels, values))
    np.testing.assert_array_equal(candidate, jnp.where(valid[:, None], x + shift, x))

    # Rounding the product before the add changes this candidate by two ulps.
    diff = jnp.full_like(points, -0.45)
    gamma = jnp.full((7, 1), 0.7, jnp.float32)
    jitter = jnp.full_like(points, 0.00004)
    mask = jnp.broadcast_to(jnp.array([True, False]), points.shape)
    args = (
        points,
        values,
        trial,
        levels,
        inside,
        jnp.float32(1),
        diff,
        gamma,
        jitter,
        mask,
    )
    rounded = jax.jit(step)(*args)[2]
    g, d, e = map(np.float32, (0.7, -0.45, 0.00004))
    one_round = np.float32(0.5 + np.float32(float(g) * float(d) + float(e)))
    two_rounds = np.float32(0.5 + np.float32(g * d + e))
    assert one_round != two_rounds
    np.testing.assert_array_equal(rounded[1], [one_round, np.float32(0.5)])
    with pytest.raises(ValueError, match="nonempty"):
        step(*[x[:0] if x.ndim else x for x in args])
    with pytest.raises(TypeError, match="float32"):
        step(*args[:-1], mask.astype(jnp.int32))


def test_displacement_rounding():
    """The scaled difference must retain its low bits until the jitter is added."""
    from jimgw.core import nested

    g, d, e = map(np.float32, (0.7, -0.45, 0.00004))
    expected = np.float32(float(g) * float(d) + float(e))
    assert expected != np.float32(g * d + e)
    args = tuple(jnp.asarray([x], dtype=jnp.float32) for x in (g, d, e))
    for fn in (nested._displacement, jax.jit(nested._displacement)):
        result = fn(*args)
        assert result.dtype == jnp.float32
        np.testing.assert_array_equal(result, [expected])


def test_native_walk(tmp_path):
    """Replay the same random draws against the portable differential evolution walk."""
    from jimgw.core import nested

    target = fused.register_transition(*_build(tmp_path))
    rng = np.random.default_rng(42)
    donors = jnp.asarray(rng.uniform(0.25, 0.75, (21, 10)), jnp.float32)
    x = jnp.asarray(rng.uniform(0.1, 0.9, (9, 10)), jnp.float32)

    def score(p):
        return -jnp.sum((p - 0.5) ** 2, axis=1)

    def run(steps, trace, kernel):
        def walk(key):
            return nested._walk(
                key,
                x,
                score(x),
                donors,
                jnp.float32(-0.9),
                score,
                steps,
                jnp.float32(1),
                trace,
                transition_kernel=kernel,
            )

        compiled = jax.jit(walk).lower(jax.random.key(42)).compile()
        assert (target in compiled.as_text()) == (kernel is not None)
        return compiled(jax.random.key(42))

    for steps, trace in [(1, False), (12, True), (112, False)]:
        actual = run(steps, trace, target)
        expected = run(steps, trace, None)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)


def test_native_chain(tmp_path):
    """Compare every saved batch, including traces and evidence, for a normalized triangle."""
    from jimgw.core import nested

    target = fused.register_transition(*_build(tmp_path))

    def density(x):
        return jnp.log(2 * x[0])

    def sample(kernel):
        history = []
        execute = staged._Execution(
            None,
            lambda name, state: history.append(state) if name == "walk" else None,
            transition_kernel=kernel,
        )
        posterior = nested.sample(
            density,
            [[0.0, 1.0]],
            seed=3,
            n_live=32,
            n_delete=4,
            precision="single",
            resolution=[np.finfo(np.float32).eps],
            paired=True,
            stages=(nested.Stage(0, 12), nested.Stage(3, 24)),
            max_iter=100,
            chunk_size=2,
            trace_walkers=True,
            execute=execute,
            transition_kernel=kernel,
        )
        (state,) = history
        return posterior, state

    actual, a = sample(target)
    expected, b = sample(None)
    n = len(expected.accepted)
    assert n > 3
    for u, v in zip(a.trace, b.trace, strict=True):
        np.testing.assert_array_equal(u[:n], v[:n])
    for key in vars(expected):
        np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    assert actual.log_evidence == pytest.approx(0.0, abs=0.25)
    assert actual.weights @ actual.points[:, 0] == pytest.approx(2 / 3, abs=0.12)
    with pytest.raises(ValueError, match="single precision"):
        nested.sample(density, [[0.0, 1.0]], seed=3, transition_kernel=target)
    with pytest.raises(ValueError, match="binned"):
        staged.run({}, None, None, None, seed=1, transition_kernel=target)
    with pytest.raises(ValueError, match="transition dispatch"):
        staged._Execution(None, transition_kernel=target)(
            "walk", jax.jit(lambda x: x + 1), jnp.ones(2)
        )


def test_native_calibration(tmp_path):
    """Check independent detectors, zero radius, high SNR and shifts of several widths."""
    from jimgw.core.single_event.aligned import native

    kernels = native.register(*_build(tmp_path))
    rng = np.random.default_rng(42)
    rows = []
    for k in (4, 6):
        b = rng.normal(size=(11, k))
        rows.append(
            (
                jnp.asarray(rng.normal(size=k) + 1j * rng.normal(size=k)),
                jnp.asarray(rng.normal(size=k)),
                jnp.asarray(b.T @ b),
            )
        )
    sigma = jnp.linspace(0.01, 0.08, 20)

    def change(errors):
        return sum(jnp.sum(a**2) + 1j * jnp.sum(p) for a, p in errors) / 9, 0.1

    def score(z, kernel):
        sums = [(z / 2, 1.5, *row) for row in rows]
        return (
            likelihood.from_sums(sums, sigma, change)
            if kernel is None
            else native.calibration(sums, sigma, change, kernel)
        )

    z = jnp.asarray(
        [0j, 1e-6j, 0.0001 + 0j, 2 + 1j, 39.99j, 40.01j, -5 + 280j, 1e4 + 1j]
    )

    def batch(kernel):
        return jax.jit(jax.vmap(lambda v: score(v, kernel)))(z)

    for a, b in zip(batch(kernels), batch(None), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

    def slope(kernel):
        return jax.grad(lambda x: score(x + 1j, kernel).value)(2.0)

    np.testing.assert_allclose(slope(kernels), slope(None), atol=1e-10, rtol=0.0)

    def special(dz, dh):
        sums = [
            (
                jnp.array(0j),
                2.0,
                jnp.array([dz + 0j]),
                jnp.array([dh]),
                jnp.zeros((1, 1)),
            )
        ]
        return native.calibration(sums, jnp.ones(2), lambda _: (0.0, 0.0), kernels)

    # With no curvature, a linear power shifts one amplitude error and nothing else.
    for shift in (0.0, 2.999, 3.0, 30.0):
        result = special(0.0, shift)
        assert result.valid
        np.testing.assert_allclose(result.value, shift**2 / 2 - 1.0, rtol=1e-12)
        np.testing.assert_allclose(result.peak, shift, rtol=1e-12, atol=1e-12)
    # The match enters through the phase: a mean of exp(|2 n|^2 / 2) for a unit vector n.
    np.testing.assert_allclose(special(2.0, 0.0).value, 1.0, rtol=1e-12)
    with pytest.raises(ValueError, match="one to three"):
        native.calibration([], sigmas=sigma, change=change, kernels=kernels)
    with pytest.raises(ValueError, match="registered"):
        score(1j, native.Kernels(kernels.calibration, kernels.chart))


@pytest.mark.parametrize("tidal", [False, True])
def test_native_chart(tidal, tmp_path):
    """Exercise spin segments, geometry and physical support with the native prior."""
    from jimgw.core.single_event.aligned import coordinates, native, proposals

    kernels = native.register(*_build(tmp_path))
    model = likelihood.from_band(*band(tidal))
    base, bounds = proposals.sampling_chart(model, model.bounds[0].mean())
    from dataclasses import replace

    charts = [base, replace(base, shift=lambda p: p["chi_1"] * 0.01)]
    if not tidal:
        charts.append(coordinates.detector_chart(base, bounds)[0])
    for chart in charts:
        x = jnp.asarray(model.bounds[:, 0] + 0.37 * np.diff(model.bounds)[:, 0])
        c = chart.forward(x)
        points = jnp.stack(
            [
                c,
                c.at[2].set(0.65),
                c.at[2].set(-0.65),
                c.at[3].set(0.0),
                c.at[4].set(0.0),
                c.at[7].set(1.0),
            ]
        )
        transform = native.transform(chart, kernels)
        actual, lp = jax.jit(jax.vmap(transform))(points)
        expected, _ = jax.vmap(chart.inverse)(points)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            lp, jax.vmap(chart.log_prior)(points), rtol=0.0, atol=1e-10
        )
        assert np.isfinite(lp[0]) and np.isneginf(lp[-3:]).all()


def test_phase_join_derivatives():
    """The log I0 expansion through r^4 fixes both derivatives at the branch."""
    for r in [np.nextafter(1e-4, 0.0), 1e-4, np.nextafter(1e-4, 1.0)]:
        v = jnp.array([r, 0.0])
        np.testing.assert_allclose(
            jax.grad(likelihood.log_phase)(v),
            [r / 2 - r**3 / 16, 0],
            atol=1e-14,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            jax.hessian(likelihood.log_phase)(v),
            np.diag([0.5 - 3 * r * r / 16, 0.5 - r * r / 16]),
            atol=1e-10,
            rtol=0.0,
        )


@pytest.mark.parametrize("tidal", [False, True])
def test_native_density(tidal, tmp_path):
    """Match two-site marginalized scores including prior and Jacobian on the full grid."""
    from ripplegw.waveforms.cbc.native import register

    from jimgw.core.single_event.aligned import coordinates, native, proposals

    built = _build(tmp_path, waveform=True)
    kernels = native.register(*built)
    target = fused.register_bins(*built, project=True)
    waveform = register(*built)
    s, f, data, psd = band(tidal)
    s["phase_c"] = 0.39
    s["detectors"].append("H1")
    s["calibration"]["H1"] = s["calibration"]["L1"]
    data["H1"], psd["H1"] = data["L1"] * 1j, psd["L1"] * 2
    model = likelihood.from_band(s, f, data, psd, waveform_kernel=waveform)
    chart, bounds = proposals.sampling_chart(model, model.bounds[0].mean())
    if not tidal:
        chart, _ = coordinates.detector_chart(chart, bounds)
    transform = native.transform(chart, kernels, with_beams=True)
    ref = np.full((2, len(f)), 1e-23 + 2e-24j)
    score = binning._summarize(
        model, ref, np.arange(len(f)), bin_kernel=target, density_kernels=kernels
    )

    def density(c):
        x, lp, beams = transform(c)
        return lp + score(x, beams), beams

    points = jnp.stack(
        [
            chart.forward(
                jnp.asarray(model.bounds[:, 0] + u * np.diff(model.bounds)[:, 0])
            )
            for u in (0.37, 0.64)
        ]
    )
    compiled = jax.jit(jax.vmap(density)).lower(points).compile()
    for name in (*kernels, target, waveform):
        assert name in compiled.as_text()
    actual, beams = compiled(points)

    def dense(c):
        x, det = chart.inverse(c)
        return model.log_density(x) + det, jnp.stack(
            model.detector_beams(model.point(x))
        )

    expected, control = jax.jit(jax.vmap(dense))(points)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(beams, control, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0.0)


@pytest.mark.parametrize("tidal", [False, True])
@pytest.mark.parametrize("phase_fit", [False, True])
def test_whole_walk(tidal, tmp_path, phase_fit):
    """Replay the same constrained moves with joint sky or fixed tidal sky."""
    from ripplegw.waveforms.cbc.native import register

    from jimgw.core import nested
    from jimgw.core.single_event.aligned import coordinates, native, proposals

    built = _build(tmp_path, waveform=True, grouped=True)
    s, f, data, psd = band(tidal)
    s["phase_c"] = 0.39
    s["detectors"].append("H1")
    s["calibration"]["H1"] = {
        k: np.interp(np.geomspace(20, 160, 6), s["calibration"]["L1"]["f"], v)
        for k, v in s["calibration"]["L1"].items()
    }
    data["H1"], psd["H1"] = data["L1"] * 1j, psd["L1"] * 2
    model = likelihood.from_band(s, f, data, psd, waveform_kernel=register(*built))
    chart, bounds = proposals.sampling_chart(model, model.bounds[0].mean())
    if phase_fit:
        from dataclasses import replace

        p = model.point(jnp.asarray(model.bounds.mean(axis=1)))
        chart = replace(chart, shift=proposals.linear_free_shift(model, p))
    if not tidal:
        chart, bounds = coordinates.detector_chart(chart, bounds)
    kernels = native.register(*built)
    inverse = native.transform(chart, kernels, with_beams=True)
    tables = []
    ref = np.full((2, len(f)), 1e-23 + 2e-24j)
    score = binning._summarize(
        model,
        ref,
        np.array([0, 1, 2, 5, 7]),
        bin_kernel=fused.register_bins(*built, project=True),
        density_kernels=kernels,
        full_factor=False,
        walk_tables=tables,
    )
    lo, hi = np.asarray(bounds).T
    width = hi - lo

    def density(u):
        x, lp, beams = inverse(lo + width * u.astype(jnp.float64))
        return jnp.where(
            jnp.isneginf(lp), -jnp.inf, lp + score(x, beams) + np.log(width).sum()
        ).astype(jnp.float32)

    evaluate = jax.vmap(density)
    starts = jnp.stack(
        [
            chart.forward(
                jnp.asarray(model.bounds[:, 0] + u * np.diff(model.bounds)[:, 0])
            )
            for u in (0.34, 0.41, 0.62, 0.68)
        ]
    )
    points = ((starts - lo) / width).astype(jnp.float32)
    scores = jax.jit(evaluate)(points)
    assert np.isfinite(scores).all()
    target = native.register_walk(*built)
    handler = native.prepare_walk(target, 12, chart, bounds, *tables)
    banded = native.prepare_walk(target, 12, chart, bounds, *tables, banded=True)
    assert banded.banded and not handler.banded
    ahead = native.prepare_walk(
        target, 12, chart, bounds, *tables, banded=True, speculative=True
    )
    assert ahead.candidates == (1 if tidal else 3)
    control = fused.register_transition(*built)

    def run(kernel):
        def replay(key, points, scores, cut):
            return nested._walk(
                key,
                points,
                scores,
                points,
                cut,
                evaluate,
                12,
                jnp.float32(1),
                True,
                transition_kernel=kernel,
            )

        args = (jax.random.key(42), points, scores, jnp.min(scores) - jnp.float32(1))
        compiled = jax.jit(replay).lower(*args).compile()
        assert (target in compiled.as_text()) == (kernel is not control)
        return compiled(*args)

    expected = run(control)
    actual = run(handler)
    assert 0 < actual[2].sum() < 12 * len(points)
    assert not actual[3]
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)

    for a, b in zip(run(banded), expected, strict=True):
        np.testing.assert_array_equal(a, b)

    for a, b in zip(run(ahead), expected, strict=True):
        np.testing.assert_array_equal(a, b)

    # A zero displacement lands exactly on the contour and must be rejected.
    def stationary(i):
        return (
            jnp.zeros_like(points),
            jnp.ones((4, 1), jnp.float32),
            jnp.zeros_like(points),
            jnp.ones_like(points, bool),
        )

    same = jnp.broadcast_to(points[0], points.shape)
    fixed = handler.run(same, scores, scores[0], stationary, False)
    assert fixed[2] == 0 and not fixed[3]

    def outside(i):
        diff, gamma, jitter, active = stationary(i)
        return diff.at[:, 0].set(2), gamma, jitter, active

    rejected = handler.run(points, scores, jnp.float32(-jnp.inf), outside, True)
    np.testing.assert_array_equal(rejected[0], points)
    np.testing.assert_array_equal(rejected[1], scores)
    assert not rejected[2].any() and not rejected[3]
    for draw in (stationary, outside):
        for kernel in (handler, ahead):
            odd = kernel._replace(steps=5)
            result = odd.run(points, scores, jnp.float32(-jnp.inf), draw, True)
            assert not result[3]
            np.testing.assert_array_equal(
                result[2], np.full(4, 5 if draw is stationary else 0)
            )
    broken = handler._replace(data=jnp.full_like(handler.data, jnp.nan))
    failed = broken.run(points, scores, jnp.float32(-jnp.inf), stationary, True)
    assert not failed[2].any() and failed[3]
    with pytest.raises(ValueError, match="Native walk requires"):
        staged.run({}, None, None, None, seed=1, walk_kernel=target)


@pytest.fixture(scope="module")
def native_guard_inputs(tmp_path_factory):
    from dataclasses import replace

    from ripplegw.waveforms.cbc.native import register

    from jimgw.core.single_event.aligned import native, proposals

    built = _build(tmp_path_factory.mktemp("guard"), waveform=True)
    s, f, data, psd = band()
    model = likelihood.from_band(s, f, data, psd, waveform_kernel=register(*built))
    chart, bounds = proposals.sampling_chart(model, model.bounds[0].mean())
    mid = jnp.asarray(model.bounds.mean(axis=1))
    chart = replace(chart, shift=proposals.linear_free_shift(model, model.point(mid)))
    tables = []
    binning._summarize(
        model,
        np.full((1, len(f)), 1e-23 + 2e-24j),
        np.array([0, 1, 2, 5, 7]),
        bin_kernel=fused.register_bins(*built, project=True),
        density_kernels=native.register(*built),
        full_factor=False,
        walk_tables=tables,
    )
    lo, hi = np.asarray(bounds).T
    u = ((chart.forward(mid) - lo) / (hi - lo)).astype(jnp.float32)
    assert np.all((u > 0) & (u < 1))

    def prepare(stage):
        target = native.register_walk(*built, stage=stage)
        return native.prepare_walk(target, 1, chart, bounds, *tables)

    return prepare(False), prepare(True), u


def test_nonfinite_fit(native_guard_inputs):
    walk, _, u = native_guard_inputs
    points = u[None, :]

    def stationary(i):
        return (
            jnp.zeros_like(points),
            jnp.ones((1, 1), jnp.float32),
            jnp.zeros_like(points),
            jnp.ones_like(points, bool),
        )

    # Poison the fit weights, then exclude the same mass by its physical prior.
    broken = walk._replace(box=walk.box.at[-1].set(jnp.nan))
    args = (points, jnp.zeros(1, jnp.float32), jnp.float32(-1), stationary, True)
    assert broken.run(*args)[3]
    outside = broken._replace(config=broken.config.at[0].set(broken.config[1] - 1e-4))
    x, y, accepted, bad = outside.run(*args)
    assert not bad
    assert not accepted.any()
    np.testing.assert_array_equal(x, points)
    np.testing.assert_array_equal(y, args[1])


@pytest.mark.parametrize("value", [np.nan, -np.inf, np.inf])
def test_invalid_stage_levels(native_guard_inputs, value):
    _, stage, u = native_guard_inputs
    run = stage.stage(12, 4, 2, 0.1, True)
    points = (
        jnp.tile(u, (12, 1)).at[:, 0].set(jnp.linspace(0.2, 0.8, 12, dtype=jnp.float32))
    )
    levels = jnp.arange(12, dtype=jnp.float32).at[1:3].set(value)
    state = run(jax.random.key(42), points, levels, None, jnp.ones(2, jnp.float32))
    assert state.invalid
    assert state.iteration == 1
    assert jnp.isfinite(state.log_integral)
    # Both invalid rows must occupy distinct, stable positions before finite rows.
    np.testing.assert_array_equal(
        state.history[0, :, :10], points[jnp.array([1, 2, 0, 3])]
    )


def test_deferred_time(native_guard_inputs):
    """The clipped phase shift can rescue an initially excluded physical time."""
    walk, _, u = native_guard_inputs
    points = u[None, :]

    def stationary(i):
        return (
            jnp.zeros_like(points),
            jnp.ones((1, 1), jnp.float32),
            jnp.zeros_like(points),
            jnp.ones_like(points, bool),
        )

    # Force a positive saturated fit and isolate a narrow interval around it.
    m = (len(walk.box) - 26) // 3
    box = walk.box.at[27 + m].set(-1e10).at[27 + 2 * m :].set(0).at[27 + 2 * m].set(1)
    t0 = box[7] + box[17] * u[7]
    shifted = t0 + box[24]
    config = walk.config.at[14:16].set(jnp.array([shifted - 1e-4, shifted + 1e-4]))
    assert t0 < config[14]
    args = (points, jnp.zeros(1, jnp.float32), jnp.float32(-jnp.inf), stationary, True)
    _, _, accepted, bad = walk._replace(config=config, box=box).run(*args)
    assert not bad and accepted[0] == 1
    _, _, accepted, bad = walk._replace(
        config=config, box=box.at[-(m - 1)].set(-1)
    ).run(*args)
    assert not bad and accepted[0] == 0


def test_nonfinite_prefit_time(native_guard_inputs):
    """Only time is outside the prior and the fit cannot recover it."""
    walk, _, u = native_guard_inputs
    points = u.at[7].set(0.5)[None, :]

    def stationary(i):
        return (
            jnp.zeros_like(points),
            jnp.ones((1, 1), jnp.float32),
            jnp.zeros_like(points),
            jnp.ones_like(points, bool),
        )

    # Make the pre-fit time exactly zero on both CPU and CUDA.
    t0 = 0.0
    box = walk.box.at[7].set(-0.125).at[17].set(0.25)
    failed = walk._replace(box=box.at[-1].set(jnp.nan))
    args = (points, jnp.zeros(1, jnp.float32), jnp.float32(-jnp.inf), stationary, True)
    assert failed.run(*args)[3]
    for low, high in (
        (t0, t0 + 0.02),
        (t0 - 0.02, t0),
        (t0 + 0.01, t0 + 0.02),
        (t0 - 0.02, t0 - 0.01),
    ):
        config = walk.config.at[14:16].set(jnp.array([low, high]))
        x, y, accepted, bad = failed._replace(config=config).run(*args)
        assert not bad
        assert not accepted.any()
        np.testing.assert_array_equal(x, points)
        np.testing.assert_array_equal(y, args[1])
