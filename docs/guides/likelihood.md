# Likelihood

The likelihood connects your detector data with a waveform model and scores how well a set of source parameters explains the observed strain.

## Waveform Model

Jim uses [ripple](https://github.com/GW-JAX-Team/ripple) waveform models, which are JAX-native and fully differentiable.
Import any available model from `jimgw.core.single_event.waveform`:

```python
from jimgw.core.single_event.waveform import RippleIMRPhenomD

waveform = RippleIMRPhenomD(f_ref=20.0)
```

See the [ripple documentation](https://gw-jax-team.github.io/ripple/) for the full list of available waveforms (aligned-spin, precessing, tidal, etc.).

## TransientLikelihoodFD

`TransientLikelihoodFD` is the standard frequency-domain likelihood for transient gravitational-wave signals:

```python
from jimgw.core.single_event.likelihood import TransientLikelihoodFD

likelihood = TransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
)
```

### Key Parameters

| Parameter | Description |
| --- | --- |
| `detectors` | List of `Detector` objects with data and PSD already set |
| `waveform` | A ripple waveform model instance |
| `f_min` / `f_max` | Frequency range for the likelihood integral |
| `fixed_parameters` | Dictionary of parameter values to hold fixed during sampling |

### Marginalisation

The likelihood can be marginalised over coalescence phase (analytically), and over coalescence time or luminosity distance (numerically).
Pass the ones you want as a list, in any order:

```python
from jimgw.core.prior import PowerLawPrior
from jimgw.core.single_event.marginalization import (
    DistanceMarginalization,
    PhaseMarginalization,
)

distance_prior = PowerLawPrior(xmin=100.0, xmax=5000.0, alpha=2.0, parameter_names=["d_L"])

likelihood = TransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    marginalizations=[PhaseMarginalization(), DistanceMarginalization(distance_prior)],
)
```

Marginalising over these parameters reduces the effective dimensionality of the problem and can significantly speed up sampling.

- `TimeMarginalization(tc_range=(-0.1, 0.1))` marginalises over `t_c` with a uniform prior in `tc_range`; see the [technical notes](../notes/likelihood_details.md#time-marginalisation) for the normalisation.
- `PhaseMarginalization()` marginalises over `phase_c` with a uniform prior; it is exact only for a signal with just the (2, 2) mode.
- `DistanceMarginalization(distance_prior)` marginalises over `d_L` with a bounded 1-D prior, and optionally takes `n_dist_points` and `ref_dist`.

Time and distance marginalisation cannot be used together, because it would be too slow.
`HeterodynedTransientLikelihoodFD` supports phase and distance marginalisation, and `MultibandedTransientLikelihoodFD` none.

### Fixing Parameters

To fix some parameters at known values (e.g. for testing or when marginalising externally), pass them via `fixed_parameters`:

```python
likelihood = TransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    fixed_parameters={
        "s1_z": 0.0,
        "s2_z": 0.0,
        "iota": 0.4,
    },
)
```

These values are automatically merged with the sampled parameters at evaluation time.

#### Derived fixed parameters (callables)

Sometimes the value you want to fix is not a constant but depends on other sampled parameters.
A common example: you want to fix the detector arrival time `t_det` rather than the geocentric coalescence time `t_c`.
The two are related by

$$t_c = t_{\text{det}} - \Delta t(\text{ra}, \text{dec})$$

so `t_c` depends on sky location, which is sampled.
Passing a plain number for `"t_c"` would not capture this.

For this case every value in `fixed_parameters` may also be a **callable** `f(params) -> value`.
The callable receives the full parameter dict at evaluation time and must return either a scalar or a full dict.
When a dict is returned, Jim extracts only the value for the key being fixed.

The cleanest way to express this is to reuse the same transform you already define for Jim's likelihood-transform pipeline and pass its `backward` method directly:

```python
from jimgw.core.single_event.transforms import (
    GeocentricArrivalTimeToDetectorArrivalTimeTransform,
)

# Maps t_det -> t_c, conditional on (ra, dec)
transform = GeocentricArrivalTimeToDetectorArrivalTimeTransform(ifo=H1)

likelihood = TransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    # transform.backward returns a dict; Jim extracts params["t_c"] automatically
    fixed_parameters={"t_c": transform.backward},
)
```

Alternatively use a plain lambda:

```python
from jimgw.core.single_event.time_utils import greenwich_mean_sidereal_time

gmst = greenwich_mean_sidereal_time(H1.data.trigger_time)
t_det_value = 0.0  # the value you are fixing

likelihood = TransientLikelihoodFD(
    ...,
    fixed_parameters={
        "t_c": lambda p: t_det_value - H1.delay_from_geocenter(p["ra"], p["dec"], gmst),
    },
)
```

Both forms are `jax.jit`-compatible.
Callables are evaluated in **insertion order**, so later entries in `fixed_parameters` can read values written by earlier ones.

## Fast Likelihoods

The likelihoods in this section are approximations that trade exactness for speed.
They are suitable when the full likelihood is computationally expensive (e.g., long duration signals) and the signal is well-approximated by the underlying assumptions of the method.
The [technical notes](../notes/likelihood_details.md#heterodyning-relative-binning) describe how each method chooses its bins and bands.

| Likelihood | Method |
| --- | --- |
| `HeterodynedTransientLikelihoodFD` | Relative binning around a reference waveform |
| `ModeBinnedTransientLikelihoodFD` | Relative binning of each co-precessing mode of IMRPhenomXPHM |
| `MultibandedTransientLikelihoodFD` | Geometric frequency banding |

### HeterodynedTransientLikelihoodFD

`HeterodynedTransientLikelihoodFD` uses the heterodyne (relative binning) technique.
It requires a set of *reference parameters* around which the binning is constructed.

#### Providing reference parameters directly

```python
from jimgw.core.single_event.likelihood import HeterodynedTransientLikelihoodFD
from jimgw.core.single_event.marginalization import PhaseMarginalization

likelihood = HeterodynedTransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    reference_parameters=ref_params,  # dict with all waveform parameters
    marginalizations=[PhaseMarginalization()],
)
```

#### Automatic reference-parameter search

If you do not have reference parameters, pass a `prior` (and any `likelihood_transforms`) and the constructor will call `maximize_likelihood` internally using `evosax.CMA_ES` (Covariance Matrix Adaptation Evolution Strategy):

```python
from jimgw.core.single_event.likelihood import HeterodynedTransientLikelihoodFD
from jimgw.core.prior import CombinePrior, UniformPrior, SinePrior, CosinePrior
from jimgw.core.single_event.transforms import MassRatioToSymmetricMassRatioTransform

prior = CombinePrior([
    UniformPrior(10.0, 100.0, parameter_names=["M_c"]),
    UniformPrior(0.125, 1.0,  parameter_names=["q"]),
    ...
    UniformPrior(0.0, 2*jnp.pi, parameter_names=["ra"]),
    CosinePrior(parameter_names=["dec"]),
])

likelihood = HeterodynedTransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    prior=prior,
    likelihood_transforms=[MassRatioToSymmetricMassRatioTransform],
    optimizer_popsize=500,
    optimizer_n_steps=1000,
    optimizer_target=None,  # optional log-likelihood value to stop early at
)
```

The optimiser runs `evosax.CMA_ES` with a JAX-native ask/tell loop, so the waveform evaluations are fully batched and JIT-compiled on CPU/GPU.
It stops once `optimizer_n_steps` generations have run, the best log-likelihood found reaches `optimizer_target`, or CMA-ES's own convergence/stall criterion (evosax's `cma_cond`, using its built-in default tolerances) detects that the search has converged or numerically degenerated — whichever comes first.
The stall tolerances are not user-configurable.
Leave `optimizer_target` unset to run up to the full `optimizer_n_steps`; the search may still stop earlier once it stalls.

### ModeBinnedTransientLikelihoodFD

`ModeBinnedTransientLikelihoodFD` is for IMRPhenomXPHM only.
The ratio of two precessing waveforms with higher modes is not smooth in frequency, but the ratio of each co-precessing mode is, so each mode has its own reference and its own sums over the bins.

```python
from jimgw.core.single_event.mode_binning import ModeBinnedTransientLikelihoodFD
from jimgw.core.single_event.waveform import RippleIMRPhenomXPHM

likelihood = ModeBinnedTransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=RippleIMRPhenomXPHM(f_ref=20.0),
    f_min=20.0,
    f_max=1024.0,
    reference_parameters=ref_params,  # dict with all waveform parameters
    phase_marginalization=True,
)
```

- **Reference parameters:** they must be close to the best fit, because the ratio to the reference has to be close to a straight line over each bin.
  Equal masses with equal aligned spins are refused, because the waveform then lacks two of the modes.
  If a mode of the reference nearly vanishes, as at nearly equal masses, the class takes the reference of this mode from less equal masses or from a signal without spins.
- **Accuracy:** `likelihood.evaluate_every_frequency(params)` gives the value without bins. Compare it with `likelihood.evaluate(params)` at some samples of a run.
- **Phase:** `phase_marginalization=True` averages the likelihood numerically over a uniform `phase_c`, including the higher modes.
- **Spins:** the sampled in-plane spins are then those at `phase_c = 0`.
  With the angles `theta_jn`, `phi_jl`, `tilt_1`, `tilt_2` and `phi_12`, the average holds for any prior on these angles.
  With Cartesian spins, the prior must not change when both in-plane spins turn by the same angle.
  A box in `s1_x` and `s1_y` is not such a prior.
- **Detectors:** the response must not depend on the frequency, so `earth_rotation` and `finite_arm_length` must be off.
- **Compiled kernel:** `compiled=True` evaluates the same likelihood with C++ code that is generated for the given detectors, and it uses all cores for a batch of points.
  It needs a CPU, double precision and the C++ compiler `c++`, and building it takes about a minute.
  The slow parts of the precession angles are interpolated, so the values differ slightly from those of the portable code, and slightly with the other points of the batch.
  The compiled likelihood has no gradient.

### MultibandedTransientLikelihoodFD

`MultibandedTransientLikelihoodFD` implements the multi-banding method.

Pass a `prior` to let the constructor infer `reference_chirp_mass`, `time_offset`, and `delta_f_end` automatically:

```python
from jimgw.core.single_event.likelihood import MultibandedTransientLikelihoodFD

likelihood = MultibandedTransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    prior=prior,
)
```

Or supply `reference_chirp_mass` explicitly when you do not have a prior object:

```python
likelihood = MultibandedTransientLikelihoodFD(
    detectors=[H1, L1],
    waveform=waveform,
    f_min=20.0,
    f_max=1024.0,
    reference_chirp_mass=1.2,
)
```

**Choosing `reference_chirp_mass`:** use the **minimum** of your chirp-mass prior.
A lower chirp mass means a longer signal and finer frequency resolution; setting the reference to the prior minimum ensures the bands are correct for all systems in the prior.

## Experimental aligned projection in staged sampling

For IMRPhenomD and IMRPhenomD_NRTidalv2, the staged sampler can combine
complex strain synthesis, detector response, arrival time, division by the
fiducial, and interpolation sums in a single native call per detector.
Enable JAX double precision before constructing the event. With the
conditioned settings, frequencies, complex strain and PSD arrays used by
`staged.run`, select the CPU implementation as follows.

```python
from tempfile import TemporaryDirectory

from jimgw.core.single_event import fused
from jimgw.core.single_event.aligned import staged

with TemporaryDirectory() as build:
    library = fused.compile_native(build, "cpu")
    kernel = fused.register_bins(library, "cpu", project=True)
    result = staged.run(
        settings, frequencies, data, psd, seed=seed,
        binned_reweight=True, bin_kernel=kernel,
    )
    corrected = result.correction
```

For CUDA, use `"cuda"` for both calls and pass the target architecture
to `compile_native` (for example `architecture="80"` for an A100).
The native operation supports one walker axis with a shared frequency grid,
reference and moment tables. It sets the ratio to zero at inactive
reference nodes. Derivatives use the equivalent JAX expression.

To evaluate the signed amplitude and phase natively as well, use the same
backend for both registrations and pass both targets to the sampler.

```python
from ripplegw.waveforms.cbc import native

with TemporaryDirectory() as build:
    library = fused.compile_native(build, "cpu", waveform=True)
    result = staged.run(
        settings, frequencies, data, psd, seed=seed,
        binned_reweight=True,
        bin_kernel=fused.register_bins(library, "cpu", project=True),
        waveform_kernel=native.register(library, "cpu"),
    )
```

At build time ripple traces its aligned coefficient and matching formulas
and emits scalar C++ for both models. Unsupported trace operations fail
the build. Rebuild the library after changing ripple or JAX. During a
walk the native coefficient handler reads shared ringdown tables and
computes one coefficient row per walker. A second native handler
evaluates the frequency dependence once per
candidate, sharing the resulting arrays across detectors. Its derivative
uses the portable JAX model. Without this option ripple evaluates the
entire waveform in JAX. Both waveform calls are checked in the compiled
initialization and walk.

### Differential evolution

Add `transition_kernel=fused.register_transition(library, "cpu")` to the
second example to enable the native single-precision walker update.
For CUDA, register all three targets on the same backend. The transition
target is checked only in the compiled walk.

Jim draws the donor pairs, scale, jitter and crossover mask in JAX.
Each native update checks the last score against the strict contour,
selects the surviving point, applies the masked differential-evolution
step and checks the open unit box. A rejected out-of-bounds proposal
scores the current point and cannot be accepted. The last score is
processed in JAX without another proposal. The walk still evaluates one
batch of scores per move. The waveform, projection and transition kernels
are separate calls inside the compiled loop. The transition uses a
float32 fused multiply-add for the scaled donor difference plus jitter.
When JAX double precision is enabled, the portable single-precision
walk widens the operands before multiplication and rounds the displacement
back to float32 after adding jitter. This can change seeded trajectories
relative to earlier builds that rounded the product first. The default
double-precision walk and float32-only environments keep their original
arithmetic. Check trajectory agreement on the target backend because
other operations and rounding at halfway cases can still differ.

### Native coordinates and marginalization

To include the prior and the phase and calibration integral, register
the density handlers from the same library. The following example
enables separate native operations for the binned walks.

```python
from jimgw.core.single_event.aligned import native as density

with TemporaryDirectory() as build:
    library = fused.compile_native(build, "cpu", waveform=True)
    result = staged.run(
        settings, frequencies, data, psd, seed=seed,
        binned_reweight=True,
        bin_kernel=fused.register_bins(library, "cpu", project=True),
        waveform_kernel=native.register(library, "cpu"),
        transition_kernel=fused.register_transition(library, "cpu"),
        density_kernels=density.register(library, "cpu"),
    )
```

The inverse map evaluates the proposal response at the trigger angle
and the physical antenna factors and delays at the sampled event time.
It includes the normalized prior and the inverse Jacobian once.
The default chirp shift runs natively. With `linear_free=True`, JAX
supplies the full phase fit during initialization. The native walk
evaluates the same fit internally. The joint detector frame is available for
free sky positions. The tidal model uses the fixed sky.

The likelihood integrates over the calibration errors first and over
the orbital phase second. With a calibration factor linear in the
errors, the log likelihood at a fixed phase is a parabola in them, so
the first integral is exact and has no limit on the size of the errors.
The phase integral then uses evenly spaced points, up to 4,096, which
is accurate for a matched filter up to about 1e6. The dense likelihood
then corrects the result for the full calibration factor at the best
errors. The binned likelihoods that guide the sampling keep the linear
factor, and the final dense weights apply the full one.

The native calculation factors the amplitude and phase blocks for each
detector.
Different spline sizes use zero padding. The native handlers operate
in double precision and use the portable expressions for derivatives.
Dense refits and posterior correction remain portable. The binned
mode requires usable bins. To run the portable binned control, omit all
kernel arguments. Also omit `binned_reweight` for the default dense sampler.

### One kernel per constrained walk

In the native density example, replace the `transition_kernel` argument
with `walk_kernel=density.register_walk(library, "cpu")`. For CUDA use
`"cuda"` for all handlers and build with the target GPU architecture.
Register every handler from the same waveform-enabled library. This
option requires a fixed move count per stage.

Jim prepares donor differences, scales, jitter and crossover masks for
the batch in JAX. The draw buffer holds 31 single-precision values per
move per walker. One CUDA block per walker (one worker on CPU) then
performs all proposals, binned scores and strict acceptance decisions
in a single call. Detector tables with fewer spline nodes are padded
with zero weights. Each walker uses a separate scratch row. Initialization
uses the separate handlers. Sorting, donor selection, evidence updates
and stopping remain in the compiled JAX loop. Dense refits and posterior
correction are unchanged.

### Native sampling stage

For a complete paired stage, use
`walk_kernel=density.register_walk(library, "cuda", stage=True)`
with the CUDA versions of the other handlers. CUDA 12.4 or newer is
required for conditional graphs. The CPU equivalent uses `"cpu"`.
Keep `transition_kernel` unset.

Each stage uses one native call after initialization. The CUDA graph
repeats stable ranking, constrained walks, live-point replacement and
the remaining-evidence test on the device. The final live population
is returned in order. The CPU path uses the same sampling rules.
Each pair of neighboring survivors supplies one possible parent and
one donor. A counter stream keyed by stage seed, iteration and walker
generates the differential-evolution moves, including jitter and masks.
Initial points use successive split keys. These streams differ from
Jim's portable walker, so a shared seed does not imply matching paths.

The default uses the chirp time shift. Set `final_phase_fit=True` to
keep the pilots on that shift and fit the full phase only for the final
walk. Use `linear_free=True` for the fit at every stage. Both fits use
network power and a zero-tide reference. The candidate retains its
sampled tides. The fit uses its own sparse frequency spacing for the
phase cutoff. Search, initial support sampling, dense refits, final
weight integration and posterior correction remain outside the graph.

### Fast mixed-precision sampling

The fast build uses single precision for the binned waveform and double precision for prior support, dense refits and posterior reweighting.
The final CUDA stage with `final_edge_fit` also tests the prior support in single precision, with a small margin at the bounds.
Use ten calibration nodes per detector, banded calibration and a chirp time shift.
The fast CPU and CUDA builds select a two- or three-detector kernel from the packed network.
Use the same library for all handlers.
The following example assumes conditioned data for an aligned binary black hole and uses the joint detector coordinates.
For the tidal model, set `detector_frame=False`.

```python
from tempfile import TemporaryDirectory

from jimgw.core.single_event import fused
from jimgw.core.single_event.aligned import native as density
from jimgw.core.single_event.aligned import staged
from ripplegw.waveforms.cbc import native as waveform

backend = "cpu"
with TemporaryDirectory() as build:
    library = fused.compile_native(build, backend, waveform=True, fast=True)
    exact_kernel = density.register_exact(library, backend)
    result = staged.run(
        settings, frequencies, data, psd,
        seed=seed,
        binned_reweight=True,
        detector_frame=True,
        fixed_geometry=True,
        bin_kernel=fused.register_bins(library, backend, project=True),
        waveform_kernel=waveform.register(library, backend),
        density_kernels=density.register(library, backend),
        walk_kernel=density.register_walk(library, backend, stage=True),
        exact_kernel=exact_kernel,
        banded=True,
    )
    corrected = result.correction
```

For CUDA, set `backend = "cuda"` and supply the GPU architecture to `compile_native`.
To run a small self-contained example, see `tests/integration/test_fast_aligned.py`.
It constructs both signals in memory and checks the initial scores against a separate native walk.

The fast path builds compact bin summaries and the calibration prior directly for each stage.
The general calibration moments remain available for other walks and diagnostics.

After each fast CUDA stage, Lightning estimates uncertainty in the log evidence from 200 simulated prior-volume histories.
NumPy generates the same random draws in groups of ten on both backends.
With JAX double precision enabled, the CUDA path accumulates their contributions on the sampling device in blocks of 8,192 rows.
A short final block is padded with zero shrinkage, so its padding adds no probability mass.
For stages of up to 65,536 rows, each block processes all 200 histories together.
Only the last block returns the integrals to the host.
This keeps at most 100 MiB of random draws on the host, plus a 12.5 MiB transfer buffer per block and runtime workspace.
Longer stages stream ten histories at a time to limit memory use, returning one result per group.
JAX can compile once for each batch size and reuse that program for different row counts.
CPU runs keep the host reduction.
Both paths compute the evidence point estimate and posterior weights on the host and include the uncertainty in the initial support fraction.
The simulated uncertainty can differ slightly through floating-point summation order.
This work is part of inference and is separate from the final dense reweighting.

To reuse native libraries across Python processes, import `NativeCache` from `jimgw.core.single_event.native_cache` and pass `cache=NativeCache()` to `fused.compile_native`.
The Python function builds from source by default.
The [native CLI](cli.md#reuse-the-native-library) enables library reuse automatically.

For repeated analyses in one Python process, compile the library and register all handlers once.
Keep the values returned by the registration functions above and pass them to every `staged.run` call.
The fast path can reuse JAX programs for initialization, sampling, conversion to physical coordinates,
prior evaluation and dense scoring. Jim supplies the current event data, calibration, geometry,
bounds and reference values at each call.

Reuse depends on the device, handlers, array shapes, dtypes and static options.
Changing the sampling schedule, detector count, frequency grid length or batch size can trigger compilation.
Even with the same settings, a different number of bins or posterior rows can change array shapes.
The time reported for explicit compilation includes looking up cached programs and checking dispatch.
Separate `jim-run` processes do not share this in-memory cache.

#### Native walk and stage limits

`Walk.run` and `Walk.stage` are forward-only. Neither defines a custom
JVP for differentiating a sampling trajectory. Use the portable density
for gradients.

Both native calls require ten sampling coordinates, 1–65,535 walker
rows, 1–3 detectors, 1–256 calibration nodes per detector after padding,
and 2–2,147,483,647 likelihood grid points. The separate calibration
handler supports up to 4,096 nodes. A full phase shift (`FullShift`)
requires at least three fit edges.

- `Walk.run` takes 1–2,147,483,647 moves per walker.
- `Walk.stage` takes 1–16,777,216 moves per walker. The product of
  rows and moves must fit in a signed 32-bit integer. Each batch removes
  one point per walker and must leave an even number of survivors, at
  least four. The live population and batch limit must each fit in a
  positive signed 32-bit integer. The stopping tolerance must be finite
  and positive.

The fast variant requires ten calibration nodes per detector.
It supports up to 320 bin edges for two detectors and up to 1,024 edges for three detectors, on CPU and CUDA.
For example, to analyze a tidal signal from H1, L1 and V1, supply the data, noise spectra and calibration for all three sites, set `settings["detectors"] = ["H1", "L1", "V1"]` and use `detector_frame=False`.
The walk and stage handlers check the detector dimensions, calibration layout and packed table metadata before launching the sampler.
Available memory can impose smaller limits.
