import json
import logging
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import corner
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tomli_w

from jimgw.core.single_event.detector import GroundBased2G
from jimgw.core.single_event.helpers import to_likelihood_space
from jimgw.core.single_event.mode_binning import ModeBinnedTransientLikelihoodFD
from jimgw.core.transforms import BijectiveTransform, NtoMTransform

logger = logging.getLogger(__name__)

# Samples compared with the portable likelihood, and the largest difference without a warning.
_CHECKED_SAMPLES, _LARGEST_DIFFERENCE = 256, 0.5
# Smallest efficiency of the weights that correct the error of the frequency bins without a warning.
_LOWEST_EFFICIENCY = 0.4


def write_outputs(jim, cfg) -> None:
    """Write samples, diagnostics, and optional corner plot under output.dir."""

    out_dir: Path = cfg.output.dir

    if out_dir.exists():
        if not cfg.output.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {out_dir}. "
                "Set output.overwrite = true to allow overwriting."
            )
        shutil.rmtree(out_dir)
        logger.info("Removed existing output directory: %s", out_dir)
    out_dir.mkdir(parents=True)

    # Samples and diagnostics
    samples = jim.get_samples(n_samples=cfg.output.n_samples)
    diagnostics = jim.get_diagnostics()
    scalar_diag = {
        k: np.asarray(v).item() for k, v in diagnostics.items() if np.ndim(v) == 0
    }
    array_diag = {k: v for k, v in diagnostics.items() if np.ndim(v) > 0}
    if isinstance(jim.likelihood, ModeBinnedTransientLikelihoodFD):
        samples = _weigh_samples(jim, samples, scalar_diag)
        scalar_diag.update(_check_samples(jim, samples))
    samples_path = out_dir / "samples.npz"
    # NumPy's stubs do not model dynamically named arrays unpacked as kwargs.
    np.savez(samples_path, **{k: np.asarray(v) for k, v in samples.items()})  # ty: ignore[invalid-argument-type]
    logger.info(
        "Saved %d samples to %s", next(iter(samples.values())).shape[0], samples_path
    )

    diag_json = out_dir / "diagnostics.json"
    diag_data: dict = {"versions": _collect_versions(cfg.sampler.type)}
    diag_data.update(scalar_diag)
    with open(diag_json, "w") as f:
        json.dump(diag_data, f, indent=2)
    logger.info("Saved diagnostics to %s", diag_json)

    if array_diag:
        diag_npz = out_dir / "diagnostics.npz"
        # NumPy's stubs do not model dynamically named arrays unpacked as kwargs.
        np.savez(diag_npz, **{k: np.asarray(v) for k, v in array_diag.items()})  # ty: ignore[invalid-argument-type]
        logger.info("Saved array diagnostics to %s", diag_npz)

    # Resolved config
    cfg_path = out_dir / "config.final.toml"
    dumped = cfg.model_dump(mode="json", exclude_none=True)
    with open(cfg_path, "wb") as f:
        tomli_w.dump(dumped, f)
    logger.info("Saved resolved config to %s", cfg_path)

    # Corner plot
    if cfg.output.save_corner:
        truths = (
            _injection_truths_in_prior_space(
                cfg.data.injection_parameters,
                jim.likelihood_transforms,
                jim.likelihood.waveform,
                ifos=list(jim.likelihood.detectors),
                jim=jim,
            )
            if cfg.data.type == "injection"
            else None
        )
        _save_corner(out_dir, samples, cfg.output.corner_parameters, truths)


def _likelihood_points(jim, samples: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    """Return samples in the parameters of the likelihood."""

    def transform(point):
        for step in jim.likelihood_transforms:
            point = step.forward(point)
        return point

    points = {
        name: jnp.asarray(samples[name], float) for name in jim.prior_parameter_names
    }
    return jax.jit(jax.vmap(transform))(points)


def _weigh_samples(
    jim, samples: dict[str, np.ndarray], diagnostics: dict
) -> dict[str, np.ndarray]:
    """Correct the samples for the error of the frequency bins, and return them with equal weights.

    Each sample gets the ratio of its likelihoods on every frequency and with the bins as its weight.
    The samples are then drawn again by weight, and the evidence and the effective sample size change with them.
    """
    binned = samples["log_likelihood"]
    try:
        exact = jim.likelihood.evaluate_samples_every_frequency(
            _likelihood_points(jim, samples)
        )
    except Exception as exc:  # noqa: BLE001 - output generation must not fail a run
        logger.warning("Could not correct the error of the frequency bins: %s", exc)
        return samples
    change = exact - binned
    # A likelihood of zero on every frequency is a valid weight of zero.
    if not (change < np.inf).all() or not np.isfinite(change).any():
        logger.warning(
            "The likelihood on every frequency is not a number for some samples. "
            "The samples are not corrected. Do not use these results."
        )
        return samples
    top = change.max()
    weights = np.exp(change - top)
    efficiency = float(weights.sum() ** 2 / (len(weights) * (weights**2).sum()))
    shift = float(top + np.log(weights.mean()))
    # JSON has no infinity, which a likelihood of zero would give.
    distance = np.abs(change[np.isfinite(change)])
    diagnostics.update(
        binning_efficiency=efficiency,
        binning_log_Z_change=shift,
        binning_median_difference=float(np.median(distance)),
        binning_largest_difference=float(distance.max()),
    )
    if "log_Z" in diagnostics:
        diagnostics["log_Z"] += shift
    if "ess" in diagnostics:
        diagnostics["ess"] *= efficiency
    if efficiency < _LOWEST_EFFICIENCY:
        logger.warning(
            "The frequency bins are not accurate enough: their error costs all but %.0f%% of the "
            "samples. Do not use these results. Choose reference parameters closer to the best "
            "fit, or a smaller epsilon.",
            100 * efficiency,
        )
    # Equal steps through the sum of the weights copy each sample about as often as its weight says.
    rng = np.random.default_rng(0)
    steps = (np.arange(len(weights)) + rng.random()) / len(weights)
    total = np.cumsum(weights)
    chosen = np.searchsorted(total / total[-1], steps, side="right")
    chosen = rng.permutation(np.minimum(chosen, np.flatnonzero(weights)[-1]))
    return {
        name: x[chosen] for name, x in (samples | {"log_likelihood": exact}).items()
    }


def _check_samples(jim, samples: dict[str, np.ndarray]) -> dict[str, float]:
    """Compare random samples with the portable likelihood on every frequency, and warn if they differ."""
    stored = samples["log_likelihood"]
    count = min(_CHECKED_SAMPLES, len(stored))
    pick = np.random.default_rng(0).choice(len(stored), count, replace=False)
    some = {name: x[pick] for name, x in samples.items()}
    try:
        every = jax.jit(
            lambda x: jax.lax.map(jim.likelihood.evaluate_every_frequency, x)
        )
        exact = np.asarray(every(_likelihood_points(jim, some)))
    except Exception as exc:  # noqa: BLE001 - output generation must not fail a run
        logger.warning("Could not check the likelihood of the samples: %s", exc)
        return {}
    largest = float(np.abs(stored[pick] - exact).max())
    # A difference that is not a number has to give the warning too.
    if not largest <= _LARGEST_DIFFERENCE:
        logger.warning(
            "For %d samples, the log likelihood differs by up to %.3g from that of the portable "
            "code on every frequency. Do not use these results.",
            count,
            largest,
        )
    return {"checked_samples": count, "checked_largest_difference": largest}


def _injection_truths_in_prior_space(
    injection_parameters: dict[str, float],
    likelihood_transforms: list[NtoMTransform],
    waveform,
    ifos: list[GroundBased2G],
    jim,
) -> Optional[dict[str, float]]:
    """Convert injection parameters to prior space for corner plot truth markers.

    injection_parameters may be in any supported parametrization (J-frame spins,
    spherical spins, q/eta, azimuth/zenith, t_det, etc.).  We convert to
    likelihood space first, then reverse the likelihood transforms to land in
    prior space — the same space that jim.get_samples() returns. Also evaluates
    and stores ``log_likelihood`` in the returned dict.
    """
    p: dict = to_likelihood_space(injection_parameters, ifos, waveform)
    p = {k: jnp.float64(v) for k, v in p.items()}

    for transform in reversed(likelihood_transforms):
        # All currently supported likelihood transforms have a backward method
        # but this may not always be the case.
        if isinstance(transform, BijectiveTransform):
            p = transform.backward(p)
        else:
            logger.warning(
                "Likelihood transform %s does not have a backward method — "
                "cannot convert truths to prior space",
                transform,
            )
            return None

    result: dict[str, float] = {k: float(v) for k, v in p.items()}

    try:
        named: dict = {k: jnp.float64(v) for k, v in result.items()}
        for transform in jim.sample_transforms:
            named = transform.forward(named)
        arr = jnp.array([named[k] for k in jim.sampling_parameter_names])
        result["log_likelihood"] = float(jim._log_likelihood_fn(arr))
    except Exception as exc:  # noqa: BLE001 - output generation must not fail a run
        logger.warning("Could not compute injection log-likelihood: %s", exc)

    return result


def _save_corner(
    out_dir: Path,
    samples: dict,
    param_names: Optional[list[str]] = None,
    truths: Optional[dict[str, float]] = None,
) -> None:
    labels = list(samples.keys())
    if param_names:
        missing = [p for p in param_names if p not in samples]
        if missing:
            logger.warning(
                "corner_parameters %s are not among the sampled parameters (%s).",
                missing,
                ", ".join(samples),
            )
        filtered = [p for p in param_names if p in samples]
        if filtered:
            labels = filtered
    data = np.column_stack([np.asarray(samples[p]) for p in labels])

    # Limit number of samples for corner plot to avoid excessive memory usage and slow plotting.
    # Use random subsampling rather than a head-slice to avoid bias from chain ordering.
    n_corner = 5000
    if data.shape[0] > n_corner:
        rng = np.random.default_rng(seed=0)
        idx = rng.choice(data.shape[0], size=n_corner, replace=False)
        data = data[idx]

    truth_values = [truths.get(p) for p in labels] if truths else None

    fig = corner.corner(data, labels=labels, truths=truth_values)
    corner_path = out_dir / "corner.png"
    fig.savefig(corner_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved corner plot to %s", corner_path)


def _collect_versions(sampler_type: str) -> dict[str, str]:
    dists = ["JimGW", "rippleGW"]
    if sampler_type == "flowmc":
        dists.append("flowMC")
    result = {}
    for dist in dists:
        try:
            result[dist] = version(dist)
        except PackageNotFoundError:
            pass
    return result
