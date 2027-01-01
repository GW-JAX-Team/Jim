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

# Samples compared with the likelihood on every frequency, and the largest difference without a warning.
_CHECKED_SAMPLES, _BINNING_LIMIT = 256, 0.5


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

    # Samples
    samples = jim.get_samples(n_samples=cfg.output.n_samples)
    samples_path = out_dir / "samples.npz"
    # NumPy's stubs do not model dynamically named arrays unpacked as kwargs.
    np.savez(samples_path, **{k: np.asarray(v) for k, v in samples.items()})  # ty: ignore[invalid-argument-type]
    logger.info(
        "Saved %d samples to %s", next(iter(samples.values())).shape[0], samples_path
    )

    # Diagnostics
    diagnostics = jim.get_diagnostics()
    scalar_diag = {k: v for k, v in diagnostics.items() if np.asarray(v).ndim == 0}
    array_diag = {k: v for k, v in diagnostics.items() if np.asarray(v).ndim > 0}

    diag_json = out_dir / "diagnostics.json"
    diag_data: dict = {"versions": _collect_versions(cfg.sampler.type)}
    diag_data.update({k: np.asarray(v).item() for k, v in scalar_diag.items()})
    if isinstance(jim.likelihood, ModeBinnedTransientLikelihoodFD):
        diag_data.update(_check_binning(jim, samples))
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


def _check_binning(jim, samples: dict[str, np.ndarray]) -> dict[str, float]:
    """Compare random samples with the likelihood on every frequency, and warn if the bins are not accurate."""
    stored = samples["log_likelihood"]
    count = min(_CHECKED_SAMPLES, len(stored))
    pick = np.random.default_rng(0).choice(len(stored), count, replace=False)
    points = {
        name: jnp.asarray(samples[name][pick]) for name in jim.prior_parameter_names
    }

    def every_frequency(point):
        for transform in jim.likelihood_transforms:
            point = transform.forward(point)
        return jim.likelihood.evaluate_every_frequency(point)

    try:
        exact = np.asarray(jax.jit(lambda x: jax.lax.map(every_frequency, x))(points))
    except Exception as exc:  # noqa: BLE001 - output generation must not fail a run
        logger.warning("Could not check the error of the frequency bins: %s", exc)
        return {}
    difference = np.abs(stored[pick] - exact)
    largest = float(difference.max())
    # A difference that is not a number has to give the warning too.
    if not largest <= _BINNING_LIMIT:
        logger.warning(
            "The frequency bins are not accurate enough: for %d samples, the log likelihood "
            "differs by up to %.3g from that on every frequency. Do not use these results. "
            "Choose reference parameters closer to the best fit, or a smaller epsilon.",
            count,
            largest,
        )
    return {
        "binning_checked_samples": count,
        "binning_median_difference": float(np.median(difference)),
        "binning_largest_difference": largest,
    }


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
