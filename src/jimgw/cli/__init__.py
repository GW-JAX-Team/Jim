import logging
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Optional, get_args

import typer
from pydantic import ValidationError

from jimgw._logging import LOG_FORMAT

if TYPE_CHECKING:
    from jimgw.cli._config import PipelineConfig

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="jim-run",
    add_completion=False,
    help="Run a jimgw parameter-estimation pipeline from a TOML config file.",
)

_INIT_TEMPLATE = """\
seed = 0

[data]
type = "gwosc"
detectors = ["H1", "L1"]
trigger_time = 1126259462.4
duration = 4.0
post_trigger_duration = 2.0
psd_duration = 1024.0

[waveform]
approximant = "IMRPhenomXAS"
f_ref = 20.0

[prior]
M_c     = { type = "uniform",   min = 10.0,  max = 80.0  }
q       = { type = "uniform",   min = 0.125, max = 1.0   }
s1_z    = { type = "uniform",   min = -0.99, max = 0.99  }
s2_z    = { type = "uniform",   min = -0.99, max = 0.99  }
iota    = { type = "sine" }
d_L     = { type = "power_law", min = 1.0,   max = 2000.0, alpha = 2.0 }
t_c     = { type = "uniform",   min = -0.1,  max = 0.1   }
phase_c = { type = "uniform",   min = 0.0,   max = 6.283185307179586 }  # 2π
psi     = { type = "uniform",   min = 0.0,   max = 3.141592653589793 }  # π
ra      = { type = "uniform",   min = 0.0,   max = 6.283185307179586 }  # 2π
dec     = { type = "cosine" }

[likelihood]
f_min = 20.0
f_max = 1024.0

# Production defaults — for a quick test try: n_chains=100, n_global_steps=100, n_production_loops=2
[sampler]
type = "flowmc"
n_chains = 1000
n_local_steps = 100
n_global_steps = 1000
n_training_loops = 50
n_production_loops = 10
n_NFproposal_batch_size = 100
global_thinning = 100

[output]
dir = "output/my_run"
# save_corner requires the 'corner' package: pip install corner
save_corner = false
"""


@app.command()
def run(
    config: Annotated[
        Optional[Path], typer.Argument(help="Path to the TOML config file.")
    ] = None,
    init: Annotated[
        Optional[Path],
        typer.Option(
            "--init",
            help="Write a minimal GW150914-style template config to PATH and exit.",
            metavar="PATH",
        ),
    ] = None,
    profile: Annotated[
        Optional[
            Literal[
                "flowmc",
                "lightning-precessing",
                "lightning-xphm",
                "aligned-bbh",
                "aligned-bns",
                "aligned-gwosc",
                "aligned-file",
            ]
        ],
        typer.Option(
            "--profile", help="Choose a template for --init (default: flowmc)."
        ),
    ] = None,
    lightning_options: Annotated[
        bool,
        typer.Option(
            "--lightning-options",
            help="List Lightning backends, waveforms and detector presets.",
        ),
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Validate configuration and aligned local inputs without sampling.",
        ),
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Enable verbose logging.")
    ] = False,
) -> None:
    """Run a jimgw parameter-estimation pipeline from CONFIG."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT)
    # jimgw logger is isolated (propagate=False), so set its level directly.
    logging.getLogger("jimgw").setLevel(level)

    if lightning_options:
        if config is not None or init is not None or profile is not None or check:
            raise typer.BadParameter("Use --lightning-options on its own.")
        _show_lightning_options()
        return
    if profile is not None and init is None:
        raise typer.BadParameter("--profile requires --init.")
    if init is not None:
        if config is not None or check:
            raise typer.BadParameter("Use --init separately from CONFIG or --check.")
        if init.exists():
            typer.echo(
                f"Error: {init} already exists. Choose a different path.", err=True
            )
            raise typer.Exit(code=2)
        try:
            init.parent.mkdir(parents=True, exist_ok=True)
            text = _INIT_TEMPLATE
            if profile and profile != "flowmc":
                text = (
                    Path(__file__).parent / "templates" / f"{profile}.toml"
                ).read_text()
            with init.open("x") as stream:
                stream.write(text)
        except OSError as exc:
            typer.echo(f"Error: could not write template to {init}: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(f"Template config written to {init}")
        raise typer.Exit()

    if config is None:
        typer.echo(
            "Error: provide a CONFIG file or use --init to create a template.", err=True
        )
        raise typer.Exit(code=2)

    if not config.exists():
        typer.echo(f"Error: config file not found: {config}", err=True)
        raise typer.Exit(code=2)

    try:
        text = config.read_bytes()
        raw = tomllib.loads(text.decode())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        typer.echo(f"Error reading config {config}:\n{exc}", err=True)
        raise typer.Exit(code=2) from exc

    logger.info("Loaded config from %s", config)

    import jax

    jax.config.update("jax_enable_x64", True)

    from jimgw.cli._config import PipelineConfig

    if _uses_native_profile(raw):
        from jimgw.cli._aligned import AlignedConfig, run_aligned

        try:
            aligned = AlignedConfig.model_validate(raw)
            _log_versions(aligned.sampler.type)
            typer.echo(run_aligned(aligned, config, text, check=check))
        except (
            ValueError,
            OSError,
            RuntimeError,
            ImportError,
            subprocess.CalledProcessError,
        ) as exc:
            if verbose:
                logger.exception("Aligned analysis failed")
            typer.echo(f"Aligned analysis error: {exc}", err=True)
            if isinstance(exc, ValidationError) and any(
                error["loc"] == ("waveform", "approximant") for error in exc.errors()
            ):
                typer.echo(
                    'For other Jim waveforms use the standard configuration with type = "lightning" and backend = "jax".',
                    err=True,
                )
            raise typer.Exit(code=2) from exc
        return

    try:
        cfg = PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        sampler = raw.get("sampler")
        errors = exc.errors()
        if (
            isinstance(sampler, dict)
            and sampler.get("type") == "lightning"
            and all(
                err["loc"][:1] == ("sampler",) and err["type"] == "extra_forbidden"
                for err in errors
            )
        ):
            fields = ", ".join(sorted(str(err["loc"][-1]) for err in errors))
            typer.echo(
                f"The standard Lightning schema rejects these [sampler] fields: {fields}. "
                'Replace the [sampler] table with type = "lightning", backend = "jax" '
                "and optional settings such as n_live, n_delete and steps.",
                err=True,
            )
            raise typer.Exit(code=2) from exc
        typer.echo(f"Config validation error:\n{exc}", err=True)
        raise typer.Exit(code=2) from exc

    if check and cfg.sampler.type != "lightning":
        typer.echo(
            f"Valid configuration for {cfg.sampler.type}. No sampling performed."
        )
        return

    _log_config_summary(cfg)
    _log_versions(cfg.sampler.type)

    out_dir = cfg.output.dir
    if not check and out_dir.exists() and not cfg.output.overwrite:
        typer.echo(
            f"Error: output directory already exists: {out_dir}. "
            "Set output.overwrite = true to allow overwriting.",
            err=True,
        )
        raise typer.Exit(code=2)

    from jimgw.cli._data import build_detectors, load_data
    from jimgw.cli._jim import build_jim
    from jimgw.cli._likelihood import build_likelihood
    from jimgw.cli._output import write_outputs
    from jimgw.cli._prior import adapt_prior_for_ns_time, build_prior
    from jimgw.cli._waveform import build_waveform
    from jimgw.core.single_event.helpers import (
        get_default_likelihood_transforms,
        get_default_periodic,
        get_default_sample_transforms,
    )

    # NS AW requires all sampling-space parameters in [0, 1].
    # Must run before build_prior so the built prior already reflects the substitution.
    if cfg.sampler.type == "blackjax-ns-aw":
        modified_prior = adapt_prior_for_ns_time(cfg.prior, cfg.sampling)
        if modified_prior is not None:
            cfg.prior = modified_prior

    try:
        waveform = build_waveform(cfg.waveform)
        ifos = build_detectors(cfg.data)
        prior = build_prior(cfg.prior)

        # NS AW and Lightning sample a unit cube.
        space: Literal["default", "unit_cube", "unbounded"] = "default"
        if cfg.sampler.type in ("blackjax-ns-aw", "lightning"):
            space = "unit_cube"
        elif cfg.sampler.type == "blackjax-smc":
            space = "unbounded"
        sample_transforms = get_default_sample_transforms(
            prior,
            ifos,
            detector_frame_time=cfg.sampling.detector_frame_time,
            detector_frame_sky=cfg.sampling.detector_frame_sky,
            space=space,
        )
        likelihood_transforms = get_default_likelihood_transforms(
            prior,
            ifos,
            waveform,
            phase_marginalization=cfg.likelihood.phase_marginalization,
        )
        periodic = get_default_periodic(prior, sample_transforms)
        if cfg.sampler.type == "lightning":
            from jimgw.core.jim import validate_waveform_inputs

            validate_waveform_inputs(
                waveform,
                prior.parameter_names,
                likelihood_transforms,
                fixed_names=set(cfg.likelihood.fixed_parameters),
                marginalized_names=cfg.likelihood.marginalized_names,
            )
        binning = cfg.likelihood.mode_binning
        if binning is not None and binning.compiled:
            from jimgw.core.single_event.mode_binning_native import check_platform

            check_platform()
    except (ValueError, KeyError, NotImplementedError) as exc:
        typer.echo(
            f"Invalid configuration for {cfg.waveform.approximant}: {exc}", err=True
        )
        raise typer.Exit(code=2) from exc

    if check:
        names = ", ".join(ifo.name for ifo in ifos)
        typer.echo(
            f"Valid configuration for lightning with {cfg.waveform.approximant} on {names} (jax). No sampling performed."
        )
        return

    load_data(ifos, cfg.data, cfg.likelihood.f_min, cfg.likelihood.f_max, waveform)
    logger.info("sample transforms: %s", [type(t).__name__ for t in sample_transforms])
    logger.info(
        "likelihood transforms: %s", [type(t).__name__ for t in likelihood_transforms]
    )
    logger.info("periodic parameters: %s", periodic)

    # Build the likelihood after populating the detectors.
    likelihood = build_likelihood(
        cfg.likelihood,
        ifos,
        waveform,
        prior=prior,
        likelihood_transforms=likelihood_transforms,
        data_cfg=cfg.data,
    )

    jim = build_jim(
        likelihood,
        prior,
        sample_transforms,
        likelihood_transforms,
        periodic,
        cfg,
        verbose=verbose,
    )

    try:
        jim.sample()
    except Exception as exc:
        logger.error("Sampling failed: %s", exc)
        raise typer.Exit(code=3) from exc
    logger.info("Sampling complete.")

    # Stage 8: write outputs
    try:
        write_outputs(jim, cfg)
    except FileExistsError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _show_lightning_options() -> None:
    import jax

    jax.config.update("jax_enable_x64", True)

    from jimgw.cli._aligned import NativeApproximant, native_network_options
    from jimgw.cli._config import waveform_names
    from jimgw.core.single_event.detector import DETECTOR_PRESETS, native_detector_names

    typer.echo("Lightning backend = 'jax' (standard likelihood)")
    typer.echo("Waveforms: " + ", ".join(waveform_names()))
    typer.echo("Detector presets for file and injection data:")
    for key, preset in DETECTOR_PRESETS.items():
        typer.echo(f"  {key} -> {', '.join(preset.names)}")
    typer.echo(
        "GWOSC: "
        + ", ".join(k for k, preset in DETECTOR_PRESETS.items() if preset.gwosc)
    )
    typer.echo("Native Lightning: " + native_network_options())
    typer.echo("Waveforms: " + ", ".join(get_args(NativeApproximant)))
    typer.echo("Detectors: " + ", ".join(native_detector_names()))


def _uses_native_profile(raw: dict) -> bool:
    from jimgw.cli._config import LightningSamplerType

    sampler = raw.get("sampler")
    if not isinstance(sampler, dict):
        return False
    name = sampler.get("type")
    standard = "likelihood" in raw
    if name not in get_args(LightningSamplerType):
        if not standard and {"pilot", "final"} <= sampler.keys():
            typer.echo(
                f"Sampler type {name!r} is incompatible with a native profile. "
                'Use type = "lightning" and backend = "cpu" or "cuda". '
                "For a standard configuration, supply a [likelihood] section "
                "and replace the native [sampler] table.",
                err=True,
            )
            raise typer.Exit(code=2)
        return False
    from jimgw.cli._aligned import NATIVE_NETWORK_SIZES

    backends = tuple(NATIVE_NETWORK_SIZES)
    backend = sampler.get("backend", "jax")
    if backend not in ("jax", *backends):
        choices = backends if name == "aligned" else ("jax", *backends)
        typer.echo(
            f"Unknown {name} backend {backend!r}. Choose {', '.join(choices)}.",
            err=True,
        )
        raise typer.Exit(code=2)
    if name == "aligned" and sampler.get("backend") == "jax":
        typer.echo(
            'The native alias "aligned" requires cpu or cuda. For standard JAX use type = "lightning".',
            err=True,
        )
        raise typer.Exit(code=2)
    native = name == "aligned" or backend in backends
    if native == standard:
        typer.echo(
            f'Sampler "{name}" has incompatible settings. The standard schema requires '
            '[likelihood] and type = "lightning" with backend = "jax". '
            'Native profiles use backend = "cpu" or "cuda" with pilot and final.',
            err=True,
        )
        raise typer.Exit(code=2)
    return native


def _log_versions(sampler_type: str) -> None:
    dists = ["JimGW", "rippleGW"]
    if sampler_type == "flowmc":
        dists.append("flowMC")
    parts = []
    for dist in dists:
        try:
            parts.append(f"{dist} {version(dist)}")
        except PackageNotFoundError:
            pass
    if parts:
        logger.info(" | ".join(parts))


def _log_config_summary(cfg: "PipelineConfig") -> None:
    logger.info("seed: %d", cfg.seed)
    logger.info(
        "data: type=%s, detectors=%s",
        cfg.data.type,
        cfg.data.detectors,
    )
    logger.info(
        "waveform: %s (f_ref=%.1f Hz)", cfg.waveform.approximant, cfg.waveform.f_ref
    )
    param_names = list(cfg.prior.root.keys())
    logger.info("prior: %d parameter(s): %s", len(param_names), param_names)
    logger.info("sampler: type=%s", cfg.sampler.type)
    logger.info("output: %s", cfg.output.dir)
