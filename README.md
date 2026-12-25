# Jim 🚬

### A JAX-based gravitational-wave inference toolkit

[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/GW-JAX-Team/Jim/main.svg)](https://results.pre-commit.ci/latest/github/GW-JAX-Team/Jim/main) [![CI](https://github.com/GW-JAX-Team/Jim/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/GW-JAX-Team/Jim/actions/workflows/CI.yml) [![coverage](https://img.shields.io/coveralls/github/GW-JAX-Team/Jim/main)](https://coveralls.io/github/GW-JAX-Team/Jim?branch=main) [![PyPI](https://img.shields.io/pypi/v/JimGW.svg)](https://pypi.org/project/JimGW/) [![Python](https://img.shields.io/badge/python-3.12--3.14-blue.svg)](https://github.com/GW-JAX-Team/Jim/blob/main/pyproject.toml) [![docs](https://img.shields.io/badge/docs-online-blue)](https://gw-jax-team.github.io/Jim/) [![license](https://img.shields.io/badge/License-MIT-blue)](https://github.com/GW-JAX-Team/Jim/blob/main/LICENSE)

Jim is a JAX-based toolkit for Bayesian parameter estimation of gravitational-wave sources.
It pairs differentiable waveform models from [ripple](https://github.com/GW-JAX-Team/ripple) with GPU-accelerated JAX-based samplers, enabling massively parallel inference.

**Supported samplers:**

- [flowMC](https://github.com/GW-JAX-Team/flowMC) — normalizing-flow-enhanced MCMC with optional parallel tempering.
- [BlackJAX NS AW](https://github.com/mrosep/blackjax_ns_gw) — nested sampling described in [Prathaban et al. 2025](https://arxiv.org/abs/2509.04336).
- [BlackJAX NSS](https://github.com/blackjax-devs/blackjax) — nested slice sampling described in [Yallup et al. 2025](https://arxiv.org/abs/2509.24949).
- [BlackJAX SwiG](https://github.com/blackjax-devs/blackjax) — nested slice sampling with waveform-cache reuse across parameter blocks described in [Yallup et al. 2026](https://arxiv.org/abs/2607.28265).
- [BlackJAX SMC](https://github.com/blackjax-devs/blackjax) — sequential Monte Carlo with optional adaptive tempering and persistent sampling.

For a quick introduction, see the [Quick Start guide](https://gw-jax-team.github.io/Jim/stable/quickstart/).

> [!WARNING]
> Jim has not yet reached v1.0.0 and the API may change.
> Use at your own risk.
> Consider pinning to a specific version if you need API stability.

## Installation

The simplest way to install Jim is through pip:

```bash
pip install JimGW
```

This will install the latest stable release and its dependencies.
Jim is built on [JAX](https://github.com/jax-ml/jax).
By default, this installs the CPU version of JAX.
If you have an NVIDIA GPU, install the CUDA-enabled version:

```bash
pip install JimGW[cuda]
```

For AMD GPUs, see the [installation guide](https://gw-jax-team.github.io/Jim/stable/installation/).

If you want to install the latest version of Jim, you can clone this repo and install it locally:

```bash
git clone https://github.com/GW-JAX-Team/Jim.git
cd Jim
pip install -e .
```

We recommend using [uv](https://docs.astral.sh/uv/) to manage your Python environment.
After cloning the repository, run `uv sync` to create a virtual environment with all dependencies installed.

## Experimental Lightning sampler

Lightning uses differential-evolution walks for nested sampling.
With `backend = "jax"`, it samples the standard Jim likelihood, including precessing waveforms such as IMRPhenomPv2.
Run `jim-run --lightning-options` to see which waveforms and detector presets your installation supports for each backend.
Try `jim-run --init precessing.toml --profile lightning-precessing` and follow the [Lightning guide](docs/guides/cli.md#choose-a-lightning-backend).

For IMRPhenomD and IMRPhenomD_NRTidalv2, Lightning also offers a staged native pipeline with pilot runs and dense reweighting.
The fast CUDA walk supports networks of two or three detectors.
The fast CPU walk supports two detectors.
The optional native backend combines waveform evaluation, detector projection and likelihood evaluation with the sampling loop on CPU or CUDA.
The standard Jim likelihood remains available.
Use `jim-run --init gw150914.toml --profile aligned-gwosc` to create an open-data example with `type = "lightning"` in the `[sampler]` section.
Follow the [step-by-step CLI tutorial](docs/tutorials/aligned_cli.md) to check the configuration, run the analysis and interpret the output.
The [aligned CLI guide](docs/guides/cli.md#fast-aligned-analyses) covers local data, CPU and CUDA settings, and weighted posterior samples.

Use the matching ripple checkout that provides `ripplegw.waveforms.cbc.aligned` and `ripplegw.waveforms.cbc.native`.
With the two repositories checked out side by side, run `python -m pip install -e ../ripple -e .` from the Jim directory.
Enable JAX double precision before importing the waveform modules.
See the [likelihood guide](docs/guides/likelihood.md#experimental-aligned-projection-in-staged-sampling) for native builds and sampling options.

## Origins

Jim was originally developed as [kazewong/jim](https://github.com/kazewong/jim) by [Kaze W. K. Wong](https://github.com/kazewong) and others.
The original repository is no longer actively maintained; this fork is the active continuation of the project.

## Attribution

If you use Jim in your research, please cite the accompanying paper:

```bibtex
@article{Wong:2023lgb,
    author = "Wong, Kaze W. K. and Isi, Maximiliano and Edwards, Thomas D. P.",
    title = "{Fast Gravitational-wave Parameter Estimation without Compromises}",
    eprint = "2302.05333",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    doi = "10.3847/1538-4357/acf5cd",
    journal = "Astrophys. J.",
    volume = "958",
    number = "2",
    pages = "129",
    year = "2023"
}
```

If you use the fast aligned-spin methods, please also cite [Alvey et al. (2026)](https://arxiv.org/abs/2612.28780).

```bibtex
@misc{Alvey2026SpeedLimit,
    author = {Alvey, James and Berry, Lawrence and Cecchini, Chiara and Chan, Robin
              and Faisal, Iman and Handley, Will and Lovick, Toby and Narola, Harsh
              and Ng, Thomas C. K. and Pieroni, Mauro and Prathaban, Metha and Sarin, Nikhil
              and Wallauer, Farah and Wong, Isaac C. F. and Wouters, Thibeau and Yallup, David},
    title = {What's the speed limit for classical gravitational wave inference?},
    year = {2026},
    eprint = {2612.28780},
    archivePrefix = {arXiv},
    primaryClass = {gr-qc},
    url = {https://arxiv.org/abs/2612.28780}
}
```
