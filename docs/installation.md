# Installation

The simplest way to install Jim is through pip:

```bash
pip install JimGW
```

This will install the latest stable release and its dependencies.
Jim is built on [JAX](https://github.com/jax-ml/jax).
By default, this installs the CPU version of JAX.
If you have an NVIDIA GPU, install the CUDA-enabled version:

```bash
pip install "JimGW[cuda]"
```

If you have an AMD GPU, install the ROCm-enabled version of JAX together with Jim.
Replace `gfx90a` (MI200 series) with your GPU's architecture:

```bash
pip install JimGW "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```

The [JAX installation page](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux) explains how to find the architecture and which GPUs and ROCm versions are supported.
We have tested Jim on an AMD Instinct MI250X only; other AMD GPUs that JAX supports should work.
Run `python -c "import jax; print(jax.devices())"` to check that JAX sees the GPU: without it, JAX falls back to the CPU.

If you want to install the latest version of Jim, you can clone this repo and install it locally:

```bash
git clone https://github.com/GW-JAX-Team/Jim.git
cd Jim
pip install -e .
```

We recommend using [uv](https://docs.astral.sh/uv/) to manage your Python environment.
After cloning the repository, run `uv sync` to create a virtual environment with all dependencies installed.

For an AMD GPU, add the ROCm packages after `uv sync`:

```bash
uv pip install "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/ --index-strategy unsafe-best-match
```

`uv run` keeps these packages, but a plain `uv sync` removes them; use `uv sync --inexact` instead.
Run the command again whenever the JAX version changes.
uv 0.14.0 [cannot install AMD's packages](https://github.com/ROCm/TheRock/issues/10863); use uv 0.13.17.
