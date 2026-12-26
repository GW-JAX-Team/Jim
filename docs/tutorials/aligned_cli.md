# Run fast aligned-spin inference from a TOML file

Use `jim-run` with Lightning's native aligned-spin pipeline to analyse GW150914 from open data.
For other waveform families, see the [JAX configuration](../guides/cli.md#choose-a-lightning-backend).
Then inspect the corrected posterior and the run times.
The same commands work with your own conditioned data for a binary black hole or binary neutron star.

## 1. Install Jim and choose a profile

Use Python 3.12 or 3.13 and matching Jim and ripple checkouts with native aligned-spin support.
From the Jim directory, with the ripple checkout beside it, run the following in a fresh virtual environment.

```bash
python -m pip install -e ../ripple -e .
jim-run --help
```

The CPU example needs a C++ compiler and, on Linux, OpenMP.
For CUDA, install a GPU-enabled JAX build and make sure `nvcc` is on your path.

| Profile for `--init` | Input | Model | Default backend |
| --- | --- | --- | --- |
| `aligned-gwosc` | GW150914 from GWOSC, H1 and L1 | IMRPhenomD | CPU |
| `aligned-file` | Local strain, PSD and calibration files, H1 and L1 | IMRPhenomD | CPU |
| `aligned-bbh` | Local GW150914 file, H1 and L1 | IMRPhenomD | CPU |
| `aligned-bns` | Local GW170817 file, H1, L1 and V1 | IMRPhenomD_NRTidalv2, fixed sky | CUDA |

The profiles are starting points.
Omitting `--profile` generates the [standard Jim example](gw150914_cli.md), which uses a different sampler and prior format.

## 2. Generate and edit the configuration

```bash
jim-run --init gw150914.toml --profile aligned-gwosc
```

Open `gw150914.toml` in a text editor.
The file contains the entire configuration, including a random seed and a prior.
Keep the generated values for this example.
These are the sections that control the run and its destination.

```toml
[sampler]
type = "lightning"
backend = "cpu"
pilot = { live = 1024, delete = 512, steps = 28 }
final = { live = 2048, delete = 512, steps = 112 }
chunk_size = 128
dlogz = 0.1
max_iter = 1000

[output]
dir = "output/GW150914-open"
```

The `type` setting selects Lightning and `backend` selects the hardware.
Jim searches for an initial waveform, then runs two short pilot stages to improve the reference waveform for relative binning.
Each pilot starts with 1,024 live points and replaces 512 at a time, using 28 moves per replacement.
The final run uses 2,048 live points and 112 moves.
Jim then evaluates the dense likelihood for 5,000 posterior picks to correct the sample weights and the evidence.

The open-data profile downloads strain and estimates noise spectra from the preceding data.
It assumes exact calibration with `calibration = "identity"`.
Choose a local profile if you need to supply calibration uncertainty or reproduce a particular data conditioning procedure.

## 3. Check and run

Run these commands from the directory containing the TOML file.

```bash
jim-run gw150914.toml --check
jim-run gw150914.toml
```

The check validates the open-data settings offline.
The second command needs internet access to fetch the data.
For a local profile the check also reads the input arrays, so you can catch a missing detector or a mismatched frequency grid before reserving a GPU.
Neither check compiles the kernels or verifies GPU availability.

To run this example on an NVIDIA GPU, change `backend` to `"cuda"` under `[sampler]` and select a fresh output directory.
If JAX selects the wrong device, set `JAX_PLATFORMS=cpu` or `JAX_PLATFORMS=cuda` to match the configuration.

## 4. Read the results

Paths in the configuration are relative to the TOML file.
Jim writes three files under `output/GW150914-open/` and refuses to overwrite an existing directory.

| File | Contents |
| --- | --- |
| `config.toml` | The configuration used for this run |
| `summary.json` | Network, device, stage settings, corrected log evidence relative to noise, its estimated uncertainty, effective sample fraction and timings |
| `posterior.npz` | Distinct physical points, parameter names, multiplicities, likelihoods and corrected weights |

Run this example in Python from the directory containing `gw150914.toml`.

```python
import json
from pathlib import Path

import numpy as np

out = Path("output/GW150914-open")
summary = json.loads((out / "summary.json").read_text())
print("log evidence", summary["log_evidence"], "+/-", summary["log_evidence_error"])
print("Effective sample fraction", summary["ess_fraction"])
print("Timings in seconds", summary["timing"])

with np.load(out / "posterior.npz", allow_pickle=False) as posterior:
    names = posterior["parameters"].tolist()
    mass = posterior["points"][:, names.index("M_c")]
    print("Mean chirp mass in solar masses", np.average(mass, weights=posterior["weights"]))
```

Repeated picks of the same sample share a row.
The weights already include the multiplicities in `count`, so use the weights directly when plotting or computing statistics.

### Read the timing breakdown

Check the top-level `native_cache` field in `summary.json` before comparing runs.
A `miss` includes a new native build, while a `hit` reuses a [cached library](../guides/cli.md#reuse-the-native-library).
Even on a hit, JAX can compile programs during the analysis.
Use the following fields in `summary.json` to compare like stages.

| Field in `timing` | What it measures |
| --- | --- |
| `native_build_s` | Check the cache, compile if needed and register the native kernels |
| `analysis_including_correction_s` | Analysis from setup through dense reweighting, including JAX compilation |
| `search_s` | Initial template search within the analysis |
| `sampling_s` | Pilot and final sampling execution within the analysis |
| `correction_s` | Dense reweighting within the analysis |

Add only `native_build_s` and `analysis_including_correction_s` to estimate compute time for the invocation.
Process startup, input preparation, downloads and writing results take additional time.
For elapsed time from the shell, run `time jim-run gw150914.toml` with a fresh output directory.

## 5. Use your own data

For a three-detector neutron star analysis, generate a separate file.

```bash
jim-run --init gw170817.toml --profile aligned-bns
```

Set `data.path` to the [conditioned NPZ file](../guides/cli.md#use-conditioned-data) containing strain, noise spectra and calibration arrays for all three sites.
Set `data.start_time` to the GPS epoch of the first sample and `data.trigger_time` to the event time.
Check the fixed sky coordinates, tidal bound and [prior and schedule](../guides/cli.md#choose-the-prior-and-schedule) against your analysis.
This template uses one pilot and selects CUDA.
Set `backend = "cpu"` to run it without a GPU.

```bash
jim-run gw170817.toml --check
jim-run gw170817.toml
```

For a two-detector black hole analysis with your own [strain and PSD files](../guides/cli.md#use-strain-and-psd-files), start with `jim-run --init bbh.toml --profile aligned-file` and follow the same input checks.
Use `--profile aligned-bbh` if your data are already conditioned.
