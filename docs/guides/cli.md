# CLI Config Reference

`jim-run` is driven entirely by a single TOML file.
This page documents every section, field, and default value.

## CLI flags

```bash
jim-run [CONFIG] [OPTIONS]
```

| Flag | Description |
| --- | --- |
| `CONFIG` | Path to the TOML config file |
| `--init PATH` | Write a GW150914-style template config to `PATH` and exit |
| `--profile NAME` | Select a template with `--init` |
| `--lightning-options` | List the installed waveform and detector choices for each Lightning backend and exit |
| `--check` | Validate settings and aligned local files without sampling |
| `--verbose`, `-v` | Enable DEBUG-level logging |
| `--help` | Show usage and exit |

---

## Choose a Lightning backend

Run `jim-run --lightning-options` to see the choices available in your installation.
Start with a profile that matches the likelihood you want to sample.
All profiles below select `type = "lightning"`.

| Profile | Backend | Inputs | Result |
| --- | --- | --- | --- |
| `lightning-precessing` | `jax` | Standard Jim likelihood, here IMRPhenomPv2 with open data | Equal-weight draws in `samples.npz` |
| `lightning-xphm` | `jax` | IMRPhenomXPHM with mode-by-mode binning and a compiled CPU kernel, here a simulated signal | Equal-weight draws in `samples.npz` |
| `aligned-gwosc` | `cpu` or `cuda` | IMRPhenomD with open data | Weighted rows in `posterior.npz` |
| `aligned-file` | `cpu` or `cuda` | IMRPhenomD with local strain and PSD files | Weighted rows in `posterior.npz` |
| `aligned-bbh` | `cpu` or `cuda` | IMRPhenomD with conditioned data | Weighted rows in `posterior.npz` |
| `aligned-bns` | `cpu` or `cuda` | IMRPhenomD_NRTidalv2 with conditioned data | Weighted rows in `posterior.npz` |

### Run a precessing example

```bash
jim-run --init precessing.toml --profile lightning-precessing
jim-run precessing.toml --check
jim-run precessing.toml
```

The offline check builds the selected waveform, detector network, prior and parameter transforms.
It reports the waveform and ordered detector channels and checks for missing or unused parameters.
It cannot establish data coverage, device availability or convergence.
The last command downloads H1 and L1 data for GW150914 and runs a single nested sampling stage with the standard Jim likelihood.
The example samples all six Cartesian spin components independently and uniformly between -0.5 and 0.5.
These illustrative priors keep both spin magnitudes below one and favour some orientations over others.
Choose priors and check convergence for your analysis before interpreting the samples.

### Run IMRPhenomXPHM with mode-by-mode binning

```bash
jim-run --init xphm.toml --profile lightning-xphm
jim-run xphm.toml --check
jim-run xphm.toml
```

The example samples a simulated signal in H1 and L1 with the spin angles, and averages the likelihood over the reference phase:

```toml
seed = 0

# A simulated signal, so that this example needs no download. See [data] in the guide for open data and files.
[data]
type = "injection"
detectors = ["H1", "L1"]
trigger_time = 1126259462.4
duration = 16.0
sampling_frequency = 2048.0
noise_seed = 0

[data.injection_parameters]
M_c      = 28.0
q        = 0.6
theta_jn = 1.1
phi_jl   = 1.0
tilt_1   = 1.0
tilt_2   = 0.8
phi_12   = 2.0
a_1      = 0.7
a_2      = 0.4
d_L      = 900.0
phase_c  = 0.7
psi      = 0.4
t_c      = 0.0
ra       = 1.375
dec      = -0.8

[waveform]
approximant = "IMRPhenomXPHM"
f_ref = 20.0

# phase_c has no prior, because the likelihood is averaged over it.
[prior]
M_c      = { type = "uniform",   min = 20.0,  max = 40.0  }
q        = { type = "uniform",   min = 0.125, max = 1.0   }
theta_jn = { type = "sine" }
phi_jl   = { type = "uniform",   min = 0.0,   max = 6.283185307179586 }
tilt_1   = { type = "sine" }
tilt_2   = { type = "sine" }
phi_12   = { type = "uniform",   min = 0.0,   max = 6.283185307179586 }
a_1      = { type = "uniform",   min = 0.0,   max = 0.99  }
a_2      = { type = "uniform",   min = 0.0,   max = 0.99  }
d_L      = { type = "power_law", min = 100.0, max = 5000.0, alpha = 2.0 }
t_det    = { type = "uniform",   min = -0.1,  max = 0.1   }
psi      = { type = "uniform",   min = 0.0,   max = 3.141592653589793 }
ra       = { type = "uniform",   min = 0.0,   max = 6.283185307179586 }
dec      = { type = "cosine" }

[likelihood]
f_min = 20.0
f_max = 1024.0
phase_marginalization = true

[likelihood.mode_binning]
compiled = true

# For real data use type = "provided" with parameters close to the best fit.
[likelihood.mode_binning.reference_parameters]
type = "injection"

# The arrival time at the first detector (t_det) and the angles about the line between the
# first two detectors. Two detectors mostly fix these, so the chains move more easily.
[sampling]
detector_frame_time = true
detector_frame_sky = true

[sampler]
type = "lightning"
backend = "jax"
n_live = 512
n_delete = 128
steps = 896
max_iter = 1000
dlogz = 0.1

[output]
dir = "output/xphm"
save_corner = false
```

The kernel runs on the CPU and needs the C++ compiler `c++`.
Building it takes about a minute at the start of each run.
See [`[likelihood.mode_binning]`](#likelihoodmode_binning) for the settings.

### Choose the waveform and network independently

The profile supplies a starting file. You can edit the following fields in its existing sections, keeping the remaining settings.
This example puts Livingston first. If you enable detector-frame time transforms, the first detector sets the time reference.

```toml
[data]
detectors = ["L1", "H1"]

[waveform]
approximant = "IMRPhenomPv2"

[sampler]
type = "lightning"
backend = "jax"
```

Changing the waveform may also require changing the prior, fixed parameters and marginalizations.
For example, IMRPhenomPv2 needs the in-plane spin components in addition to the aligned components.
Run `jim-run precessing.toml --check` again after editing.
If the backend cannot use your choices, Jim exits with an error before sampling.

The standard JAX backend uses the frequency-domain compact binary models registered by the installed version of ripple.
The native CPU and CUDA kernels currently accept IMRPhenomD and IMRPhenomD_NRTidalv2 on distinct sites drawn from H1, L1 and V1.
Choose two or three sites.

### Switch an existing standard configuration to Lightning

To adapt a standard Jim file, keep `[data]`, `[likelihood]`, `[waveform]`, `[prior]` and `[output]`.
Replace the entire `[sampler]` table, removing options from the old sampler.
If your prior uses geocentric `t_c`, set `detector_frame_time = false` in `[sampling]` to preserve that prior.

```toml
[sampling]
detector_frame_time = false
detector_frame_sky = false

[sampler]
type = "lightning"
backend = "jax"
n_live = 512
n_delete = 128
steps = 112
chunk_size = 8
max_iter = 1000
dlogz = 0.1
```

The JAX backend uses the device selected by JAX.
It evaluates the configured likelihood directly, without the native search, pilot refits or separate dense correction.
Changing only `backend` in a native profile will leave the wrong data and prior format.
Jim rejects incompatible configurations and never substitutes another waveform or backend.

The example writes `output/precessing/config.final.toml` and `samples.npz` with physical parameter arrays and corresponding `log_likelihood` values.
Read `log_Z`, `log_Z_error`, `remaining_dlogz` and `ess` from `diagnostics.json`.
The ESS describes the quadrature weights before resampling and does not measure autocorrelation.
Inspect per-batch acceptance counts in `diagnostics.npz` under `n_accept_history`.
See [Lightning in Python](samplers.md#lightning) for the sampling interface.

## Fast aligned analyses

For a worked example, follow the [aligned CLI tutorial](../tutorials/aligned_cli.md).

Use Lightning for a template search, pilot runs, dense refits, a final nested sampling run and dense reweighting in one command.
Select `type = "lightning"` and `backend = "cpu"` or `"cuda"` in a native profile.
Jim also accepts `type = "aligned"` as an alias on this path.

### Start with open data

Install Jim with a ripple version providing the native aligned waveforms.
From a Jim checkout with the paired ripple checkout beside it, use a fresh environment.

```bash
python -m pip install -e ../ripple -e .
jim-run --init gw150914.toml --profile aligned-gwosc
jim-run gw150914.toml --check
jim-run gw150914.toml
```

This example uses H1 and L1 on the CPU and needs a C++ compiler, with OpenMP on Linux.
The check validates the settings offline.
The run downloads GWOSC strain and estimates the noise spectra using the preceding data.
The template sets `calibration = "identity"` and treats the strain calibration as exact.
Jim does this with a calibration uncertainty of 1e-5 in amplitude and in phase (radians), because the native kernels need a positive value.
This example uses different data conditioning and calibration assumptions from an analysis with external calibration products.

### Use strain and PSD files

Use Jim's standard `type = "file"` data to analyze your own files.

```bash
jim-run --init bbh.toml --profile aligned-file
```

```toml
[data]
type = "file"
detectors = ["H1", "L1"]
trigger_time = 1126259462.391
strain_files = { H1 = "H1.hdf5", L1 = "L1.hdf5" }
strain_channels = { H1 = "strain", L1 = "strain" }
psd_files = { H1 = "H1_psd.txt", L1 = "L1_psd.txt" }
calibration_files = { H1 = "H1_calibration.txt", L1 = "L1_calibration.txt" }
calibration_correction = "template"
f_min = 20.0
f_max = 896.0
```

The strain, channel, PSD and ASD settings accept the same formats as in a [standard run](#type-file-load-from-local-files).
Each strain file must hold exactly the segment to analyze, with the same start time and sampling for all detectors.
Jim applies its default window to the strain, unless an NPZ file stores another one.
The PSD must cover the band from `f_min` to `f_max` in $\mathrm{Hz}$.

Set exactly one of these calibration options.

| Setting | Meaning |
| --- | --- |
| `calibration = "identity"` | Treat the strain calibration as exact |
| `calibration_files` | One uncertainty envelope for each detector |

An envelope is a text file with seven columns: frequency, median amplitude, median phase, lower amplitude, lower phase, upper amplitude and upper phase.
The bounds are one standard deviation from the median and phases are in radians.
Set `calibration_correction` to `"data"` if the envelope corrects the data and to `"template"` if it corrects the waveform.
There is no default because the wrong choice reverses the correction.
The LIGO-Virgo-KAGRA analysis of GW150914 in GWTC-2.1 used `"template"`.
Jim places ten nodes between `f_min` and `f_max`, as bilby does, and marginalizes over their values.

### Use conditioned data

The `conditioned` type reads strain that is already windowed and Fourier transformed.
Use it to reproduce an analysis bin by bin.

Choose the template for your source, then edit the file before running.
The black hole template uses two detectors and IMRPhenomD.
The neutron star template uses three detectors, fixed sky position and IMRPhenomD_NRTidalv2.

```bash
jim-run --init bbh.toml --profile aligned-bbh
jim-run --init bns.toml --profile aligned-bns
```

Set `data.path` to an NPZ file, `data.start_time` to the actual GPS time of its first sample and `data.trigger_time` to the GPS trigger time.
Both input and output paths in aligned configurations are relative to the TOML file.
Use the Fourier transform relative to the segment start and multiply by the sample spacing.
Supply a common band with exactly the following arrays, repeating the H1 entries for every site in `data.detectors`.

| NPZ key | Contents |
| --- | --- |
| `grid` | Positive, uniform, increasing float64 frequencies in $\mathrm{Hz}$ |
| `H1_strain` | Complex128 strain on the grid |
| `H1_psd` | Positive float64 one-sided strain PSD on the grid, with optional positive infinity in a low-frequency prefix |
| `H1_f` | Ten logarithmically spaced calibration frequencies in $\mathrm{Hz}$ |
| `H1_mu_A`, `H1_sigma_A` | Ten fractional amplitude means, and standard deviations relative to the mean-corrected amplitude |
| `H1_mu_phi`, `H1_sigma_phi` | Ten phase means and standard deviations in radians |

All calibration standard deviations must be from $10^{-5}$ to $10^3$.

For example, write the arrays from your conditioning code with NumPy.

```python
import numpy as np

arrays = {"grid": frequencies}
for name in detectors:
    arrays[f"{name}_strain"] = strain[name]
    arrays[f"{name}_psd"] = psd[name]
    for key in ("f", "mu_A", "sigma_A", "mu_phi", "sigma_phi"):
        arrays[f"{name}_{key}"] = calibration[name][key]
np.savez("GW150914.npz", **arrays)
```

Run the input check on any machine.
It opens the file and checks the network, grid, calibration arrays, PSD masks and timing.
It does not compile a kernel or test GPU availability.

```bash
jim-run bbh.toml --check
jim-run bbh.toml
```

Set `sampler.backend = "cuda"` on a machine with a CUDA-enabled JAX installation and NVCC.
Both backends support two or three detectors.
Select the JAX platform matching the backend if more than one is installed.
See the [native kernel limits](likelihood.md#native-walk-and-stage-limits).

### Reuse the native library

For native CPU and CUDA runs on Linux and macOS, `jim-run` looks for a compatible compiled library before starting the analysis.
Keep the compiler installed even for repeat runs.
Jim uses it to check the build flags, target, toolchain and headers, including the generated ripple tables.
Changes to those inputs trigger a new build.
The cache stores only native code.
Each invocation reads the current data and settings, runs inference and writes a new set of results.
JAX compilation has a separate cache.

By default, Jim uses `$XDG_CACHE_HOME/jimgw/native` or `~/.cache/jimgw/native` when `XDG_CACHE_HOME` is unset.
Set `JIM_NATIVE_CACHE_DIR` to an absolute path to choose a different directory.
Use a trusted location because Jim loads executable code from it.
Jim creates a private directory if needed.
An existing directory must belong to you and deny group and other access (mode `0700`).
To bypass the cache for one run, use the following command.

```bash
JIM_NATIVE_CACHE_DIR=off jim-run bbh.toml
```

Check `native_cache` in `summary.json` or the run log.

| Value | Meaning |
| --- | --- |
| `hit` | Jim verified and reused the library. |
| `miss` | Jim built and saved a library because it found no valid match. |
| `disabled` | Jim built the library with caching turned off or unsupported. |
| `unavailable` | Jim built the library for this run because it could not safely check or save a cache entry. |

Concurrent first runs can each compile a library.
Jim publishes only complete entries.
To free disk space, remove the `*.bin` files from Jim's native cache directory while no runs are using it.

### Choose the prior and schedule

The three aligned-spin profiles generate Lightning configurations with a dedicated prior and sampling schedule.
Set detector-frame chirp mass limits `M_c` in solar masses, minimum mass ratio `q_min`, maximum spin magnitude `a_max`, distance limits `d_L` in $\mathrm{Mpc}$ and geocentric time offsets `t_c` in seconds from the trigger.
The mass prior is uniform in component masses within the configured support.
The distance density scales as the square of the luminosity distance.
The tidal model also requires `ra` and `dec` in radians and the upper bound `lambda_max` on each tidal deformability.
The black hole model samples the sky.
The likelihood marginalizes over the calibration errors and the phase, for calibration errors of any size.

Each of `sampler.pilot` and `sampler.final` takes `live`, `delete` and `steps`.
The first two specify live points and replacements per batch, and the last sets the moves per replacement.
Black hole runs use two pilots and tidal runs use one.
The survivor count must be even and at least four.
Choose `chunk_size` to divide both `delete` and `4 * live` in each stage.
The templates use a stopping tolerance `dlogz = 0.1` and at most 1,000 batches per stage.

### Choose the execution options

The optional `[sampler.options]` table switches on faster execution paths.
Every switch is a boolean and is off by default.
Jim refuses an unsupported combination during `--check` or before sampling.

| Option | Backend | Effect |
| --- | --- | --- |
| `final_edge_fit` | both | Fit the arrival time of the final stage from the phases of the likelihood pass. Requires IMRPhenomD and two detectors |
| `final_lookahead` | CUDA | Score the candidates for two moves at once in the final stage. Requires `final_edge_fit` |
| `correction_tables` | both | Reuse frequency powers during dense reweighting |
| `fixed_prior_batch` | both | Evaluate the physical prior in one fixed shape |
| `device_draws` | CUDA | Simulate the evidence uncertainty with random draws on the GPU |
| `native_search` | CPU | Form the search templates with the native waveform |
| `overlap_cpu_setup` | CPU | Prepare the prior and proposals during the search. Requires `fixed_prior_batch` |
| `overlap_initial_compile` | CPU | Compile the initial draws during the search |
| `shared_initial_shape` | CPU | Use one program for the initial draws of all stages |
| `reuse_bin_geometry` | CPU | Keep the bin edges between stages |
| `compiled_refit_delays` | CPU | Compute the detector delays of a refit in one program |
| `fixed_export_batch` | CPU | Convert the samples to physical parameters in blocks of one shape. Excludes `final_edge_fit` |

`final_edge_fit` changes the proposed arrival times, so the samples differ from a run without it.
On CUDA it also calculates the parameters and the prior of each proposed point in single precision.
A small margin at the prior bounds keeps every accepted point inside them.
`final_lookahead` does not change the samples.
`device_draws` changes the simulated evidence error only.
The other switches can change results through rounding.

For a black hole binary on two detectors and the CPU, use these settings.

```toml
[sampler.options]
final_edge_fit = true
correction_tables = true
fixed_prior_batch = true
native_search = true
overlap_cpu_setup = true
overlap_initial_compile = true
shared_initial_shape = true
reuse_bin_geometry = true
compiled_refit_delays = true
```

For a neutron star binary on the CPU, replace `final_edge_fit` with `fixed_export_batch`.
On CUDA, set `chunk_size = "all"` in `[sampler]` to evaluate each initial batch in one call, and use these settings.
Leave out `final_edge_fit` and `final_lookahead` for a neutron star binary.

```toml
[sampler.options]
final_edge_fit = true
final_lookahead = true
correction_tables = true
fixed_prior_batch = true
device_draws = true
```

### Read the result

Choose a fresh `output.dir` for each run.
Jim saves the input TOML, a `summary.json` with corrected natural log evidence relative to noise, its estimated uncertainty, ESS retention and timings, and a `posterior.npz` with distinct draws from the 5,000 dense correction picks.
The sampling time sums the pilot and final executions.
Analysis time includes setup, JAX compilation and correction.
The separate `timing.native_build_s` field includes cache lookup, any native compilation and registration of the kernels.

```python
import numpy as np

with np.load("output/GW150914/posterior.npz", allow_pickle=False) as posterior:
    names = posterior["parameters"].tolist()
    mass = posterior["points"][:, names.index("M_c")]
    print(np.average(mass, weights=posterior["weights"]))
```

The corrected weights already include the multiplicities in `count`.
Keep the weights when plotting or computing posterior statistics.

## Top-level fields

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `seed` | int | `0` | JAX random seed for everything except injected noise, which has its own `noise_seed` |

!!! note "Reproducibility"
    The same config, with the same `seed` and `noise_seed`, gives bit-identical samples.
    This is not guaranteed on GPU, across JAX versions, or for sharded nested sampling with a different `n_devices`.

---

## `[data]`

Selects where strain and PSD data come from.
The `type` field is required and determines which other fields are valid.
Set `detectors` to a nonempty list of preset names in the order you want.
File and injection data support multi-channel presets. For example, `["CE", "ET"]` expands to `CE`, `ET1`, `ET2` and `ET3` in that order.
Use the expanded names for file keys. Each channel must occur only once.

### `type = "gwosc"` — fetch from GWOSC

Fetches public strain from the Gravitational-Wave Open Science Center and estimates the PSD.
Choose sites from the GWOSC list in `jim-run --lightning-options` that have data for your time interval.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `detectors` | list[str] | — | Detector identifiers, e.g. `["H1", "L1", "V1"]` |
| `trigger_time` | float | — | GPS trigger time (seconds) |
| `duration` | float | — | Analysis segment length (seconds) |
| `post_trigger_duration` | float | `2.0` | Seconds after the trigger kept in the window |
| `psd_duration` | float | — | Off-source segment length for PSD estimation (seconds) |

### `type = "injection"` — synthetic signal in Gaussian noise

Injects a waveform into simulated Gaussian noise drawn from the detector PSD.

By default the PSD is the design-sensitivity ASD Jim ships for each detector; see [Default design-sensitivity ASD](data.md#default-design-sensitivity-asd).
To use your own, set `psd_files` or `asd_files`; see the note on PSD and ASD files below.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `detectors` | list[str] | — | Detector identifiers |
| `trigger_time` | float | — | GPS trigger time |
| `duration` | float | — | Segment length (seconds) |
| `sampling_frequency` | float | — | Sample rate in Hz (e.g. `2048.0`) |
| `injection_parameters` | dict[str, float] | — | Signal parameters to inject |
| `zero_noise` | bool | `false` | If `true`, inject into zero noise. |
| `noise_seed` | int | — | Seed for the injected noise. Required unless `zero_noise = true`. |
| `psd_files` | dict[str, path] | — | Map from detector name to PSD file. Mutually exclusive with `asd_files`. Omit both to use the built-in design-sensitivity ASD. |
| `asd_files` | dict[str, path] | — | Map from detector name to ASD file. Mutually exclusive with `psd_files`. |

Example:

```toml
[data]
type = "injection"
detectors = ["H1", "L1"]
trigger_time = 1126259462.4
duration = 4.0
sampling_frequency = 2048.0
noise_seed = 0

[data.injection_parameters]
M_c     = 28.3
q       = 0.85
s1_z    = 0.0
s2_z    = 0.0
iota    = 0.4
d_L     = 440.0
t_c     = 0.0
phase_c = 0.0
psi     = 0.0
ra      = 1.375
dec     = -1.21
```

### `type = "file"` — load from local files

Loads strain and PSD from local files.
Useful for offline or CI use.

Supported strain formats: `.npz`, `.gwf` / `.gwf.gz`, `.hdf5` / `.h5`, `.csv`.
PSD and ASD formats are described in the note on PSD and ASD files below.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `detectors` | list[str] | — | Detector identifiers |
| `trigger_time` | float | — | GPS trigger time |
| `strain_files` | dict[str, path] | — | Map from individual detector name to strain file (any supported format) |
| `psd_files` | dict[str, path] | — | Map from detector name to PSD file. Exactly one of `psd_files` and `asd_files` is required. |
| `asd_files` | dict[str, path] | — | Map from detector name to ASD file. Exactly one of `psd_files` and `asd_files` is required. |
| `strain_channels` | dict[str, str] | `{}` | Channel name per detector for GWF/HDF5 files (e.g. `"H1:GDS-CALIB_STRAIN"`). If omitted, common LIGO/Virgo preset channel names are tried for `.gwf` files. |

For `detectors = ["ET"]`, provide separate entries for `ET1`, `ET2` and `ET3` in `strain_files`, `strain_channels`, `psd_files` and `asd_files`.
`detectors = ["ET_2L"]` works the same way with `ET_Sar` and `ET_EMR`.

Example with `.npz` files (no channels required):

```toml
[data]
type = "file"
detectors = ["H1", "L1"]
trigger_time = 1126259462.4

[data.strain_files]
H1 = "h1_strain.npz"
L1 = "l1_strain.npz"

[data.psd_files]
H1 = "h1_psd.npz"
L1 = "l1_psd.npz"
```

Example with `.gwf` frame files and `.txt` ASD curves:

```toml
[data]
type = "file"
detectors = ["H1", "L1"]
trigger_time = 1126259462.4

[data.strain_files]
H1 = "H-H1_LOSC_4_V2-1126259446-32.gwf"
L1 = "L-L1_LOSC_4_V2-1126259446-32.gwf"

[data.strain_channels]
H1 = "H1:GWOSC-4KHZ_R1_STRAIN"
L1 = "L1:GWOSC-4KHZ_R1_STRAIN"

[data.asd_files]
H1 = "O3-H1_asd.txt"
L1 = "O3-L1_asd.txt"
```

!!! note "PSD and ASD files"
    `file` and `injection` runs read the PSD from the files named in one of two tables:

    | Table | Values | Formats |
    | --- | --- | --- |
    | `psd_files` | PSD, $\mathrm{Hz}^{-1}$ | `.npz`, `.txt`, `.dat`, `.csv` |
    | `asd_files` | ASD, $\mathrm{Hz}^{-1/2}$ | `.npz`, `.txt`, `.dat`, `.csv` |

    - Set at most one of the two tables.
    - Once a table is set it must name every detector in `detectors`; there is no per-detector fallback to the built-in default.
    - `ET` and `ET_2L` are named by their individual detectors: `ET1`, `ET2` and `ET3`, or `ET_Sar` and `ET_EMR`.
    - An `.npz` archive holds `values` and `frequencies` arrays; the table it is listed under decides whether `values` is read as a PSD or an ASD.
    - Text files have two columns: frequency in Hz, then the value.

!!! note "Next-generation detector response"
    `injection` and `file` runs with `ET`, `ET_2L` or `CE` in `detectors` can turn on two options for those detectors; see [Next-generation detectors](data.md#next-generation-detectors) for when each matters.
    The injected signal and the likelihood use the same response.

    | Field | Type | Default | Description |
    | --- | --- | --- | --- |
    | `earth_rotation` | bool | `false` | Follow the Earth's rotation while the signal is in the frequency range of the data. |
    | `finite_arm_length` | bool | `false` | Do not assume the arms are short compared to the gravitational wavelength. |

---

## `[waveform]`

Copy the exact model name from `jim-run --lightning-options` for the backend you chose.
Jim passes `f_ref` to the waveform constructor.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `approximant` | str | — | Waveform model name |
| `f_ref` | float | `20.0` | Reference frequency in Hz for spin conventions |

---

## `[prior]`

Each entry maps a parameter name to a prior specification.
The parameter name becomes the column name in the output samples.

```toml
[prior]
M_c = { type = "uniform", min = 10.0, max = 80.0 }
iota = { type = "sine" }
```

### Prior types

#### `uniform`

```toml
param = { type = "uniform", min = <float>, max = <float> }
```

Uniform distribution on [`min`, `max`].

#### `gaussian`

```toml
param = { type = "gaussian", loc = <float>, scale = <float> }
```

Normal distribution with mean `loc` and standard deviation `scale`.

#### `sine`

```toml
param = { type = "sine" }
```

Sine-weighted prior on $[0, \pi]$.
Standard choice for inclination `iota`.

#### `cosine`

```toml
param = { type = "cosine" }
```

Cosine-weighted prior on $[-\pi/2, \pi/2]$.
Standard choice for declination `dec`.

#### `power_law`

```toml
param = { type = "power_law", min = <float>, max = <float>, alpha = <float> }
```

Power-law $p(x) \propto x^\alpha$ on [`min`, `max`].
Use `alpha = 2` for a prior uniform in volume on luminosity distance.

#### `rayleigh`

```toml
param = { type = "rayleigh", scale = <float> }
```

Rayleigh distribution with scale parameter σ.

#### `uniform_sphere`

```toml
spin1 = { type = "uniform_sphere" }
```

Uniform distribution on the unit sphere.
Generates **three** output parameters: `{name}_mag`, `{name}_theta`, `{name}_phi`.
Use for 3-D spin vectors.

---

## `[sampling]`

Optional section that controls the coordinate system the sampler explores.
The CLI auto-infers transforms for all other cases and declares the angles that wrap around as [periodic](samplers.md#periodic-parameters) for every sampler whenever their prior covers one full period.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `detector_frame_time` | bool | `true` | Sample the arrival time at the first detector in `data.detectors` rather than the geocentric time. Set to `false` to sample the geocentric `t_c` directly. |
| `detector_frame_sky` | bool | `true` | Sample `azimuth`/`zenith` relative to the detector baseline (requires ≥ 2 detectors) rather than `ra`/`dec`. Set to `false` to sample `ra`/`dec` directly. |

---

## `[likelihood]`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `f_min` | float | — | Lower frequency cutoff in Hz |
| `f_max` | float | — | Upper frequency cutoff in Hz |
| `fixed_parameters` | dict[str, float] | `{}` | Parameters held fixed at these values and excluded from sampling |
| `phase_marginalization` | bool | `false` | Analytically marginalise over coalescence phase |
| `time_marginalization` | table | — | Optional — Numerically marginalise over coalescence time (see below) |
| `distance_marginalization` | table | — | Optional — Numerically marginalise over luminosity distance (see below) |
| `heterodyne` | table | — | Optional — Use the relative-binning likelihood (see below) |
| `multiband` | table | — | Optional — Use the multi-banded likelihood (see below) |
| `mode_binning` | table | — | Optional — Use the mode-by-mode binning of IMRPhenomXPHM (see below) |

The marginalisations can be combined, except time with distance, which would be too slow.
The likelihood with `heterodyne` supports phase and distance marginalisation, and the one with `multiband` supports none.
With `mode_binning`, only the phase can be marginalised, as an average over 2π.
A marginalised parameter must not appear in `[prior]` or `fixed_parameters`.

### `[likelihood.time_marginalization]`

```toml
[likelihood.time_marginalization]
tc_range = [-0.1, 0.1]  # seconds relative to trigger_time
```

### `[likelihood.distance_marginalization]`

```toml
[likelihood.distance_marginalization]
n_dist_points = 10000  # integration grid size
# ref_dist = 440.0     # optional: reference distance in Mpc; omit to auto-select

[likelihood.distance_marginalization.distance_prior]
d_L = { type = "power_law", min = 1.0, max = 2000.0, alpha = 2.0 }
```

### `[likelihood.heterodyne]`

Enables `HeterodynedTransientLikelihoodFD` (relative binning).

```toml
[likelihood.heterodyne]
# Binning: specify at most one of the two options below.
# epsilon = 0.5  # max phase change per bin in rad (default when neither is set)
# n_bins = 60    # fixed bin count (mutually exclusive with epsilon)

[likelihood.heterodyne.reference_parameters]
type = "optimizer"   # "optimizer" | "provided" | "injection"
popsize = 500
n_steps = 1000
# target = -1234.5    # optional log-likelihood value to stop the search early at
```

| `reference_parameters.type` | Description |
| --- | --- |
| `"optimizer"` | Find reference parameters via CMA-ES optimisation (default) |
| `"provided"` | Supply explicit likelihood-space values via a `values` dict |
| `"injection"` | Use `data.injection_parameters` as reference (injection runs only) |

### `[likelihood.multiband]`

Enables `MultibandedTransientLikelihoodFD` (geometric frequency banding).

All fields are optional; when omitted, defaults are chosen adaptively based on the data and prior.

### `[likelihood.mode_binning]`

Enables `ModeBinnedTransientLikelihoodFD`, relative binning for IMRPhenomXPHM that bins each co-precessing mode separately.

```toml
[likelihood.mode_binning]
compiled = true     # compiled CPU kernel; false uses the portable JAX code
# epsilon = 0.05    # largest change of the phase bound over a bin in rad (default)
# n_phases = 1024   # phases of the average with phase_marginalization (default)

[likelihood.mode_binning.reference_parameters]
type = "provided"   # "provided" | "injection"
values = { M_c = 28.0, eta = 0.234, s1_x = 0.4, s1_y = -0.2, s1_z = 0.3, s2_x = -0.1, s2_y = 0.2, s2_z = 0.1, d_L = 900.0, phase_c = 0.0, iota = 1.1, ra = 1.375, dec = -0.8, psi = 0.4, t_c = 0.0 }
```

- **Reference:** it must be close to the best fit, because the bins are accurate only near it. There is no search for it. `values` are in likelihood space, with `eta` and Cartesian spins.
- **Correction after the run:** each sample is evaluated again on every frequency, and the samples are drawn again by the ratio of the two likelihoods. `log_Z` and `ess` in `diagnostics.json` are corrected too. `binning_efficiency` is the share of the samples that the correction keeps. Below 0.4, Jim logs a warning. Do not use such a run: choose a reference closer to the best fit or a smaller `epsilon`. The correction cannot bring back a region that the bins suppressed.
- **Check after the run:** up to 256 of the corrected samples are compared with the portable code on every frequency. `checked_largest_difference` is the largest difference of the log likelihood. Above 0.5, Jim logs a warning.
- **Binaries without precession angles:** for about 0.2% of binaries with isotropic spins, the angles of IMRPhenomXPHM have no usable solution. Their likelihood is zero. LALSimulation finds the same binaries and changes to other angles.
- **Averaged phase:** `phase_marginalization = true` needs a prior that does not change when both in-plane spins turn by the same angle. Use the spin angles as in the profile, a `uniform_sphere` prior for each spin, or its magnitude and angles with a uniform `s1_phi` or `s2_phi` over 2π. Priors on `s1_x`, `s1_y`, `s2_x` or `s2_y` are refused. So are fixed values of them, unless both components of that spin are fixed to zero.
- **Not supported:** `heterodyne`, `multiband`, time and distance marginalisation, `earth_rotation` and `finite_arm_length`.

---

## `[sampler]`

The `type` field selects the sampler.
For Lightning, [choose a profile](#choose-a-lightning-backend) before configuring the sampler.

### Sampler comparison

| `type` | Algorithm | Evidence |
| --- | --- | --- |
| `flowmc` | Normalizing-flow MCMC | No |
| `blackjax-smc` | Sequential Monte Carlo | Yes |
| `blackjax-nss` | Nested slice sampling | Yes |
| `blackjax-swig` | Nested Slice within Gibbs with waveform caching | Yes |
| `blackjax-ns-aw` | Nested sampling (acceptance-walk) | Yes |
| `lightning` | Differential-evolution nested sampling with JAX or a staged native backend | Yes |

### `type = "lightning"`

The standard Jim configuration uses the following fields.
The [native profiles](#fast-aligned-analyses) have a separate pilot and final schedule.

| Field | Default | Description |
| --- | --- | --- |
| `backend` | `"jax"` | Evaluate the standard Jim likelihood |
| `n_live` | 512 | Number of live points |
| `n_delete` | 128 | Points replaced per iteration. Leave an even number of survivors, at least four |
| `steps` | 112 | Constrained proposals per replacement |
| `chunk_size` | Full batch | Limit simultaneous likelihood evaluations. Must divide both `n_live` and `n_delete` |
| `max_iter` | 1000 | Batch limit. Reaching it raises an error |
| `dlogz` | 0.1 | Stop when the estimated remaining change in log evidence is at most this value |

### `type = "flowmc"`

| Field | Default | Description |
| --- | --- | --- |
| `n_chains` | `1000` | Number of parallel chains |
| `n_local_steps` | `100` | Local MCMC steps per chain per global step |
| `n_global_steps` | `1000` | Global (normalizing-flow) steps per training loop |
| `n_training_loops` | `20` | Number of training loops |
| `n_production_loops` | `10` | Number of production (no-training) loops |
| `n_epochs` | `20` | Normalizing-flow training epochs per loop |
| `local_kernel` | `"MALA"` | Local kernel: `"MALA"`, `"HMC"`, or `"GRW"`, or a sub-table for kernel-specific settings (see below) |
| `n_NFproposal_batch_size` | `1000` | Flow proposal batch size |
| `global_thinning` | `1` | Keep every Nth global step in the production chain |
| `local_thinning` | `1` | Keep every Nth local step |
| `early_stopping` | `true` | Stop training when the loss plateaus |
| `parallel_tempering` | disabled | Set to `true` to enable with defaults, `false` (or omit) to disable, or a sub-table for custom settings (see below) |
| `checkpoint_dir` | `{output.dir}/` | Directory for `checkpoint.pkl`; set by the CLI automatically |
| `checkpoint_interval` | `600.0` | Seconds between checkpoint writes; `0` disables checkpointing |

Local-kernel sub-table:

```toml
[sampler.local_kernel]
kernel = "HMC"
step_size = 0.01
n_leapfrog_steps = 20
```

Parallel-tempering sub-table:

```toml
[sampler.parallel_tempering]
n_temperatures = 5
max_temperature = 10.0
n_tempered_steps = 5
```

### `type = "blackjax-smc"`

| Field | Default | Description |
| --- | --- | --- |
| `n_particles` | `5000` | Number of particles |
| `mcmc_kernel` | `"tpCN"` | Kernel that moves the particles: `"tpCN"` or `"GRW"`, or a sub-table for kernel-specific settings (see below) |
| `flow` | enabled | Normalizing-flow coordinates for the kernel: a sub-table for custom settings (see below), or `false` to disable |
| `target_ess_fraction` | `3.0` (`0.9` if `persistent_sampling = false`) | Optional — target effective sample size as a fraction of `n_particles`; use instead of `target_ess`, not both |
| `target_ess` | — | Optional — target absolute ESS count; use instead of `target_ess_fraction`, not both |
| `batch_size` | `0` | Particles per sequential batch when evaluating the posterior; `0` evaluates all at once |
| `persistent_sampling` | `true` | Reuse particles across temperatures |
| `temperature_ladder` | — | Optional — fixed list of temperatures from 0.0 to 1.0; omit to use adaptive tempering |
| `checkpoint_dir` | `{output.dir}/` | Directory for `checkpoint.pkl`; set by the CLI automatically |
| `checkpoint_interval` | `600.0` | Seconds between checkpoint writes; `0` disables checkpointing |

Kernel sub-table, t-pCN (the default):

```toml
[sampler.mcmc_kernel]
kernel = "tpCN"
n_patience_per_dim = 20       # stop after this many steps per dimension without improvement
n_max_per_dim = 100           # at most this many steps per dimension per temperature
target_acceptance_rate = 0.15
```

Kernel sub-table, Gaussian random walk:

```toml
[sampler.mcmc_kernel]
kernel = "GRW"
n_mcmc_steps_per_dim = 100    # steps per dimension per temperature
initial_cov_scale = 0.5       # first scale of the proposal covariance
target_acceptance_rate = 0.234
scale_adaptation_gain = 3.0
```

Flow sub-table:

```toml
[sampler.flow]
n_layers = 6
hidden_size = [64, 64]
n_bins = 8
n_epochs = 200                # training epochs per temperature
batch_size = 500
learning_rate = 1e-3
```

### `type = "blackjax-nss"`

| Field | Default | Description |
| --- | --- | --- |
| `n_live` | `1000` | Number of live points |
| `n_delete_frac` | `0.5` | Fraction of live points replaced per iteration |
| `num_inner_steps_per_dim` | `10` | Slice steps per dimension for the nested kernel |
| `termination_dlogz` | `0.1` | Stop when the remaining log-evidence contribution falls below this |
| `n_devices` | `1` | Number of local devices used to shard live points; `n_live` and `n_delete` must be divisible by it |
| `checkpoint_dir` | `{output.dir}/` | Directory for `checkpoint.pkl`; set by the CLI automatically |
| `checkpoint_interval` | `600.0` | Seconds between checkpoint writes; `0` disables checkpointing |

### `type = "blackjax-swig"`

| Field | Default | Description |
| --- | --- | --- |
| `blocks` | required | Ordered lists of sampling-space parameter names |
| `n_live` | `500` | Number of live points |
| `n_delete_frac` | `0.5` | Fraction of live points replaced per iteration |
| `num_inner_steps_per_dim` | `1` | Slice steps per dimension within each block |
| `num_gibbs_sweeps` | `2` | Complete block sweeps per replacement |
| `termination_dlogz` | `0.1` | Stop when the remaining evidence contribution falls below this |
| `n_devices` | `1` | Number of local devices used to shard live points; `n_live` and `n_delete` must be divisible by it |
| `checkpoint_dir` | `{output.dir}/` | Directory for `checkpoint.pkl`; set by the CLI automatically |
| `checkpoint_interval` | `600.0` | Seconds between checkpoint writes; `0` disables checkpointing |

### `type = "blackjax-ns-aw"`

Requires all sampling-space parameters to lie in $[0, 1]$.
The CLI enforces this automatically.

| Field | Default | Description |
| --- | --- | --- |
| `n_live` | `1000` | Number of live points |
| `n_delete_frac` | `0.5` | Fraction of live points replaced per iteration |
| `n_target` | `60` | Target number of accepted steps per replacement |
| `max_mcmc` | `5000` | Maximum MCMC steps per replacement attempt |
| `termination_dlogz` | `0.1` | Termination criterion on remaining log-evidence |
| `checkpoint_dir` | `{output.dir}/` | Directory for `checkpoint.pkl`; set by the CLI automatically |
| `checkpoint_interval` | `600.0` | Seconds between checkpoint writes; `0` disables checkpointing |

---

## `[output]`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `dir` | path | — | Directory to write all outputs into |
| `overwrite` | bool | `false` | Allow overwriting an existing output directory |
| `save_corner` | bool | `false` | Save a corner plot (`corner.png`); requires the `corner` package |
| `n_samples` | int | `0` | Number of posterior samples to save; `0` means save all |
| `corner_parameters` | list[str] | — | Optional — parameter names to include in the corner plot; default is all parameters |

### Output files

| File | Description |
| --- | --- |
| `samples.npz` | Posterior samples; one array key per parameter name, plus `log_likelihood` |
| `diagnostics.json` | Scalar diagnostics: log evidence (nested samplers), acceptance rates, etc. |
| `diagnostics.npz` | Array diagnostics: log-probability traces, chain arrays, etc. |
| `config.final.toml` | The fully-resolved config including all defaults; re-run with `jim-run config.final.toml` |
| `corner.png` | Corner plot (only when `save_corner = true`) |
