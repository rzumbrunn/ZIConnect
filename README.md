# Getting started

## Optuna
```
optuna-dashboard sqlite:///optuna_study.db --artifact-dir ./data/artifacts
```

## Labeled measurement data

Measurement APIs return xarray objects so array dimensions and physical axes stay
associated with the data:

- `get_phase_trace(...)` returns a `Dataset` with `phase(channel, sample)`,
  `relative_time(channel, sample)`, and `start_time(channel)`.
- `get_phase_noise_direct(...)` and its retry wrapper return a phase-noise
  `DataArray` indexed by `frequency`.
- `load_samples(...)` returns a list of waveform `DataArray` objects.

New continuous-power samples and collected/downsampled acquisitions are written
as NetCDF (`.nc`) datasets; PLL optimization phase-noise comparisons are saved
as NetCDF as well. Existing sample and collection `.npz` files remain readable.
Waveforms use a `sample` dimension with a `time` coordinate in seconds;
collected data also retains record indices and host timestamps.