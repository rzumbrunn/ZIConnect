import numpy as np
import xarray as xr

from ziconnect.analyze_power_acquisition import _select_waveform_before
from ziconnect.contiunuous_power_acquisition import (
    collect_downsampled,
    downsample,
    open_acquisition_dataset,
)


def test_time_filter_does_not_broadcast_across_record_metadata():
    dataset = xr.Dataset(
        {
            "wave": ("sample", [1.0, 2.0, 3.0, 4.0]),
            "host_timestamps": ("record", [100.0, 200.0]),
        },
        coords={
            "sample": np.arange(4),
            "time": ("sample", [0.0, 1.0, 2.0, 3.0]),
            "record": np.arange(2),
        },
    )

    selected = _select_waveform_before(dataset, end_time=2.0)

    assert selected.dims == ("sample",)
    np.testing.assert_array_equal(selected, [1.0, 2.0])
    np.testing.assert_array_equal(selected["time"], [0.0, 1.0])


def _write_legacy_sample(path, wave, timestamp_host):
    np.savez(
        path,
        wave=np.asarray(wave, dtype=np.float64),
        index=0,
        fs=8.0,
        dt=0.125,
        n_points=len(wave),
        freq_res=1.0,
        timestamp_device=123456789012345,
        timestamp_host=timestamp_host,
    )


def test_downsample_and_collect_legacy_samples_as_netcdf(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_legacy_sample(run_dir / "sample_00000.npz", np.arange(8), 100.0)
    _write_legacy_sample(run_dir / "sample_00001.npz", np.arange(10, 18), 100.5)

    downsample(run_dir, factor=2)
    collected_path = run_dir / "downsampled_2.nc"
    collect_downsampled(run_dir, factor=2)

    collected = open_acquisition_dataset(collected_path)
    assert collected["wave"].dims == ("sample",)
    np.testing.assert_array_equal(collected["wave"], [0, 2, 4, 6, 10, 12, 14, 16])
    np.testing.assert_allclose(
        collected["time"], [0, 0.25, 0.5, 0.75, 0.5, 0.75, 1.0, 1.25]
    )
    np.testing.assert_array_equal(
        collected["record_index"], [0, 0, 0, 0, 1, 1, 1, 1]
    )
    np.testing.assert_allclose(collected["host_timestamps"], [100.0, 100.5])
    assert collected.attrs["fs"] == 4.0
    assert collected.attrs["dt"] == 0.25
    assert collected.attrs["timestamp_device"] == 123456789012345


def test_open_acquisition_dataset_adapts_legacy_collection_npz(tmp_path):
    path = tmp_path / "downsampled_100.npz"
    np.savez(
        path,
        wave=np.array([1.0, 2.0, 3.0]),
        times=np.array([0.0, 0.1, 0.2]),
        host_timestamps=np.array([100.0]),
        fs=10.0,
        dt=0.1,
        timestamp_host=100.0,
    )

    dataset = open_acquisition_dataset(path)

    assert dataset["wave"].dims == ("sample",)
    np.testing.assert_array_equal(dataset["time"], [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(dataset["host_timestamps"], [100.0])
