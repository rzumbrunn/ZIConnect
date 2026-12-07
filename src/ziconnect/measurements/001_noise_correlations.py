import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import PyQt6
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr


from ziconnect import ZICustomConnection




SERIAL = "dev13087"
HOST = "exp-pc-torus.ethz.ch"
PORT = 8004

if __name__ == "__main__":


    trace = ZICustomConnection.get_phase_trace(
        host=HOST,
        port=PORT,
        serial=SERIAL,
        channels=[2,3,5], # path 1, 2, and common (160 MHz) on path 2
        sampling_rate=200,
        no_samples=10000,
        plot=True,
        verbose=True
    )


    # ============== CROSS CORRELATION ANALYSIS ==============
    phase_values = trace["phase"] - trace["phase"].mean("sample")
    channels = [int(channel) for channel in phase_values["channel"].to_numpy()]
    dt = float(
        trace["relative_time"]
        .sel(channel=channels[0])
        .diff("sample")
        .median()
    )
    sample_count = phase_values.sizes["sample"]
    lags = np.arange(-sample_count + 1, sample_count)
    correlations = {}
    for left_index, left_channel in enumerate(channels):
        for right_channel in channels[left_index:]:
            left = phase_values.sel(channel=left_channel).to_numpy()
            right = phase_values.sel(channel=right_channel).to_numpy()
            correlations[f"channel_{left_channel}_{right_channel}"] = (
                "lag",
                np.correlate(left, right, mode="full"),
            )
    correlations = xr.Dataset(
        correlations,
        coords={"lag": lags, "lag_time": ("lag", lags * dt)},
    )
    correlations["lag"].attrs["units"] = "samples"
    correlations["lag_time"].attrs["units"] = "s"
    for variable in correlations.data_vars:
        correlations[variable].attrs["units"] = "rad^2"

    correlation_time = int(
        correlations[f"channel_{channels[0]}_{channels[1]}"].idxmax("lag").item()
    )
    print(
        f"Correlation lag between channels {channels[0]} and {channels[1]}: "
        f"{correlation_time} samples ({correlation_time * dt:.6g} s)"
    )

    fig, axs = plt.subplots(3, 3, figsize=(10, 10))
    plt.subplots_adjust(hspace=0.3, wspace=0.3)
    plot_pairs = {
        (0, 0): (channels[0], channels[0]),
        (0, 1): (channels[0], channels[1]),
        (1, 1): (channels[1], channels[1]),
        (0, 2): (channels[0], channels[2]),
        (1, 2): (channels[1], channels[2]),
        (2, 2): (channels[2], channels[2]),
    }
    for position, (left_channel, right_channel) in plot_pairs.items():
        correlation = correlations[f"channel_{left_channel}_{right_channel}"]
        axs[position].plot(
            correlations["lag_time"].to_numpy(),
            correlation.to_numpy(),
        )
        relation = "Autocorrelation" if left_channel == right_channel else "Cross-correlation"
        axs[position].set_title(f"{relation} Channels {left_channel} and {right_channel}")
    for ax in axs.flat:
        ax.set_xlabel("Lag (s)")
        ax.set_ylabel("Correlation")
        ax.axvline(x=correlation_time * dt, color="r", linestyle="--", label="Correlation lag")
        ax.legend()
    for position in ((1, 0), (2, 0), (2, 1)):
        axs[position].axis("off")
    plt.show(block=False)

    ## ============== ALAN VARIANCE ANALYSIS ==============
    import allantools as at

    allan_results = {}
    for channel in channels:
        tau, deviation, *_ = at.oadev(
            phase_values.sel(channel=channel).to_numpy(),
            rate=1 / dt,
            data_type="freq",
            taus="octave",
        )
        allan_results[f"channel_{channel}"] = xr.DataArray(
            deviation,
            dims=("tau",),
            coords={"tau": tau},
            name=f"allan_deviation_channel_{channel}",
        )
    allan_data = xr.Dataset(allan_results)
    allan_data["tau"].attrs["units"] = "s"
    plt.figure(figsize=(10, 5))
    for channel in channels:
        curve = allan_data[f"channel_{channel}"]
        plt.loglog(
            curve["tau"].to_numpy(),
            curve.to_numpy(),
            label=f"Channel {channel}",
        )
    plt.xlabel("Tau (s)")
    plt.ylabel("Allan Deviation")
    plt.title("Allan Deviation by Channel")
    plt.legend()
    plt.grid()

    plt.show()








