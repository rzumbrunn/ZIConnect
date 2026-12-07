import time
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import xarray as xr
import allantools as at
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ziconnect.contiunuous_power_acquisition import open_acquisition_dataset


def _select_waveform_before(data: xr.Dataset, end_time: float) -> xr.DataArray:
    return data["wave"].where(data["time"] < end_time, drop=True)



def main():
    runs = [
        # {
        #     "run_dir": "data/power_remote/dev3917_20261123_111737",
        #     "title": "Noise baseline",
        #     "downsample_factor": 100,
        # },
        {
            "run_dir": "data/power_remote/dev3917_20261123_174831",
            "title": "Polarisation noise",
            "downsample_factor": 100,
        },
        {
            "run_dir": "data/power_remote/dev3917_20261124_164727",
            "title": "Zero measurement (no power)",
            "downsample_factor": 100,
        },
        {
            "run_dir": "data/power_remote/dev3917_20261125_171536",
            "title": "Noise baseline (normalized)",
            "downsample_factor": 100,
        }
    ]

    fig = make_subplots(rows=1, cols=3, subplot_titles=("Power Acquisition", "FFT of Power Acquisition", "Allan Variance"))
    for i, run in enumerate(runs):
        run_dir = run["run_dir"]
        title = run["title"]
        downsample_factor = run["downsample_factor"]


        netcdf_path = Path(run_dir) / "downsampled_100.nc"
        data_path = (
            netcdf_path
            if netcdf_path.exists()
            else Path(run_dir) / "downsampled_100.npz"
        )
        data = open_acquisition_dataset(data_path)

        data = data.sortby("time")
        start_time = int(data.attrs["timestamp_host"])

        tend = 10000  # seconds
        wave = _select_waveform_before(data, tend)
        times = wave["time"].to_numpy()


        print(f"Loaded waveform data from {data_path}", f"Waveform length: {wave.sizes['sample']}")

        ds_factor = 1
        plot_ds_factor = 100

        wave_ds = wave.isel(sample=slice(None, None, ds_factor))
        t_ds = times[::ds_factor] - times[0]

        currcol = 1

        fig.add_trace(go.Scatter(x=t_ds[::plot_ds_factor], y=wave_ds.to_numpy()[::plot_ds_factor], opacity=0.7, mode="lines", name=f"Waveform {title}"), row=1, col=currcol); currcol += 1
        # add start and end host time in datetime format (rotated 90 degrees) as annotation
        fig.add_annotation(x=t_ds[0] + (t_ds[-1] - t_ds[0]) * 0.1* i, y=0, xref="x", yref="y", text=fr"Start run {title}: {time.ctime(start_time)}", showarrow=True, arrowhead=1, ax=0, ay=-40, row=1, col=currcol-1, textangle=-90)
        fig.add_annotation(x=t_ds[-1] + (t_ds[-1] - t_ds[0]) * 0.1* i, y=0, xref="x", yref="y", text=fr"End run {title}: {time.ctime(start_time+ t_ds[-1])}", showarrow=True, arrowhead=1, ax=0, ay=-40, row=1, col=currcol-1, textangle=-90)

        # #standard fft
        resampled_wave = np.interp(
            np.linspace(t_ds[0], t_ds[-1], wave_ds.size),
            t_ds,
            wave_ds.to_numpy(),
        )
        resampled_t = np.linspace(t_ds[0], t_ds[-1], wave_ds.size)

        # freqs = np.fft.fftshift(np.fft.fftfreq(len(wave_ds), d=(t_ds[1] - t_ds[0])))
        # fft_data = np.fft.fftshift(np.fft.fft(wave_ds))
        freqs = np.fft.fftshift(np.fft.fftfreq(len(resampled_wave), d=(resampled_t[1] - resampled_t[0])))
        fft_data = 1/len(resampled_wave) *   np.fft.fftshift(np.fft.fft(resampled_wave))
        fft_spectrum = xr.DataArray(
            np.abs(fft_data),
            dims=("frequency",),
            coords={"frequency": freqs},
            name="fft_magnitude",
        )
        fft_spectrum.coords["frequency"].attrs["units"] = "Hz"

        # downsampled for plotting
        ds_factor_fft = 10
        
      
        fig.add_trace(go.Scatter(x=fft_spectrum["frequency"].to_numpy()[::ds_factor_fft], y=fft_spectrum.to_numpy()[::ds_factor_fft], opacity=0.7, mode="lines", name=f"FFT Magnitude {title}"), row=1, col=currcol); currcol += 1

        # alan variance
        # taus = np.logspace(-2, 6, num=20)  # Tau values from 1 ms to 1000 s
        adev = at.oadev(wave_ds.to_numpy(), rate=1/(t_ds[1]-t_ds[0]), data_type='freq', taus='octave')  # Calculate Allan deviation
        allan_deviation = xr.DataArray(
            adev[1],
            dims=("tau",),
            coords={"tau": adev[0]},
            name="allan_deviation",
        )
        allan_deviation.coords["tau"].attrs["units"] = "s"
        fig.add_trace(go.Scatter(x=allan_deviation["tau"].to_numpy(), y=allan_deviation.to_numpy(), opacity=0.7, mode="lines", name=f" Allan Variance {title}"), row=1, col=currcol); currcol += 1





    fig.update_layout(title_text="Power Acquisition Analysis")
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Normalized amplitude", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", type="log", row=1, col=2)
    fig.update_yaxes(title_text="FFT magnitude", type="log", row=1, col=2)
    fig.update_xaxes(title_text="Tau (s)", type="log", row=1, col=3)
    fig.update_yaxes(title_text="Allan Deviation", type="log", row=1, col=3)
    fig.show()

        
        # nufft
        # A = NUFFT()
        # om = np.random.randn(2 * len(wave_ds), 2) * np.pi  # Random frequency locations for NUFFT
        # Nd = (len(wave_ds),)
        # Kd = (2 * len(wave_ds),)
        # Jd = (6,)
        # A.plan(om, Nd, Kd, Jd)
        # y = A.forward(wave_ds)
        # freqs = np.fft.fftshift(np.fft.fftfreq(len(wave_ds), d=(t_ds[1] - t_ds[0])))

        # fig2 = go.Figure()
        # fig2.add_trace(go.Scatter(x=freqs, y=np.abs(np.fft.fftshift(y)), mode="lines", name="NUFFT Magnitude"))
        # fig2.update_layout(title="NUFFT of Power Acquisition", xaxis_title="Frequency (Hz)", yaxis_title="Magnitude")
        # fig2.update_xaxes(type="log")
        # fig2.update_yaxes(type="log")
        # fig2.show()





if __name__ == "__main__":
    main()