import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import xarray as xr
import zhinst.toolkit as tk

# use qt6 backend for matplotlib
matplotlib.use("QtAgg")

class LabOneConnectionError(ConnectionError):
    """Raised when the LabOne server cannot be reached on the requested port."""


def init_session(host: str="mfli-torus.ethz.ch", port: int=8004) -> tk.Session:
    """
    Initializes a session to the Zurich Instruments LabOne server.

    Parameters
    ----------
    host : str, optional
        The hostname of the Zurich Instruments LabOne server. Default is "mfli-torus.ethz.ch".

    Returns
    -------
    session : zhinst.toolkit.Session
        An instance of the Session class representing the connection to the LabOne server.
    """
    return tk.Session(host, port, allow_version_mismatch=True)

def round_to_nearest_order_of_two(value: float) -> float:
    if value <= 0:
        raise ValueError("Value must be positive.")
    order_of_two = 2 ** round(np.log2(value))
    return order_of_two

def get_phase_noise_direct_retry(
    session: tk.Session,
    serial: str,
    retries: int = 10,
    channel: int = 0,
    frequency_span: float = 20000,
    frequency_res: float = 10,
    no_samples: int = 10,
    plot: bool = True,
) -> xr.DataArray:
    """
    get_phase_noise_direct_retry Gets the phase noise from the PLL. If none data is returned, tries again until it works, or until backoff is reached

    Args:
        host (str): LabOne server host.
        port (int): LabOne server port.
        serial (str): Device serial number.
        channel (int, optional): Channel number. Defaults to 0.
        frequency_span (float, optional): Frequency span. Defaults to 20000.
        frequency_res (float, optional): Frequency resolution. Defaults to 10.
        plot (bool, optional): Whether to plot the results. Defaults to True.
    """
    for attempt in range(retries):
        try:
            phase_noise = get_phase_noise_direct(
                session=session,
                serial=serial,
                channel=channel,
                frequency_span=frequency_span,
                frequency_res=frequency_res,
                no_samples=no_samples,
                plot=plot, 
            )
            if not np.isfinite(phase_noise.to_numpy()).all():
                raise ValueError("Received non-finite values in phase noise data.")
            return phase_noise

        except ValueError as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                print("Retrying...")
            else:
                print("All attempts failed.")
                raise


def get_phase_noise_direct(
    session: tk.Session,
    serial: str,
    channel: int = 0,
    frequency_span: float = 20000,
    frequency_res: float = 50,
    no_samples: int = 10,
    plot: bool = True,
    reference_data_path: str | Path | None = None,
) -> xr.DataArray:
    """
    get_phase_noise_direct _summary_

    Args:
        host (str): _description_
        port (int): _description_
        serial (str): _description_
        channel (int, optional): _description_. Defaults to 0.
        frequency_span (float, optional): The frequency span of the spectrum. The usable bandwidth will be half of that to make sure we don't have aliasing. Defaults to 20000.
        frequency_res (float, optional): _description_. Defaults to 50.
        no_samples (int, optional): _description_. Defaults to 10.
        plot (bool, optional): _description_. Defaults to True.
        reference_data_path (str | Path | None, optional): _description_. Defaults to None.

    Returns:
        xarray.DataArray: Mean phase-noise spectrum indexed by frequency.
    """
    # session = init_session(host, port)
    daq_module = session.modules.daq
    daq_module.grid.mode(4) # 0 off, 1 nearest, 2, linear, 3 exact, 4 magic????
    daq_module.type(0)
    daq_module.preview(1)
    daq_module.grid.rows(1)
    daq_module.grid.repetitions(10)
    daq_module.grid.rowrepetition(1)
    daq_module.grid.waterfall(1)
    daq_module.grid.overwrite(1)
    daq_module.device(serial)
    daq_module.historylength(1)
    daq_module.delay(0)
    daq_module.spectrum.enable(1)

    sample_points = round_to_nearest_order_of_two(2 * frequency_span / frequency_res)
    adjusted_frequency_span = sample_points * frequency_res / 2
    rate = 2 * adjusted_frequency_span * np.pi *2

    filter_margin_factor =4 # how much tighter should the filter be compared to the bandwidth of daq
    session.devices[serial].demods[channel].timeconstant(1.0 / (2*np.pi *2*adjusted_frequency_span/filter_margin_factor)) # adjust filter time constant to match the aquisition bandwidth f_3db = (1/(2*pi * tau))
    daq_module.spectrum.frequencyspan(2*adjusted_frequency_span)
    # session.devices[serial].demods[channel].rate(rate)
    print(f"requested rate: {rate}")



    daq_module.grid.cols(sample_points)
    daq_module.endless(0)

    subscriptions = [
        f'/{serial}/demods/{channel}/sample.Theta.fft.abs.pwr.avg'
        # f'/{serial}/demods/{channel}/sample.xiy.fft.abs.pwr.avg'
        # f'/{serial}/demods/{channel}/sample.X.fft.abs.avg'
        # f'/{serial}/demods/{channel}/sample.Theta.fft.abs.avg'
    ] 
    for sub in subscriptions:
        daq_module.subscribe(sub)
    
    daq_module.execute()
    result = 0
    while daq_module.progress() < 1.0 and not daq_module.finished():
        time.sleep(1)
        result = daq_module.read()
        print(f"Progress {float(daq_module.progress()) * 100:.2f} %\r")
    daq_module.finish()
    daq_module.unsubscribe('*')
    print("Data acquisition finished.")


    sub_results = {}
    for sub in subscriptions:
    
        try:  
            # VHFLI also has triggered data so we first need to remove it for now
            if "/triggered" in sub:
                continue
            sub_results[sub] = result[sub.lower()]
        except KeyError:
            print(f"Failed to retrieve data for subscription: {sub}")

    # print(sub_results)
    for sub, data in sub_results.items():
        for i, d in enumerate(data): # for every datapoint (row)

            #TODO: only works on sample.theta.fft.abs.pwr.avg

            headers = d.header

            bandwidth = headers['bandwidth']
            normalized_equivalent_noise_bandwidth = headers['nenbw']   
            print(f"Bandwidth: {bandwidth[0]} Hz, Normalized Equivalent Noise Bandwidth: {normalized_equivalent_noise_bandwidth[0]} Hz")
            center_frequency = headers['center'] # pre demodulation
            freq_delta = headers['gridcoldelta'][0] # frequency resolution

            freq_num = headers['gridcols'][0] # number of bins


            frequencies = np.asarray(d.frequency)
            spectra = np.asarray(d.value).T
            values = xr.DataArray(
                spectra,
                dims=("frequency", "average"),
                coords={
                    "frequency": frequencies,
                    "average": np.arange(spectra.shape[1]),
                },
                name="phase_noise_spectrum",
            )
            values = values *2 # both sided spectrum? (TODO: check if this is correct)
            values = values * (180 / np.pi) ** 2 # convert to deg^2, as in LabOne
            values = values/ (normalized_equivalent_noise_bandwidth[0] * freq_delta)  # convert to deg^2/Hz, as in LabOne
            values.attrs["units"] = "deg^2/Hz"
            values.coords["frequency"].attrs["units"] = "Hz"
            mean_values = values.mean(dim="average")
            mean_values.attrs.update(
                units="deg^2/Hz",
                long_name="Mean phase-noise power spectral density",
            )
            freq_range = [
                frequencies[0],    
                frequencies[-1],
            ]
            freq_delta = frequencies[1] - frequencies[0]

            ref_data = np.loadtxt('data/tmp/dev13087_demods_2_sample_theta_fft_abs_pwr_avg_00001.csv', delimiter=";", skiprows=1)
            # ref_freqs = ref_data[:, 1]
            ref_values = ref_data[:, 2] * (180 / np.pi) ** 2
            ref_values = ref_values / (normalized_equivalent_noise_bandwidth[0] * freq_delta)
            ref_freqs = np.linspace(freq_range[0], freq_range[1], len(ref_values))
            reference = xr.DataArray(
                ref_values,
                dims=("frequency",),
                coords={"frequency": ref_freqs},
                name="reference_phase_noise",
                attrs={"units": "deg^2/Hz"},
            )
            ref_values = reference.interp(
                frequency=values["frequency"],
                kwargs={"fill_value": "extrapolate"},
            )
            ref_values.coords["frequency"].attrs["units"] = "Hz"
            # Resample the real data to match the reference frequencies
            # interp_func = interp1d(frequencies, values, kind='linear', fill_value="extrapolate")
            # values = interp_func(ref_freqs)  # Interpolate reference values to match the acquired frequencies
            # frequencies = ref_freqs  # Update frequencies to match the reference frequencies

            # print average ratio
            print(
                "Average ratio of measured to reference: "
                f"{(mean_values.isel(frequency=slice(100, None)) / ref_values.isel(frequency=slice(100, None))).mean().item()}"
            )


            print("SET")
            print(f"frequency span: {adjusted_frequency_span} Hz, frequency res: {frequency_res} Hz") 
            print("ACTUAL")
            print(f"frequency span: {freq_range[1] - freq_range[0]} Hz, frequency res: {freq_delta} Hz - Bins {freq_num}") 
            if plot:
                plt.figure(figsize=(10, 5))
                plt.plot(frequencies, values.to_numpy(), alpha=0.4)
                plt.plot(frequencies, mean_values.to_numpy(), color='black', linewidth=2, label='Mean')
                plt.plot(frequencies, ref_values.to_numpy(), color='red', linewidth=2, label='Reference')
                #plt.plot(frequencies, np.nan_to_num(mean_values/ref_values), color='black', linewidth=2, label='Measured')
                plt.title(rf"Subscription: {sub} - Data Point {i}: Frequency Resolution: {freq_delta:.2f} Hz - BW: {bandwidth[0]:.2f} Hz ")
                plt.xlabel("Frequency (Hz)")
                plt.ylabel("Value")
                plt.yscale("log")
                plt.xscale("log")
                plt.grid()  

    if plot:
        plt.show() 
    # return sub_results  
    return mean_values.rename("phase_noise")

def get_phase_trace(
    host: str,
    port: int,
    serial: str,
    channels: list[int] | tuple[int, ...] = (0,),
    sampling_rate: float = 20000,
    no_samples: int = 10,
    plot: bool = True,
    verbose: bool = False,
) -> xr.Dataset:
    """
    Acquire a phase trace from a demodulator channel.

    Args:
        host: LabOne server host.
        port: LabOne server port.
        serial: Device serial number.
        channels: Demodulator channels to acquire data from. Note that the channels here are 0-indexed, as opposed to the web-ui. Defaults to [0]. 
        sampling_rate: Requested demodulator output rate in samples per second.
        no_samples: Number of phase samples to acquire.
        plot: Whether to plot the acquired phase trace. Defaults to True.
        verbose: Whether to print verbose output. Defaults to False.

    Returns:
        Dataset containing phase(channel, sample), relative_time(channel, sample),
        and start_time(channel), with channel and sample coordinates.

    Raises:
        ValueError: If the sampling rate, sample count, or channel is invalid.
        TimeoutError: If the requested number of samples is not received in time.
    """
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be a positive finite number.")
    if isinstance(no_samples, bool) or not isinstance(no_samples, (int, np.integer)) or no_samples <= 0:
        raise ValueError("no_samples must be a positive integer.")
    if not isinstance(channels, (list, tuple)):
        raise ValueError("channels must be a list or tuple of integers.")
    if not channels:
        raise ValueError("channels must contain at least one demodulator channel.")
    if not all(isinstance(c, (int, np.integer)) and c >= 0 for c in channels):
        raise ValueError("All channels must be non-negative integers.")
    if len(set(channels)) != len(channels):
        raise ValueError("channels must not contain duplicates.")

    session = init_session(host, port)
    device = session.devices[serial]

    demodulators = [device.demods[c] for c in channels]
    for demodulator in demodulators:
        demodulator.rate(sampling_rate)
    actual_sampling_rate = float(demodulators[0].rate())
    if not np.isfinite(actual_sampling_rate) or actual_sampling_rate <= 0:
        raise RuntimeError(f"Device returned an invalid demodulator rate: {actual_sampling_rate}.")

    session.sync()
    clockbase = float(session.daq_server.getDouble(f"/{serial}/clockbase"))
    if not np.isfinite(clockbase) or clockbase <= 0:
        raise RuntimeError(f"Device returned an invalid clockbase: {clockbase}.")

    daq_module = session.modules.daq
    subscriptions = [f"/{serial}/demods/{c}/sample.Theta" for c in channels]
    daq_module.grid.mode(4)
    daq_module.type(0)
    daq_module.preview(1)
    daq_module.grid.rows(1)
    daq_module.grid.repetitions(1)
    daq_module.grid.rowrepetition(1)
    daq_module.grid.waterfall(1)
    daq_module.grid.overwrite(1)
    daq_module.device(serial)
    daq_module.historylength(1)
    daq_module.delay(0)
    daq_module.spectrum.enable(0)
    daq_module.grid.cols(no_samples)
    daq_module.endless(0)

    acquisition_duration = no_samples / actual_sampling_rate
    deadline = time.monotonic() + max(5.0, 5 * acquisition_duration + 2.0)

    for sub in subscriptions:
        daq_module.subscribe(sub)

    if verbose:
        sys_start_time = time.time()
        print(f"Acquiring {no_samples} at a rate of {actual_sampling_rate:.2f} samples/s : Estimated duration: {acquisition_duration:.2f} s")


    try:
        daq_module.execute()
        result = {}
        while daq_module.progress() < 1.0 and not daq_module.finished():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out acquiring phase data from {serial} demodulator channels {channels}."
                )
            result = daq_module.read(clk_rate=clockbase)
            time.sleep(0.05)
        result = daq_module.read(clk_rate=clockbase)
    finally:
        daq_module.finish()
        daq_module.unsubscribe("*")

    if verbose:
        print(f"Acquired {no_samples} samples from {serial} demodulator channels {channels}, took {time.time() - sys_start_time:.2f} s.")

    phases = []
    relative_times = []
    start_times = []
    for sub in subscriptions:
        bursts = result.get(sub.lower(), [])
        if not bursts:
            raise RuntimeError(f"No phase data received from {sub}.")
        if len(bursts) != 1:
            raise RuntimeError(f"Expected one phase trace from {sub}, received {len(bursts)}.")
        
        bursts = result.get(sub.lower(), [])
        phase = np.asarray(bursts[0].value, dtype=float).reshape(-1)
        relative_time = np.asarray(bursts[0].time, dtype=float).reshape(-1).copy()
        if phase.size < no_samples or relative_time.size < no_samples:
            raise RuntimeError(
                f"Received {phase.size} phase samples and {relative_time.size} timestamps "
                f"from {sub}; expected {no_samples}."
            )
        phase = phase[:no_samples]
        relative_time = relative_time[:no_samples]
        start_times.append(float(relative_time[0]))
        relative_time -= relative_time[0]
        phases.append(phase)
        relative_times.append(relative_time)

    sample_coordinate = np.arange(no_samples)
    phase_values = np.unwrap(np.asarray(phases), axis=1)
    phase_data = xr.DataArray(
        phase_values,
        dims=("channel", "sample"),
        coords={"channel": channels, "sample": sample_coordinate},
        name="phase",
        attrs={"units": "rad"},
    )
    relative_time_data = xr.DataArray(
        np.asarray(relative_times),
        dims=("channel", "sample"),
        coords={"channel": channels, "sample": sample_coordinate},
        name="relative_time",
        attrs={"units": "s"},
    )
    trace = xr.Dataset(
        {
            "phase": phase_data,
            "relative_time": relative_time_data,
            "start_time": (
                "channel",
                np.asarray(start_times),
                {"units": "s"},
            ),
        },
        attrs={"sampling_rate": actual_sampling_rate, "sampling_rate_units": "Hz"},
    )

    if plot:
        fig, axs = plt.subplots(len(channels), 1, figsize=(10, 5 * len(channels)), sharex=True)

        std_dev = float(trace["phase"].std("sample").max())
        y_lims = [
            (
                float(trace["phase"].sel(channel=channel).mean()) - 3 * std_dev,
                float(trace["phase"].sel(channel=channel).mean()) + 3 * std_dev,
            )
            for channel in channels
        ]
        
        if len(channels) == 1:
            axs = [axs]
        first_start_time = start_times[0]
        for ax, channel, start_time, y_lim in zip(axs, channels, start_times, y_lims):
            channel_trace = trace.sel(channel=channel)
            aligned_time = (
                channel_trace["relative_time"] + start_time - first_start_time
            )
            ax.plot(
                aligned_time.to_numpy(),
                channel_trace["phase"].to_numpy(),
                marker="o",
                linestyle="-",
                markersize=3,
            )
            ax.set_title(f"Phase Trace from {serial} Demodulator Channel {channel}")
            ax.set_xlabel("Time (s)")
            ax.set_ylim(*y_lim)
            ax.set_ylabel("Phase (rad)")
            ax.grid()

        plt.tight_layout()
        plt.show(block=False)

    return trace