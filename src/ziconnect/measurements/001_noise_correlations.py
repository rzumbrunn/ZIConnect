import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import PyQt6
import numpy as np
import matplotlib.pyplot as plt



from ziconnect import ZICustomConnection




SERIAL = "dev13087"
HOST = "exp-pc-torus.ethz.ch"
PORT = 8004

if __name__ == "__main__":
    phase_values, relative_times, start_times = ZICustomConnection.get_phase_trace(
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
    # cross correlation between the two channels and extract correlation time

    phase_values = phase_values - np.mean(phase_values, axis=1, keepdims=True)




    c00 = np.correlate(phase_values[0], phase_values[0], mode='full')
    c01 = np.correlate(phase_values[0], phase_values[1], mode='full')
    c11 = np.correlate(phase_values[1], phase_values[1], mode='full')
    c02 = np.correlate(phase_values[0], phase_values[2], mode='full')
    c12 = np.correlate(phase_values[1], phase_values[2], mode='full')
    c22 = np.correlate(phase_values[2], phase_values[2], mode='full')

    dt = relative_times[0][1] - relative_times[0][0]
    cc_time = np.linspace(-len(phase_values[0]*dt), len(phase_values[0]*dt), len(c01))

    #extract correlation time from cross correlation
    correlation_time = np.argmax(c01) - len(phase_values[0]) + 1
    print(f"Correlation time between channel 2 and 3: {correlation_time} samples, which corresponds to {correlation_time/20000} seconds")

    # plot the autocorrelation and cross correlation with correlation time as a decay line



    fig, axs = plt.subplots(3,3, figsize=(10, 10))
    plt.subplots_adjust(hspace=0.3, wspace=0.3)
    axs[0,0].plot(cc_time, c00)
    axs[0,0].set_title("Autocorrelation Channel 2")
    axs[0,1].plot(cc_time, c01)
    axs[0,1].set_title("Cross-correlation Channel 2 and 3")
    axs[1,1].plot(cc_time, c11)
    axs[1,1].set_title("Autocorrelation Channel 3")
    axs[1,0].axis('off')
    axs[0,2].plot(cc_time, c02)
    axs[0,2].set_title("Cross-correlation Channel 2 and 5")
    axs[1,2].plot(cc_time, c12)
    axs[1,2].set_title("Cross-correlation Channel 3 and 5")
    axs[2,0].axis('off')
    axs[2,1].axis('off')
    axs[2,2].plot(cc_time, c22)
    axs[2,2].set_title("Autocorrelation Channel 5")
    for ax in axs.flat:
        ax.set_xlabel("Lag")
        ax.set_ylabel("Correlation")
        ax.axvline(x=correlation_time, color='r', linestyle='--', label='Correlation Time')
        ax.legend() 
    plt.show(block=False)


    ## ============== ALAN VARIANCE ANALYSIS ==============
    import allantools as at

    # calculate allan deviation for both channels
    adev_ch2 = at.oadev(phase_values[0], rate=200, data_type='freq', taus='octave')
    adev_ch3 = at.oadev(phase_values[1], rate=200, data_type='freq', taus='octave')
    adev_ch5 = at.oadev(phase_values[2], rate=200, data_type='freq', taus='octave')

    # plot allan deviation for both in the same plot
    plt.figure(figsize=(10, 5))
    plt.loglog(adev_ch2[0], adev_ch2[1], label='Channel 2')
    plt.loglog(adev_ch3[0], adev_ch3[1], label='Channel 3')
    plt.loglog(adev_ch5[0], adev_ch5[1], label='Channel 5')
    plt.xlabel('Tau (s)')
    plt.ylabel('Allan Deviation')
    plt.title('Allan Deviation for Channel 2, 3 and 5')
    plt.legend()
    plt.grid()

    plt.show()








