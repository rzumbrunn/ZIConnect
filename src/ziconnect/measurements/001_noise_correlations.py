import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import PyQt6



from ziconnect import ZICustomConnection




SERIAL = "dev13087"
HOST = "exp-pc-torus.ethz.ch"
PORT = 8004

if __name__ == "__main__":
    phase_values, relative_times = ZICustomConnection.get_phase_trace(
        host=HOST,
        port=PORT,
        serial=SERIAL,
        channels=[2,3],
        sampling_rate=20000,
        no_samples=1000,
        plot=True,
    )



