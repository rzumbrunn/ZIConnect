from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from ziconnect import ZICustomConnection


class FakeSetting:
    def __init__(self):
        self.value = None

    def __call__(self, value=None):
        if value is not None:
            self.value = value
        return self.value


class FakeDemodulator:
    def __init__(self):
        self.sampling_rate = None

    def rate(self, value=None):
        if value is not None:
            self.sampling_rate = value
        return self.sampling_rate


class FakeDaqModule:
    def __init__(self, result):
        self.grid = SimpleNamespace(
            mode=FakeSetting(),
            rows=FakeSetting(),
            repetitions=FakeSetting(),
            rowrepetition=FakeSetting(),
            waterfall=FakeSetting(),
            overwrite=FakeSetting(),
            cols=FakeSetting(),
        )
        self.spectrum = SimpleNamespace(enable=FakeSetting())
        for setting in ("type", "preview", "device", "historylength", "delay", "endless"):
            setattr(self, setting, FakeSetting())
        self.result = result
        self.subscribed_path = None
        self.unsubscribed = False
        self.finished_called = False
        self.read_clockbase = None

    def subscribe(self, path):
        self.subscribed_path = path

    def execute(self):
        pass

    def progress(self):
        return 1.0

    def finished(self):
        return True

    def read(self, *, clk_rate):
        self.read_clockbase = clk_rate
        return self.result

    def finish(self):
        self.finished_called = True

    def unsubscribe(self, path):
        self.unsubscribed = path == "*"


class FakeSession:
    def __init__(self, result):
        self.demodulators = [FakeDemodulator(), FakeDemodulator()]
        self.devices = {
            "dev1234": SimpleNamespace(demods=self.demodulators)
        }
        self.daq_module = FakeDaqModule(result)
        self.modules = SimpleNamespace(daq=self.daq_module)
        self.daq_server = SimpleNamespace(getDouble=lambda path: 1_000_000)
        self.synced = False

    def sync(self):
        self.synced = True


def test_get_phase_trace_returns_labeled_phase_and_time(monkeypatch):
    subscription = "/dev1234/demods/1/sample.Theta"
    session = FakeSession(
        {
            subscription.lower(): [
                SimpleNamespace(
                    value=np.array([[0.1, 0.2, 0.3, 0.4]]),
                    time=np.array([1.0, 1.001, 1.002, 1.003]),
                )
            ]
        }
    )
    monkeypatch.setattr(ZICustomConnection, "init_session", lambda host, port: session)

    trace = ZICustomConnection.get_phase_trace(
        "localhost",
        8004,
        "dev1234",
        channels=[1],
        sampling_rate=1000,
        no_samples=3,
        plot=False,
    )

    assert isinstance(trace, xr.Dataset)
    assert trace["phase"].dims == ("channel", "sample")
    assert trace["relative_time"].dims == ("channel", "sample")
    assert trace["phase"].sel(channel=1).attrs["units"] == "rad"
    np.testing.assert_array_equal(trace["phase"].sel(channel=1), [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        trace["relative_time"].sel(channel=1), [0, 0.001, 0.002]
    )
    assert trace["start_time"].sel(channel=1).item() == 1.0
    assert session.demodulators[1].sampling_rate == 1000
    assert session.daq_module.subscribed_path == subscription
    assert session.daq_module.grid.cols.value == 3
    assert session.daq_module.read_clockbase == 1_000_000
    assert session.synced
    assert session.daq_module.finished_called
    assert session.daq_module.unsubscribed


def test_get_phase_trace_cleans_up_when_no_phase_data_is_returned(monkeypatch):
    session = FakeSession({})
    monkeypatch.setattr(ZICustomConnection, "init_session", lambda host, port: session)

    with pytest.raises(RuntimeError, match="No phase data received"):
        ZICustomConnection.get_phase_trace(
            "localhost", 8004, "dev1234", plot=False
        )

    assert session.daq_module.finished_called
    assert session.daq_module.unsubscribed


def test_get_phase_trace_rejects_non_positive_sampling_rate(monkeypatch):
    monkeypatch.setattr(
        ZICustomConnection,
        "init_session",
        lambda host, port: pytest.fail("Should not connect with invalid parameters."),
    )

    with pytest.raises(ValueError, match="sampling_rate"):
        ZICustomConnection.get_phase_trace(
            "localhost", 8004, "dev1234", sampling_rate=0
        )


def test_get_phase_trace_rejects_empty_channels(monkeypatch):
    monkeypatch.setattr(
        ZICustomConnection,
        "init_session",
        lambda host, port: pytest.fail("Should not connect without channels."),
    )

    with pytest.raises(ValueError, match="at least one"):
        ZICustomConnection.get_phase_trace(
            "localhost", 8004, "dev1234", channels=[], plot=False
        )


def test_get_phase_noise_retry_preserves_labeled_spectrum(monkeypatch):
    expected = xr.DataArray(
        [1.0, 2.0],
        dims=("frequency",),
        coords={"frequency": [10.0, 20.0]},
        name="phase_noise",
    )
    monkeypatch.setattr(
        ZICustomConnection,
        "get_phase_noise_direct",
        lambda **kwargs: expected,
    )

    result = ZICustomConnection.get_phase_noise_direct_retry(
        session=None,
        serial="dev1234",
        retries=1,
        plot=False,
    )

    xr.testing.assert_identical(result, expected)


def test_init_session_allows_version_mismatch_and_propagates_errors(monkeypatch):
    failure = RuntimeError("LabOne server error")

    def create_session(host, port, *, allow_version_mismatch):
        assert host == "localhost"
        assert port == 8004
        assert allow_version_mismatch is True
        raise failure

    monkeypatch.setattr(ZICustomConnection.tk, "Session", create_session)

    with pytest.raises(RuntimeError) as error:
        ZICustomConnection.init_session("localhost", 8004)

    assert error.value is failure
