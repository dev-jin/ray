"""Unit tests for the watcher that collects the Xid errors of NVIDIA GPUs."""

import ctypes
import logging
import queue
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Union

import pytest

import ray._private.thirdparty.pynvml as real_pynvml
from ray._common.test_utils import wait_for_condition
from ray.dashboard.modules.reporter import gpu_event_watcher
from ray.dashboard.modules.reporter.gpu_event_watcher import NvidiaXidWatcher
from ray.dashboard.modules.reporter.gpu_providers import (
    _UNSAFE_PROCESS_UTIL_NAME_PATTERNS,
    MB,
    RAY_DASHBOARD_ENABLE_GPU_HEALTH_METRICS,
    RAY_DASHBOARD_ENABLE_GPU_XID_WATCHER,
    GpuMetricProvider,
    NvidiaGpuProvider,
)

WAIT_TIMEOUT_MS = 50
XID_EVENT = real_pynvml.nvmlEventTypeXidCriticalError


class FakeNVMLError(Exception):
    """Carries the NVML error code in ``value``, as ``pynvml.NVMLError`` does."""

    def __init__(self, value: int):
        super().__init__(f"NVML error {value}")
        self.value = value


class FakeNvml:
    """A fake pynvml module that delivers the events that a test queues.

    Like NVML, it counts initializations, it shuts down only when the count
    returns to zero, and its event calls fail while it isn't initialized.
    """

    NVMLError = FakeNVMLError
    NVML_ERROR_UNINITIALIZED = real_pynvml.NVML_ERROR_UNINITIALIZED
    NVML_ERROR_NOT_SUPPORTED = real_pynvml.NVML_ERROR_NOT_SUPPORTED
    NVML_ERROR_FUNCTION_NOT_FOUND = real_pynvml.NVML_ERROR_FUNCTION_NOT_FOUND
    NVML_ERROR_TIMEOUT = real_pynvml.NVML_ERROR_TIMEOUT
    NVML_ERROR_GPU_IS_LOST = real_pynvml.NVML_ERROR_GPU_IS_LOST
    NVML_ERROR_UNKNOWN = real_pynvml.NVML_ERROR_UNKNOWN
    NVML_TEMPERATURE_GPU = real_pynvml.NVML_TEMPERATURE_GPU
    nvmlEventTypeXidCriticalError = XID_EVENT

    def __init__(self, gpu_names: List[str]):
        self.gpu_names = gpu_names
        # Real NVML handles are pointers, and so are these.
        self.handles = [ctypes.c_void_p(0x1000 + i) for i in range(len(gpu_names))]
        self.init_count = 0
        self.lowest_init_count_while_watching: Optional[int] = None
        self.supported_event_types: Dict[int, int] = {}
        self.failing_calls: Dict[str, Union[Exception, Dict[int, Exception]]] = {}
        self.calls: Dict[str, int] = {}
        self.registered: List[int] = []
        self.event_set_is_open = False
        # What the next waits return or raise. An empty queue is a timeout.
        self.pending_events: "queue.Queue[Any]" = queue.Queue()

    def _called(self, name: str, gpu_index: Optional[int] = None) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        failure = self.failing_calls.get(name)
        if isinstance(failure, dict):
            failure = failure.get(gpu_index)
        if failure is not None:
            raise failure
        if name != "nvmlInit" and self.init_count == 0:
            raise FakeNVMLError(self.NVML_ERROR_UNINITIALIZED)

    def _index(self, handle: ctypes.c_void_p) -> int:
        return handle.value - 0x1000

    def queue_xid(self, gpu_index: int, xid: int) -> None:
        self.pending_events.put(
            SimpleNamespace(
                device=ctypes.c_void_p(self.handles[gpu_index].value),
                eventType=XID_EVENT,
                eventData=xid,
            )
        )

    # -- The session --

    def nvmlInit(self) -> None:
        self._called("nvmlInit")
        self.init_count += 1

    def nvmlShutdown(self) -> None:
        self._called("nvmlShutdown")
        self.init_count -= 1
        if self.event_set_is_open:
            lowest = self.lowest_init_count_while_watching
            if lowest is None or self.init_count < lowest:
                self.lowest_init_count_while_watching = self.init_count

    # -- Events --

    def nvmlEventSetCreate(self) -> str:
        self._called("nvmlEventSetCreate")
        self.event_set_is_open = True
        return "event-set"

    def nvmlDeviceGetSupportedEventTypes(self, handle: ctypes.c_void_p) -> int:
        index = self._index(handle)
        self._called("nvmlDeviceGetSupportedEventTypes", index)
        return self.supported_event_types.get(index, XID_EVENT)

    def nvmlDeviceRegisterEvents(
        self, handle: ctypes.c_void_p, event_types: int, event_set: str
    ) -> None:
        index = self._index(handle)
        self._called("nvmlDeviceRegisterEvents", index)
        assert event_types == XID_EVENT
        assert event_set == "event-set"
        self.registered.append(index)

    def nvmlEventSetWait_v2(self, event_set: str, timeout_ms: int) -> Any:
        self._called("nvmlEventSetWait_v2")
        assert event_set == "event-set" and self.event_set_is_open
        try:
            event = self.pending_events.get(timeout=timeout_ms / 1000)
        except queue.Empty:
            raise FakeNVMLError(self.NVML_ERROR_TIMEOUT)
        if isinstance(event, Exception):
            raise event
        return event

    def nvmlEventSetFree(self, event_set: str) -> None:
        self._called("nvmlEventSetFree")
        assert event_set == "event-set"
        self.event_set_is_open = False

    # -- Devices --

    def nvmlDeviceGetCount(self) -> int:
        self._called("nvmlDeviceGetCount")
        return len(self.gpu_names)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> ctypes.c_void_p:
        self._called("nvmlDeviceGetHandleByIndex", index)
        return self.handles[index]

    def nvmlDeviceGetName(self, handle: ctypes.c_void_p) -> bytes:
        self._called("nvmlDeviceGetName", self._index(handle))
        return self.gpu_names[self._index(handle)].encode()

    def nvmlDeviceGetUUID(self, handle: ctypes.c_void_p) -> bytes:
        self._called("nvmlDeviceGetUUID", self._index(handle))
        return f"GPU-{self._index(handle)}".encode()

    # -- What the GPU provider needs for one collection cycle --

    def nvmlDeviceGetMigMode(self, handle: ctypes.c_void_p) -> Any:
        raise FakeNVMLError(self.NVML_ERROR_NOT_SUPPORTED)

    def nvmlDeviceGetMemoryInfo(self, handle: ctypes.c_void_p) -> Any:
        self._called("nvmlDeviceGetMemoryInfo", self._index(handle))
        return SimpleNamespace(used=256 * MB, total=1024 * MB)

    def nvmlDeviceGetUtilizationRates(self, handle: ctypes.c_void_p) -> Any:
        return SimpleNamespace(gpu=75)

    def nvmlDeviceGetComputeRunningProcesses(self, handle: ctypes.c_void_p) -> list:
        return []

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle: ctypes.c_void_p) -> list:
        return []

    def nvmlDeviceGetProcessesUtilizationInfo(
        self, handle: ctypes.c_void_p, last_seen_ts: int
    ) -> list:
        return []

    def nvmlDeviceGetPowerUsage(self, handle: ctypes.c_void_p) -> int:
        return 100000

    def nvmlDeviceGetTemperature(self, handle: ctypes.c_void_p, sensor: int) -> int:
        return 50


@pytest.fixture
def fake_nvml(monkeypatch) -> FakeNvml:
    """Replace the pynvml module by a fake with two GPUs."""
    fake = FakeNvml(["NVIDIA A100", "NVIDIA A100"])
    monkeypatch.setattr("ray._private.thirdparty.pynvml", fake)
    # The watcher is the subject here, so keep the GPU provider's health
    # queries out of the way.
    monkeypatch.setenv(RAY_DASHBOARD_ENABLE_GPU_HEALTH_METRICS, "0")
    return fake


@pytest.fixture
def watcher(fake_nvml):
    watcher = NvidiaXidWatcher(
        skip_device_name_patterns=_UNSAFE_PROCESS_UTIL_NAME_PATTERNS,
        wait_timeout_ms=WAIT_TIMEOUT_MS,
        node_ip="10.0.0.7",
    )
    yield watcher
    watcher.stop()


def event_counts(watcher: NvidiaXidWatcher) -> Dict[tuple, int]:
    """Return the count of each (GPU index, Xid) that the watcher recorded."""
    return {
        (count["index"], count["xid"]): count["count"]
        for count in watcher.get_event_counts()
    }


def wait_for_waits(fake_nvml: FakeNvml, num_waits: int) -> None:
    """Wait until the watcher thread has started ``num_waits`` more waits."""
    target = fake_nvml.calls.get("nvmlEventSetWait_v2", 0) + num_waits
    wait_for_condition(
        lambda: fake_nvml.calls.get("nvmlEventSetWait_v2", 0) >= target,
        retry_interval_ms=10,
    )


def test_events_are_counted_per_gpu_and_xid(fake_nvml, watcher):
    assert watcher.start()
    assert fake_nvml.registered == [0, 1]
    start_time = time.time()

    fake_nvml.queue_xid(1, 79)
    fake_nvml.queue_xid(1, 79)
    fake_nvml.queue_xid(0, 48)
    wait_for_condition(lambda: len(watcher.get_recent_events()) == 3)
    # The waits that follow time out, which must change nothing.
    wait_for_waits(fake_nvml, 3)

    assert watcher.is_running()
    assert event_counts(watcher) == {(1, 79): 2, (0, 48): 1}
    for count in watcher.get_event_counts():
        assert count["name"] == "NVIDIA A100"
        assert count["uuid"] == f"GPU-{count['index']}"
        assert start_time <= count["last_timestamp_s"] <= time.time()
    recent_events = watcher.get_recent_events()
    assert [(event["index"], event["xid"]) for event in recent_events] == [
        (1, 79),
        (1, 79),
        (0, 48),
    ]
    assert recent_events[1]["timestamp_s"] == pytest.approx(
        max(c["last_timestamp_s"] for c in watcher.get_event_counts() if c["xid"] == 79)
    )


def test_one_warning_per_gpu_and_xid_names_the_node(fake_nvml, watcher, caplog):
    assert watcher.start()

    with caplog.at_level(logging.WARNING, logger=gpu_event_watcher.__name__):
        fake_nvml.queue_xid(0, 48)
        fake_nvml.queue_xid(0, 48)
        fake_nvml.queue_xid(1, 48)
        wait_for_condition(lambda: event_counts(watcher) == {(0, 48): 2, (1, 48): 1})

    # The second Xid 48 of GPU 0 comes within the interval of its warning.
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert warnings == [
        "GPU 0 (NVIDIA A100, GPU-0) on node 10.0.0.7 reported Xid 48",
        "GPU 1 (NVIDIA A100, GPU-1) on node 10.0.0.7 reported Xid 48",
    ]


def test_snapshots_are_copies(fake_nvml, watcher):
    assert watcher.start()
    fake_nvml.queue_xid(0, 48)
    wait_for_condition(lambda: event_counts(watcher) == {(0, 48): 1})

    watcher.get_event_counts()[0]["count"] = 100
    watcher.get_recent_events().clear()

    assert event_counts(watcher) == {(0, 48): 1}
    assert len(watcher.get_recent_events()) == 1


def test_event_of_a_lost_gpu_needs_no_query(fake_nvml, watcher):
    """A GPU that fell off the bus can report an Xid and answer nothing else."""
    assert watcher.start()
    fake_nvml.failing_calls["nvmlDeviceGetUUID"] = FakeNVMLError(
        fake_nvml.NVML_ERROR_GPU_IS_LOST
    )
    fake_nvml.failing_calls["nvmlDeviceGetName"] = FakeNVMLError(
        fake_nvml.NVML_ERROR_GPU_IS_LOST
    )

    fake_nvml.queue_xid(1, 79)
    wait_for_condition(lambda: event_counts(watcher) == {(1, 79): 1})

    (count,) = watcher.get_event_counts()
    assert (count["name"], count["uuid"]) == ("NVIDIA A100", "GPU-1")


def test_event_with_an_unknown_handle_is_matched_by_uuid(fake_nvml, watcher):
    assert watcher.start()
    # The same GPU under a handle that the watcher didn't see at registration.
    other_handle = ctypes.c_void_p(0x2000)
    fake_nvml._index = lambda handle: 1 if handle.value == 0x2000 else handle.value
    fake_nvml.pending_events.put(
        SimpleNamespace(device=other_handle, eventType=XID_EVENT, eventData=31)
    )

    wait_for_condition(lambda: event_counts(watcher) == {(1, 31): 1})


@pytest.mark.parametrize(
    "failing_call",
    ["nvmlDeviceGetSupportedEventTypes", "nvmlDeviceRegisterEvents"],
)
def test_registration_failure_of_one_gpu_leaves_the_others_watched(
    fake_nvml, watcher, failing_call
):
    fake_nvml.failing_calls[failing_call] = {
        0: FakeNVMLError(fake_nvml.NVML_ERROR_NOT_SUPPORTED)
    }

    assert watcher.start()
    assert fake_nvml.registered == [1]

    fake_nvml.queue_xid(1, 79)
    wait_for_condition(lambda: event_counts(watcher) == {(1, 79): 1})


def test_gpu_without_xid_events_is_not_registered(fake_nvml, watcher):
    fake_nvml.supported_event_types[0] = 0

    assert watcher.start()
    assert fake_nvml.registered == [1]


def test_gpu_with_unsafe_nvml_library_is_not_registered(fake_nvml, watcher):
    fake_nvml.gpu_names[0] = "MetaX PPU Accelerator"

    assert watcher.start()
    assert fake_nvml.registered == [1]
    assert fake_nvml.calls["nvmlDeviceGetSupportedEventTypes"] == 1


@pytest.mark.parametrize(
    "failing_call, failure",
    [
        ("nvmlInit", FakeNVMLError(real_pynvml.NVML_ERROR_UNKNOWN)),
        (
            "nvmlEventSetCreate",
            FakeNVMLError(real_pynvml.NVML_ERROR_FUNCTION_NOT_FOUND),
        ),
        ("nvmlDeviceGetCount", RuntimeError("not an NVML error")),
        (
            "nvmlDeviceRegisterEvents",
            FakeNVMLError(real_pynvml.NVML_ERROR_NOT_SUPPORTED),
        ),
    ],
)
def test_setup_failure_disables_the_watcher(fake_nvml, watcher, failing_call, failure):
    fake_nvml.failing_calls[failing_call] = failure

    assert not watcher.start()

    assert not watcher.is_running()
    assert watcher.get_event_counts() == []
    assert "nvmlEventSetWait_v2" not in fake_nvml.calls
    # The watcher gave back what it took.
    assert fake_nvml.init_count == 0
    assert not fake_nvml.event_set_is_open


def test_stop_releases_the_event_set_and_the_session_once(fake_nvml, watcher):
    assert watcher.start()
    wait_for_waits(fake_nvml, 1)

    stop_start = time.monotonic()
    watcher.stop()
    stop_duration_s = time.monotonic() - stop_start

    assert not watcher.is_running()
    # One wait is the longest that the thread can take to see the request.
    # The margin is for a loaded test machine.
    assert stop_duration_s < WAIT_TIMEOUT_MS / 1000 + 1
    assert fake_nvml.calls["nvmlEventSetFree"] == 1
    assert fake_nvml.calls["nvmlShutdown"] == 1
    assert fake_nvml.init_count == 0

    # Stopping again does nothing.
    watcher.stop()
    assert fake_nvml.calls["nvmlEventSetFree"] == 1
    assert fake_nvml.calls["nvmlShutdown"] == 1


def test_wait_errors_back_off_and_recover(fake_nvml, watcher, monkeypatch):
    monkeypatch.setattr(gpu_event_watcher, "_WAIT_ERROR_BACKOFF_S", 0.2)
    assert watcher.start()
    wait_for_waits(fake_nvml, 1)
    waits_before = fake_nvml.calls["nvmlEventSetWait_v2"]

    for _ in range(100):
        fake_nvml.pending_events.put(FakeNVMLError(fake_nvml.NVML_ERROR_UNKNOWN))
    time.sleep(0.5)

    # Without a pause between failed waits, the thread would have gone
    # through all 100 failures by now. Pauses of 0.2 s and 0.4 s allow three.
    assert fake_nvml.calls["nvmlEventSetWait_v2"] - waits_before <= 4
    assert watcher.is_running()

    while not fake_nvml.pending_events.empty():
        fake_nvml.pending_events.get_nowait()
    fake_nvml.queue_xid(0, 48)
    wait_for_condition(lambda: event_counts(watcher) == {(0, 48): 1})


def test_gpu_provider_cycles_do_not_end_the_watchers_session(fake_nvml, watcher):
    """Test that the provider's per-cycle NVML shutdown keeps the watcher running.

    The GPU provider initializes NVML and shuts it down around every
    collection cycle. NVML counts initializations and shuts down only when
    the count returns to zero, so the watcher's own initialization keeps the
    session of its event set open. This holds as long as the provider never
    shuts down more often than it initializes.
    """
    assert watcher.start()
    provider = NvidiaGpuProvider()
    # The availability check is another initialization and shutdown.
    assert provider.is_available()

    for _ in range(3):
        assert len(provider.get_gpu_utilization()) == 2
        assert fake_nvml.init_count == 1
        fake_nvml.queue_xid(0, 48)
        wait_for_waits(fake_nvml, 2)

    assert fake_nvml.calls["nvmlShutdown"] == 4
    assert fake_nvml.lowest_init_count_while_watching == 1
    assert watcher.is_running()
    assert event_counts(watcher) == {(0, 48): 3}

    watcher.stop()
    assert fake_nvml.init_count == 0


def test_metric_provider_reports_xid_events_next_to_usage(fake_nvml):
    provider = GpuMetricProvider()
    try:
        assert provider.initialize()
        fake_nvml.queue_xid(1, 79)
        wait_for_condition(lambda: len(provider.get_gpu_xid_event_counts()) == 1)

        # GPU 1 can no longer be queried, and its Xid is still reported.
        fake_nvml.failing_calls["nvmlDeviceGetMemoryInfo"] = {
            1: FakeNVMLError(fake_nvml.NVML_ERROR_GPU_IS_LOST)
        }
        assert [gpu["index"] for gpu in provider.get_gpu_usage()] == [0]
        (count,) = provider.get_gpu_xid_event_counts()
        assert (count["index"], count["uuid"], count["xid"]) == (1, "GPU-1", 79)
    finally:
        provider.shutdown()

    assert provider.get_gpu_xid_event_counts() == []
    assert fake_nvml.init_count == 0
    assert fake_nvml.calls["nvmlEventSetFree"] == 1


def test_metric_provider_reports_usage_when_the_watcher_cannot_start(fake_nvml):
    fake_nvml.failing_calls["nvmlEventSetCreate"] = FakeNVMLError(
        fake_nvml.NVML_ERROR_FUNCTION_NOT_FOUND
    )
    provider = GpuMetricProvider()

    assert provider.initialize()

    assert len(provider.get_gpu_usage()) == 2
    assert provider.get_gpu_xid_event_counts() == []
    assert fake_nvml.init_count == 0


def test_kill_switch_starts_no_watcher(fake_nvml, monkeypatch):
    monkeypatch.setenv(RAY_DASHBOARD_ENABLE_GPU_XID_WATCHER, "0")
    provider = GpuMetricProvider()

    assert provider.initialize()

    assert len(provider.get_gpu_usage()) == 2
    assert provider.get_gpu_xid_event_counts() == []
    assert "nvmlEventSetCreate" not in fake_nvml.calls
    assert provider._xid_watcher is None


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
