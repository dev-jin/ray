"""Watch NVIDIA GPUs for the Xid errors that the driver reports.

An Xid is an error report from the NVIDIA driver, identified by a number. NVML
has no query for past Xid errors. It delivers them as events, and only to a
listener that registered before they happened. The watcher is that listener.
"""

import collections
import ctypes
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Pattern, Sequence, Tuple, TypedDict

logger = logging.getLogger(__name__)

# How long one wait for an event lasts. The watcher checks whether it should
# stop between two waits.
_WAIT_TIMEOUT_MS = 2000
_MAX_RECENT_EVENTS = 256
# Log at most one warning per GPU and Xid in this interval.
_WARNING_INTERVAL_S = 60.0
# After a wait fails with another error than a timeout, the watcher pauses
# for this long, and doubles the pause for each further failure in a row, up
# to the maximum.
_WAIT_ERROR_BACKOFF_S = 2.0
_MAX_WAIT_ERROR_BACKOFF_S = 60.0


class GpuXidEvent(TypedDict):
    """One Xid error that a GPU reported."""

    index: int
    name: str
    uuid: str
    xid: int
    timestamp_s: float


class GpuXidEventCount(TypedDict):
    """How often a GPU reported an Xid since the watcher started."""

    index: int
    name: str
    uuid: str
    xid: int
    count: int
    last_timestamp_s: float


def _device_address(device_handle: Any) -> Optional[int]:
    """Return the address that an NVML device handle points to."""
    return ctypes.cast(device_handle, ctypes.c_void_p).value


class NvidiaXidWatcher:
    """Collects the Xid errors of the NVIDIA GPUs of this node.

    A daemon thread waits on an NVML event set and records every Xid event.
    Readers get a copy of what it recorded, and the watcher itself never
    touches the metrics recorder.

    The watcher holds its own NVML initialization from ``start`` until it
    stops, because an event set needs NVML to stay initialized. NVML counts
    initializations and shuts down only when the count reaches zero, so the
    GPU provider can keep initializing and shutting down NVML around each of
    its collection cycles without ending the watcher's session.

    Args:
        skip_device_name_patterns: The watcher doesn't register for the events
            of devices whose name matches one of these patterns.
        wait_timeout_ms: How long one wait for an event lasts, which is also
            how long the watcher can take to notice that it should stop.
        node_ip: The IP address of this node, which the warning about an
            Xid error names.
    """

    def __init__(
        self,
        skip_device_name_patterns: Sequence[Pattern[str]] = (),
        wait_timeout_ms: int = _WAIT_TIMEOUT_MS,
        node_ip: Optional[str] = None,
    ):
        self._node_ip = node_ip
        self._skip_device_name_patterns = skip_device_name_patterns
        self._wait_timeout_ms = wait_timeout_ms
        self._pynvml = None
        self._event_set = None
        # The (index, name, UUID) of each watched GPU, by the address of its
        # NVML handle. Recorded up front, because a GPU that reports a fatal
        # Xid might not answer queries anymore.
        self._devices: Dict[Optional[int], Tuple[int, str, str]] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop_requested = threading.Event()
        self._lock = threading.Lock()
        self._recent_events: Deque[GpuXidEvent] = collections.deque(
            maxlen=_MAX_RECENT_EVENTS
        )
        self._event_counts: Dict[Tuple[str, int], GpuXidEventCount] = {}
        self._last_warning_ts: Dict[Tuple[str, int], float] = {}

    def start(self) -> bool:
        """Register for the Xid events of every GPU and start the thread.

        Returns:
            True if the watcher is running. False if NVML or every GPU lacks
            support for Xid events, in which case the watcher stays off.
        """
        if self.is_running():
            return True

        try:
            import ray._private.thirdparty.pynvml as pynvml

            self._pynvml = pynvml
            pynvml.nvmlInit()
        except Exception as e:
            logger.info(f"Not watching GPUs for Xid errors: {e}")
            return False

        try:
            self._event_set = pynvml.nvmlEventSetCreate()
            self._register_devices()
        except Exception as e:
            logger.info(f"Not watching GPUs for Xid errors: {e}")
            self._release()
            return False

        if not self._devices:
            logger.info("Not watching GPUs for Xid errors: no GPU supports Xid events")
            self._release()
            return False

        logger.info(f"Watching {len(self._devices)} GPU(s) for Xid errors")
        self._stop_requested.clear()
        self._thread = threading.Thread(
            target=self._run, name="ray-gpu-xid-watcher", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop the thread, which frees the event set and shuts NVML down."""
        thread = self._thread
        if thread is None:
            return
        self._stop_requested.set()
        # The thread notices the request after its current wait at the latest.
        thread.join(timeout=self._wait_timeout_ms / 1000 + 5)
        if thread.is_alive():
            logger.warning("The GPU Xid watcher thread didn't stop in time")
        else:
            self._thread = None

    def is_running(self) -> bool:
        """Return whether the thread is watching for Xid events."""
        return self._thread is not None and self._thread.is_alive()

    def get_event_counts(self) -> List[GpuXidEventCount]:
        """Return how often each GPU reported each Xid since the watcher started."""
        with self._lock:
            return [dict(count) for count in self._event_counts.values()]

    def get_recent_events(self) -> List[GpuXidEvent]:
        """Return the most recent Xid events, oldest first."""
        with self._lock:
            return list(self._recent_events)

    def _register_devices(self) -> None:
        pynvml = self._pynvml
        for index in range(pynvml.nvmlDeviceGetCount()):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                name = self._decode(pynvml.nvmlDeviceGetName(handle))
                # A third-party NVML-compatible library can terminate the
                # process on a call that it doesn't implement.
                if any(
                    pattern.search(name) for pattern in self._skip_device_name_patterns
                ):
                    continue
                uuid = self._decode(pynvml.nvmlDeviceGetUUID(handle))
                supported_event_types = pynvml.nvmlDeviceGetSupportedEventTypes(handle)
                if not supported_event_types & pynvml.nvmlEventTypeXidCriticalError:
                    continue
                pynvml.nvmlDeviceRegisterEvents(
                    handle, pynvml.nvmlEventTypeXidCriticalError, self._event_set
                )
            except pynvml.NVMLError as e:
                logger.debug(f"Not watching GPU {index} for Xid errors: {e}")
                continue
            self._devices[_device_address(handle)] = (index, name, uuid)

    def _run(self) -> None:
        pynvml = self._pynvml
        consecutive_errors = 0
        try:
            while not self._stop_requested.is_set():
                try:
                    event = pynvml.nvmlEventSetWait_v2(
                        self._event_set, self._wait_timeout_ms
                    )
                except pynvml.NVMLError as e:
                    if getattr(e, "value", None) == pynvml.NVML_ERROR_TIMEOUT:
                        # No event happened during the wait.
                        consecutive_errors = 0
                        continue
                    consecutive_errors += 1
                    if consecutive_errors == 1:
                        logger.info(f"Failed to wait for GPU Xid events: {e}")
                    # A wait that fails does so at once, so don't spin.
                    self._stop_requested.wait(
                        min(
                            _WAIT_ERROR_BACKOFF_S
                            * 2 ** min(consecutive_errors - 1, 16),
                            _MAX_WAIT_ERROR_BACKOFF_S,
                        )
                    )
                    continue
                consecutive_errors = 0
                if event.eventType & pynvml.nvmlEventTypeXidCriticalError:
                    self._record_event(event)
        except Exception:
            logger.exception("The GPU Xid watcher stopped unexpectedly")
        finally:
            self._release()

    def _record_event(self, event: Any) -> None:
        device = self._devices.get(_device_address(event.device))
        if device is None:
            device = self._find_device_by_uuid(event.device)
        if device is None:
            logger.debug("Ignoring an Xid event from a GPU that isn't watched")
            return
        index, name, uuid = device
        # For an Xid event, the event data is the Xid.
        xid = int(event.eventData)
        now = time.time()
        key = (uuid, xid)

        with self._lock:
            self._recent_events.append(
                GpuXidEvent(index=index, name=name, uuid=uuid, xid=xid, timestamp_s=now)
            )
            count = self._event_counts.get(key)
            if count is None:
                count = self._event_counts[key] = GpuXidEventCount(
                    index=index,
                    name=name,
                    uuid=uuid,
                    xid=xid,
                    count=0,
                    last_timestamp_s=now,
                )
            count["count"] += 1
            count["last_timestamp_s"] = now

        if now - self._last_warning_ts.get(key, 0.0) >= _WARNING_INTERVAL_S:
            self._last_warning_ts[key] = now
            node = f" on node {self._node_ip}" if self._node_ip else ""
            logger.warning(f"GPU {index} ({name}, {uuid}){node} reported Xid {xid}")

    def _find_device_by_uuid(
        self, device_handle: Any
    ) -> Optional[Tuple[int, str, str]]:
        """Find the watched GPU of an event whose handle wasn't seen before."""
        try:
            uuid = self._decode(self._pynvml.nvmlDeviceGetUUID(device_handle))
        except Exception as e:
            logger.debug(f"Failed to identify the GPU of an Xid event: {e}")
            return None
        for device in self._devices.values():
            if device[2] == uuid:
                return device
        return None

    def _release(self) -> None:
        """Free the event set and give up the watcher's NVML initialization."""
        pynvml = self._pynvml
        if self._event_set is not None:
            try:
                pynvml.nvmlEventSetFree(self._event_set)
            except Exception as e:
                logger.debug(f"Error freeing the GPU event set: {e}")
            self._event_set = None
        try:
            pynvml.nvmlShutdown()
        except Exception as e:
            logger.debug(f"Error shutting down NVML: {e}")
        self._devices = {}

    @staticmethod
    def _decode(b: Any) -> str:
        if isinstance(b, bytes):
            return b.decode("utf-8")
        return b
