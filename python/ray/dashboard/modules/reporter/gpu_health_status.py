"""Summarize the hardware health of a GPU as one status.

The status is ``failed``, ``degraded`` or ``ok``:

- ``failed``: the GPU failed to remap a memory row, or it recently reported an
  Xid error that NVIDIA documents as a hardware fault which stops the GPU
  from being usable until it is reset or replaced.
- ``degraded``: the GPU still works, with a known problem. It counted an
  uncorrected ECC error since the driver loaded, it has a page retirement or
  a row remapping that is pending, or it runs at reduced clocks because of
  its temperature or a hardware slowdown.
- ``ok``: none of the above.
"""

import logging
import os
from typing import FrozenSet, Iterable, Optional

from ray.dashboard.modules.reporter.gpu_event_watcher import GpuXidEventCount
from ray.dashboard.modules.reporter.gpu_providers import GpuHealthInfo

logger = logging.getLogger(__name__)

GPU_HEALTH_STATUS_OK = "ok"
GPU_HEALTH_STATUS_DEGRADED = "degraded"
GPU_HEALTH_STATUS_FAILED = "failed"
GPU_HEALTH_STATUSES = (
    GPU_HEALTH_STATUS_OK,
    GPU_HEALTH_STATUS_DEGRADED,
    GPU_HEALTH_STATUS_FAILED,
)

# The Xid errors that mark a GPU as failed, from the NVIDIA Xid documentation
# (https://docs.nvidia.com/deploy/xid-errors/):
#   48: double-bit ECC error
#   64: failure to record a page retirement or a row remapping
#   79: the GPU has fallen off the bus
#   95: uncontained ECC error
# Most other Xid errors come from the application or the driver, or the GPU
# recovers from them, so they don't change the status.
DEFAULT_GPU_FATAL_XIDS: FrozenSet[int] = frozenset({48, 64, 79, 95})
# A comma-separated list of Xid numbers that replaces the default above, for
# example "48,64,79,95,119". An empty value means that no Xid marks a GPU as
# failed.
RAY_DASHBOARD_GPU_FATAL_XIDS = "RAY_DASHBOARD_GPU_FATAL_XIDS"
# A GPU counts as failed for this long after its latest fatal Xid error. A GPU
# that is reset or that recovers gets its status from its other health values
# afterwards.
GPU_FATAL_XID_WINDOW_S = 600.0

# The clock event reasons that degrade a GPU. The other reasons, such as
# gpu_idle or sw_power_cap, are part of normal operation.
_DEGRADING_CLOCK_EVENT_REASONS = frozenset(
    {
        "hw_slowdown",
        "sw_thermal_slowdown",
        "hw_thermal_slowdown",
        "hw_power_brake_slowdown",
    }
)


def get_gpu_fatal_xids() -> FrozenSet[int]:
    """Return the Xid errors that mark a GPU as failed.

    Returns:
        The numbers in ``RAY_DASHBOARD_GPU_FATAL_XIDS`` if it is set and
        valid, the default set otherwise.
    """
    value = os.environ.get(RAY_DASHBOARD_GPU_FATAL_XIDS)
    if value is None:
        return DEFAULT_GPU_FATAL_XIDS
    try:
        return frozenset(int(xid) for xid in value.split(",") if xid.strip())
    except ValueError:
        logger.warning(
            f"Ignoring {RAY_DASHBOARD_GPU_FATAL_XIDS}={value!r}, which isn't a "
            "comma-separated list of Xid numbers."
        )
        return DEFAULT_GPU_FATAL_XIDS


def get_gpu_health_status(
    health: Optional[GpuHealthInfo],
    xid_event_counts: Iterable[GpuXidEventCount],
    now_s: float,
    fatal_xids: FrozenSet[int] = DEFAULT_GPU_FATAL_XIDS,
    fatal_xid_window_s: float = GPU_FATAL_XID_WINDOW_S,
) -> str:
    """Return the health status of one GPU.

    Args:
        health: The health values of the GPU, or None if they aren't known.
        xid_event_counts: The Xid errors that the GPU reported.
        now_s: The current Unix time.
        fatal_xids: The Xid errors that mark a GPU as failed.
        fatal_xid_window_s: How long a GPU counts as failed after its latest
            fatal Xid error.

    Returns:
        ``failed``, ``degraded`` or ``ok``.
    """
    health = health or {}

    if health.get("remapped_rows_failure"):
        return GPU_HEALTH_STATUS_FAILED
    for xid_event_count in xid_event_counts:
        if (
            xid_event_count["xid"] in fatal_xids
            and now_s - xid_event_count["last_timestamp_s"] <= fatal_xid_window_s
        ):
            return GPU_HEALTH_STATUS_FAILED

    if (
        health.get("ecc_uncorrected_volatile", 0) > 0
        or health.get("retired_pages_pending")
        or health.get("remapped_rows_pending")
        or _DEGRADING_CLOCK_EVENT_REASONS.intersection(
            health.get("clock_event_reasons") or ()
        )
    ):
        return GPU_HEALTH_STATUS_DEGRADED

    return GPU_HEALTH_STATUS_OK
