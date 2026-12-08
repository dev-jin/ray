"""Unit tests for the status that summarizes the hardware health of a GPU."""

import sys
from typing import List, Optional

import pytest

from ray.dashboard.modules.reporter.gpu_event_watcher import GpuXidEventCount
from ray.dashboard.modules.reporter.gpu_health_status import (
    DEFAULT_GPU_FATAL_XIDS,
    GPU_FATAL_XID_WINDOW_S,
    RAY_DASHBOARD_GPU_FATAL_XIDS,
    get_gpu_fatal_xids,
    get_gpu_health_status,
)

NOW_S = 1700000000.0


def xid_event_count(xid: int, age_s: float) -> GpuXidEventCount:
    """Return the count of an Xid that the GPU last reported ``age_s`` ago."""
    return GpuXidEventCount(
        index=0,
        name="NVIDIA A100",
        uuid="GPU-0",
        xid=xid,
        count=1,
        last_timestamp_s=NOW_S - age_s,
    )


@pytest.mark.parametrize(
    "health,xid_event_counts,expected_status",
    [
        (None, [], "ok"),
        ({}, [], "ok"),
        (
            {
                "ecc_corrected_volatile": 12,
                "ecc_corrected_aggregate": 40,
                "ecc_uncorrected_volatile": 0,
                # Errors from before the driver last loaded.
                "ecc_uncorrected_aggregate": 3,
                "retired_pages_sbe": 2,
                "retired_pages_dbe": 1,
                "retired_pages_pending": False,
                "remapped_rows_correctable": 1,
                "remapped_rows_uncorrectable": 1,
                "remapped_rows_pending": False,
                "remapped_rows_failure": False,
                "pcie_replay_count": 5,
                "clock_event_reasons": ["gpu_idle", "sw_power_cap"],
            },
            [],
            "ok",
        ),
        ({"ecc_uncorrected_volatile": 1}, [], "degraded"),
        ({"retired_pages_pending": True}, [], "degraded"),
        ({"remapped_rows_pending": True}, [], "degraded"),
        ({"clock_event_reasons": ["hw_slowdown"]}, [], "degraded"),
        ({"clock_event_reasons": ["sw_thermal_slowdown"]}, [], "degraded"),
        ({"clock_event_reasons": ["gpu_idle", "hw_thermal_slowdown"]}, [], "degraded"),
        ({"clock_event_reasons": ["hw_power_brake_slowdown"]}, [], "degraded"),
        ({"remapped_rows_failure": True}, [], "failed"),
        # A failure outranks what would degrade the GPU.
        ({"remapped_rows_failure": True, "remapped_rows_pending": True}, [], "failed"),
        (None, [xid_event_count(79, age_s=1)], "failed"),
        ({}, [xid_event_count(48, age_s=GPU_FATAL_XID_WINDOW_S)], "failed"),
        ({}, [xid_event_count(48, age_s=GPU_FATAL_XID_WINDOW_S + 1)], "ok"),
        (
            {"remapped_rows_pending": True},
            [xid_event_count(48, age_s=GPU_FATAL_XID_WINDOW_S + 1)],
            "degraded",
        ),
        # Xid 13 and 31 are errors of the application.
        ({}, [xid_event_count(13, age_s=1), xid_event_count(31, age_s=1)], "ok"),
        (
            {"ecc_uncorrected_volatile": 1},
            [xid_event_count(31, age_s=1), xid_event_count(95, age_s=1)],
            "failed",
        ),
    ],
)
def test_gpu_health_status(
    health: Optional[dict],
    xid_event_counts: List[GpuXidEventCount],
    expected_status: str,
):
    assert get_gpu_health_status(health, xid_event_counts, NOW_S) == expected_status


def test_gpu_health_status_with_other_fatal_xids():
    xid_event_counts = [xid_event_count(119, age_s=1)]

    assert get_gpu_health_status({}, xid_event_counts, NOW_S) == "ok"
    assert (
        get_gpu_health_status({}, xid_event_counts, NOW_S, fatal_xids=frozenset({119}))
        == "failed"
    )


@pytest.mark.parametrize(
    "value,expected_xids",
    [
        (None, DEFAULT_GPU_FATAL_XIDS),
        ("79", {79}),
        ("48, 79,119,", {48, 79, 119}),
        ("", set()),
        ("79,fatal", DEFAULT_GPU_FATAL_XIDS),
    ],
)
def test_get_gpu_fatal_xids(monkeypatch, value: Optional[str], expected_xids: set):
    if value is None:
        monkeypatch.delenv(RAY_DASHBOARD_GPU_FATAL_XIDS, raising=False)
    else:
        monkeypatch.setenv(RAY_DASHBOARD_GPU_FATAL_XIDS, value)

    assert get_gpu_fatal_xids() == expected_xids


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
