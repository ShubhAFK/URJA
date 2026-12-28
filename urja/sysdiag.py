"""Windows system diagnostics via ctypes only (zero external packages).

Provides available RAM, commit charge, pagefile usage, system CPU %,
AC/battery status, and active Windows power plan.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", wt.DWORD),
        ("ProcessCount", wt.DWORD),
        ("ThreadCount", wt.DWORD),
    ]


class _ENUM_PAGE_FILE_INFO(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("Reserved", wt.DWORD),
        ("TotalSize", ctypes.c_size_t),
        ("TotalInUse", ctypes.c_size_t),
        ("PeakUsage", ctypes.c_size_t),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wt.BYTE),
        ("BatteryFlag", wt.BYTE),
        ("BatteryLifePercent", wt.BYTE),
        ("SystemStatusFlag", wt.BYTE),
        ("BatteryLifeTime", wt.DWORD),
        ("BatteryFullLifeTime", wt.DWORD),
    ]


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


_PF_CB = ctypes.WINFUNCTYPE(wt.BOOL, ctypes.c_void_p, ctypes.POINTER(_ENUM_PAGE_FILE_INFO), wt.LPCWSTR)


def _ft_u64(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


class CpuSampler:
    """Delta-based system CPU % sampler using Win32 GetSystemTimes."""

    def __init__(self) -> None:
        self._prev: tuple[int, int, int] | None = None

    def prime(self) -> None:
        self.sample_pct()

    def sample_pct(self) -> float | None:
        if sys.platform != "win32":
            return None
        try:
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None
            cur = (_ft_u64(idle), _ft_u64(kernel), _ft_u64(user))
            prev = self._prev
            self._prev = cur
            if prev is None:
                return None
            d_idle = cur[0] - prev[0]
            d_kernel = cur[1] - prev[1]
            d_user = cur[2] - prev[2]
            total = d_kernel + d_user
            if total <= 0:
                return None
            busy = max(0, total - d_idle)
            return max(0.0, min(100.0, 100.0 * busy / total))
        except Exception:
            return None


def mem_snapshot() -> dict[str, int]:
    """Return available RAM, commit charge, commit limit, and pagefile usage (MB)."""
    out = {"avail_mb": -1, "commit_mb": -1, "commit_lim_mb": -1, "pagefile_mb": -1, "pagefile_tot_mb": -1}
    if sys.platform != "win32":
        return out
    try:
        m = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            out["avail_mb"] = int(m.ullAvailPhys // 1048576)

        psapi = ctypes.windll.psapi
        pi = _PERFORMANCE_INFORMATION(cb=ctypes.sizeof(_PERFORMANCE_INFORMATION))
        page_sz = 4096
        if psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            page_sz = int(pi.PageSize or 4096)
            out["commit_mb"] = int((pi.CommitTotal * page_sz) // 1048576)
            out["commit_lim_mb"] = int((pi.CommitLimit * page_sz) // 1048576)

        pf_use_pages = 0
        pf_tot_pages = 0

        @_PF_CB
        def _cb(ctx, info, name):  # noqa: ARG001
            nonlocal pf_use_pages, pf_tot_pages
            pf_use_pages += int(info.contents.TotalInUse)
            pf_tot_pages += int(info.contents.TotalSize)
            return True

        psapi.EnumPageFilesW(_cb, None)
        out["pagefile_mb"] = int((pf_use_pages * page_sz) // 1048576)
        out["pagefile_tot_mb"] = int((pf_tot_pages * page_sz) // 1048576)
    except Exception:
        pass
    return out


def power_snapshot() -> dict[str, str]:
    """Return AC/Battery state, battery %, and active Windows power plan name."""
    out = {"ac": "unknown", "battery_pct": "na", "plan": "unknown"}
    if sys.platform != "win32":
        return out
    try:
        sps = _SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            ac_map = {0: "Battery", 1: "AC", 255: "Unknown"}
            out["ac"] = ac_map.get(int(sps.ACLineStatus), "Unknown")
            pct = int(sps.BatteryLifePercent)
            out["battery_pct"] = f"{pct}%" if 0 <= pct <= 100 else "na"

        p_guid = ctypes.POINTER(_GUID)()
        if ctypes.windll.powrprof.PowerGetActiveScheme(None, ctypes.byref(p_guid)) == 0 and p_guid:
            try:
                sz = wt.DWORD(256)
                buf = (ctypes.c_wchar * 128)()
                rc = ctypes.windll.powrprof.PowerReadFriendlyName(
                    None, p_guid, None, None, ctypes.cast(buf, ctypes.POINTER(wt.BYTE)), ctypes.byref(sz)
                )
                if rc == 0 and buf.value:
                    out["plan"] = buf.value
            finally:
                ctypes.windll.kernel32.LocalFree(p_guid)
    except Exception:
        pass
    return out


def sample_point(cpu: CpuSampler | None = None) -> dict:
    """Capture a lightweight point-in-time system snapshot (RAM/commit/pagefile/CPU)."""
    snap = mem_snapshot()
    snap["cpu_pct"] = cpu.sample_pct() if cpu is not None else None
    return snap
