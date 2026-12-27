"""Hardware probes release NVML and registry resources on failure."""

from __future__ import annotations

import subprocess
import sys
import types
from unittest.mock import MagicMock, patch


def _fake_nvml(name, *, fail_on_handle):
    module = types.ModuleType(name)
    module.nvmlInit = MagicMock()
    module.nvmlShutdown = MagicMock()
    if fail_on_handle:
        module.nvmlDeviceGetHandleByIndex = MagicMock(side_effect=RuntimeError("no device"))
    else:
        module.nvmlDeviceGetHandleByIndex = MagicMock(return_value="handle")
    module.nvmlDeviceGetName = MagicMock(return_value=b"RTX 4090")
    module.nvmlDeviceGetCount = MagicMock(return_value=1)
    return module


def _bare_monitor():
    from llm_model_explorer.core.hardware import HardwareMonitor

    monitor = HardwareMonitor.__new__(HardwareMonitor)
    monitor.handle = None
    monitor.gpu_name = None
    monitor.gpu_count = 0
    monitor.nvidia_available = False
    return monitor


def test_failed_nvml_probe_shuts_nvml_down():
    nvidia_smi = _fake_nvml("nvidia_smi", fail_on_handle=True)
    pynvml = _fake_nvml("pynvml", fail_on_handle=True)
    with patch.dict(sys.modules, {"nvidia_smi": nvidia_smi, "pynvml": pynvml}):
        monitor = _bare_monitor()
        monitor._detect_nvidia()

    assert monitor.nvidia_available is False
    nvidia_smi.nvmlShutdown.assert_called_once()
    pynvml.nvmlShutdown.assert_called_once()


def test_successful_nvml_probe_keeps_context_open():
    nvidia_smi = _fake_nvml("nvidia_smi", fail_on_handle=False)
    with patch.dict(sys.modules, {"nvidia_smi": nvidia_smi}):
        monitor = _bare_monitor()
        monitor._detect_nvidia()

    assert monitor.nvidia_available is True
    assert monitor.gpu_name == "RTX 4090"
    nvidia_smi.nvmlShutdown.assert_not_called()


def test_winreg_key_is_closed():
    key = MagicMock()
    key.__enter__.return_value = key
    winreg = types.ModuleType("winreg")
    winreg.HKEY_LOCAL_MACHINE = object()
    winreg.OpenKey = MagicMock(return_value=key)
    winreg.QueryValueEx = MagicMock(return_value=("  Test CPU  ", 1))
    from llm_model_explorer.core import hardware

    with (
        patch.dict(sys.modules, {"winreg": winreg}),
        patch.object(hardware.platform, "system", return_value="Windows"),
    ):
        assert hardware.get_real_cpu_name() == "Test CPU"
    key.__exit__.assert_called_once()


def test_sysctl_cpu_probe_has_timeout():
    from llm_model_explorer.core import hardware

    with (
        patch.object(hardware.platform, "system", return_value="Darwin"),
        patch.object(hardware.platform, "processor", return_value="fallback"),
        patch.object(
            hardware.subprocess,
            "check_output",
            side_effect=subprocess.TimeoutExpired("sysctl", 2),
        ) as check_output,
    ):
        assert hardware.get_real_cpu_name() == "fallback"
    assert check_output.call_args.kwargs.get("timeout") == 2
