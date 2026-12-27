"""Windows display-class registry GPU detection fallback (#281).

rocm-smi/lspci are Linux-only; on Windows AMD/Intel (and NVIDIA without
pynvml) are detected from the display-class registry instead. Fails soft.
"""

from __future__ import annotations

import sys
import types

import pytest

from llm_model_explorer.core import hardware


class _FakeKey:
    def __init__(self, data):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeWinreg:
    HKEY_LOCAL_MACHINE = 0

    def __init__(self, subkeys):
        self._subkeys = subkeys
        self._names = list(subkeys)

    def OpenKey(self, parent, name):
        if parent == self.HKEY_LOCAL_MACHINE:
            return _FakeKey(self._subkeys)
        if isinstance(parent, _FakeKey) and parent._data is self._subkeys and name in self._subkeys:
            return _FakeKey(self._subkeys[name])
        raise OSError("key not found")

    def EnumKey(self, key, index):
        if isinstance(key, _FakeKey) and key._data is self._subkeys and index < len(self._names):
            return self._names[index]
        raise OSError("no more keys")

    def QueryValueEx(self, key, name):
        data = key._data
        if isinstance(data, dict) and name in data and not isinstance(data.get(name), dict):
            return (data[name], 1)
        raise OSError("no value")


@pytest.fixture
def fake_winreg(monkeypatch):
    def install(subkeys):
        fake = _FakeWinreg(subkeys)
        monkeypatch.setitem(sys.modules, "winreg", fake)
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
        return fake

    return install


class TestWindowsGpuNames:
    def test_non_windows_returns_empty(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
        assert hardware.windows_gpu_names() == []

    def test_parses_name_and_vram(self, fake_winreg):
        fake_winreg({
            "0000": {"DriverDesc": "AMD Radeon RX 7900 XTX", "HardwareInformation.qwMemorySize": 24 * 1024**3},
            "0001": {"DriverDesc": "Intel(R) Arc(TM) A770 Graphics", "HardwareInformation.qwMemorySize": 16 * 1024**3},
        })
        adapters = hardware.windows_gpu_names()
        assert adapters[0] == ("AMD Radeon RX 7900 XTX", 24 * 1024**3)
        assert adapters[1][0] == "Intel(R) Arc(TM) A770 Graphics"

    def test_skips_non_numeric_and_empty(self, fake_winreg):
        fake_winreg({
            "Properties": {"DriverDesc": "not an adapter"},
            "0000": {"DriverDesc": "  "},
            "0001": {"DriverDesc": "NVIDIA GeForce RTX 4090"},
        })
        adapters = hardware.windows_gpu_names()
        assert adapters == [("NVIDIA GeForce RTX 4090", None)]

    def test_missing_vram_is_none(self, fake_winreg):
        fake_winreg({"0000": {"DriverDesc": "AMD Radeon RX 6700 XT"}})
        assert hardware.windows_gpu_names() == [("AMD Radeon RX 6700 XT", None)]

    def test_fail_soft_on_registry_error(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")

        class Boom:
            HKEY_LOCAL_MACHINE = 0

            def OpenKey(self, *a):
                raise OSError("denied")

        monkeypatch.setitem(sys.modules, "winreg", Boom())
        assert hardware.windows_gpu_names() == []


class TestDetectWindowsGpu:
    def _monitor(self):
        m = hardware.HardwareMonitor.__new__(hardware.HardwareMonitor)
        m.nvidia_available = m.amd_available = m.apple_available = m.intel_available = False
        m.gpu_name = "No GPU detected"
        m.gpu_count = 0
        m._windows_vram_bytes = None
        return m

    def test_detects_amd(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hardware, "windows_gpu_names", lambda: [("AMD Radeon RX 7900 XTX", 24 * 1024**3)])
        m = self._monitor()
        m._detect_windows_gpu()
        assert m.amd_available is True
        assert m.gpu_name == "AMD Radeon RX 7900 XTX"
        assert m.gpu_count == 1
        assert m._windows_vram_bytes == 24 * 1024**3

    def test_detects_intel(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hardware, "windows_gpu_names", lambda: [("Intel(R) Arc(TM) A770 Graphics", 16 * 1024**3)])
        m = self._monitor()
        m._detect_windows_gpu()
        assert m.intel_available is True

    def test_detects_nvidia(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hardware, "windows_gpu_names", lambda: [("NVIDIA GeForce RTX 4090", 24 * 1024**3)])
        m = self._monitor()
        m._detect_windows_gpu()
        assert m.nvidia_available is True

    def test_skips_integrated_and_unknown(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hardware, "windows_gpu_names", lambda: [("Microsoft Basic Display Adapter", None)])
        m = self._monitor()
        m._detect_windows_gpu()
        assert not (m.nvidia_available or m.amd_available or m.intel_available)
        assert m.gpu_name == "No GPU detected"

    def test_non_windows_noop(self, monkeypatch):
        monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
        m = self._monitor()
        m._detect_windows_gpu()
        assert not (m.nvidia_available or m.amd_available or m.intel_available)


class TestSpecsVramFallback:
    def test_registry_vram_populates_total(self, monkeypatch):
        m = hardware.HardwareMonitor.__new__(hardware.HardwareMonitor)
        m.nvidia_available = m.apple_available = m.intel_available = False
        m.amd_available = True
        m.gpu_name = "AMD Radeon RX 7900 XTX"
        m.gpu_count = 1
        m.cpu_name = "CPU"
        m.cpu_cores = 8
        m._amd_vram_raw = None
        m._windows_vram_bytes = 24 * 1024**3
        m._mem_bandwidth_gb_s = 0.0
        monkeypatch.setattr(hardware, "_virtual_memory", lambda: types.SimpleNamespace(total=64 * 1024**3, available=32 * 1024**3))
        monkeypatch.setattr(hardware, "detect_gpu_vendor", lambda monitor: "amd")
        specs = m.get_specs()
        assert specs["vram_total"] == pytest.approx(24.0)
        assert specs["vram_total_all"] == pytest.approx(24.0)
        assert specs["vram_free"] == pytest.approx(24.0)  # documented idle approximation
        assert specs["backend"] == "rocm"
