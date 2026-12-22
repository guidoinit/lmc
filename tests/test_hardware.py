"""Test del rilevamento GPU (NVIDIA CUDA / AMD ROCm / Apple MPS) e dell'offload."""
from __future__ import annotations

import json
import sys
import types

import pytest

from lmc import backends, hardware


def _nvidia_info(two_gpus: bool = False) -> dict:
    devices = [{
        "index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia",
        "backend": "cuda", "memory_total": 24 * 1024 ** 3,
    }]
    if two_gpus:
        devices.append({
            "index": 1, "name": "NVIDIA GeForce RTX 4080", "vendor": "nvidia",
            "backend": "cuda", "memory_total": 16 * 1024 ** 3,
        })
    return {
        "installed": True, "version": "2.6.0", "cuda": "12.4", "hip": None,
        "gpu_backend": "cuda", "cuda_available": True, "device_count": len(devices),
        "devices": devices, "mps_built": False, "mps_available": False,
    }


def _rocm_info() -> dict:
    return {
        "installed": True, "version": "2.6.0+rocm6.3", "cuda": None, "hip": "6.3.42131",
        "gpu_backend": "rocm", "cuda_available": True, "device_count": 1,
        "devices": [{
            "index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd",
            "backend": "rocm", "memory_total": 24 * 1024 ** 3,
        }],
        "mps_built": False, "mps_available": False,
    }


def _cpu_mps_info() -> dict:
    return {
        "installed": True, "version": "2.6.0", "cuda": None, "hip": None,
        "gpu_backend": None, "cuda_available": False, "device_count": 0,
        "devices": [], "mps_built": True, "mps_available": True,
    }


def test_vendor_from_name():
    assert hardware.vendor_from_name("NVIDIA GeForce RTX 4090") == "nvidia"
    assert hardware.vendor_from_name("AMD Radeon RX 7900 XTX") == "amd"
    assert hardware.vendor_from_name("Apple M3 Max") == "apple"
    assert hardware.vendor_from_name("Some Accelerator") == "other"
    assert hardware.vendor_from_name(None) == "other"


def test_env_n_gpu_layers(monkeypatch):
    monkeypatch.delenv("LMC_N_GPU_LAYERS", raising=False)
    assert hardware.env_n_gpu_layers() is None
    monkeypatch.setenv("LMC_N_GPU_LAYERS", "12")
    assert hardware.env_n_gpu_layers() == 12
    monkeypatch.setenv("LMC_N_GPU_LAYERS", " -1 ")
    assert hardware.env_n_gpu_layers() == -1
    monkeypatch.setenv("LMC_N_GPU_LAYERS", "non-numero")
    assert hardware.env_n_gpu_layers() is None


def test_resolve_device_nvidia_cuda():
    info = _nvidia_info(two_gpus=True)
    r = hardware.resolve_device("auto", info=info, allow_mps=False)
    assert r["device"] == "cuda" and r["backend"] == "cuda" and r["vendor"] == "nvidia"
    assert "RTX 4090" in r["label"] and r["note"] is None
    assert hardware.resolve_device("gpu", info=info)["device"] == "cuda"
    assert hardware.resolve_device("cuda:1", info=info)["device"] == "cuda:1"
    assert "RTX 4080" in hardware.resolve_device("cuda:1", info=info)["label"]
    out = hardware.resolve_device("cuda:5", info=info)
    assert out["device"] == "cpu" and "non disponibile" in out["note"]
    out = hardware.resolve_device("rocm", info=info)
    assert out["device"] == "cpu" and "NVIDIA" in out["note"]


def test_resolve_device_amd_rocm():
    info = _rocm_info()
    for pref in ("auto", "cuda", "rocm", "hip", "amd"):
        r = hardware.resolve_device(pref, info=info)
        assert r["device"] == "cuda", pref
        assert r["backend"] == "rocm" and r["vendor"] == "amd", pref
        assert "RX 7900 XTX" in r["label"] and "ROCm" in r["label"]
    assert hardware.resolve_device("cpu", info=info)["device"] == "cpu"


def test_resolve_device_fallbacks():
    cpu = {
        "installed": True, "version": "2.6.0", "cuda": None, "hip": None,
        "gpu_backend": None, "cuda_available": False, "device_count": 0,
        "devices": [], "mps_built": False, "mps_available": False,
    }
    assert hardware.resolve_device("auto", info=cpu)["device"] == "cpu"
    out = hardware.resolve_device("cuda", info=cpu)
    assert out["device"] == "cpu" and "CUDA" in out["note"]
    out = hardware.resolve_device("rocm", info=cpu)
    assert out["device"] == "cpu" and "ROCm" in out["note"]
    out = hardware.resolve_device("sconosciuto", info=cpu)
    assert out["device"] == "cpu" and "non riconosciuto" in out["note"]

    # ROCm installato ma nessuna GPU AMD visibile
    rocm_empty = {**_rocm_info(), "cuda_available": False, "device_count": 0, "devices": []}
    out = hardware.resolve_device("auto", info=rocm_empty)
    assert out["device"] == "cpu"


def test_resolve_device_mps_gating():
    info = _cpu_mps_info()
    # auto resta CPU (MPS sperimentale e disattivato di default)
    auto = hardware.resolve_device("auto", info=info, allow_mps=True)
    assert auto["device"] == "cpu" and auto["note"] is None
    out = hardware.resolve_device("mps", info=info, allow_mps=False)
    assert out["device"] == "cpu" and "LMC_ALLOW_MPS" in out["note"]
    assert hardware.resolve_device("mps", info=info, allow_mps=True)["device"] == "mps"
    assert hardware.resolve_device("gpu", info=info, allow_mps=True)["device"] == "mps"
    assert hardware.resolve_device("gpu", info=info, allow_mps=False)["device"] == "cpu"


def test_hardware_summary_shape_and_hints(monkeypatch):
    nvidia = _nvidia_info()
    monkeypatch.setattr(hardware, "torch_info", lambda force=False: nvidia)
    monkeypatch.setattr(hardware, "llama_cpp_info", lambda force=False: {
        "available": True, "version": "0.3.0", "gpu_offload": True,
        "max_devices": 2, "n_gpu_layers_default": -1,
    })
    monkeypatch.setattr(hardware, "driver_info", lambda force=False: {
        "nvidia_smi": True, "nvidia_smi_gpus": [{"name": "RTX 4090", "memory_total": 1, "driver": "550"}],
        "amd_smi": False, "rocm_smi": False, "rocminfo": False, "amd_kfd": False,
    })
    hardware.clear_cache()
    try:
        s = hardware.hardware_summary(force=True)
        assert s["backend"] == "cuda" and s["vendor"] == "nvidia"
        assert s["training"]["device"] == "cuda"
        assert s["devices"][0]["name"] == "NVIDIA GeForce RTX 4090"
        assert s["llama_cpp"]["gpu_offload"] is True
        assert s["hints"] == []
        assert json.loads(json.dumps(s))["torch"]["cuda"] == "12.4"

        # AMD rilevata via driver ma PyTorch senza ROCm -> suggerimento
        cpu = {
            "installed": True, "version": "2.6.0", "cuda": None, "hip": None,
            "gpu_backend": None, "cuda_available": False, "device_count": 0,
            "devices": [], "mps_built": False, "mps_available": False,
        }
        hints = hardware._build_hints(cpu, {"available": True, "gpu_offload": False},
                                      {"amd_smi": True, "rocm_smi": False, "rocminfo": False,
                                       "amd_kfd": False}, [])
        assert any("ROCm" in h for h in hints)
        assert any("llama-cpp-python" in h for h in hints)
    finally:
        hardware.clear_cache()


def test_hardware_summary_rocm_amd(monkeypatch):
    rocm = _rocm_info()
    monkeypatch.setattr(hardware, "torch_info", lambda force=False: rocm)
    monkeypatch.setattr(hardware, "llama_cpp_info", lambda force=False: {
        "available": False, "version": None, "gpu_offload": False,
        "max_devices": 0, "n_gpu_layers_default": 0,
    })
    monkeypatch.setattr(hardware, "driver_info", lambda force=False: {
        "nvidia_smi": False, "nvidia_smi_gpus": [], "amd_smi": True,
        "rocm_smi": False, "rocminfo": False, "amd_kfd": True,
    })
    hardware.clear_cache()
    try:
        s = hardware.hardware_summary(force=True)
        assert s["backend"] == "rocm" and s["vendor"] == "amd"
        assert s["torch"]["hip"] == "6.3.42131"
        assert s["training"]["device"] == "cuda"
        assert any("llama-cpp-python" in h for h in s["hints"])
    finally:
        hardware.clear_cache()


def test_llama_n_gpu_layers_precedence(monkeypatch):
    monkeypatch.delenv("LMC_N_GPU_LAYERS", raising=False)
    monkeypatch.setattr(hardware, "llama_cpp_info", lambda force=False: {"n_gpu_layers_default": -1})
    assert backends._llama_n_gpu_layers({"n_gpu_layers": 12}) == 12
    assert backends._llama_n_gpu_layers({"num_gpu": 4}) == 4
    assert backends._llama_n_gpu_layers({"n_gpu_layers": "auto"}) == -1
    assert backends._llama_n_gpu_layers({}) == -1
    monkeypatch.setenv("LMC_N_GPU_LAYERS", "7")
    assert backends._llama_n_gpu_layers({}) == 7
    assert backends._llama_n_gpu_layers({"num_gpu": 0}) == 0
    monkeypatch.setattr(hardware, "llama_cpp_info", lambda force=False: {"n_gpu_layers_default": 0})
    monkeypatch.delenv("LMC_N_GPU_LAYERS")
    assert backends._llama_n_gpu_layers({}) == 0


def test_get_llama_passes_gpu_layers_and_falls_back(monkeypatch):
    calls: list[dict] = []

    class FakeLlama:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs.get("n_gpu_layers"):
                raise RuntimeError("GPU non disponibile")

        def close(self):
            pass

    fake_mod = types.ModuleType("llama_cpp")
    fake_mod.Llama = FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)
    backends._llama_cache.clear()
    try:
        llm = backends._get_llama("/tmp/fake.gguf", 2048, -1)
        assert llm is not None
        assert calls[0]["n_gpu_layers"] == -1 and calls[0]["n_ctx"] == 2048
        assert calls[-1]["n_gpu_layers"] == 0  # fallback CPU
        # secondo uso con stessi parametri: cache (nessuna nuova init)
        n_calls = len(calls)
        backends._get_llama("/tmp/fake.gguf", 2048, -1)
        assert len(calls) == n_calls
    finally:
        backends._llama_cache.clear()


def test_ollama_chat_passes_gpu_options(monkeypatch):
    captured: dict = {}

    class FakeResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            yield json.dumps({"message": {"content": "ciao"}, "done": True, "done_reason": "stop"})

    def fake_stream(method, url, json=None, timeout=None):
        captured["payload"] = json
        return FakeResp()

    monkeypatch.setattr(backends.httpx, "stream", fake_stream)
    events = list(backends.ollama_chat(
        "modello", [{"role": "user", "content": "x"}],
        {"temperature": 0.5, "num_gpu": 12, "main_gpu": 1},
    ))
    opts = captured["payload"]["options"]
    assert opts["num_gpu"] == 12 and opts["main_gpu"] == 1 and opts["temperature"] == 0.5
    assert any(e["type"] == "done" for e in events)
