"""Unit test for the GPU memory cap in src/common.py, with the CUDA calls replaced by fakes (runs on CPU)."""

import pytest
import torch

from src.common import GB, configure_gpu_memory


def fake_cuda(monkeypatch: pytest.MonkeyPatch, free_gb: float, total_gb: float) -> list[float]:
    """Pretend a GPU with free_gb of total_gb is free. Returns the list that collects the fractions set."""
    fractions = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_gb * GB, total_gb * GB))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", fractions.append)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    return fractions


def test_configure_gpu_memory_caps_at_free_minus_headroom(monkeypatch):
    fractions = fake_cuda(monkeypatch, free_gb=7.0, total_gb=8.0)
    configure_gpu_memory(headroom_gb=1.0)
    assert fractions == [pytest.approx(6.0 / 8.0)]  # (7 GB free - 1 GB headroom) / 8 GB


def test_configure_gpu_memory_refuses_when_too_little_is_free(monkeypatch):
    fake_cuda(monkeypatch, free_gb=0.5, total_gb=8.0)
    with pytest.raises(RuntimeError):
        configure_gpu_memory(headroom_gb=1.0)
