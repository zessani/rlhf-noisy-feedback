"""Unit tests for src/common.py: the GPU memory cap (CUDA calls faked, runs on CPU) and the finished-run check."""

import json

import pytest
import torch

from src.common import GB, already_finished, configure_gpu_memory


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


def test_already_finished(tmp_path):
    run_cfg = {"method": "ppo", "seed": 0}
    assert not already_finished(tmp_path, run_cfg)
    (tmp_path / "run_config.json").write_text(json.dumps({"run": run_cfg, "base": {}}))
    (tmp_path / "eval_metrics.json").write_text("{}")
    assert already_finished(tmp_path, run_cfg)
    with pytest.raises(ValueError):  # same run name, edited config: must not be skipped silently
        already_finished(tmp_path, {"method": "ppo", "seed": 0, "ppo": {"total_steps": 5}})
