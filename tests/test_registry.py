import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.validation.registry import TrialRegistry, config_hash


@pytest.fixture()
def reg(tmp_path):
    return TrialRegistry(tmp_path / "trials.jsonl")


def test_log_and_count(reg):
    reg.log({"k": 1}, {"sharpe": 0.5}, strategy="s")
    reg.log({"k": 2}, {"sharpe": 0.8}, strategy="s")
    assert reg.n_trials("s") == 2


def test_duplicate_config_counted_once(reg):
    reg.log({"k": 1}, {"sharpe": 0.5}, strategy="s")
    reg.log({"k": 1}, {"sharpe": 0.5}, strategy="s")     # 同配置重跑
    assert reg.n_trials("s") == 1, "同配置只应记一次，否则 DSR 的 N 会被夸大"


def test_failed_trials_still_count(reg):
    reg.log({"k": 1}, ok=False, strategy="s")
    reg.log({"k": 2}, ok=True, strategy="s")
    assert reg.n_trials("s") == 2, "失败也必须计入尝试次数"


def test_best_and_hash(reg):
    reg.log({"k": 1}, {"sharpe": 0.5}, strategy="s")
    reg.log({"k": 2}, {"sharpe": 0.9}, strategy="s")
    assert reg.best("s")["metrics"]["sharpe"] == 0.9
    assert config_hash({"a": 1}) == config_hash({"a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_default_path_follows_data_root(monkeypatch, tmp_path):
    monkeypatch.delenv("PA_DATA_ROOT", raising=False)
    monkeypatch.setenv("MYQUANT_DATA_ROOT", str(tmp_path / "data"))
    reg = TrialRegistry()
    assert reg.path == tmp_path / "data" / "trials.jsonl"
