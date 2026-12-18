"""CLI smoke test: snapshot selection and auditable run metadata."""
from __future__ import annotations

import json

from myquant import runs
from myquant.cli import main
from myquant.data.build import make_snapshot
from myquant.validation.registry import config_hash


def test_cli_run_uses_snapshot_and_records_metadata(data_root, tmp_path, monkeypatch):
    make_snapshot("snap-cli", root=data_root)
    monkeypatch.setenv("MYQUANT_DATA_ROOT", str(data_root))
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")

    rc = main([
        "run", "--code", "X", "--fast", "1", "--slow", "2",
        "--start", "20240102", "--end", "20240105",
        "--run-id", "test-run", "--snapshot", "snap-cli",
    ])
    assert rc == 0
    meta = json.loads((tmp_path / "runs" / "test-run" / "meta.json").read_text())
    assert meta["snapshot"] == "snap-cli"
    assert meta["data_root"].endswith("/snapshots/snap-cli/data")
    assert meta["config_hash"] == config_hash(meta["config"])
    assert "commit" in meta and "generated_at" in meta
