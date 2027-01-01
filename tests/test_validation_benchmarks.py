"""Protect benchmark provenance and frozen results."""

import sys

import pytest

from benchmarks import holdout_benchmark, validation_benchmark
from benchmarks.validation_holdout import build_holdout_dataset


@pytest.mark.parametrize("runner", [holdout_benchmark, validation_benchmark])
def test_existing_report_is_never_overwritten(runner, tmp_path, monkeypatch):
    report = tmp_path / "existing.json"
    report.write_text('{"historical": true}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(report)])
    with pytest.raises((SystemExit, FileExistsError)):
        runner.main()
    assert report.read_text(encoding="utf-8") == '{"historical": true}'


def test_enhanced_runner_cannot_label_itself_baseline(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--run", "baseline"])
    with pytest.raises(SystemExit):
        holdout_benchmark.main()


def test_frozen_holdout_integrity():
    holdout_benchmark.verify_dataset(build_holdout_dataset())
