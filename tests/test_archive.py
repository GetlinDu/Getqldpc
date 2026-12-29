"""Study storage and CLI behavior without the published datasets."""

import json

import numpy as np
import pytest

from getqldpc import ablation, archive


def test_report_round_trip_and_safe_replacement(tmp_path):
    report = {"study": "example", "getqldpc": "a recorded release"}
    archive.save_report(tmp_path, report, {"dets": [1, 0, 0]})
    assert report == archive.load_report(tmp_path)
    assert report["getqldpc"] == "a recorded release"
    assert report["schema_version"] == 1
    assert set(archive.environment_versions()) <= report.keys()
    with archive.open_archive(tmp_path, report) as arrays:
        np.testing.assert_array_equal(arrays["dets"], [1, 0, 0])
    with pytest.raises(ValueError, match="overwrite"):
        archive.save_report(tmp_path, {}, {"dets": [0]})
    with pytest.raises(ValueError, match="pickle"):
        archive.save_report(tmp_path, {}, {"objects": [None]}, overwrite=True)
    with pytest.raises(ValueError):
        archive.save_report(tmp_path, {"bad": float("nan")}, {"dets": [0]}, overwrite=True)
    assert report == archive.load_report(tmp_path)
    with archive.open_archive(tmp_path, report) as arrays:
        np.testing.assert_array_equal(arrays["dets"], [1, 0, 0])
    archive.save_report(tmp_path, {}, {"dets": [0]}, overwrite=True)
    with pytest.raises(ValueError, match="checksum"):
        archive.open_archive(tmp_path, report)


@pytest.mark.parametrize("bad", [[], {"schema_version": 2}, {"schema_version": True}])
def test_invalid_or_unknown_report_schema(tmp_path, bad):
    (tmp_path / "report.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        archive.load_report(tmp_path)


@pytest.mark.parametrize("action", ["plot", "replay"])
@pytest.mark.parametrize("report", [{}, {"study": "unknown"}, {"study": "continuous", "cells": [{}]}])
def test_unrecognized_or_incomplete_reports_give_cli_errors(tmp_path, capsys, action, report):
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        ablation.main([action, "--output-dir", str(tmp_path)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "study" in err or "compare_continuous.py" in err


def test_run_checks_all_destinations_before_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "_measure", lambda *_: pytest.fail("Started measurement"))
    (tmp_path / "comparison.png").write_bytes(b"previous figure")
    with pytest.raises(SystemExit):
        ablation.main(["run", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "shots.npz").exists()
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        ablation.run_ablation(tmp_path)


def test_default_runs_are_independent_and_replayable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["run", "--code", "bb_18", "--p-values", "0.006", "--rounds", "1",
            "--seeds", "1", "--shots-per-seed", "4", "--extra-d7", "0"]
    assert ablation.main(args) == 0
    assert ablation.main(args) == 0
    first, second = sorted((tmp_path / "runs").iterdir())
    report = archive.load_report(first)
    assert report["study"] == "ablation"
    assert report["schema_version"] == archive.SCHEMA_VERSION
    assert ablation.replay(first, all_shots=True)["checked"] == 3 * 6 * 4
    assert (second / "comparison.png").is_file()


def test_plot_checks_companions_before_rendering(tmp_path):
    (tmp_path / "report.json").write_text('{"study":"memory","shots_sha256":"A"}', encoding="utf-8")
    (tmp_path / "diagnostics.json").write_text('{"shots_sha256":"B"}', encoding="utf-8")
    with pytest.raises(SystemExit):
        ablation.main(["plot", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "comparison.png").exists()


def test_platform_roundoff_is_limited_to_the_paired_probability():
    effect = {"shots": 8192, "delta": -0.0013427734375, "p_value": 0.48711706729559423}
    # Same SciPy calculation on Windows and Linux in the W6 control.
    linux = dict(effect, p_value=0.48711706729559334)
    assert archive.summaries_match({"w6": effect}, {"w6": linux})
    for change in ({"shots": 8193}, {"delta": effect["delta"] + 1e-16},
                   {"p_value": .48712}, {"unexpected": 1}):
        assert not archive.summaries_match(effect, dict(linux, **change))
    assert not archive.summaries_match({"p_value": 1e-40}, {"p_value": 0.0})
