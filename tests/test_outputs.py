"""Exercise the actual CLI boundaries, including old names for read-only inputs."""

import json
from pathlib import Path

import pytest

from getqldpc import __version__, cli
from getqldpc.benchmark import save_benchmark_artifacts
from getqldpc.outputs import prepare_output


def test_cli_preflights_all_paths_before_search(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.JointCircuitDecoderOptimizer, "run", lambda *_: pytest.fail("Started search"))
    previous = tmp_path / "bb_36_projective_si1000_optimization_trace.json"
    previous.write_bytes(b"keep this run")
    with pytest.raises(SystemExit) as error:
        cli.main(["--output-dir", str(tmp_path), "--rounds", "5", "--seed", "123"])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_bytes() == b"keep this run"


@pytest.mark.parametrize("overwrite", [False, True])
def test_published_outputs_protected_even_with_overwrite(tmp_path, monkeypatch, overwrite):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src/getqldpc").mkdir(parents=True)
    path = tmp_path / "results"
    path.mkdir()
    old = path / "existing.json"
    old.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="read-only"):
        prepare_output(path / "archive", ["new.png"], overwrite=overwrite)
    with pytest.raises(ValueError, match="read-only"):
        save_benchmark_artifacts([], path, "existing", overwrite=overwrite)
    with pytest.raises(SystemExit):
        cli.main(["--output-dir", "results", *(["--overwrite"] if overwrite else [])])
    assert old.read_bytes() == b"preserve"
    assert list(path.iterdir()) == [old]


def test_explicit_replacement_is_scoped_to_known_targets(tmp_path):
    data, table = save_benchmark_artifacts([], tmp_path)
    other = tmp_path / "other.md"
    other.write_bytes(b"keep")
    table.write_bytes(b"old")
    with pytest.raises(ValueError, match="overwrite"):
        save_benchmark_artifacts([], tmp_path)
    assert table.read_bytes() == b"old"
    save_benchmark_artifacts([], tmp_path, overwrite=True)
    assert data.read_bytes() == b"[]" and table.read_bytes() != b"old" and other.read_bytes() == b"keep"
    with pytest.raises(ValueError, match="filename"):
        save_benchmark_artifacts([], tmp_path, "../escape", overwrite=True)


@pytest.mark.parametrize("options", [
    ["--decoder", "relay", "--adaptive"],
    ["--decoder", "relay", "--decoder", "relay"],
    ["--decoder", "relay", "--encoding-mode", "coherent_verified"],
    ["--decoder", "memory", "--code", "bb_18"],
    ["--seed", "-1"],
])
def test_reject_incompatible_options_before_creating_output(tmp_path, monkeypatch, options):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(options)
    assert error.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.benchmark
def test_fixed_cli_skips_search_and_records_each_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.JointCircuitDecoderOptimizer, "run", lambda *_: pytest.fail("Started search"))
    args = ["--code", "bb_18", "--decoder", "relay", "--decoder", "bp-osd",
            "--max-shots", "5", "--p-values", ".002"]
    for seed in (12, 13):
        assert cli.main(args + ["--seed", str(seed)]) == 0
    paths = list((tmp_path / "runs").iterdir())
    assert len(paths) == 2 and not (tmp_path / "results").exists()
    seen = set()
    for directory in paths:
        detail, = directory.glob("*_run.json")
        info = json.loads(detail.read_text("utf-8"))
        seen.add(info["arguments"]["seed"])
        assert info["environment"]["getqldpc"] == __version__
        assert "stage1_history" not in info and "schedule_params" in info
        report, = directory.glob("*_fixed.json")
        rows = json.loads(report.read_text("utf-8"))
        assert [r["label"] for r in rows] == ["relay", "bp-osd"]
        assert all(r["schedule_depth"] == 12 for r in rows)
        assert len(list(directory.iterdir())) == 4
    assert seen == {12, 13}


@pytest.mark.archive
def test_scaling_analysis_keeps_published_report_read_only(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    import compare_scaling

    monkeypatch.chdir(tmp_path)
    source = root / "results/continuous_v120/scaling"
    previous = (source / "report.json").read_bytes()
    output = compare_scaling.analyze(source)
    assert output.resolve().parent == tmp_path.resolve() / "runs"
    assert (source / "report.json").read_bytes() == previous
    report = json.loads((output / "report.json").read_text("utf-8"))
    assert report["shots_sha256"] == json.loads(previous)["shots_sha256"]
    assert (output / "scaling.png").read_bytes().startswith(b"\x89PNG")
