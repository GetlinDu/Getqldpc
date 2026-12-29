"""Check published study formats and all archived rendering paths offline."""

from pathlib import Path

import pytest

from getqldpc import ablation, archive


pytestmark = pytest.mark.archive
RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = sorted(p.parent for p in RESULTS.rglob("report.json"))


@pytest.mark.parametrize("source", SOURCES, ids=[p.relative_to(RESULTS).as_posix() for p in SOURCES])
def test_archive_checksums_and_isolated_figures(source, tmp_path):
    report = archive.load_report(source)
    with archive.open_archive(source, report) as arrays:
        assert arrays.files
    assert ablation.main(["plot", "--input-dir", str(source), "--output-dir", str(tmp_path)]) == 0
    expected = {p.name for p in source.glob("*.png")} or {"comparison.png"}
    assert {p.name for p in tmp_path.iterdir()} == expected
    for name in expected:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")


def test_legacy_plot_redirects_published_output_and_checks_conflicts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = RESULTS / "continuous_v120" / "long"
    assert ablation.main(["plot", "--output-dir", str(source)]) == 0
    image, = (tmp_path / "runs").glob("*/comparison.png")
    image.write_bytes(b"old figure")
    args = ["plot", "--input-dir", str(source), "--output-dir", str(image.parent)]
    with pytest.raises(SystemExit):
        ablation.main(args)
    assert image.read_bytes() == b"old figure"
    assert ablation.main([*args, "--overwrite"]) == 0
    assert image.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("folder,script", [
    ("refined_v110/windows", "compare_windows.py"),
    ("continuous_v120", "compare_continuous.py"),
    ("continuous_v120/bb288", "compare_continuous.py"),
    ("continuous_v120/long", "continuous_memory.py"),
    ("continuous_v120/scaling", "compare_scaling.py"),
    ("continuous_v120/scaling/followup", "compare_scaling.py"),
])
def test_replay_gives_specialized_command(folder, script, capsys):
    source = RESULTS / folder
    with pytest.raises(SystemExit) as exc:
        ablation.main(["replay", "--input-dir", str(source)])
    assert exc.value.code == 2
    assert f'benchmarks/{script} --replay --input-dir "{source}"' in capsys.readouterr().err
