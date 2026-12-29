"""Run the documented entry points without depending on the caller's working directory."""

from pathlib import Path
import runpy

import pytest


DEMOS = Path(__file__).resolve().parents[1] / "demos"
ARCHIVE = pytest.mark.archive


@pytest.mark.parametrize("name,expected", [
    ("quickstart", ("108 detectors", "4 logical bits", "Syndrome verified")),
    ("stream", ("capacity 576", "through block 24", "Stream and complete-record API agree")),
    pytest.param("codesign", ("W4=1,512", "W4=0", "26/3000", "0.87%"), marks=ARCHIVE),
    pytest.param("throughput", ("agree on all 256", "1.24x", "4.34x"), marks=ARCHIVE),
    pytest.param("replay", ("Shot 282", "Shot 2109", "refined correct", "refined failed",
                            "rescued 32 records and introduced 2 failures"), marks=ARCHIVE),
    pytest.param("windows", ("6,656 paired records", "1,348 failures", "-2.18 percentage points",
                             "+43.9%"), marks=ARCHIVE),
    pytest.param("scaling", ("sparse (5 failures)", "model unbracketed", "model rejected",
                             "withheld"), marks=ARCHIVE),
])
def test_demo(name, expected, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(DEMOS / f"{name}.py"), run_name="__main__")
    output = " ".join(capsys.readouterr().out.split())
    for value in expected:
        assert value in output
    assert not list(tmp_path.iterdir())
