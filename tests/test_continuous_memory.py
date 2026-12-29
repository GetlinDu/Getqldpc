"""The long-stream benchmark replays commits without a long DEM or resampling."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import getqldpc as q
from getqldpc import ablation


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import continuous_memory

    return continuous_memory


def test_short_run_and_commit_replay(study, tmp_path, monkeypatch):
    build_graph = q.DEMHypergraph.from_stim_dem

    def bounded(dem):
        assert dem.num_detectors <= 11 * 36
        return build_graph(dem)

    monkeypatch.setattr(q.DEMHypergraph, "from_stim_dem", staticmethod(bounded))
    study.measure(tmp_path, workers=2, shots=2, rounds=20, codes=["bb_36"])
    report = ablation._load_report(tmp_path)
    cell, = report["cells"]
    assert cell["detectors"] == 20 * 36 and cell["buffer_detectors"] == 8 * 36
    assert cell["reference_rounds"] == 11 and 0 < cell["templates"] <= cell["commits"]
    assert sum(cell["widths"].values()) == cell["commits"] - 2
    assert sum(cell["terminal_widths"].values()) == 2
    with ablation._open_archive(tmp_path, report) as archive:
        data = dict(archive)
    assert cell["failures"] == np.any(data["0_pred"] != data["0_obs"], axis=1).sum()
    for i in range(2):
        start, stop, seen, width, count = data[f"0_{i}_events"].T
        assert start[0] == 0 and stop[-1] == 21
        np.testing.assert_array_equal(start[1:], stop[:-1])
        assert set(width[:-1]) <= {6, 8} and width[-1] == 21 - start[-1]
        assert np.all(width <= seen - start) and np.all(seen - start <= 8)
        assert len(data[f"0_{i}_faults"]) == count.sum()
        np.testing.assert_array_equal(data[f"0_{i}_frames"][-1], data["0_pred"][i])

    monkeypatch.setattr(q, "compile_projective_encoding_circuit", lambda *a, **kw: pytest.fail("resampled"))
    assert study.replay(tmp_path, workers=1) == cell["commits"]
    # Even if the final frame and archive checksum agree, a changed prefix must fail.
    data["0_0_frames"][0, 0] ^= 1
    ablation._save_report(tmp_path, report, data, overwrite=True)
    with pytest.raises(AssertionError, match="0_0_frames"):
        study.replay(tmp_path, workers=1)


@pytest.mark.parametrize("start, observed", [(1, 1), (0, 2)])
def test_noncausal_or_skipped_commit_is_rejected(study, start, observed):
    event = SimpleNamespace(start_block=start, stop_block=1, observed_blocks=observed, width=1)
    stream = SimpleNamespace(push=lambda *args, **kwargs: (event,))
    plan = SimpleNamespace(stream=lambda: stream, max_width=8)
    with pytest.raises(ValueError, match="commitment"):
        study._trace(plan, [1, 1], np.array([0, 1]))
