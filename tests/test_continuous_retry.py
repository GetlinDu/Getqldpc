"""Only cheaper same-syndrome retries can revise a committed prefix."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import getqldpc as q
from getqldpc import ablation, cli
from getqldpc.continuous import _choose
from getqldpc.transfer import memory_map


@pytest.mark.parametrize("stage,expected_cost,alternative,accepted,tried", [
    (0, 2., [1, 0], False, False),  # plain BP
    (1, 2., [1, 0], False, False),  # Relay
    (2, 8., [1, 0], False, False),  # below the gate
    (2, 6., [0, 0], False, True),   # cheap but infeasible
    (2, 6., [0, 1], False, True),   # same cost
    (2, 6., [1, 0], True, True),    # valid and cheaper at the gate
])
def test_retry_requires_post_cost_and_parity(stage, expected_cost, alternative, accepted, tried):
    old = np.array([0, 1], np.uint8)
    new = np.array(alternative, np.uint8)
    graph = SimpleNamespace(prior_llrs=np.array([1., 5.]), h_dem=np.ones((1, 2), np.uint8))
    dec = SimpleNamespace(dem=graph, _expected_cost=expected_cost, _cost_scale=2.,
                          decode_detailed=Mock(return_value=(None, old, stage)))
    alt = SimpleNamespace(decode_detailed=Mock(return_value=(None, new)))
    hard, retried, changed = _choose(dec, alt, np.ones(1, np.uint8))
    np.testing.assert_array_equal(hard, new if accepted else old)
    assert retried == tried == alt.decode_detailed.called
    assert changed == accepted


def test_automatic_retry_is_limited_to_adaptive_refined_plans():
    code = q.AVAILABLE_PRESETS["bb_36"]()
    schedule = q.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    config = q.make_refined_relay_lsd_config(distance=6)
    with pytest.raises(ValueError, match="retry"):
        q.ContinuousWindowDecoder(code, schedule, retry=True)
    for kwargs, enabled in [({}, True), ({"max_width": 6}, False), ({"retry": False}, False),
                            ({"max_width": 6, "retry": True}, True)]:
        plan = q.ContinuousWindowDecoder(code, schedule, config, noise=q.NoiseModelConfig(p=.004), **kwargs)
        assert plan.retry is enabled
        _, dec, other = plan._template(0, 6, False, False)
        if enabled:
            assert dec.dem is other.dem and other.config.relay_legs == 0
            assert other.config.bp_max_iter == 9 and other.config.bp_damping == .1
            assert not other.config.refine_recovery and config.refine_recovery
            assert not other.config.cycle4_rebound_only and not other.config.cycle4_window
            np.testing.assert_array_equal(other.chk_order, dec.chk_order[::-1])
            np.testing.assert_array_equal(other.var_alphas, np.full(dec.dem.num_faults, .6))
        else:
            assert other is None
        plan.close()


def test_bb288_transfers_existing_prior_and_refined_config(monkeypatch, tmp_path):
    code = q.AVAILABLE_PRESETS["bb_288"]()
    assert code.nominal_distance == 18 and code.max_check_weight == 6 and code.k == 12
    assert q.build_bb_algebraic_schedule(code, *ablation.ARCHIVED).verify(code)[0]
    priors = np.array([.01, .05])
    assert memory_map(18, priors, 864) == memory_map(12, priors, 864)
    evaluate = Mock(return_value=Mock(fitted_effective_distance=None))
    result = Mock(stage1_history=[], stage2_history=[])
    result.summary_dict.return_value = {}
    result.optimized_schedule.params = {}
    monkeypatch.setattr(cli.JointCircuitDecoderOptimizer, "run", lambda *_: result)
    monkeypatch.setattr(cli, "evaluate_pipeline_curve", evaluate)
    monkeypatch.setattr(cli, "save_benchmark_artifacts", Mock(return_value=("data", "table")))
    monkeypatch.setattr(cli, "plot_codesign_comparison", Mock())
    assert cli.main(["--code", "bb_288", "--refined", "--output-dir", str(tmp_path)]) == 0
    assert evaluate.call_args_list[-1].kwargs["decoder_config"] == q.make_refined_relay_lsd_config(distance=18)
