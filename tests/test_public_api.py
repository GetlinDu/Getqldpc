"""Public entry points must preserve each underlying decoder's results."""

import numpy as np
import pytest

import getqldpc as q
from getqldpc import ablation, cli


def test_named_presets_preserve_factories():
    assert cli.build_parser().parse_args(["--decoder", "relay"]).decoder == ["relay"]
    factories = {
        "bp-osd": q.make_baseline_bposd_config, "bp-lsd": q.make_baseline_bplsd_config,
        "relay": q.make_codesigned_relay_lsd_config, "adaptive": q.make_adaptive_relay_lsd_config,
        "accuracy": q.make_accuracy_relay_lsd_config, "guarded": q.make_guarded_relay_lsd_config,
        "posterior": q.make_posterior_relay_lsd_config, "calibrated": q.make_calibrated_relay_lsd_config,
        "transfer": q.make_transfer_relay_lsd_config, "memory": q.make_memory_relay_lsd_config,
        "refined": q.make_refined_relay_lsd_config,
    }
    assert set(q.DECODER_PRESETS) == factories.keys()
    for name, factory in factories.items():
        options = {"distance": 18} if name in {"memory", "refined"} else {}
        assert q.decoder_config(name, **options) == factory(**options)
    assert q.decoder_config() is not q.decoder_config()
    for name in ("refined", "memory", "unknown"):
        with pytest.raises(ValueError):
            q.decoder_config(name)
    with pytest.raises(ValueError, match="Unknown code"):
        q.load_code("bb_999")


def test_unified_predictions_leave_detailed_apis_intact():
    code = q.load_code("bb_36")
    schedule = q.build_bb_algebraic_schedule(code, *ablation.ARCHIVED)
    noise = q.NoiseModelConfig(p=.004)
    circuit = q.compile_projective_encoding_circuit(code, schedule, rounds=8, noise=noise)
    graph = q.DEMHypergraph.from_stim_dem(circuit.detector_error_model(approximate_disjoint_errors=True))
    dets = circuit.compile_detector_sampler(seed=1324).sample(3)
    config = q.decoder_config("refined", distance=6)
    full = q.create_decoder(graph, "refined", distance=6)
    sliding = q.SlidingWindowDecoder(graph, q.projective_round_sizes(code, 8), config, window_size=6)
    continuous = q.ContinuousWindowDecoder(code, schedule, config, noise=noise)
    for plan in (full, sliding, continuous):
        try:
            single = q.predict(plan, dets[0])
            batch = q.predict(plan, dets)
            np.testing.assert_array_equal(single, plan.decode_detailed(dets[0])[0])
            np.testing.assert_array_equal(single, batch[0])
            raw = plan.decode_batch(dets)
            np.testing.assert_array_equal(batch, raw[0] if plan is full else raw)
            assert batch.shape == (3, code.k)
            with pytest.raises(ValueError):
                q.predict(plan, dets[None])
        finally:
            plan.close()
