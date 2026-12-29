"""Getqldpc (`getqldpc`): Fault-Tolerant QLDPC Encoding Circuit & Decoder Co-Design."""

from .codes import (
    AVAILABLE_PRESETS,
    CSSCode,
    build_bivariate_bicycle_code,
    build_generalized_bicycle_code,
    build_hypergraph_product_code,
)
from .codesign import CoDesignConfig, CoDesignResult, JointCircuitDecoderOptimizer
from .decoder import (
    CoDesignedQLDPCDecoder,
    DecoderConfig,
    make_accuracy_relay_lsd_config,
    make_adaptive_relay_lsd_config,
    make_baseline_bplsd_config,
    make_baseline_bposd_config,
    make_codesigned_relay_lsd_config,
    make_guarded_relay_lsd_config,
    make_posterior_relay_lsd_config,
    make_calibrated_relay_lsd_config,
    make_transfer_relay_lsd_config,
    make_memory_relay_lsd_config,
    make_refined_relay_lsd_config,
)
from .dem_analysis import DEMHypergraph, DEMTopologicalReport, analyze_dem_topology
from .encoding import (
    NoiseModelConfig,
    SyndromeSchedule,
    compile_coherent_verified_circuit,
    build_bb_algebraic_schedule,
    compile_projective_encoding_circuit,
    synthesize_coherent_encoder,
)
from .window import SlidingWindowDecoder, WindowCommit, WindowStream, projective_round_sizes
from .continuous import ContinuousCommit, ContinuousStream, ContinuousWindowDecoder

from .api import DECODER_PRESETS, create_decoder, decoder_config, load_code, predict

__version__ = "1.3.0"

__all__ = [
    "__version__",
    "load_code",
    "DECODER_PRESETS",
    "decoder_config",
    "create_decoder",
    "predict",
    "AVAILABLE_PRESETS",
    "CSSCode",
    "build_bivariate_bicycle_code",
    "build_generalized_bicycle_code",
    "build_hypergraph_product_code",
    "NoiseModelConfig",
    "SyndromeSchedule",
    "build_bb_algebraic_schedule",
    "compile_projective_encoding_circuit",
    "compile_coherent_verified_circuit",
    "synthesize_coherent_encoder",
    "DEMHypergraph",
    "DEMTopologicalReport",
    "analyze_dem_topology",
    "DecoderConfig",
    "SlidingWindowDecoder",
    "ContinuousWindowDecoder",
    "ContinuousCommit",
    "ContinuousStream",
    "WindowCommit",
    "WindowStream",
    "projective_round_sizes",
    "make_accuracy_relay_lsd_config",
    "CoDesignedQLDPCDecoder",
    "make_adaptive_relay_lsd_config",
    "make_baseline_bposd_config",
    "make_baseline_bplsd_config",
    "make_codesigned_relay_lsd_config",
    "make_guarded_relay_lsd_config",
    "make_posterior_relay_lsd_config",
    "make_calibrated_relay_lsd_config",
    "make_transfer_relay_lsd_config",
    "make_memory_relay_lsd_config",
    "make_refined_relay_lsd_config",
    "CoDesignConfig",
    "CoDesignResult",
    "JointCircuitDecoderOptimizer",
]
