"""Convenience entry points shared by Python callers and the command line."""

import numpy as np

from . import decoder
from .codes import AVAILABLE_PRESETS, CSSCode
from .dem_analysis import DEMHypergraph


# Registration order is also the historical co-design comparison order.
_FACTORIES = {
    "bp-osd": decoder.make_baseline_bposd_config,
    "bp-lsd": decoder.make_baseline_bplsd_config,
    "relay": decoder.make_codesigned_relay_lsd_config,
    "adaptive": decoder.make_adaptive_relay_lsd_config,
    "accuracy": decoder.make_accuracy_relay_lsd_config,
    "guarded": decoder.make_guarded_relay_lsd_config,
    "posterior": decoder.make_posterior_relay_lsd_config,
    "calibrated": decoder.make_calibrated_relay_lsd_config,
    "transfer": decoder.make_transfer_relay_lsd_config,
    "memory": decoder.make_memory_relay_lsd_config,
    "refined": decoder.make_refined_relay_lsd_config,
}
DECODER_PRESETS = tuple(_FACTORIES)


def load_code(name: str) -> CSSCode:
    """Build a fresh code by its preset name."""
    if name not in AVAILABLE_PRESETS:
        raise ValueError(f"Unknown code {name!r}. Choose from {', '.join(AVAILABLE_PRESETS)}")
    return AVAILABLE_PRESETS[name]()


def decoder_config(preset: str = "relay", *, distance: int | None = None) -> decoder.DecoderConfig:
    """Resolve a preset, requiring the nominal BB distance for Memory and Refined."""
    if preset not in _FACTORIES:
        raise ValueError(f"Unknown decoder {preset!r}. Choose from {', '.join(DECODER_PRESETS)}")
    if preset in ("memory", "refined"):
        return _FACTORIES[preset](distance=distance)
    return _FACTORIES[preset]()


def create_decoder(
    graph: DEMHypergraph, preset: str = "relay", *, distance: int | None = None, seed: int = 2026,
) -> decoder.CoDesignedQLDPCDecoder:
    """Build a full-record decoder for a compiled detector graph. Close after use."""
    return decoder.CoDesignedQLDPCDecoder(graph, decoder_config(preset, distance=distance), seed=seed)


def predict(plan, syndromes: np.ndarray) -> np.ndarray:
    """Return just the logical bits for one record or a batch, preserving the shot axis.

    Works with full-record, sliding-window and continuous decoders. Use the original
    decode_detailed or decode_batch methods for implementation-specific diagnostics.
    """
    records = np.asarray(syndromes)
    if records.ndim == 1:
        return plan.decode_detailed(records)[0]
    if records.ndim != 2:
        raise ValueError("Expected one detector record or a two-dimensional batch")
    result = plan.decode_batch(records)
    return result[0] if isinstance(result, tuple) else result
