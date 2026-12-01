"""Stage I spatial codec variants with a 3-bit per-frame 32x32 latent."""

import torch
from torch import nn


NAME = "spatial32c32"
CHANNELS = 32
WIDE_NAME = "spatial32c64"
VARIANT_CHANNELS = {NAME: CHANNELS, WIDE_NAME: 64}


class Spatial32Codec(nn.Module):
    def __init__(self, source, channels):
        super().__init__()
        self.spatial_encoder = source.spatial_encoder
        self.spatial_decoder = source.spatial_decoder
        self.to_latent = nn.Conv2d(72, channels, kernel_size=1)
        self.from_latent = nn.Conv2d(channels, 72, kernel_size=1)
        self.quantizer = source.individual_quantizer

    def forward(self, video):
        if video.ndim != 5 or video.shape[1:] != (4, 3, 256, 256):
            raise ValueError("Spatial32 requires [B,4,3,256,256]")
        features = self.spatial_encoder(video.flatten(0, 1))
        latent = self.to_latent(features)
        received = self.quantizer(latent)
        result = self.spatial_decoder(self.from_latent(received)).reshape_as(video)
        with torch.no_grad():
            saturated = ((latent < -1) | (latent > 1)).float().mean().item()
        return result, result.new_zeros(()), {"common": 0.0, "individual": saturated}


def expand_c32_weights(model, state):
    initialized = model.state_dict()
    # New encoder channels keep their random initialization. Zero the new decoder
    # columns so the initial reconstruction uses the original 32 channels.
    return {
        **state,
        "to_latent.weight": torch.cat((state["to_latent.weight"], initialized["to_latent.weight"][CHANNELS:]), dim=0),
        "to_latent.bias": torch.cat((state["to_latent.bias"], initialized["to_latent.bias"][CHANNELS:]), dim=0),
        "from_latent.weight": torch.cat((state["from_latent.weight"],
                                         torch.zeros_like(initialized["from_latent.weight"][:, CHANNELS:])), dim=1),
    }


def register(runner):
    original_build = runner.build_model
    original_initialize = runner.initialize_trunk
    original_budget = runner.budget

    def build(codec, variant):
        if variant in VARIANT_CHANNELS:
            return Spatial32Codec(original_build(codec, "baseline"), VARIANT_CHANNELS[variant])
        return original_build(codec, variant)

    def initialize(model, checkpoint):
        if not isinstance(model, Spatial32Codec):
            return original_initialize(model, checkpoint)
        if checkpoint["config"]["model_variant"] != runner.BASE_MODEL:
            raise ValueError("Spatial32 initialization requires an original Step40/56 checkpoint")
        for prefix in ("spatial_encoder", "spatial_decoder"):
            prefix_with_dot = prefix + "."
            state = {
                key.removeprefix(prefix_with_dot): value
                for key, value in checkpoint["model"].items() if key.startswith(prefix_with_dot)
            }
            getattr(model, prefix).load_state_dict(state, strict=True)

    def budget(variant):
        if variant not in VARIANT_CHANNELS:
            return original_budget(variant)
        elements = 4 * VARIANT_CHANNELS[variant] * 32**2
        return {
            "common_elements": 0,
            "individual_elements": elements,
            "payload_bytes_3bit_per_gop": elements * 3 // 8,
            "cbr_dimension_ratio_256_canvas": elements / (4 * 3 * 256**2),
        }

    runner.VARIANTS.update({name: (channels, 32) for name, channels in VARIANT_CHANNELS.items()})
    runner.build_model = build
    runner.initialize_trunk = initialize
    runner.budget = budget
