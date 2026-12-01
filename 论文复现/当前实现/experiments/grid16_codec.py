"""Stage I variant retaining a 16x16 temporal grid at the spatial72 payload."""

import torch
from torch import nn
from torch.nn import functional as F


NAME = "grid16c18"
NEW_LAYERS = (
    "temporal_encoder.stage5.merge.",
    "temporal_decoder.decode_stage5.expansion.",
    "individual_extractor.",
    "individual_upsample.",
)


class Grid16Codec(nn.Module):
    def __init__(self, source, codec, individual_branch):
        super().__init__()
        for name, module in source.named_children():
            self.add_module(name, module)
        self.moe_counts = source.moe_counts
        # Both calls receive NCHW inside the existing temporal stages.
        self.temporal_encoder.stage5.merge = nn.Conv2d(96, 120, kernel_size=1)
        self.temporal_decoder.decode_stage5.expansion = nn.Conv2d(120, 96, kernel_size=1)
        self.individual_extractor = individual_branch(codec.study.base, 18, sender=True)
        self.individual_upsample = individual_branch(codec.study.base, 18, sender=False)

    def forward(self, video):
        if video.ndim != 5 or video.shape[1:] != (4, 3, 256, 256):
            raise ValueError("grid16c18 requires [B,4,3,256,256]")
        spatial = self.spatial_encoder(video.flatten(0, 1)).unflatten(0, video.shape[:2])
        temporal, enc_aux = self.temporal_encoder(spatial, return_aux=True)
        common_full = self.common_extractor(temporal).squeeze(1)
        common = F.avg_pool2d(common_full, 2)
        common_before_quantization = F.interpolate(common, scale_factor=2, mode="nearest").unsqueeze(1)
        individual, extract_aux = self.individual_extractor(
            temporal - common_before_quantization, return_aux=True
        )
        common_q = self.common_quantizer(common.unsqueeze(1))
        individual_q = self.individual_quantizer(individual)
        restored_common = F.interpolate(common_q.squeeze(1), scale_factor=2, mode="nearest").unsqueeze(1)
        expanded, upsample_aux = self.individual_upsample(individual_q, return_aux=True)
        decoded, dec_aux = self.temporal_decoder(restored_common + expanded, return_aux=True)
        reconstructed = self.spatial_decoder(decoded.flatten(0, 1)).reshape_as(video)
        aux = sum(
            value * count for value, count in
            zip((enc_aux, extract_aux, upsample_aux, dec_aux), self.moe_counts)
        ) / sum(self.moe_counts)
        with torch.no_grad():
            saturation = {
                name: ((tensor < -1) | (tensor > 1)).float().mean().item()
                for name, tensor in (("common", common), ("individual", individual))
            }
        return reconstructed, aux, saturation


def register(runner):
    build_original = runner.build_model
    initialize_original = runner.initialize_trunk

    def build(codec, variant):
        if variant != NAME:
            return build_original(codec, variant)
        source = build_original(codec, "baseline")
        return Grid16Codec(source, codec, runner.ProjectedIndividualBranch)

    def initialize(model, checkpoint):
        if not isinstance(model, Grid16Codec):
            return initialize_original(model, checkpoint)
        if checkpoint["config"]["model_variant"] != runner.BASE_MODEL:
            raise ValueError("grid16c18 initialization requires the original Step40/56 checkpoint")
        compatible = {
            key: value for key, value in checkpoint["model"].items()
            if not key.startswith(NEW_LAYERS)
        }
        loaded = model.load_state_dict(compatible, strict=False)
        expected = {key for key in model.state_dict() if key.startswith(NEW_LAYERS)}
        if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
            raise RuntimeError("grid16c18 shared trunk does not match the checkpoint")

    runner.VARIANTS[NAME] = (18, 16)
    runner.build_model = build
    runner.initialize_trunk = initialize
