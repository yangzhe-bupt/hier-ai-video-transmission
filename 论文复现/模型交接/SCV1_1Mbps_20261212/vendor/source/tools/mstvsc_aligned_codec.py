"""MSTVSC-style shared and per-frame residual codec for Stage I."""

import torch
from torch import nn

COMMON_CHANNELS = 128
INDIVIDUAL_CHANNELS = 384


def resized(frames, layer):
    return layer(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])


def uniform_quantizer(original, bits):
    return type(original)(bits=bits, min_value=original.min_value, max_value=original.max_value)


class AlignedCodec(nn.Module):
    """A spatial–temporal codec with shared and per-frame residual latents."""

    def __init__(self, source, base, projection, bits):
        super().__init__()
        self.spatial_encoder = source.spatial_encoder
        self.spatial_decoder = source.spatial_decoder
        self.temporal_encoder = source.temporal_encoder
        self.temporal_decoder = source.temporal_decoder
        self.common_extractor = source.common_extractor

        # Keep the second temporal stage at 16x16 to limit loss of detail.
        self.temporal_encoder.stage5.merge = nn.Conv2d(96, 120, 1)
        self.temporal_decoder.decode_stage5.expansion = nn.Conv2d(120, 96, 1)
        self.common_projection = projection(120, COMMON_CHANNELS)
        self.common_restore = projection(COMMON_CHANNELS, 120)
        self.individual_downsample = base.step06.PatchMerging(120, INDIVIDUAL_CHANNELS)
        self.individual_upsample = base.step06.PatchExpansion(INDIVIDUAL_CHANNELS, 120)
        self.individual_encode = base.step07.SwinBlock3D(dim=INDIVIDUAL_CHANNELS, num_heads=6,
                                                          window_size=(4, 4, 4), shift_size=(0, 0, 0))
        self.individual_decode = base.step07.SwinBlock3D(dim=INDIVIDUAL_CHANNELS, num_heads=6,
                                                          window_size=(4, 4, 4), shift_size=(0, 0, 0))
        for block in (self.individual_encode, self.individual_decode):
            base.step11.replace_mlp_with_moe(block, num_experts=4, top_k=2)
        self.common_quantizer = uniform_quantizer(source.common_quantizer, bits)
        self.individual_quantizer = uniform_quantizer(source.individual_quantizer, bits)
        self.moe_counts = (source.moe_counts[0], 1, 1, source.moe_counts[-1])

    def encode_features(self, video):
        spatial = resized(video, self.spatial_encoder)
        temporal, temporal_aux = self.temporal_encoder(spatial, return_aux=True)
        common = self.common_projection(self.common_extractor(temporal))
        residual = temporal - self.common_restore(common)
        individual, individual_aux = self.individual_encode(resized(residual, self.individual_downsample), return_aux=True)
        return common, individual, (temporal_aux, individual_aux)

    def decode_features(self, common, individual):
        detail, detail_aux = self.individual_decode(individual, return_aux=True)
        merged = self.common_restore(common) + resized(detail, self.individual_upsample)
        spatial, temporal_aux = self.temporal_decoder(merged, return_aux=True)
        return resized(spatial, self.spatial_decoder), (detail_aux, temporal_aux)

    def forward(self, video):
        common, individual, encoder_aux = self.encode_features(video)
        reconstructed, decoder_aux = self.decode_features(self.common_quantizer(common),
                                                           self.individual_quantizer(individual))
        terms = zip((*encoder_aux, *decoder_aux), self.moe_counts, strict=True)
        aux = sum(term * count for term, count in terms) / sum(self.moe_counts)
        with torch.no_grad():
            saturation = {"common": (common.abs() > 1).float().mean().item(),
                          "individual": (individual.abs() > 1).float().mean().item()}
        return reconstructed, aux, saturation
