"""Full-grid common and per-frame residual codec initialized from Spatial32."""

import torch
from torch import nn
from torch.nn import functional as F

from mstvsc_aligned_codec import resized, uniform_quantizer


CHANNELS = 32


def zero_layer(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class TemporalResidual(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.block = base.step07.SwinBlock3D(dim=CHANNELS, num_heads=4, window_size=(4, 4, 4),
                                              shift_size=(0, 0, 0))
        base.step11.replace_mlp_with_moe(self.block, num_experts=4, top_k=2)
        self.projection = zero_layer(nn.Conv2d(CHANNELS, CHANNELS, 1))

    def forward(self, features):
        transformed, aux = self.block(features, return_aux=True)
        return features + resized(transformed, self.projection), aux


class Common32Codec(nn.Module):
    """Send one shared latent and three conditional per-frame residuals."""

    def __init__(self, source, base, bits):
        super().__init__()
        self.spatial_encoder = source.spatial_encoder
        self.spatial_decoder = source.spatial_decoder
        self.to_latent = nn.Conv2d(72, CHANNELS, kernel_size=1)
        self.from_latent = nn.Conv2d(CHANNELS, 72, kernel_size=1)
        self.encoder_context = TemporalResidual(base)
        self.decoder_context = TemporalResidual(base)
        self.common_delta = zero_layer(nn.Conv3d(CHANNELS, CHANNELS, (4, 3, 3), padding=(0, 1, 1)))
        self.residual_prediction = zero_layer(nn.Conv2d(CHANNELS, 3 * CHANNELS, 1))
        self.common_quantizer = uniform_quantizer(source.common_quantizer, bits)
        self.individual_quantizer = uniform_quantizer(source.individual_quantizer, bits)

    def predict(self, common):
        return self.residual_prediction(common[:, 0]).unflatten(1, (3, CHANNELS))

    def encode_spatial(self, frames):
        return self.to_latent(self.spatial_encoder(frames))

    def decode_spatial(self, latent):
        return self.spatial_decoder(self.from_latent(latent))

    def encode_features(self, video):
        spatial = self.encode_spatial(video.flatten(0, 1)).unflatten(0, video.shape[:2])
        return self.encode_temporal(spatial)

    def encode_temporal(self, spatial):
        temporal, aux = self.encoder_context(spatial)
        delta = self.common_delta(temporal.transpose(1, 2)).transpose(1, 2)
        common = temporal[:, :1] + delta
        common_q = self.common_quantizer(common)
        # Predict from the quantized shared feature so both sides use the same prediction.
        individual = temporal[:, 1:] - self.predict(common_q)
        with torch.no_grad():
            saturation = {"common": (common.abs() > 1).float().mean().item(),
                          "individual": (individual.abs() > 1).float().mean().item()}
        return common_q, self.individual_quantizer(individual), (aux, saturation)

    def decode_temporal(self, common_q, individual_q):
        temporal = torch.cat((common_q, self.predict(common_q) + individual_q), dim=1)
        return self.decoder_context(temporal)

    def decode_features(self, common_q, individual_q):
        temporal, aux = self.decode_temporal(common_q, individual_q)
        frames = self.decode_spatial(temporal.flatten(0, 1))
        return frames.unflatten(0, temporal.shape[:2]), aux

    def forward(self, video):
        common, individual, (encoder_aux, saturation) = self.encode_features(video)
        frames, decoder_aux = self.decode_features(common, individual)
        return frames, (encoder_aux + decoder_aux) * .5, saturation


class Common32DetailCodec(Common32Codec):
    """Pack half-stride spatial detail into the existing 32-channel lattice."""

    def __init__(self, source, base, bits):
        super().__init__(source, base, bits)
        detail_channels = CHANNELS // 4  # Four subpixel positions per latent pixel.
        self.detail_encoder = zero_layer(nn.Conv2d(48, detail_channels, 1))
        self.detail_decoder = zero_layer(nn.Conv2d(detail_channels, 48, 1))

    def encode_spatial_parts(self, frames):
        encoder = self.spatial_encoder
        early = encoder.stage1(encoder.patch_embed(frames))
        middle = encoder.stage2(encoder.merge1(early))
        deep = encoder.stage3(encoder.merge2(middle))
        detail = F.pixel_unshuffle(self.detail_encoder(middle), 2)
        return self.to_latent(deep), detail

    def encode_spatial(self, frames):
        base, detail = self.encode_spatial_parts(frames)
        return base + detail

    def decode_spatial_parts(self, latent, detail):
        decoder = self.spatial_decoder
        deep = decoder.stage3(self.from_latent(latent))
        detail_features = self.detail_decoder(F.pixel_shuffle(detail, 2))
        middle = decoder.stage2(decoder.expand3(deep) + detail_features)
        early = decoder.stage1(decoder.expand2(middle))
        return decoder.output_activation(decoder.expand1(early))

    def decode_spatial(self, latent):
        return self.decode_spatial_parts(latent, latent)


class Common32WideDetailCodec(Common32DetailCodec):
    """Send dedicated 64×64 detail features for all four frames alongside Common32."""

    def __init__(self, source, base, bits):
        super().__init__(source, base, bits)
        # Informative sender features let the zero-initialized decoder path learn first.
        nn.init.xavier_uniform_(self.detail_encoder.weight, gain=.25)
        self.detail_quantizer = uniform_quantizer(source.individual_quantizer, bits)

    def encode_features(self, video):
        base, detail = self.encode_spatial_parts(video.flatten(0, 1))
        common, individual, (aux, saturation) = self.encode_temporal(base.unflatten(0, video.shape[:2]))
        with torch.no_grad():
            saturation["detail"] = (detail.abs() > 1).float().mean().item()
        detail = self.detail_quantizer(detail.unflatten(0, video.shape[:2]))
        common = torch.cat((common, detail[:, :1]), dim=2)
        individual = torch.cat((individual, detail[:, 1:]), dim=2)
        return common, individual, (aux, saturation)

    def decode_features(self, common_q, individual_q):
        common, first_detail = common_q.split(CHANNELS, dim=2)
        individual, later_detail = individual_q.split(CHANNELS, dim=2)
        temporal, aux = self.decode_temporal(common, individual)
        detail = torch.cat((first_detail, later_detail), dim=1)
        frames = self.decode_spatial_parts(temporal.flatten(0, 1), detail.flatten(0, 1))
        return frames.unflatten(0, temporal.shape[:2]), aux
