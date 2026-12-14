"""Trainable 16x16 base and ordered residual bottlenecks around pretrained Common32."""
import importlib
import sys
import torch
from torch import nn
from .runtime import ROOT, sha256

VARIANT = 'scalable_common16_c32_g8_b6_v1'
PRETRAINED_SHA256 = '8ecfccf0004d46e5022c2881f376652fa3729d60cebd38c76f25bbefafb6570c'
MODES = (0, 5, 8)


def build_backbone():
    source = ROOT / 'vendor/source'
    sys.path[:0] = [str(source/'tools'), str(source/'step')]
    stage = importlib.import_module('stage1_codec')
    codec = importlib.import_module('40_residual_full_codec')
    return stage.build_model(codec, stage.COMMON32_VARIANT)


class Analysis(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.Tanh())

    def forward(self, x):
        return self.layers(x.flatten(0, 1)).unflatten(0, x.shape[:2])


class Synthesis(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 32, 3, padding=1))

    def forward(self, x):
        return self.layers(x.flatten(0, 1)).unflatten(0, x.shape[:2])


def quantize(x, training, mode='noise'):
    x = x.clamp(-1, 1).float()
    step = 2.0 / 63
    rounded = -1 + torch.round((x+1)/step)*step
    if not training:return rounded
    if mode=='ste':return x+(rounded-x).detach()
    if mode=='noise':return x+(torch.rand_like(x)-.5)*step
    raise ValueError('Unknown training quantizer')


class ScalableCodec(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = build_backbone()
        self.quantization_mode = 'noise'
        if pretrained:
            path = ROOT / 'assets/narrow_pretrained.pt'
            if sha256(path) != PRETRAINED_SHA256:
                raise ValueError('Unexpected pretrained narrow checkpoint')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved.get('variant') != 'mstvsclike_common32' or saved.get('quantization_bits') != 6:
                raise ValueError('Expected a trained narrow six-bit Common32 checkpoint')
            self.backbone.load_state_dict(saved['model'], strict=True)
        self.base_analysis, self.base_synthesis = Analysis(), Synthesis()
        self.enhancement_analysis, self.enhancement_synthesis = Analysis(), Synthesis()

    def freeze_backbone(self, freeze):
        self.backbone.requires_grad_(not freeze)

    def encode_features(self, video):
        b = self.backbone
        spatial = b.encode_spatial(video.flatten(0, 1)).unflatten(0, video.shape[:2])
        temporal, aux = b.encoder_context(spatial)
        common = temporal[:, :1] + b.common_delta(temporal.transpose(1, 2)).transpose(1, 2)
        base = quantize(self.base_analysis(common), self.training, self.quantization_mode)
        # Prediction uses the SAME quantized-and-restored base at both endpoints.
        restored_base = self.base_synthesis(base)
        residual = temporal[:, 1:] - b.predict(restored_base)
        enhancement = quantize(self.enhancement_analysis(residual), self.training, self.quantization_mode)
        return base, enhancement, aux

    def decode_features(self, base, enhancement, groups):
        if type(groups) is not int or not 0 <= groups <= 8:
            raise ValueError('Enhancement prefix must contain 0..8 groups')
        if base.shape[1:] != (1, 32, 16, 16) or enhancement.shape[1:] != (3, 32, 16, 16):
            raise ValueError('Wrong scalable feature layout')
        mask = enhancement.new_zeros((1, 1, 32, 1, 1))
        mask[:, :, :groups*4] = 1
        restored_base = self.base_synthesis(base)
        restored_residual = self.enhancement_synthesis(enhancement * mask)
        # Do not turn a synthesis bias into a fictitious enhancement in base-only mode.
        if groups == 0:
            restored_residual = restored_residual * 0
        return self.backbone.decode_features(restored_base, restored_residual)

    def forward(self, video, groups):
        base, enhancement, encoder_aux = self.encode_features(video)
        output, decoder_aux = self.decode_features(base, enhancement, groups)
        return output, (encoder_aux+decoder_aux)*.5


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('variant') != VARIANT:
        raise ValueError('Not a scalable Common16 checkpoint; legacy LAN packages cannot load it')
    model = ScalableCodec(pretrained=False)
    model.quantization_mode = checkpoint.get('arguments',{}).get('qat_mode','noise')
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device), checkpoint
