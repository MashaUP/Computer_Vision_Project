"""One interface for every encoder-decoder in the comparison.

``encode(x)`` takes RGB in [0, 1] (B, 3, H, W), applies the input normalisation of the original
method and returns the feature pyramid, finest first: ``feats[-1]`` is the deepest map
(stride 32), the one LeJEPA is applied to. ``decode(feats, hw)`` returns the decoder's native
output and ``to_depth(out)`` converts it to a positive depth.

The ``output_kind`` of each model says what ``decode`` returns:

* ``sigmoid_disparity``: FlexDepth, Monodepth2 convention, in (0, 1).
* ``relu_inverse_depth``: ZipDepth, affine-invariant inverse depth in [0, inf).
* ``depth``: BoRe-Depth (1 / (10 * sigmoid + 0.01), SC-Depth style) and METER (metric depth).

How decoder outputs are trained in step 3 (photometric vs. GT loss) is still open.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sota import loader


class DepthBaseline(nn.Module):
    name = "base"
    output_kind = "depth"

    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.encoder_frozen = False

    def freeze_encoder(self) -> "DepthBaseline":
        """Step 3: encoder frozen *and* in eval mode, so BatchNorm statistics never change.

        ``train()`` below keeps it in eval mode afterwards (FlexDepth's ``--freeze_encoder`` only
        disabled gradients and left BatchNorm updating).
        """
        self.encoder_frozen = True
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        return self

    def decoder_parameters(self) -> list[nn.Parameter]:
        """Trainable parameters in step 3 (override if a small fusion layer lives on the encoder)."""
        return list(self.decoder.parameters())

    def train(self, mode: bool = True) -> "DepthBaseline":
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()  # note: BoRe's MPViT.train() returns None, so never chain .eval()
        return self

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        raise NotImplementedError

    def decode(self, feats: list[torch.Tensor], hw: tuple[int, int]) -> torch.Tensor:
        raise NotImplementedError

    def decode_scales(self, feats: list[torch.Tensor], hw: tuple[int, int]) -> list[torch.Tensor]:
        """Every output scale the photometric loss uses, finest first (default: only ``decode``)."""
        return [self.decode(feats, hw)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x), x.shape[-2:])

    def to_depth(self, out: torch.Tensor, min_depth: float = 0.1, max_depth: float = 80.0) -> torch.Tensor:
        """Native output -> positive depth (scale is learned by the decoder; metrics align it)."""
        return out.clamp(min=min_depth)

    def deepest_channels(self) -> int:
        with torch.no_grad():
            was_training = self.encoder.training
            self.encoder.eval()
            c = self.encode(torch.rand(1, 3, 128, 128, device=next(self.parameters()).device))[-1].shape[1]
            self.encoder.train(was_training)
        return c


class FlexDepth(DepthBaseline):
    name = "flexdepth"
    output_kind = "sigmoid_disparity"

    def __init__(self, scale: str = "n"):
        with loader.isolated_import("flexdepth", chdir=True):
            from options import FlexdepthOptions
            import networks

            opts_obj = FlexdepthOptions()
            opts_obj.options = opts_obj.parser.parse_args(
                ["--encoder_model_type", f"yolo11{scale}-seg", "--decoder_model_type", f"flex{scale}", "--dy_mu"]
            )
            opts_obj._apply_decoder_defaults()
            opts_obj._validate_decoder_options()
            opt = opts_obj.options
            enc = networks.YOLOEncoder(False, scale=f"{scale}-seg")
            dec = networks.FlexDepthDecoder(enc.num_ch_enc, opt.scales, scale=scale, opt=opt)
        super().__init__(enc, dec)
        self.scale = scale
        # FlexDepth's FLOPs profiler forwards torch.empty() through the live encoder: BN running stats can come out NaN
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.reset_running_stats()

    def encode(self, x):
        return list(self.encoder(x))  # YOLOEncoder normalises internally: (x - 0.45) / 0.225

    def decode(self, feats, hw):
        return self.decoder(feats)[("disp", 0)]

    def decode_scales(self, feats, hw):
        out = self.decoder(feats)               # Monodepth2 decoder: 4 sigmoid disparities, 1/1 .. 1/8
        return [out[("disp", s)] for s in range(4)]

    def to_depth(self, out, min_depth=0.1, max_depth=80.0):
        # Monodepth2 disp_to_depth: sigmoid disparity spans [1/max_depth, 1/min_depth]
        return 1.0 / (1.0 / max_depth + (1.0 / min_depth - 1.0 / max_depth) * out)

    # ---- stage 2 of the original FlexDepth training (training/trainer.py, stage2_epochs > 0)
    def as_teacher(self, freeze: int) -> "FlexDepth":
        """Frozen copy whose decoder also returns its last feature map: ``freeze`` 1 = the end-of-stage-1 teacher,
        2 = the moving teacher (the keys ``disp_f`` / ``disp_f_0`` of the original decoder)."""
        # a fresh model + state_dict, not deepcopy: the encoder / decoder cache graph-carrying tensors of their last forward
        t = FlexDepth(self.scale).to(next(self.parameters()).device)
        t.load_state_dict(self.state_dict())
        t.decoder.freeze = freeze
        return t.requires_grad_(False)

    def decode_teacher(self, feats):
        """Teacher heads: the 4 sigmoid disparities and the decoder feature map ``(B, C, H, W)`` for MuPredictor."""
        out, k = self.decoder(feats), ("" if self.decoder.freeze == 1 else "_0")
        return [out[(f"disp_f{k}", s)] for s in range(4)], out[f"feature_disp{k}"]

    def stage2_nets(self, dy_mu: bool, pretrained: bool = True) -> "FlexDepthStage2":
        return FlexDepthStage2(self.decoder.num_ch_dec[1], dy_mu, pretrained)


class FlexDepthStage2(nn.Module):
    """Uncertainty net of the original stage 2 (3-frame ResNet-18 + ``VarDecoder``) and, with ``dy_mu``, ``MuPredictor``."""

    def __init__(self, mu_channels: int, dy_mu: bool, pretrained: bool = True):
        super().__init__()
        with loader.isolated_import("flexdepth", chdir=True):
            import networks

            self.var_encoder = networks.ResnetEncoder(18, pretrained, num_input_images=3)
            self.var_decoder = networks.VarDecoder(self.var_encoder.num_ch_enc, range(4))
            self.mu = networks.MuPredictor(mu_channels, target_mu=0.1) if dy_mu else None

    def forward(self, frames):
        """``frames``: target, previous, next concatenated ``(B, 9, H, W)`` -> 4 variance maps in (0, 1)."""
        out = self.var_decoder(self.var_encoder(frames))
        return [out[("var", s)] for s in range(4)]

    def predict_mu(self, f_final, f_first):
        return self.mu(f_final, f_first)           # (B, 1, 1, 1) in [0.08, 0.15]


class ZipDepth(DepthBaseline):
    name = "zipdepth"
    output_kind = "relu_inverse_depth"

    def __init__(self, variant: str = "base"):
        model = loader.load_zipdepth(variant)
        super().__init__(model.encoder, model.decoder)
        self.register_buffer("mean", model.mean.clone(), persistent=False)
        self.register_buffer("std", model.std.clone(), persistent=False)
        self.variant = variant

    def encode(self, x):
        s_half, feats = self.encoder((x - self.mean) / self.std)  # ZipDepth normalises in its forward
        return [s_half, *feats]

    def decode(self, feats, hw):
        return self.decoder(feats[0], feats[1:], tuple(hw))

    def to_depth(self, out, min_depth=0.1, max_depth=80.0):
        return 1.0 / (out + 1.0 / max_depth)  # inverse depth, bounded by max_depth

    def freeze_encoder(self) -> "ZipDepth":
        super().freeze_encoder()
        # cross_scale.low_to_high (18,432 params) is not reached from the deepest map, so train it with the decoder
        self.encoder.cross_scale.low_to_high.requires_grad_(True)
        return self

    def decoder_parameters(self) -> list[nn.Parameter]:
        return list(self.decoder.parameters()) + list(self.encoder.cross_scale.low_to_high.parameters())


class BoReDepth(DepthBaseline):
    name = "bore"
    output_kind = "depth"

    def __init__(self):
        model = loader.load_bore()
        super().__init__(model.encoder, model.decoder)
        # ImageNet statistics: those of the released BoRe-Depth inference (sota/bore_depth/datasets/transforms.py)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def encode(self, x):
        return list(self.encoder((x - self.mean) / self.std))

    def decode(self, feats, hw):
        return self.decoder(feats)[0]  # finest-scale depth

    def enable_grad_checkpointing(self):
        """Recompute every MPViT block (attention layer, InvRes, patch embedding) in the backward pass: same gradients,
        less memory, slower.

        Per block, not per stage: a whole stage recomputed at once re-materialises all its activations together and the
        dense recipe (256 / 128 px views) still ran out of memory (lab, 15/12). The forwards are wrapped on the instances
        (``sota/`` untouched, state-dict keys unchanged). The recompute updates BatchNorm running statistics twice per
        step; harmless here, as fine-tuning re-estimates them (bn_lists).
        """
        from torch.utils.checkpoint import checkpoint

        for m in self.encoder.modules():
            if type(m).__name__ in ("MHCABlock", "ResBlock", "DWCPatchEmbed"):
                fwd = m.forward
                m.forward = lambda *a, _f=fwd: (checkpoint(_f, *a, use_reentrant=False)
                                                if torch.is_grad_enabled() else _f(*a))
        return self


class METER(DepthBaseline):
    """Phase-1 METER (``models/meter.py``) behind the same interface."""
    name = "meter"
    output_kind = "depth"

    def __init__(self, arch: str = "xxs", skip_from_transformer: bool = False):
        from models.meter import METERModel

        m = METERModel(arch, skip_from_transformer=skip_from_transformer, verbose=False)
        super().__init__(m.encoder, m.decoder)
        self.arch = arch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def encode(self, x):
        out, skips = self.encoder((x - self.mean) / self.std)  # ImageNet normalisation (phase 1)
        return [*skips, out]

    def decode(self, feats, hw):
        return self.decoder(feats[-1], feats[:-1])


MODEL_NAMES = ("flexdepth", "zipdepth", "bore", "meter")


def build_model(name: str, variant: str | None = None) -> DepthBaseline:
    """``flexdepth`` (n|s|m...), ``zipdepth`` (base|small), ``bore``, ``meter`` (xxs|xs|s): see ``MODEL_NAMES``."""
    if name == "flexdepth":
        return FlexDepth(variant or "n")
    if name == "zipdepth":
        return ZipDepth(variant or "base")
    if name == "bore":
        return BoReDepth()
    if name == "meter":
        return METER(variant or "xxs")
    raise ValueError(f"unknown model {name!r}")
