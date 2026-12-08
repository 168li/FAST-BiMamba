"""FAST-BiMamba: a shared configurable model for fine-grained motor EEG.

The architecture is identical across datasets. Dataset-dependent dimensions,
stack depth, dropout, and projection-head width are supplied through
``ModelConfig`` by the experiment configuration.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from mamba_ssm import Mamba
from torch import nn


@dataclass(frozen=True)
class ModelConfig:

    temporal_kernel: int = 5
    block_kernel: int = 0
    num_kernel: int = 64
    depth: int = 5
    dropout: float = 0.5
    d_state: int = 40
    d_conv: int = 4
    expand: int = 2
    spatial_reduction: int = 4
    spatial_kernel_divisor: int = 6
    frequency_reduction: int = 4
    frequency_gate_init: float = 0.1
    layer_scale_init: float = 0.1
    projection_hidden: int = 256
    projection_dim: int = 128

    def validate(self) -> None:
        if self.temporal_kernel <= 0 or self.temporal_kernel % 2 == 0:
            raise ValueError("temporal_kernel must be a positive odd integer")
        if self.block_kernel < 0 or (
            self.block_kernel > 0 and self.block_kernel % 2 == 0
        ):
            raise ValueError("block_kernel must be zero or a positive odd integer")
        if self.num_kernel <= 0 or self.depth <= 0:
            raise ValueError("num_kernel and depth must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 2 <= self.d_conv <= 4:
            raise ValueError("d_conv must be in [2, 4] for causal-conv1d")
        for name in (
            "d_state",
            "expand",
            "spatial_reduction",
            "spatial_kernel_divisor",
            "frequency_reduction",
            "projection_hidden",
            "projection_dim",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


class Conv2dWithConstraint(nn.Conv2d):
    """Two-dimensional convolution with an EEG-style max-norm constraint."""

    def __init__(self, *args, max_norm=1.0, apply_constraint=True, **kwargs):
        self.max_norm = max_norm
        self.apply_constraint = apply_constraint
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.apply_constraint:
            with torch.no_grad():
                self.weight.renorm_(p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class DynamicSpatialAdaptiveFilter(nn.Module):
    """Channel attention followed by local-to-global spatial filtering."""

    def __init__(
        self,
        *,
        num_channels: int,
        num_kernel: int,
        reduction: int,
        spatial_kernel_divisor: int,
    ):
        super().__init__()
        attention_hidden = max(1, num_kernel // reduction)
        self.spatial_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((num_channels, 1)),
            nn.Conv2d(num_kernel, attention_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(attention_hidden),
            nn.ELU(),
            nn.Conv2d(attention_hidden, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        local_kernel = min(
            num_channels,
            max(2, num_channels // spatial_kernel_divisor),
        )
        local_stride = max(1, local_kernel // 2)
        global_kernel = (num_channels - local_kernel) // local_stride + 1
        self.spatial_filter = nn.Sequential(
            Conv2dWithConstraint(
                num_kernel,
                num_kernel,
                (local_kernel, 1),
                stride=(local_stride, 1),
                groups=num_kernel,
                max_norm=2,
            ),
            nn.BatchNorm2d(num_kernel),
            nn.ELU(),
            Conv2dWithConstraint(
                num_kernel,
                num_kernel,
                (global_kernel, 1),
                groups=num_kernel,
                max_norm=2,
            ),
            nn.BatchNorm2d(num_kernel),
            nn.ELU(),
            nn.MaxPool2d((1, 2), stride=(1, 2)),
        )

    def forward(self, x):
        return self.spatial_filter(x * self.spatial_attention(x))


class BiMamba(nn.Module):
    """Independent forward/backward Mamba streams with linear fusion."""

    def __init__(self, *, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        mamba_args = {
            "d_model": d_model,
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
        }
        self.forward_mamba = Mamba(**mamba_args)
        self.backward_mamba = Mamba(**mamba_args)
        self.fusion = nn.Linear(2 * d_model, d_model)

    def forward(self, x):
        forward_features = self.forward_mamba(x)
        backward_features = self.backward_mamba(x.flip(1)).flip(1)
        return self.fusion(
            torch.cat((forward_features, backward_features), dim=-1)
        )


class FASTBiMambaBlock(nn.Module):
    """Bidirectional Mamba/frequency branch with a parallel temporal CNN."""

    def __init__(self, *, dimension: int, kernel_size: int, config: ModelConfig):
        super().__init__()
        self.normalization = nn.LayerNorm(dimension)
        self.bimamba = BiMamba(
            d_model=dimension,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
        )

        frequency_hidden = max(1, dimension // config.frequency_reduction)
        self.frequency_attention = nn.Sequential(
            nn.Linear(dimension, frequency_hidden),
            nn.GELU(),
            nn.Linear(frequency_hidden, dimension),
            nn.Sigmoid(),
        )
        self.frequency_gate = nn.Parameter(
            torch.tensor(float(config.frequency_gate_init))
        )
        self.layer_scale = nn.Parameter(
            torch.full((dimension,), float(config.layer_scale_init))
        )
        self.dropout = config.dropout

        self.cnn = nn.Sequential(
            nn.Dropout1d(p=config.dropout),
            nn.Conv1d(
                dimension,
                dimension,
                kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(dimension),
            nn.ELU(),
            nn.MaxPool1d(2, 2),
        )
        self.sequence_pool = nn.MaxPool1d(2, 2)
        self.branch_gate = nn.Sequential(
            nn.Linear(2 * dimension, dimension),
            nn.Sigmoid(),
        )

    def forward(self, sequence, convolution):
        normalized = self.normalization(sequence)
        time_features = self.bimamba(normalized)

        spectrum = torch.fft.rfft(normalized, dim=1)
        frequency_mask = self.frequency_attention(torch.abs(spectrum))
        frequency_features = torch.fft.irfft(
            spectrum * frequency_mask,
            n=sequence.size(1),
            dim=1,
        )
        hybrid = time_features + torch.tanh(self.frequency_gate) * frequency_features
        hybrid = F.dropout(hybrid, p=self.dropout, training=self.training)
        sequence = sequence + hybrid * self.layer_scale
        sequence = self.sequence_pool(sequence.transpose(1, 2)).transpose(1, 2)

        convolution = self.cnn(convolution)
        convolution_sequence = convolution.transpose(1, 2)
        gate = self.branch_gate(torch.cat((sequence, convolution_sequence), dim=-1))
        fused = gate * sequence + (1.0 - gate) * convolution_sequence
        return fused, convolution


class FASTBiMamba(nn.Module):
    """The single FAST-BiMamba implementation used for all three datasets.

    By default, :meth:`forward` returns classification logits only. Set
    ``return_projection=True`` during supervised-contrastive training. This
    keeps validation and inference independent of the projection head.
    """

    def __init__(
        self,
        *,
        num_channels: int | None = None,
        num_timepoints: int | None = None,
        num_classes: int = 3,
        config: ModelConfig | None = None,
        num_chan: int | None = None,
        num_time: int | None = None,
        depth: int | None = None,
        num_kernel: int | None = None,
        dropout: float | None = None,
    ):
        super().__init__()
        num_channels = num_channels if num_channels is not None else num_chan
        num_timepoints = (
            num_timepoints if num_timepoints is not None else num_time
        )
        if num_channels is None or num_timepoints is None:
            raise ValueError("num_channels/num_chan and num_timepoints/num_time are required")
        if config is None:
            is_five_f = num_channels == 21 and num_timepoints == 400
            config = ModelConfig(
                depth=depth if depth is not None else (4 if is_five_f else 5),
                num_kernel=num_kernel if num_kernel is not None else 64,
                dropout=dropout if dropout is not None else (0.25 if is_five_f else 0.5),
                projection_hidden=64 if is_five_f else 256,
                projection_dim=32 if is_five_f else 128,
            )
        config.validate()
        self.config = config
        self.temporal_convolution = nn.Sequential(
            Conv2dWithConstraint(
                1,
                config.num_kernel,
                (1, config.temporal_kernel),
                padding=(0, config.temporal_kernel // 2),
                max_norm=2,
            ),
            nn.BatchNorm2d(config.num_kernel),
            nn.ELU(),
        )
        self.spatial_filter = DynamicSpatialAdaptiveFilter(
            num_channels=num_channels,
            num_kernel=config.num_kernel,
            reduction=config.spatial_reduction,
            spatial_kernel_divisor=config.spatial_kernel_divisor,
        )
        block_kernel = config.block_kernel or config.temporal_kernel
        self.blocks = nn.ModuleList(
            FASTBiMambaBlock(
                dimension=config.num_kernel,
                kernel_size=block_kernel,
                config=config,
            )
            for _ in range(config.depth)
        )

        final_length = int((num_timepoints * 0.5) / (2**config.depth))
        if final_length < 1:
            raise ValueError(
                f"num_timepoints={num_timepoints} is too short for depth={config.depth}"
            )
        feature_dimension = config.num_kernel * final_length
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dimension, config.projection_hidden),
            nn.BatchNorm1d(config.projection_hidden),
            nn.GELU(),
            nn.Linear(config.projection_hidden, config.projection_dim),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(feature_dimension, num_classes),
        )

    def forward_features(self, eeg):
        features = self.temporal_convolution(eeg.unsqueeze(1))
        features = self.spatial_filter(features)
        convolution = features.squeeze(2)
        sequence = convolution.transpose(1, 2)
        for block in self.blocks:
            sequence, convolution = block(sequence, convolution)
        return sequence.flatten(start_dim=1)

    def forward_logits(self, eeg):
        """Inference path that does not execute the contrastive projection head."""
        features = self.forward_features(eeg)
        return self.classifier(features)

    def forward(self, eeg, *, return_projection: bool = True):
        features = self.forward_features(eeg)
        logits = self.classifier(features)
        if not return_projection:
            return logits
        projection = F.normalize(self.projection_head(features), dim=1)
        return logits, projection


__all__ = ["FASTBiMamba", "ModelConfig"]


if __name__ == "__main__":
    # Standalone input/output example 
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This example requires CUDA because mamba-ssm uses fused CUDA kernels."
        )

    example_device = torch.device("cuda:0")
    example_config = ModelConfig(
        depth=5,
        dropout=0.5,
        projection_hidden=256,
        projection_dim=128,
    )
    example_model = FASTBiMamba(
        num_channels=128,
        num_timepoints=1400,
        num_classes=3,
        config=example_config,
    ).to(example_device)
    example_model.eval()

    example_eeg = torch.randn(4, 128, 1400, device=example_device)
    with torch.no_grad():
        example_logits = example_model.forward_logits(example_eeg)

    print(f"Input shape:  {tuple(example_eeg.shape)}")
    print(f"Output shape: {tuple(example_logits.shape)}")
    print("Output logits:")
    print(example_logits)
