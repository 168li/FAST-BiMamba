"""EEG-ConvMamba baseline model.

Architecture source:
https://github.com/Jianxi-Huang/EEG-ConvMamba
Reference commit: a4448ede95066e3257724c66263b71f19625e92b

Only the original network definition is retained here. Dataset loading,
training, and result-saving functions are intentionally not duplicated.
"""

import torch
from mamba_ssm import Mamba
from torch import nn


class DropPath(nn.Module):
    """Per-sample stochastic depth without requiring timm."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x * random_tensor / keep_prob


class RMSNorm(nn.Module):
    """Portable RMSNorm matching the normalization used by the official model."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(x.dtype)
        return normalized * self.weight


class BiMambaMixer(nn.Module):
    """Official BiMamba-v2 when available, otherwise two standard Mambas."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.native_bimamba = None
        try:
            native = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                bimamba_type="v2",
                if_devide_out=True,
            )
        except TypeError:
            self.forward_mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.backward_mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.native_bimamba = native

    def forward(self, x):
        if self.native_bimamba is not None:
            return self.native_bimamba(x)
        forward_output = self.forward_mamba(x)
        backward_output = self.backward_mamba(
            x.flip(dims=[1])
        ).flip(dims=[1])
        return (forward_output + backward_output) / 2.0


class ConvMambaBlock(nn.Module):
    """Pre-normalized residual block following official VisionMamba flow."""

    def __init__(self, dim, drop_path=0.0):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mixer = BiMambaMixer(dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, hidden_states, residual=None):
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + self.drop_path(hidden_states)
        hidden_states = self.mixer(self.norm(residual))
        return hidden_states, residual


class ConvMambaEncoder(nn.Module):
    def __init__(self, embed_dim=40, depth=6, drop_path_rate=0.3):
        super().__init__()
        path_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        inter_rates = [0.0] + path_rates
        self.layers = nn.ModuleList(
            [
                ConvMambaBlock(embed_dim, drop_path=inter_rates[index])
                for index in range(depth)
            ]
        )
        self.final_drop_path = DropPath(drop_path_rate)
        self.norm_f = RMSNorm(embed_dim)

    def forward(self, x):
        residual = None
        hidden_states = x
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + self.final_drop_path(hidden_states)
        return self.norm_f(residual)


def feature_sequence_length(num_time):
    """Length after official conv/pool configuration."""
    after_temporal_conv = num_time - 15 + 1
    after_spatial_pool = (after_temporal_conv - 75) // 12 + 1
    after_projection_pool = (after_spatial_pool - 3) // 3 + 1
    if after_projection_pool < 1:
        raise ValueError(
            f"num_time={num_time} is too short for EEG-ConvMamba pooling"
        )
    return after_projection_pool


class MultiBranchFeatureExtractor(nn.Module):
    """Four temporal branches followed by spatial convolution and pooling."""

    def __init__(
        self,
        num_chan,
        num_time,
        dropout=0.5,
        temporal_filters=10,
        embed_dim=40,
    ):
        super().__init__()
        if embed_dim != temporal_filters * 4:
            raise ValueError("embed_dim must equal four times temporal_filters")
        self.num_time = num_time
        self.temporal_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(1, temporal_filters, kernel_size=(1, 15)),
                    nn.BatchNorm2d(temporal_filters),
                )
                for _ in range(4)
            ]
        )
        self.spatial_features = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=(num_chan, 1)),
            nn.BatchNorm2d(embed_dim),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 75), stride=(1, 12)),
            nn.Dropout(dropout),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=(1, 1)),
            nn.AvgPool2d((1, 3)),
            nn.Dropout(dropout),
        )

    def forward(self, eeg):
        if eeg.ndim != 3:
            raise ValueError(f"Expected [batch, channels, time], got {eeg.shape}")
        x = eeg.unsqueeze(1)
        temporal = torch.cat(
            [branch(x) for branch in self.temporal_branches], dim=1
        )
        features = self.projection(self.spatial_features(temporal))
        return features.squeeze(2).transpose(1, 2)


class ClassificationHead(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.layers(x.flatten(start_dim=1))


class EEGConvMamba(nn.Module):
    def __init__(
        self,
        num_chan,
        num_time,
        num_classes,
        depth=5,
        feature_dropout=0.5,
        embed_dim=40,
    ):
        super().__init__()
        sequence_length = feature_sequence_length(num_time)
        self.feature_extractor = MultiBranchFeatureExtractor(
            num_chan=num_chan,
            num_time=num_time,
            dropout=feature_dropout,
            temporal_filters=embed_dim // 4,
            embed_dim=embed_dim,
        )
        self.encoder = ConvMambaEncoder(
            embed_dim=embed_dim,
            depth=depth,
            drop_path_rate=0.3,
        )
        self.classifier = ClassificationHead(
            input_dim=sequence_length * embed_dim,
            num_classes=num_classes,
        )

    def forward(self, eeg):
        features = self.feature_extractor(eeg)
        features = self.encoder(features)
        return self.classifier(features)
